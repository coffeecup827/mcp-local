import logging
import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_local.config import Settings
from mcp_local.engine.patcher import PatchError, apply_patches, parse_search_replace
from mcp_local.llm_client import ChatMessage, LlamaClient, LLMClientError
from mcp_local.logger_config import logger_config
from mcp_local.workspace import Workspace, WorkspaceError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppContext:
  """Shared resources created once at startup and injected into every tool."""

  http: httpx.AsyncClient
  settings: Settings
  llm: LlamaClient
  workspace: Workspace


@asynccontextmanager
async def app_lifespan(_server: MCPServer) -> AsyncGenerator[AppContext, None]:
  settings = Settings()
  logger_config(settings.log_level)
  timeout = httpx.Timeout(settings.llm_timeout_seconds, connect=5.0)

  async with httpx.AsyncClient(
    base_url=settings.llm_base_url,
    timeout=timeout,
  ) as client:
    try:
      resp = await client.get("/health", timeout=5.0)
      logger.info(
        "Startup probe %s/health -> HTTP %s",
        settings.llm_base_url,
        resp.status_code,
      )
    except httpx.HTTPError as exc:
      logger.warning(
        "llama-server unreachable at %s during startup (%s); "
        "server will stay up and retry on tool calls.",
        settings.llm_base_url,
        exc,
      )

    llm = LlamaClient(client, settings)
    workspace = Workspace(settings.workspace_root)
    try:
      yield AppContext(settings=settings, http=client, llm=llm, workspace=workspace)
    finally:
      logger.info("Shutting down mcp-local lifespan and closing HTTP pool.")


_OUTER_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\n(.*)\n```\s*$", re.DOTALL)
_MD_OUTER_FENCE_RE = re.compile(r"^\s*(`{3,4})(?:markdown|md)\n(.*)\n\1\s*$", re.DOTALL)

_WRITE_SYSTEM_PROMPT = (
  "You are a local file-writing worker. Output ONLY the exact, complete contents of the "
  "target file matching the instructions. Do not add conversational preamble, postscript, "
  "or an outer Markdown fence wrapping the entire file.\n"
  "Rules:\n"
  "1. Never use placeholders or omissions (such as '# ... existing code ...').\n"
  "2. Use only APIs, types, and signatures given in the instructions or reference context.\n"
  "3. Match the formatting, typing, and conventions of the reference context files."
)


def _strip_outer_fence(raw: str, target: Path) -> str:
  """Unwrap an accidental outer fence while preserving internal fences in .md files."""
  if target.suffix.lower() in {".md", ".markdown"}:
    match = _MD_OUTER_FENCE_RE.match(raw)
    return match.group(2) if match else raw.strip("\r\n")

  match = _OUTER_FENCE_RE.match(raw)
  return match.group(1) if match else raw.strip("\r\n")


async def run_write_file(
  app: AppContext,
  path: str,
  instructions: str,
  context_files: Sequence[str] | None = None,
  ctx: Context[AppContext] | None = None,
) -> dict[str, object]:
  """Generate and write a full file inside the workspace (single-shot)."""
  try:
    target = app.workspace.resolve_path(path)
    context_payload = app.workspace.load_context(
      context_files,
      exclude=target,
      max_chars=app.settings.max_context_chars,
    )
  except WorkspaceError as exc:
    raise ToolError(str(exc)) from exc

  if ctx is not None:
    await ctx.report_progress(
      progress=0.25,
      total=1.0,
      message=f"Generating '{path}' via local LLM...",
    )

  messages: list[ChatMessage] = [
    ChatMessage(role="system", content=_WRITE_SYSTEM_PROMPT),
    ChatMessage(
      role="user",
      content=(
        f"Target file: {path}\n\n"
        f"Reference context:\n{context_payload}\n\n"
        f"Instructions:\n{instructions}"
      ),
    ),
  ]

  try:
    result = await app.llm.complete(messages)
  except LLMClientError as exc:
    raise ToolError(f"Local LLM request failed: {exc}") from exc

  code = _strip_outer_fence(result.content, target)
  if not code.strip():
    raise ToolError(f"write_file produced empty content for '{path}'.")
  if not code.endswith("\n"):
    code += "\n"

  if ctx is not None:
    await ctx.report_progress(progress=0.85, total=1.0, message=f"Writing '{path}'...")

  try:
    app.workspace.write_text(path, code)
  except WorkspaceError as exc:
    raise ToolError(str(exc)) from exc

  if ctx is not None:
    await ctx.report_progress(progress=1.0, total=1.0, message=f"Wrote '{path}'.")

  return {
    "status": "ok",
    "path": path,
    "lines": len(code.splitlines()),
  }


_PATCH_SYSTEM_PROMPT = (
  "You are a precise local code-patching worker. Output ONLY one or more SEARCH/REPLACE "
  "blocks in this exact format:\n"
  "<<<<<<< SEARCH\n"
  "<exact existing lines from the target file>\n"
  "=======\n"
  "<replacement lines>\n"
  ">>>>>>> REPLACE\n\n"
  "Rules:\n"
  "1. Copy SEARCH lines verbatim from the target file, including exact indentation.\n"
  "2. Include enough surrounding lines in SEARCH so it matches uniquely once.\n"
  "3. Leave the REPLACE section empty only when deleting lines.\n"
  "4. Never output the whole file or use placeholders like '# ... existing code ...'.\n"
  "5. Implement the instructions literally using only APIs and signatures given in the "
  "instructions, target file, or reference context."
)


async def run_patch_file(
  app: AppContext,
  path: str,
  instructions: str,
  context_files: Sequence[str] | None = None,
  ctx: Context[AppContext] | None = None,
) -> dict[str, object]:
  """Generate, apply in memory, and write SEARCH/REPLACE patches with retries on PatchError."""
  try:
    target = app.workspace.resolve_path(path)
    original = app.workspace.read_text(path)
    context_payload = app.workspace.load_context(
      context_files,
      exclude=target,
      max_chars=app.settings.max_context_chars,
    )
  except WorkspaceError as exc:
    raise ToolError(str(exc)) from exc

  lang = target.suffix.lstrip(".")
  messages: list[ChatMessage] = [
    ChatMessage(role="system", content=_PATCH_SYSTEM_PROMPT),
    ChatMessage(
      role="user",
      content=(
        f"Target file: {path}\n"
        f"```{lang}\n{original}\n```\n\n"
        f"Reference context:\n{context_payload}\n\n"
        f"Instructions:\n{instructions}"
      ),
    ),
  ]

  max_attempts = app.settings.max_retries
  last_error = "unknown patch error"
  for attempt in range(1, max_attempts + 1):
    if ctx is not None:
      await ctx.report_progress(
        progress=float(attempt - 1),
        total=float(max_attempts),
        message=f"Patching '{path}' (attempt {attempt}/{max_attempts})...",
      )

    try:
      result = await app.llm.complete(messages)
    except LLMClientError as exc:
      raise ToolError(f"Local LLM request failed: {exc}") from exc

    try:
      blocks = parse_search_replace(result.content)
      patched = apply_patches(original, blocks, filename=path)
    except PatchError as exc:
      last_error = str(exc)
      logger.warning(
        "patch_file failed to apply for %s (attempt %d/%d): %s",
        path,
        attempt,
        max_attempts,
        last_error,
      )
      messages.append(ChatMessage(role="assistant", content=result.content))
      messages.append(
        ChatMessage(
          role="user",
          content=(
            f"Your patch could not be applied:\n{last_error}\n\n"
            "Fix the SEARCH/REPLACE block(s) so every SEARCH section matches the target "
            "file verbatim and uniquely. Output ONLY the corrected SEARCH/REPLACE block(s)."
          ),
        )
      )
      continue

    try:
      app.workspace.write_text(path, patched.content)
    except WorkspaceError as exc:
      raise ToolError(str(exc)) from exc

    if ctx is not None:
      await ctx.report_progress(
        progress=float(max_attempts),
        total=float(max_attempts),
        message=f"Applied {len(blocks)} patch block(s) to '{path}'.",
      )

    return {
      "status": "ok",
      "path": path,
      "blocks_applied": len(blocks),
      "attempts": attempt,
      "diff": patched.diff,
    }

  raise ToolError(
    f"patch_file failed for '{path}' after {max_attempts} attempts: {last_error}"
  )


mcp = MCPServer("mcp-local", lifespan=app_lifespan)


@mcp.tool()
async def ping_llm(ctx: Context[AppContext]) -> dict[str, Any]:
  """Check whether the local llama-server is reachable and ready for inference."""
  app = ctx.request_context.lifespan_context
  try:
    health_resp = await app.http.get("/health", timeout=5.0)
    health_resp.raise_for_status()
    health_body: Any = health_resp.json()
  except httpx.ConnectError as exc:
    raise ToolError(
      f"Cannot reach llama-server at {app.settings.llm_base_url}. "
      "Start it with `systemctl --user start llama-qwen`."
    ) from exc
  except httpx.HTTPStatusError as exc:
    raise ToolError(
      f"llama-server /health returned HTTP {exc.response.status_code}: "
      f"{exc.response.text[:200]}"
    ) from exc
  except (httpx.HTTPError, ValueError) as exc:
    raise ToolError(f"Invalid response probing llama-server /health: {exc}") from exc

  return {
    "base_url": app.settings.llm_base_url,
    "configured_model": app.settings.llm_model,
    "health": health_body,
  }


@mcp.tool()
async def patch_file(
  ctx: Context[AppContext],
  path: str,
  instructions: str,
  context_files: list[str] | None = None,
) -> dict[str, object]:
  """Apply targeted SEARCH/REPLACE edits to an existing workspace file via the local LLM.

  Args:
    path: Workspace-relative path of the existing file to edit.
    instructions: Exact specification of the changes to apply.
    context_files: Optional list of workspace-relative reference files to include.
  """
  app = ctx.request_context.lifespan_context
  return await run_patch_file(app, path, instructions, context_files, ctx=ctx)


@mcp.tool()
async def write_file(
  ctx: Context[AppContext],
  path: str,
  instructions: str,
  context_files: list[str] | None = None,
) -> dict[str, object]:
  """Create or overwrite a workspace file using the local LLM.

  Args:
    path: Workspace-relative path of the file to create or overwrite.
    instructions: Exact specification of what the file should contain.
    context_files: Optional list of workspace-relative reference files to include.
  """
  app = ctx.request_context.lifespan_context
  return await run_write_file(app, path, instructions, context_files, ctx=ctx)


def main() -> None:
  """CLI entry point for running mcp-local over stdio transport."""
  mcp.run(transport="stdio")