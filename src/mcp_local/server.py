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
from mcp_local.engine.validator import validate_syntax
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
  "You are a precise local file-writing worker. Follow these rules strictly:\n"
  "1. Output ONLY the complete, final contents of the target file.\n"
  "2. Never add conversational preamble, explanations, or an outer Markdown fence wrapping "
  "the file.\n"
  "3. Never use placeholders or omissions (such as '# ... existing code ...').\n"
  "4. Implement the instructions literally—use only APIs, imports, and signatures given in the "
  "instructions or reference context; do not invent undocumented methods or unrelated refactors.\n"
  "5. Match the indentation, typing, and conventions of the reference context files."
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
) -> dict[str, object]:
  """Generate, syntax-check, and write a full file inside the workspace."""
  try:
    target = app.workspace.resolve_path(path)
  except WorkspaceError as exc:
    raise ToolError(str(exc)) from exc

  context_payload = app.workspace.load_context(
    context_files,
    exclude=target,
    max_chars=app.settings.max_context_chars,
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

  last_error = "unknown syntax error"
  for attempt in range(1, app.settings.max_retries + 1):
    try:
      result = await app.llm.complete(messages)
    except LLMClientError as exc:
      raise ToolError(f"Local LLM request failed: {exc}") from exc

    code = _strip_outer_fence(result.content, target)
    if code and not code.endswith("\n"):
      code += "\n"

    validation = validate_syntax(target, code)
    if validation.valid:
      try:
        app.workspace.write_text(path, code)
      except WorkspaceError as exc:
        raise ToolError(str(exc)) from exc

      return {
        "status": "ok",
        "path": path,
        "lines": len(code.splitlines()),
        "attempts": attempt,
        "checker": validation.checker,
      }

    last_error = validation.error or "syntax check failed"
    logger.warning(
      "write_file syntax check failed for %s (attempt %d/%d): %s",
      path,
      attempt,
      app.settings.max_retries,
      last_error,
    )
    messages.append(ChatMessage(role="assistant", content=code))
    messages.append(
      ChatMessage(
        role="user",
        content=(
          f"Your output failed {validation.checker} syntax validation:\n{last_error}\n\n"
          "Fix the syntax error and output ONLY the complete corrected file."
        ),
      )
    )

  raise ToolError(
    f"write_file failed syntax validation for '{path}' after "
    f"{app.settings.max_retries} attempts: {last_error}"
  )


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
) -> dict[str, object]:
  """Generate, apply in memory, syntax-check, and write SEARCH/REPLACE patches."""
  try:
    target = app.workspace.resolve_path(path)
    original = app.workspace.read_text(path)
  except WorkspaceError as exc:
    raise ToolError(str(exc)) from exc

  context_payload = app.workspace.load_context(
    context_files,
    exclude=target,
    max_chars=app.settings.max_context_chars,
  )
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

  last_error = "unknown patch error"
  for attempt in range(1, app.settings.max_retries + 1):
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
        app.settings.max_retries,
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

    validation = validate_syntax(target, patched.content)
    if validation.valid:
      try:
        app.workspace.write_text(path, patched.content)
      except WorkspaceError as exc:
        raise ToolError(str(exc)) from exc

      return {
        "status": "ok",
        "path": path,
        "blocks_applied": len(blocks),
        "attempts": attempt,
        "checker": validation.checker,
        "diff": patched.diff,
      }

    last_error = validation.error or "syntax check failed"
    logger.warning(
      "patch_file syntax check failed for %s (attempt %d/%d): %s",
      path,
      attempt,
      app.settings.max_retries,
      last_error,
    )
    messages.append(ChatMessage(role="assistant", content=result.content))
    messages.append(
      ChatMessage(
        role="user",
        content=(
          f"Your patch applied, but the resulting file failed {validation.checker} "
          f"syntax validation:\n{last_error}\n\n"
          "Fix the bug and output ONLY the corrected SEARCH/REPLACE block(s)."
        ),
      )
    )

  raise ToolError(
    f"patch_file failed for '{path}' after {app.settings.max_retries} attempts: {last_error}"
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

  result: dict[str, Any] = {
    "base_url": app.settings.llm_base_url,
    "configured_model": app.settings.llm_model,
    "health": health_body,
  }

  return result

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
  return await run_patch_file(app, path, instructions, context_files)

@mcp.tool()
async def write_file(
  ctx: Context[AppContext],
  path: str,
  instructions: str,
  context_files: list[str] | None = None,
) -> dict[str, object]:
  """Create or overwrite a workspace file using the local LLM with syntax validation.

  Args:
    path: Workspace-relative path of the file to create or overwrite.
    instructions: Exact specification of what the file should contain.
    context_files: Optional list of workspace-relative reference files to include.
  """
  app = ctx.request_context.lifespan_context
  return await run_write_file(app, path, instructions, context_files)

def main() -> None:
  """CLI entry point for running mcp-local over stdio transport."""
  mcp.run(transport="stdio")