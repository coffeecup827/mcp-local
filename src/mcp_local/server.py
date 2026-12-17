import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mcp_local.config import Settings
from mcp_local.logger_config import logger_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppContext:
  """Shared resources created once at startup and injected into every tool."""

  http: httpx.AsyncClient
  settings: Settings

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

    try:
      yield AppContext(settings=settings, http=client)
    finally:
      logger.info("Shutting down mcp-local lifespan and closing HTTP pool.")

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

def main() -> None:
  """CLI entry point for running mcp-local over stdio transport."""
  mcp.run(transport="stdio")