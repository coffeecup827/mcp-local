import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from mcp.server.mcpserver import MCPServer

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

def main() -> None:
  """CLI entry point for running mcp-local over stdio transport."""
  mcp.run(transport="stdio")