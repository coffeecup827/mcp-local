from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_local.config import Settings
from mcp_local.llm_client import LlamaClient
from mcp_local.server import AppContext, run_write_file
from mcp_local.workspace import Workspace


def _build_app(
  tmp_path: Path,
  replies: list[str],
  *,
  max_retries: int = 3,
) -> AppContext:
  remaining = iter(replies)

  def handler(_request: httpx.Request) -> httpx.Response:
    content = next(remaining)
    return httpx.Response(
      200,
      json={"choices": [{"message": {"content": content}}]},
    )

  settings = Settings(workspace_root=tmp_path, max_retries=max_retries)
  http = httpx.AsyncClient(
    base_url="http://127.0.0.1:8080",
    transport=httpx.MockTransport(handler),
  )
  return AppContext(
    settings=settings,
    http=http,
    llm=LlamaClient(http, settings),
    workspace=Workspace(tmp_path),
  )


async def test_write_file_strips_fences_and_writes(tmp_path: Path) -> None:
  app = _build_app(tmp_path, ["```python\ndef add(a: int, b: int) -> int:\n  return a + b\n```"])
  async with app.http:
    res = await run_write_file(app, "src/math_utils.py", "Write add(a, b).")

  assert res["status"] == "ok"
  assert res["attempts"] == 1
  assert (tmp_path / "src/math_utils.py").read_text(encoding="utf-8") == (
    "def add(a: int, b: int) -> int:\n  return a + b\n"
  )


async def test_write_file_retries_on_syntax_error_then_succeeds(tmp_path: Path) -> None:
  app = _build_app(
    tmp_path,
    [
      "def broken(:\n  pass\n",
      "def fixed() -> int:\n  return 42\n",
    ],
  )
  async with app.http:
    res = await run_write_file(app, "ok.py", "Write fixed().")

  assert res["attempts"] == 2
  assert "return 42" in (tmp_path / "ok.py").read_text(encoding="utf-8")


async def test_write_file_exhausts_retries_without_touching_disk(tmp_path: Path) -> None:
  app = _build_app(tmp_path, ["def bad(:\n", "def still_bad(:\n"], max_retries=2)
  async with app.http:
    with pytest.raises(ToolError, match="failed syntax validation"):
      await run_write_file(app, "never.py", "Write valid code.")

  assert not (tmp_path / "never.py").exists()


async def test_write_file_rejects_path_escape(tmp_path: Path) -> None:
  app = _build_app(tmp_path, ["x = 1\n"])
  async with app.http:
    with pytest.raises(ToolError, match="escapes workspace root"):
      await run_write_file(app, "../outside.py", "Escape.")

async def test_write_file_preserves_markdown_content(tmp_path: Path) -> None:
  doc = "# Architecture\n\n```python\nx = 1\n```\n"
  app = _build_app(tmp_path, [doc])
  async with app.http:
    res = await run_write_file(app, "ARCHITECTURE.md", "Document architecture.")

  assert res["checker"] == "skipped"
  assert (tmp_path / "ARCHITECTURE.md").read_text(encoding="utf-8") == doc