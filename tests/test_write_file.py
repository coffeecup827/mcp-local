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
  max_context_chars: int = 90_000,
) -> AppContext:
  remaining = iter(replies)

  def handler(_request: httpx.Request) -> httpx.Response:
    content = next(remaining)
    return httpx.Response(
      200,
      json={"choices": [{"message": {"content": content}}]},
    )

  settings = Settings(workspace_root=tmp_path, max_context_chars=max_context_chars)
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
  assert res["path"] == "src/math_utils.py"
  assert res["lines"] == 2
  assert (tmp_path / "src/math_utils.py").read_text(encoding="utf-8") == (
    "def add(a: int, b: int) -> int:\n  return a + b\n"
  )


async def test_write_file_rejects_empty_output_without_touching_disk(tmp_path: Path) -> None:
  app = _build_app(tmp_path, ["```python\n   \n```"])
  async with app.http:
    with pytest.raises(ToolError, match="empty content"):
      await run_write_file(app, "empty.py", "Write valid code.")

  assert not (tmp_path / "empty.py").exists()


async def test_write_file_rejects_context_overflow_before_llm(tmp_path: Path) -> None:
  (tmp_path / "ref.py").write_text("x" * 1_200, encoding="utf-8")
  app = _build_app(tmp_path, [], max_context_chars=1_000)
  async with app.http:
    with pytest.raises(ToolError, match="exceeds remaining budget"):
      await run_write_file(app, "out.py", "Use ref.", context_files=["ref.py"])

  assert not (tmp_path / "out.py").exists()


async def test_write_file_rejects_path_escape(tmp_path: Path) -> None:
  app = _build_app(tmp_path, [])
  async with app.http:
    with pytest.raises(ToolError, match="escapes workspace root"):
      await run_write_file(app, "../outside.py", "Escape.")


async def test_write_file_preserves_markdown_content(tmp_path: Path) -> None:
  doc = "# Architecture\n\n```python\nx = 1\n```\n"
  app = _build_app(tmp_path, [doc])
  async with app.http:
    res = await run_write_file(app, "ARCHITECTURE.md", "Document architecture.")

  assert res["status"] == "ok"
  assert res["lines"] == 5
  assert (tmp_path / "ARCHITECTURE.md").read_text(encoding="utf-8") == doc