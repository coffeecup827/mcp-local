from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from mcp_local.config import Settings
from mcp_local.llm_client import LlamaClient
from mcp_local.server import AppContext, run_patch_file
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


async def test_patch_file_applies_and_returns_diff(tmp_path: Path) -> None:
  (tmp_path / "calc.py").write_text(
    "def add(a: int, b: int) -> int:\n  return a + b\n",
    encoding="utf-8",
  )
  patch = (
    "<<<<<<< SEARCH\n"
    "  return a + b\n"
    "=======\n"
    "  return a + b + 1\n"
    ">>>>>>> REPLACE"
  )
  app = _build_app(tmp_path, [patch])
  async with app.http:
    res = await run_patch_file(app, "calc.py", "Add 1 to the return value.")

  assert res["status"] == "ok"
  assert res["blocks_applied"] == 1
  assert res["attempts"] == 1
  assert "+  return a + b + 1" in str(res["diff"])
  assert "return a + b + 1" in (tmp_path / "calc.py").read_text(encoding="utf-8")


async def test_patch_file_retries_on_match_and_syntax_errors(tmp_path: Path) -> None:
  (tmp_path / "mod.py").write_text("def greet() -> str:\n  return 'hi'\n", encoding="utf-8")
  bad_match = (
    "<<<<<<< SEARCH\n"
    "  return 'missing'\n"
    "=======\n"
    "  return 'hello'\n"
    ">>>>>>> REPLACE"
  )
  bad_syntax = (
    "<<<<<<< SEARCH\n"
    "  return 'hi'\n"
    "=======\n"
    "  return 'hello\n"
    ">>>>>>> REPLACE"
  )
  good_patch = (
    "<<<<<<< SEARCH\n"
    "  return 'hi'\n"
    "=======\n"
    "  return 'hello'\n"
    ">>>>>>> REPLACE"
  )
  app = _build_app(tmp_path, [bad_match, bad_syntax, good_patch], max_retries=3)
  async with app.http:
    res = await run_patch_file(app, "mod.py", "Return 'hello'.")

  assert res["attempts"] == 3
  assert "return 'hello'" in (tmp_path / "mod.py").read_text(encoding="utf-8")


async def test_patch_file_exhausted_retries_leaves_file_untouched(tmp_path: Path) -> None:
  original = "x = 1\n"
  (tmp_path / "keep.py").write_text(original, encoding="utf-8")
  app = _build_app(tmp_path, ["not a patch", "still not a patch"], max_retries=2)
  async with app.http:
    with pytest.raises(ToolError, match="patch_file failed"):
      await run_patch_file(app, "keep.py", "Change x to 2.")

  assert (tmp_path / "keep.py").read_text(encoding="utf-8") == original


async def test_patch_file_rejects_missing_file_before_llm(tmp_path: Path) -> None:
  app = _build_app(tmp_path, [])
  async with app.http:
    with pytest.raises(ToolError, match="File not found"):
      await run_patch_file(app, "nope.py", "Edit missing file.")