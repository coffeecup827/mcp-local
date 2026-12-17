from pathlib import Path

import pytest

from mcp_local.workspace import Workspace, WorkspaceError


def test_init_rejects_missing_root(tmp_path: Path) -> None:
  with pytest.raises(WorkspaceError, match="not an existing directory"):
    Workspace(tmp_path / "does_not_exist")


def test_resolve_path_blocks_traversal_and_absolute(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)

  for bad in ("", "   ", ".", "..", "../outside.py", "/etc/passwd", "a\x00b"):
    with pytest.raises(WorkspaceError):
      ws.resolve_path(bad)


def test_resolve_path_blocks_symlink_escape(tmp_path: Path) -> None:
  root = tmp_path / "repo"
  root.mkdir()
  outside = tmp_path / "secret.txt"
  outside.write_text("nope", encoding="utf-8")
  (root / "link.txt").symlink_to(outside)

  ws = Workspace(root)
  with pytest.raises(WorkspaceError, match="escapes workspace root"):
    ws.resolve_path("link.txt")


def test_write_and_read_text(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)
  written = ws.write_text("src/app/hello.py", "print('hi')\n")

  assert written == (tmp_path / "src/app/hello.py").resolve()
  assert ws.read_text("src/app/hello.py") == "print('hi')\n"


def test_read_missing_and_write_directory_raise(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)
  (tmp_path / "pkg").mkdir()

  with pytest.raises(WorkspaceError, match="File not found"):
    ws.read_text("missing.py")

  with pytest.raises(WorkspaceError, match="Cannot overwrite directory"):
    ws.write_text("pkg", "data")


def test_load_context_excludes_target_and_skips_missing(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)
  target = ws.write_text("target.py", "x = 1\n")
  ws.write_text("a.py", "a" * 600)

  payload = ws.load_context(
    ["target.py", "a.py", "missing.py"],
    exclude=target,
    max_chars=900,
  )

  assert "target.py" not in payload
  assert "### Context File: a.py" in payload
  assert "a" * 600 in payload
  assert "[Skipped: file not found]" in payload


def test_load_context_raises_on_budget_overflow(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)
  ws.write_text("a.py", "a" * 600)
  ws.write_text("b.py", "b" * 600)

  with pytest.raises(WorkspaceError, match="exceeds remaining budget"):
    ws.load_context(["a.py", "b.py"], max_chars=900)

def test_resolve_path_allows_in_workspace_absolute_path(tmp_path: Path) -> None:
  ws = Workspace(tmp_path)
  target = tmp_path / "include" / "schedule" / "PumpSchedule.h"

  assert ws.resolve_path(str(target)) == target.resolve()
  with pytest.raises(WorkspaceError, match="escapes workspace root"):
    ws.resolve_path(str(tmp_path))