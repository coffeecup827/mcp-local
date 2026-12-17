"""Sandboxed workspace path resolution, plain file I/O, and context loading."""

from collections.abc import Sequence
from pathlib import Path


class WorkspaceError(Exception):
  """Raised when a path escapes the workspace or fails a file I/O check."""


class Workspace:
  """Confines all file reads and writes to a single resolved root directory."""

  def __init__(self, root: Path) -> None:
    resolved = root.expanduser().resolve()
    if not resolved.is_dir():
      raise WorkspaceError(f"Workspace root is not an existing directory: '{resolved}'.")
    self._root = resolved

  @property
  def root(self) -> Path:
    """Return the canonical workspace root path."""
    return self._root

  def resolve_path(self, rel_path: str) -> Path:
    """Resolve a workspace-relative path, blocking traversal and symlink escapes."""
    cleaned = rel_path.strip()
    if not cleaned or "\x00" in cleaned:
      raise WorkspaceError("Path must be a non-empty relative path.")

    candidate = Path(cleaned)
    if candidate.is_absolute():
      raise WorkspaceError(f"Absolute paths are not allowed: '{rel_path}'.")

    resolved = (self._root / candidate).resolve()
    if resolved == self._root or not resolved.is_relative_to(self._root):
      raise WorkspaceError(f"Path '{rel_path}' escapes workspace root '{self._root}'.")
    return resolved

  def read_text(self, rel_path: str) -> str:
    """Read a UTF-8 text file inside the workspace."""
    target = self.resolve_path(rel_path)
    if not target.is_file():
      raise WorkspaceError(f"File not found inside workspace: '{rel_path}'.")
    return target.read_text(encoding="utf-8", errors="replace")

  def write_text(self, rel_path: str, content: str) -> Path:
    """Write UTF-8 text directly to a file inside the workspace."""
    target = self.resolve_path(rel_path)
    if target.is_dir():
      raise WorkspaceError(f"Cannot overwrite directory '{rel_path}' as a file.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="")
    return target

  def load_context(
    self,
    context_files: Sequence[str] | None,
    *,
    exclude: Path | None = None,
    max_chars: int = 90_000,
  ) -> str:
    """Read reference files within a character budget for LLM prompt context."""
    if not context_files:
      return "None provided."

    sections: list[str] = []
    used_chars = 0

    for rel in context_files:
      try:
        path = self.resolve_path(rel)
      except WorkspaceError as exc:
        sections.append(f"### Context File: {rel}\n[Skipped: {exc}]")
        continue

      if exclude is not None and path == exclude:
        continue
      if not path.is_file():
        sections.append(f"### Context File: {rel}\n[Skipped: file not found]")
        continue

      remaining = max_chars - used_chars
      if remaining <= 500:
        sections.append(f"### Context File: {rel}\n[Omitted: context budget reached]")
        break

      text = path.read_text(encoding="utf-8", errors="replace")
      if len(text) > remaining:
        text = text[:remaining] + "\n... [TRUNCATED TO FIT CONTEXT BUDGET]"

      used_chars += len(text)
      lang = path.suffix.lstrip(".")
      sections.append(f"### Context File: {rel}\n```{lang}\n{text}\n```")

    return "\n\n".join(sections) if sections else "None provided."