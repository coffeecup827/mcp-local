"""SEARCH/REPLACE block parser for deterministic code patching."""

from dataclasses import dataclass
from enum import Enum, auto


class PatchError(Exception):
  """Base error for all deterministic patch parsing and application failures."""


class PatchParseError(PatchError):
  """Raised when model output does not contain valid SEARCH/REPLACE blocks."""


@dataclass(frozen=True, slots=True)
class PatchBlock:
  """One atomic SEARCH -> REPLACE edit extracted from model output."""

  search: str
  replace: str


class _ParseState(Enum):
  OUTSIDE = auto()
  IN_SEARCH = auto()
  IN_REPLACE = auto()


_SEARCH_MARKER = "<<<<<<< SEARCH"
_DIVIDER_MARKER = "======="
_REPLACE_MARKER = ">>>>>>> REPLACE"


def parse_search_replace(raw_text: str) -> list[PatchBlock]:
  """Parse one or more SEARCH/REPLACE blocks from raw LLM text.

  Ignores surrounding prose or Markdown code fences outside the markers,
  allows empty REPLACE sections (deletions), and raises PatchParseError
  on malformed, unclosed, empty-SEARCH, or missing blocks.
  """
  normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
  lines = normalized.split("\n")

  state = _ParseState.OUTSIDE
  search_lines: list[str] = []
  replace_lines: list[str] = []
  blocks: list[PatchBlock] = []
  block_start_line = 0

  for line_no, line in enumerate(lines, start=1):
    stripped = line.strip()

    if state is _ParseState.OUTSIDE:
      if stripped == _SEARCH_MARKER:
        state = _ParseState.IN_SEARCH
        search_lines = []
        replace_lines = []
        block_start_line = line_no
      elif stripped == _REPLACE_MARKER:
        raise PatchParseError(
          f"Line {line_no}: unexpected '{_REPLACE_MARKER}' outside a SEARCH block."
        )

    elif state is _ParseState.IN_SEARCH:
      if stripped == _DIVIDER_MARKER:
        if not "\n".join(search_lines).strip():
          raise PatchParseError(
            f"Line {line_no}: SEARCH block started on line {block_start_line} is empty."
          )
        state = _ParseState.IN_REPLACE
      elif stripped in (_SEARCH_MARKER, _REPLACE_MARKER):
        raise PatchParseError(
          f"Line {line_no}: expected '{_DIVIDER_MARKER}' before '{stripped}' "
          f"(block started on line {block_start_line})."
        )
      else:
        search_lines.append(line)

    else:  # _ParseState.IN_REPLACE
      if stripped == _REPLACE_MARKER:
        blocks.append(
          PatchBlock(
            search="\n".join(search_lines),
            replace="\n".join(replace_lines),
          )
        )
        state = _ParseState.OUTSIDE
      elif stripped in (_SEARCH_MARKER, _DIVIDER_MARKER):
        raise PatchParseError(
          f"Line {line_no}: expected '{_REPLACE_MARKER}' before '{stripped}' "
          f"(block started on line {block_start_line})."
        )
      else:
        replace_lines.append(line)

  if state is not _ParseState.OUTSIDE:
    raise PatchParseError(
      f"Unclosed SEARCH/REPLACE block started on line {block_start_line}."
    )
  if not blocks:
    raise PatchParseError("No valid SEARCH/REPLACE blocks found in output.")

  return blocks