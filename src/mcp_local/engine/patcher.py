"""SEARCH/REPLACE block parser, 2-tier applier, and unified diff generator."""

import difflib
from dataclasses import dataclass
from enum import Enum, auto


class PatchError(Exception):
  """Base error for all deterministic patch parsing and application failures."""


class PatchParseError(PatchError):
  """Raised when model output does not contain valid SEARCH/REPLACE blocks."""


class PatchMatchError(PatchError):
  """Raised when a SEARCH block cannot be uniquely matched in the target file."""


@dataclass(frozen=True, slots=True)
class PatchBlock:
  """One atomic SEARCH -> REPLACE edit extracted from model output."""

  search: str
  replace: str


@dataclass(frozen=True, slots=True)
class PatchResult:
  """Outcome of applying one or more PatchBlocks in memory."""

  content: str
  diff: str
  applied_blocks: int
  fuzzy_matches: int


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


def _find_matches(
  content_lines: list[str],
  search_lines: list[str],
  *,
  strip_whitespace: bool,
) -> list[int]:
  """Return all starting line indices where search_lines matches content_lines."""
  window = len(search_lines)
  if window == 0 or window > len(content_lines):
    return []

  target = [line.strip() for line in search_lines] if strip_whitespace else search_lines
  matches: list[int] = []
  for idx in range(len(content_lines) - window + 1):
    candidate = content_lines[idx : idx + window]
    if strip_whitespace:
      candidate = [line.strip() for line in candidate]
    if candidate == target:
      matches.append(idx)
  return matches


def _leading_whitespace(lines: list[str]) -> str:
  """Return the leading indentation prefix of the first non-blank line."""
  for line in lines:
    if line.strip():
      return line[: len(line) - len(line.lstrip())]
  return ""


def _reindent_replace(
  matched_lines: list[str],
  search_lines: list[str],
  replace_lines: list[str],
) -> list[str]:
  """Shift replace_lines so their base indentation matches the real file slice."""
  file_indent = _leading_whitespace(matched_lines)
  search_indent = _leading_whitespace(search_lines)
  if file_indent == search_indent:
    return replace_lines

  adjusted: list[str] = []
  for line in replace_lines:
    if not line.strip():
      adjusted.append("")
    elif line.startswith(search_indent):
      adjusted.append(file_indent + line[len(search_indent) :])
    else:
      adjusted.append(line)
  return adjusted


def generate_unified_diff(original: str, updated: str, filename: str = "file") -> str:
  """Return a unified diff string comparing original and updated text."""
  orig_lines = original.replace("\r\n", "\n").replace("\r", "\n").splitlines()
  new_lines = updated.replace("\r\n", "\n").replace("\r", "\n").splitlines()
  diff_lines = difflib.unified_diff(
    orig_lines,
    new_lines,
    fromfile=f"a/{filename}",
    tofile=f"b/{filename}",
    lineterm="",
  )
  return "\n".join(diff_lines)


def apply_patches(
  original: str,
  blocks: list[PatchBlock],
  *,
  filename: str = "file",
) -> PatchResult:
  """Apply PatchBlocks sequentially in memory and return updated text + diff.

  Uses 2-tier matching per block:
    1. Exact line-for-line unique match.
    2. Leading/trailing whitespace-tolerant unique match (with indentation alignment).

  Raises PatchMatchError if any block matches 0 times or more than 1 time.
  """
  normalized = original.replace("\r\n", "\n").replace("\r", "\n")
  has_trailing_newline = normalized.endswith("\n")
  working_lines = normalized.splitlines()
  fuzzy_matches = 0

  for index, block in enumerate(blocks, start=1):
    search_lines = block.search.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    replace_norm = block.replace.replace("\r\n", "\n").replace("\r", "\n")
    replace_lines = [] if replace_norm == "" else replace_norm.split("\n")

    exact_hits = _find_matches(working_lines, search_lines, strip_whitespace=False)
    if len(exact_hits) == 1:
      start = exact_hits[0]
      working_lines[start : start + len(search_lines)] = replace_lines
      continue
    if len(exact_hits) > 1:
      raise PatchMatchError(
        f"Block {index} is ambiguous: matched {len(exact_hits)} locations. "
        "Include more surrounding context lines in SEARCH."
      )

    fuzzy_hits = _find_matches(working_lines, search_lines, strip_whitespace=True)
    if len(fuzzy_hits) == 1:
      start = fuzzy_hits[0]
      matched_slice = working_lines[start : start + len(search_lines)]
      adjusted_replace = _reindent_replace(matched_slice, search_lines, replace_lines)
      working_lines[start : start + len(search_lines)] = adjusted_replace
      fuzzy_matches += 1
      continue
    if len(fuzzy_hits) > 1:
      raise PatchMatchError(
        f"Block {index} is ambiguous under whitespace-tolerant matching: "
        f"matched {len(fuzzy_hits)} locations. Include more surrounding context lines."
      )

    raise PatchMatchError(
      f"Block {index} SEARCH text was not found in {filename}. "
      "Verify exact lines from the current file."
    )

  updated = (
    "\n".join(working_lines) + ("\n" if has_trailing_newline else "")
    if working_lines
    else ""
  )
  diff = generate_unified_diff(normalized, updated, filename=filename)
  return PatchResult(
    content=updated,
    diff=diff,
    applied_blocks=len(blocks),
    fuzzy_matches=fuzzy_matches,
  )