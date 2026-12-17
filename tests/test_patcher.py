"""Unit tests for the SEARCH/REPLACE parser."""

import pytest

from mcp_local.engine.patcher import (
  PatchBlock,
  PatchMatchError,
  PatchParseError,
  apply_patches,
  parse_search_replace,
)


def test_parse_single_block_with_surrounding_prose() -> None:
  raw = (
    "Here is the fix:\n"
    "```python\n"
    "<<<<<<< SEARCH\n"
    "def add(a: int, b: int) -> int:\n"
    "  return a - b\n"
    "=======\n"
    "def add(a: int, b: int) -> int:\n"
    "  return a + b\n"
    ">>>>>>> REPLACE\n"
    "```\n"
    "Done!\n"
  )
  blocks = parse_search_replace(raw)
  assert blocks == [
    PatchBlock(
      search="def add(a: int, b: int) -> int:\n  return a - b",
      replace="def add(a: int, b: int) -> int:\n  return a + b",
    )
  ]


def test_parse_multiple_blocks_and_empty_replace_deletion() -> None:
  raw = (
    "<<<<<<< SEARCH\n"
    "import os\n"
    "=======\n"
    ">>>>>>> REPLACE\n\n"
    "<<<<<<< SEARCH\n"
    "x = 1\n"
    "=======\n"
    "x = 2\n"
    ">>>>>>> REPLACE\n"
  )
  blocks = parse_search_replace(raw)
  assert blocks == [
    PatchBlock(search="import os", replace=""),
    PatchBlock(search="x = 1", replace="x = 2"),
  ]


def test_parse_normalizes_crlf_and_ignores_markdown_underlines() -> None:
  raw = (
    "Summary\r\n"
    "=======\r\n"
    "<<<<<<< SEARCH\r\n"
    "foo = 1\r\n"
    "=======\r\n"
    "foo = 2\r\n"
    ">>>>>>> REPLACE\r\n"
  )
  assert parse_search_replace(raw) == [PatchBlock(search="foo = 1", replace="foo = 2")]


@pytest.mark.parametrize(
  ("raw", "expected_fragment"),
  [
    ("Just some prose, no patch here.", "No valid SEARCH/REPLACE blocks"),
    ("<<<<<<< SEARCH\n   \n=======\nnew\n>>>>>>> REPLACE", "is empty"),
    ("<<<<<<< SEARCH\nold\n=======\nnew", "Unclosed SEARCH/REPLACE block"),
    ("<<<<<<< SEARCH\nold", "Unclosed SEARCH/REPLACE block"),
    (">>>>>>> REPLACE\n", "unexpected '>>>>>>> REPLACE'"),
    ("<<<<<<< SEARCH\nold\n>>>>>>> REPLACE\n", "expected '======='"),
    ("<<<<<<< SEARCH\nold\n=======\nnew\n=======\n", "expected '>>>>>>> REPLACE'"),
  ],
)
def test_parse_rejects_malformed_blocks(raw: str, expected_fragment: str) -> None:
  with pytest.raises(PatchParseError, match=expected_fragment):
    parse_search_replace(raw)

def test_apply_exact_match_and_unified_diff() -> None:
  original = "def add(a: int, b: int) -> int:\n  return a - b\n"
  blocks = [
    PatchBlock(
      search="def add(a: int, b: int) -> int:\n  return a - b",
      replace="def add(a: int, b: int) -> int:\n  return a + b",
    )
  ]
  result = apply_patches(original, blocks, filename="math_utils.py")

  assert result.content == "def add(a: int, b: int) -> int:\n  return a + b\n"
  assert result.applied_blocks == 1
  assert result.fuzzy_matches == 0
  assert "--- a/math_utils.py" in result.diff
  assert "+++ b/math_utils.py" in result.diff
  assert "-  return a - b" in result.diff
  assert "+  return a + b" in result.diff


def test_apply_deletion_removes_lines_cleanly() -> None:
  original = "import os\nimport sys\n\nx = 1\n"
  blocks = [PatchBlock(search="import os", replace="")]

  result = apply_patches(original, blocks)
  assert result.content == "import sys\n\nx = 1\n"


def test_apply_tier2_whitespace_and_indentation_alignment() -> None:
  original = "class Calc:\n    def mul(self, a: int, b: int) -> int:\n      return a + b   \n"
  # Model guessed 2-space base indent and omitted trailing spaces
  blocks = [
    PatchBlock(
      search="  def mul(self, a: int, b: int) -> int:\n    return a + b",
      replace="  def mul(self, a: int, b: int) -> int:\n    return a * b",
    )
  ]

  result = apply_patches(original, blocks, filename="calc.py")
  assert result.content == (
    "class Calc:\n    def mul(self, a: int, b: int) -> int:\n      return a * b\n"
  )
  assert result.fuzzy_matches == 1


def test_apply_sequential_multiple_blocks() -> None:
  original = "a = 1\nb = 2\n"
  blocks = [
    PatchBlock(search="a = 1", replace="a = 10"),
    PatchBlock(search="a = 10\nb = 2", replace="a = 10\nb = 20"),
  ]

  result = apply_patches(original, blocks)
  assert result.content == "a = 10\nb = 20\n"
  assert result.applied_blocks == 2


def test_apply_rejects_ambiguous_exact_match() -> None:
  original = "x = 1\ny = 2\nx = 1\n"
  blocks = [PatchBlock(search="x = 1", replace="x = 99")]

  with pytest.raises(PatchMatchError, match="ambiguous: matched 2 locations"):
    apply_patches(original, blocks)


def test_apply_rejects_ambiguous_fuzzy_match() -> None:
  original = "  x = 1\n    x = 1\n"
  blocks = [PatchBlock(search="x = 1", replace="x = 99")]

  with pytest.raises(PatchMatchError, match="ambiguous under whitespace-tolerant"):
    apply_patches(original, blocks)


def test_apply_rejects_missing_search_block() -> None:
  original = "x = 1\n"
  blocks = [PatchBlock(search="does_not_exist()", replace="x = 2")]

  with pytest.raises(PatchMatchError, match="was not found in app.py"):
    apply_patches(original, blocks, filename="app.py")