"""Unit tests for the SEARCH/REPLACE parser."""

import pytest

from mcp_local.engine.patcher import PatchBlock, PatchParseError, parse_search_replace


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