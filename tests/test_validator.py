"""Unit tests for the in-memory syntax validator."""

from pathlib import Path

import pytest

from mcp_local.engine.validator import validate_syntax


def test_validate_python_valid() -> None:
  code = "def greet(name: str) -> str:\n  return f'hi {name}'\n"
  result = validate_syntax("app.py", code)
  assert result.valid is True
  assert result.checker == "python_ast"
  assert result.error is None


def test_validate_python_syntax_and_indentation_errors() -> None:
  bad_syntax = "def broken(:\n  pass\n"
  res_syntax = validate_syntax(Path("broken.py"), bad_syntax)
  assert res_syntax.valid is False
  assert res_syntax.checker == "python_ast"
  assert res_syntax.error is not None
  assert "line 1" in res_syntax.error

  bad_indent = "def ok() -> None:\nreturn None\n"
  res_indent = validate_syntax("indent.py", bad_indent)
  assert res_indent.valid is False
  assert res_indent.checker == "python_ast"
  assert res_indent.error is not None
  assert "line 2" in res_indent.error


def test_validate_json_valid_and_invalid() -> None:
  ok = validate_syntax("config.JSON", '{"port": 8080, "ok": true}\n')
  assert ok.valid is True
  assert ok.checker == "json"

  bad = validate_syntax("config.json", '{"port": 8080,}\n')
  assert bad.valid is False
  assert bad.checker == "json"
  assert bad.error is not None
  assert "JSONDecodeError" in bad.error


def test_validate_brace_language_ignores_strings_and_comments() -> None:
  ts_code = (
    "// { unclosed in line comment\n"
    "/* [ unclosed\n"
    "   ( in block comment */\n"
    'const msg = "escaped \\" } bracket";\n'
    "const tmpl = `template {\n  ignored\n`;\n"
    "export function sum(nums: number[]): number {\n"
    "  return nums.reduce((a, b) => a + b, 0);\n"
    "}\n"
  )
  result = validate_syntax("math.ts", ts_code)
  assert result.valid is True
  assert result.checker == "balanced_delimiters"
  assert result.error is None


@pytest.mark.parametrize(
  ("code", "expected_fragment"),
  [
    ("function f() {\n  return 1;\n", "Unclosed '{' opened at line 1"),
    ("const x = [1, 2);\n", "opened '[' at line 1, closed with ')' at line 1"),
    ("const x = 1;\n}\n", "Unmatched closing '}' at line 2"),
    ("/* never closed\nconst x = 1;\n", "Unclosed block comment"),
  ],
)
def test_validate_brace_language_rejects_imbalanced_code(
  code: str,
  expected_fragment: str,
) -> None:
  result = validate_syntax("app.js", code)
  assert result.valid is False
  assert result.checker == "balanced_delimiters"
  assert result.error is not None
  assert expected_fragment in result.error


def test_validate_unknown_extension_is_skipped() -> None:
  result = validate_syntax("README.md", "# Unclosed { in prose\n")
  assert result.valid is True
  assert result.checker == "skipped"
  assert result.error is None