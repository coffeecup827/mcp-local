"""In-memory syntax validation for patched or generated source files."""

import ast
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ValidationResult:
  """Result of running an in-memory syntax check on candidate file text."""

  valid: bool
  checker: str
  error: str | None = None


_OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_CLOSING_DELIMITERS: frozenset[str] = frozenset(_OPEN_TO_CLOSE.values())
_BRACE_EXTENSIONS: frozenset[str] = frozenset({
  ".js",
  ".jsx",
  ".mjs",
  ".cjs",
  ".ts",
  ".tsx",
  ".c",
  ".h",
  ".cpp",
  ".hpp",
  ".java",
  ".cs",
  ".go",
  ".css",
  ".scss",
})


def _check_balanced_delimiters(code: str) -> str | None:
  """Verify (), [], {} balance while ignoring strings and C-style comments."""
  normalized = code.replace("\r\n", "\n").replace("\r", "\n")
  stack: list[tuple[str, int]] = []

  i = 0
  line = 1
  n = len(normalized)
  in_quote: str | None = None
  in_line_comment = False
  in_block_comment = False

  while i < n:
    ch = normalized[i]
    nxt = normalized[i + 1] if i + 1 < n else ""

    if ch == "\n":
      line += 1
      in_line_comment = False
      i += 1
      continue

    if in_line_comment:
      i += 1
      continue

    if in_block_comment:
      if ch == "*" and nxt == "/":
        in_block_comment = False
        i += 2
      else:
        i += 1
      continue

    if in_quote is not None:
      if ch == "\\" and i + 1 < n:
        if nxt == "\n":
          line += 1
        i += 2
        continue
      if ch == in_quote:
        in_quote = None
      i += 1
      continue

    if ch == "/" and nxt == "/":
      in_line_comment = True
      i += 2
      continue
    if ch == "/" and nxt == "*":
      in_block_comment = True
      i += 2
      continue
    if ch in ("'", '"', "`"):
      in_quote = ch
      i += 1
      continue

    if ch in _OPEN_TO_CLOSE:
      stack.append((ch, line))
    elif ch in _CLOSING_DELIMITERS:
      if not stack:
        return f"Unmatched closing '{ch}' at line {line}."
      open_ch, open_line = stack.pop()
      if _OPEN_TO_CLOSE[open_ch] != ch:
        return (
          f"Mismatched delimiter: opened '{open_ch}' at line {open_line}, "
          f"closed with '{ch}' at line {line}."
        )
    i += 1

  if in_block_comment:
    return "Unclosed block comment '/*'."
  if stack:
    open_ch, open_line = stack[-1]
    return f"Unclosed '{open_ch}' opened at line {open_line}."
  return None


def validate_syntax(file_path: str | Path, content: str) -> ValidationResult:
  """Validate candidate file text in memory based on its file extension.

  Dispatches to:
    - ast.parse for Python (.py, .pyi)
    - json.loads for JSON (.json)
    - balanced-delimiter scan for C-style brace languages
    - pass-through ("skipped") for unrecognized extensions
  """
  path = Path(file_path)
  suffix = path.suffix.lower()

  if suffix in {".py", ".pyi"}:
    try:
      ast.parse(content, filename=str(path))
    except SyntaxError as exc:
      loc = f"line {exc.lineno}, col {exc.offset}" if exc.lineno is not None else "unknown location"
      return ValidationResult(
        valid=False,
        checker="python_ast",
        error=f"Python SyntaxError at {loc}: {exc.msg}",
      )
    return ValidationResult(valid=True, checker="python_ast")

  if suffix == ".json":
    try:
      json.loads(content)
    except json.JSONDecodeError as exc:
      return ValidationResult(
        valid=False,
        checker="json",
        error=f"JSONDecodeError at line {exc.lineno}, col {exc.colno}: {exc.msg}",
      )
    return ValidationResult(valid=True, checker="json")

  if suffix in _BRACE_EXTENSIONS:
    err = _check_balanced_delimiters(content)
    if err is not None:
      return ValidationResult(valid=False, checker="balanced_delimiters", error=err)
    return ValidationResult(valid=True, checker="balanced_delimiters")

  return ValidationResult(valid=True, checker="skipped")