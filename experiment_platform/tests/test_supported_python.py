"""The package declares ``requires-python``; no source file may need a newer interpreter's grammar.

Developing on a newer interpreter can silently accept syntax that the declared minimum rejects (PEP 701 f-strings
and PEP 695 generics arrived in 3.12). This scans every Python file in the package, its tests and its scripts for
those constructs, so a violation fails on any interpreter instead of only in a minimum-version CI job.
"""

import ast
import io
import re
import tokenize
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCANNED = ("src", "tests", "scripts")
FIRST_PEP_701_AND_695 = (3, 12)


def declared_minimum() -> tuple[int, int]:
    spec = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["requires-python"]
    match = re.fullmatch(r"\s*>=\s*(\d+)\.(\d+)(?:\.\d+)?\s*", spec)
    assert match, f"requires-python must be a single '>=X.Y' lower bound, got {spec!r}"
    return int(match.group(1)), int(match.group(2))


class _Frame:
    """One f-string being tokenized: its quote delimiter, first line and number of open replacement-field braces."""

    def __init__(self, start_token):
        self.delimiter = start_token.string.lstrip("rRfFbBuU")
        self.row = start_token.start[0]
        self.depth = 0


def _fstring_problems(source: str) -> list[str]:
    """PEP 701 uses of f-strings, found on the 3.12+ tokenizer (older interpreters reject them while parsing)."""
    start = getattr(tokenize, "FSTRING_START", None)
    end = getattr(tokenize, "FSTRING_END", None)
    if start is None:
        return []
    found = []
    stack: list[_Frame] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        row = token.start[0]
        if any(frame.depth > 0 for frame in stack):
            if "\\" in token.string:
                found.append(f"line {row}: backslash inside an f-string expression")
            if token.type == tokenize.COMMENT:
                found.append(f"line {row}: comment inside an f-string expression")
            literal = token.string.lstrip("rRfFbBuU")
            if token.type in (start, tokenize.STRING) and any(literal.startswith(f.delimiter) for f in stack):
                found.append(f"line {row}: f-string expression reuses the enclosing quote")
            if any(f.depth > 0 and len(f.delimiter) == 1 and row != f.row for f in stack):
                found.append(f"line {row}: line break inside a single-quoted f-string expression")
        if token.type == start:
            stack.append(_Frame(token))
        elif token.type == end:
            stack.pop()
        elif stack and token.type == tokenize.OP and token.string in ("{", "}"):
            stack[-1].depth += 1 if token.string == "{" else -1
    return found


def newer_syntax(source: str) -> list[str]:
    """Constructs in ``source`` that are not valid before Python 3.12, or a note that it does not parse at all."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [f"line {error.lineno}: {error.msg}"]
    found = _fstring_problems(source)
    type_alias = getattr(ast, "TypeAlias", None)
    for node in ast.walk(tree):
        if type_alias is not None and isinstance(node, type_alias):
            found.append(f"line {node.lineno}: 'type' statement")
        if getattr(node, "type_params", None):
            found.append(f"line {node.lineno}: PEP 695 type parameters")
    return sorted(set(found))


def python_files():
    for folder in SCANNED:
        yield from sorted((ROOT / folder).rglob("*.py"))


def test_no_source_file_needs_a_grammar_newer_than_the_declared_minimum_python():
    if declared_minimum() >= FIRST_PEP_701_AND_695:
        return
    violations = {
        str(path.relative_to(ROOT)): problems
        for path in python_files()
        if (problems := newer_syntax(path.read_text(encoding="utf-8")))
    }
    assert violations == {}, f"files need syntax newer than requires-python {declared_minimum()}: {violations}"


@pytest.mark.parametrize(
    "source",
    [
        "f\"{'a\\u00e9'}\"\n",
        "f'{x[\"k\\n\"]}'\n",
        'x = f"{d["k"]}"\n',
        'x = f"{f"{z}"}"\n',
        "x = f'{\n    1 + 1\n}'\n",
        "x = f'{a  # note\n}'\n",
        "type Alias = int\n",
        "def first[T](items: list[T]) -> T:\n    return items[0]\n",
        "class Box[T]:\n    pass\n",
    ],
)
def test_detector_flags_syntax_that_python_3_11_rejects(source):
    assert newer_syntax(source) != []


@pytest.mark.parametrize(
    "source",
    [
        "x = f\"{a['k']}\"\n",
        'x = f\'{a["k"]}\'\n',
        'x = f"{a!r:>{width}}"\n',
        'x = f"""{a["k"]}\nsecond line"""\n',
        "x = 'a' f\"{d['k']}\" '\\u00e9'\n",
        'x = f"{rng.choice(SUFFIXES)}\\u00e9"\n',
        'x = f"{{literal}} {a + {1: 2}[1]}"\n',
        "def first(items):\n    return items[0]\n",
    ],
)
def test_detector_accepts_syntax_that_python_3_11_accepts(source):
    assert newer_syntax(source) == []
