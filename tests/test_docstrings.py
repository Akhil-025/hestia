"""Every function must say something a newcomer can use, not only repeat its own name."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"tests", "data", "logs", ".venv", "venv", "__pycache__", ".git", "node_modules", ".hypothesis"}
FILLER = re.compile(
    r"The result of (?!the\b|a\b|its\b)\w+|Helper used by|True if so, otherwise False\.|When this point is reached|"
    r"^\w+ the ``_?[A-Z]\w+``\.$|Return whether it (?:can i|looks like|allows)\b", re.M)
SETTING_UP = re.compile(r"^Initiali[sz]e the ``\w+``\.$", re.M)


def sources() -> list[Path]:
    """The program's own Python files.

    Returns:
        list[Path]: The files, without tests and installed packages.
    """
    return [p for p in sorted(ROOT.rglob("*.py")) if not SKIP & set(p.relative_to(ROOT).parts)]


def problems(source: str) -> list[str]:
    """Name what is wrong with the docstrings of a file.

    Args:
        source (str): The file's text.

    Returns:
        list[str]: One line for each problem.
    """
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        doc = ast.get_docstring(node)
        if not doc:
            out.append(f"line {node.lineno}: {node.name} has no docstring")
            continue
        found = FILLER.search(SETTING_UP.sub("", doc))
        if found:
            out.append(f"line {node.lineno}: {node.name} says only {found[0]!r}")
        if isinstance(node, ast.ClassDef):
            continue
        spec = node.args
        named = [a.arg for a in spec.posonlyargs + spec.args + spec.kwonlyargs if a.arg not in ("self", "cls", "s")]
        for name, words in re.findall(r"^\s*(\w+)[^:\n]*: If True, ([\w ]+)\.", doc, re.M):
            if not set(words.split()) - set(name.split("_")):
                out.append(f"line {node.lineno}: {node.name} only repeats the name {name}")
        for name in named:
            if "Args:" in doc and not re.search(rf"^\s*\**{re.escape(name)}\b.*:", doc, re.M):
                out.append(f"line {node.lineno}: {node.name} doesn't explain {name}")
    return out


@pytest.mark.parametrize("path", sources(), ids=lambda p: str(p.relative_to(ROOT)))
def test_docstrings_say_something(path):
    """Check that no docstring is missing or empty of meaning."""
    found = problems(path.read_text(encoding="utf-8"))
    assert not found, "\n".join(found)


def test_every_module_explains_itself():
    """Check that each file with code begins with a description."""
    bare = [str(p.relative_to(ROOT)) for p in sources()
            if p.name != "__init__.py" and not ast.get_docstring(ast.parse(p.read_text(encoding="utf-8")))]
    assert not bare, bare


def test_the_check_notices_empty_words():
    """Check that the check itself works."""
    assert problems('def f(x):\n    """The result of f."""\n')
    assert problems('def f(x):\n    pass\n')
    assert problems('def f(x, y):\n    """Add.\n\n    Args:\n        x: One.\n    """\n')
    assert problems('def f(go):\n    """Add.\n\n    Args:\n        go: If True, go.\n    """\n')
    assert not problems('def f(x):\n    """Double a number.\n\n    Args:\n        x: The number.\n    """\n')
