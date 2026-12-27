"""Things that work on Linux and fail on Windows, found without needing a Windows computer."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterator

import pytest

ROOT = Path(__file__).resolve().parent.parent
PLACES = ("core", "modules", "scripts", "companion", "tests")
FILES = sorted([*ROOT.glob("*.py"), *(f for p in PLACES for f in (ROOT / p).rglob("*.py") if "__pycache__" not in f.parts)])


def _faults(tree: ast.AST) -> Iterator[tuple[int, str]]:
    """Calls that behave differently on Windows.

    Args:
        tree (ast.AST): A parsed file.

    Yields:
        tuple[int, str]: The line and what is wrong there.
    """
    for x in ast.walk(tree):
        if not isinstance(x, ast.Call):
            continue
        attr = isinstance(x.func, ast.Attribute)
        name = x.func.attr if attr else getattr(x.func, "id", "")
        base = getattr(x.func.value, "id", "") if attr else ""
        names = {k.arg for k in x.keywords}
        named = "encoding" in names or None in names
        if attr and name == "read_text" and not x.args and not named or attr and name == "write_text" and len(x.args) < 2 and not named:
            yield x.lineno, f"{name} without encoding"
        if not attr and name == "open" and not named:
            mode = ([*x.args[1:2], *(k.value for k in x.keywords if k.arg == "mode")] or [ast.Constant("r")])[0]
            if isinstance(mode, ast.Constant) and "b" not in str(mode.value):
                yield x.lineno, "open without encoding"
        if base == "subprocess" and names & {"text", "universal_newlines"} and not named:
            yield x.lineno, f"subprocess.{name} without encoding"
        if base == "subprocess" and x.args and isinstance(x.args[0], ast.List) and x.args[0].elts and getattr(x.args[0].elts[0], "value", "") == "which":
            yield x.lineno, "the program which doesn't exist on Windows; use shutil.which"


def test_no_file_relies_on_the_computers_own_encoding():
    """Windows reads text as cp1252 unless told otherwise, which garbles rupee signs and accents."""
    assert len(FILES) > 300
    bad = [f"{f.relative_to(ROOT)}:{line}: {what}" for f in FILES for line, what in _faults(ast.parse(f.read_bytes()))]
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("code", ["p.read_text()", "p.write_text('x')", "open('f')", "open('f', 'w')", "subprocess.run(['git'], text=True)", "subprocess.run(['which', 'node'])"])
def test_the_check_catches_each_fault(code):
    """Each kind of fault is seen.

    Args:
        code: A line with the fault.
    """
    assert len(list(_faults(ast.parse(code)))) == 1


@pytest.mark.parametrize("code", ["p.read_text(encoding='utf-8')", "p.write_text('x', 'utf-8')", "open('f', 'rb')", "subprocess.run(['git'])", "shutil.which('node')"])
def test_the_check_leaves_good_code_alone(code):
    """Good lines aren't reported.

    Args:
        code: A line without a fault.
    """
    assert not list(_faults(ast.parse(code)))
