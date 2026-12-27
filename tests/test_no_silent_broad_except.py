# tests/test_no_silent_broad_except.py
"""
Production code must not swallow `except Exception` (or a bare `except`) with a bare `pass`: at the very least the error
is logged at debug level, so turning logging up shows what was ignored. Narrow, expected cases (ValueError on a parse,
queue.Empty, an optional ImportError, a cleanup OSError ...) are fine and are not checked here.
"""
from __future__ import annotations

import ast
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKIP = ("tests", "scripts", "__pycache__", ".git", "static", "data", "venv", ".venv", "env", "node_modules",
        ".upgrade_backups", "hestia_upgrade", "site-packages")


def _production_files():
    """Production files.

    Yields:
        Each item in turn.
    """
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def _broad(handler: ast.ExceptHandler) -> bool:
    """Return the broad.

    Args:
        handler (ast.ExceptHandler): Handler to call.

    Returns:
        bool: True if so, otherwise False.
    """
    if handler.type is None:
        return True
    t = handler.type
    names = [ast.unparse(x) for x in (t.elts if isinstance(t, ast.Tuple) else [t])]
    return any(n in ("Exception", "BaseException") for n in names)


def silent_broad_handlers(path: str):
    """Return the silent broad handlers.

    Args:
        path (str): Filesystem path to work on.

    Returns:
        The silent broad handlers.
    """
    tree = ast.parse(open(path, encoding="utf-8", errors="ignore").read())
    return [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.ExceptHandler) and _broad(n) and len(n.body) == 1 and isinstance(n.body[0], ast.Pass)]


def test_no_broad_except_is_silently_swallowed():
    """Check behaviour with no broad except is silently swallowed."""
    offenders = {os.path.relpath(p, ROOT): lines for p in _production_files() if (lines := silent_broad_handlers(p))}
    assert not offenders, (
        "These handlers swallow every error with `pass`; log it instead, e.g. "
        f"logging.getLogger(__name__).debug('what was ignored', exc_info=True): {offenders}")


def test_the_checker_itself_catches_the_pattern(tmp_path):
    """Check that the checker itself catches the pattern.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    bad = tmp_path / "bad.py"
    bad.write_text("try:\n    1/0\nexcept Exception:\n    pass\ntry:\n    1/0\nexcept:\n    pass\n"
                   "try:\n    1/0\nexcept ValueError:\n    pass\ntry:\n    1/0\nexcept Exception:\n    log()\n", encoding="utf-8")
    assert silent_broad_handlers(str(bad)) == [3, 7]


def test_every_file_that_logs_this_way_imports_logging():
    """Check that every file that logs this way imports logging."""
    for p in _production_files():
        src = open(p, encoding="utf-8", errors="ignore").read()
        if "logging.getLogger(__name__).debug(" in src:
            tree = ast.parse(src)
            imported = any(isinstance(n, ast.Import) and any(a.name == "logging" for a in n.names) for n in ast.walk(tree)) or \
                any(isinstance(n, ast.ImportFrom) and n.module == "logging" for n in ast.walk(tree))
            assert imported, f"{os.path.relpath(p, ROOT)} uses logging without importing it"
