"""
core/packages.py

Tells which packages from ``requirements.txt`` aren't installed.

An update of Hestia can bring new ones. Without them single abilities fail one by one, each with its own message, which
looks as if Hestia were broken. This is checked once at the start and in the self-check, and names the one command that
puts it right.
"""
from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

_ROOT = Path(__file__).resolve().parent.parent
_LINE = re.compile(r"^\s*([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])?\s*([^;#]*)(?:;\s*([^#]*))?")
HOW = "pip install -r requirements.txt"


def _applies(marker: str) -> bool:
    """Whether a requirement is meant for this system.

    Args:
        marker (str): What stands after the semicolon, such as ``sys_platform == "win32"``.

    Returns:
        bool: True if so, and when the marker can't be read.
    """
    if not marker.strip():
        return True
    try:
        from packaging.markers import Marker
        return bool(Marker(marker.strip()).evaluate())
    except Exception:
        m = re.search(r"sys_platform\s*(==|!=)\s*['\"](\w+)", marker)
        return True if m is None else (sys.platform == m[2]) == (m[1] == "==")


def missing(path: Optional[Path] = None, installed: Optional[Callable[[str], bool]] = None) -> list[str]:
    """The packages that aren't installed.

    Args:
        path (Optional[Path]): The requirements file. Optional.
        installed (Optional[Callable[[str], bool]]): Tells whether a package is there; for tests. Optional.

    Returns:
        list[str]: Their names, in the order of the file; empty when the file can't be read.
    """
    def there(name: str) -> bool:
        """Whether a package is installed.

        Args:
            name (str): Its name.

        Returns:
            bool: True if so.
        """
        try:
            metadata.version(name)
            return True
        except metadata.PackageNotFoundError:
            return False

    have = installed or there
    if path is None:
        # A small server is set up from the shorter list, which leaves PyTorch and what needs it out on purpose.
        hub = _ROOT / "requirements-hub.txt"
        path = hub if hub.exists() and not have("torch") else _ROOT / "requirements.txt"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        m = _LINE.match(line) if not line.lstrip().startswith(("#", "-")) else None
        if m and _applies(m[3] or "") and not have(m[1]):
            out.append(m[1])
    return out


def sentence(names: list[str]) -> str:
    """What is missing and how to put it right.

    Args:
        names (list[str]): From ``missing``.

    Returns:
        str: The sentence, or "" when nothing is missing.
    """
    if not names:
        return ""
    shown = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
    return f"{len(names)} package{'s' if len(names) > 1 else ''} from requirements.txt {'are' if len(names) > 1 else 'is'} not installed: {shown}"
