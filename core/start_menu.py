"""
core/start_menu.py

The programs in the Windows Start menu, also those from the Store such as WhatsApp, which have no file that could be started by name. Read
once and kept, since asking Windows takes a few seconds. The screen tools have their own copy of this: they also run on computers without Hestia.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from typing import Optional

_LIST = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress"
_lock = threading.Lock()
_entries: list[tuple[str, str]] = []


def entries() -> list[tuple[str, str]]:
    """Every entry of the Start menu.

    Returns:
        list[tuple[str, str]]: Name and id; empty on other systems or when Windows doesn't answer.
    """
    with _lock:
        if not _entries and os.name == "nt":
            try:
                out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _LIST], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40, creationflags=0x08000000).stdout
                rows = json.loads(out or "[]")
            except (OSError, subprocess.SubprocessError, ValueError):
                rows = []
            _entries.extend((str(r["Name"]), str(r["AppID"])) for r in (rows if isinstance(rows, list) else [rows]))
        return list(_entries)


def known(name: str) -> bool:
    """Whether a program of exactly this name is installed, from what was read already; it never waits for Windows.

    Args:
        name (str): The name.

    Returns:
        bool: True if so.
    """
    want = name.strip().lower()
    return bool(want) and any(n.lower() == want for n, _ in _entries)


def best_app(name: str, apps: list[tuple[str, str]]) -> Optional[tuple[str, str]]:
    """The Start menu entry a name means.

    Args:
        name (str): Such as "vs code".
        apps (list[tuple[str, str]]): Name and id of each entry.

    Returns:
        Optional[tuple[str, str]]: The entry.
    """
    short = {"vs code": "visual studio code", "vscode": "visual studio code", "chrome": "google chrome", "edge": "microsoft edge", "browser": "microsoft edge", "explorer": "file explorer", "files": "file explorer", "terminal": "windows terminal", "teams": "microsoft teams",
             "mail": "outlook", "calc": "calculator"}
    want = name.lower().strip()
    best: Optional[tuple[int, int, tuple[str, str]]] = None
    for w in dict.fromkeys((want, short.get(want, want))):
        for a in apps:
            n = a[0].lower()
            if re.search(r"\b(?:uninstall|readme|release notes|help|website)\b", n) and not re.search(r"\b(?:uninstall|readme|help)\b", want):
                continue
            score = 4 if n == w else 3 if n.startswith(w + " ") else 2 if re.search(rf"\b{re.escape(w)}\b", n) else 1 if all(p in n for p in w.split()) else 0
            if score and (best is None or (score, -len(n)) > best[:2]):
                best = (score, -len(n), a)
    return best[2] if best else None


def start(name: str) -> str:
    """Start a program.

    Args:
        name (str): As people call it.

    Returns:
        str: Its name in the Start menu; "" when there is none like that.
    """
    hit = best_app(name, entries())
    if hit is None:
        return ""
    subprocess.Popen(["explorer.exe", "shell:AppsFolder\\" + hit[1]])
    return hit[0]
