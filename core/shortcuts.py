"""
/shortcuts: saved commands you run by typing (or saying) "/name". A shortcut can be any Hestia request, not just a
search prompt - "/standup" -> "what needs my attention and what's on my calendar today" - and takes arguments:
"{input}" in the saved text is replaced by whatever follows the name ("/eli5 quantum tunnelling"); without it the
argument is appended. Several requests chained with " then " run one after another.

Stored in data/shortcuts.json.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Optional

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,30}$")
RESERVED = {"help", "shortcuts"}


class Shortcuts:
    """Your own short commands: ``/name`` runs the requests you saved under it."""
    def __init__(self, path="data/shortcuts.json"):
        """Initialise the ``Shortcuts``.

        Args:
            path (str): Filesystem path to work on. Defaults to ``'data/shortcuts.json'``.
        """
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        """Read the shortcuts; none when there is no file.

        Returns:
            dict: What was read.
        """
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save(self, data: dict) -> None:
        """Save the shortcuts, never leaving half a file.

        Args:
            data (dict): Input data.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def all(self) -> dict:
        """Every shortcut and what it does.

        Returns:
            dict: Every shortcut and what it does.
        """
        return self._load()

    def save(self, name: str, command: str) -> str:
        """Save a shortcut under a name.

        Args:
            name (str): Name to use.
            command (str): What the shortcut stands for.

        Returns:
            str: The text.

        Raises:
            ValueError: If ``command.lstrip().startswith('/')``.
        """
        name = name.strip().lstrip("/").lower()
        if not _NAME.match(name) or name in RESERVED:
            raise ValueError("a shortcut name is one word: letters, digits, - or _ (e.g. /standup)")
        command = command.strip()
        if not command:
            raise ValueError("the shortcut needs a command to run")
        if command.lstrip().startswith("/"):
            raise ValueError("a shortcut can't start with another shortcut")
        with self._lock:
            data = self._load()
            existed = name in data
            data[name] = {"command": command, "created": data.get(name, {}).get("created", time.time()), "uses": data.get(name, {}).get("uses", 0)}
            self._save(data)
        return "updated" if existed else "saved"

    def delete(self, name: str) -> bool:
        """Delete a shortcut.

        Args:
            name (str): Name to use.

        Returns:
            bool: True if that was done, otherwise False.
        """
        name = name.strip().lstrip("/").lower()
        with self._lock:
            data = self._load()
            if name not in data:
                return False
            del data[name]
            self._save(data)
        return True

    def expand(self, text: str) -> Optional[list[str]]:
        """'/name args' -> the requests to run, or None when text isn't a known shortcut.

        Args:
            text (str): The text to work on.

        Returns:
            Optional[list[str]]: The entries, each a ``str``.
        """
        m = re.match(r"^\s*/([a-z][a-z0-9_-]{0,30})\b\s*(.*)$", text or "", re.I | re.S)
        if not m:
            return None
        name, arg = m.group(1).lower(), m.group(2).strip()
        with self._lock:
            data = self._load()
            sc = data.get(name)
            if sc is None:
                return None
            sc["uses"] = sc.get("uses", 0) + 1
            self._save(data)
        cmd = sc["command"]
        cmd = cmd.replace("{input}", arg) if "{input}" in cmd else (f"{cmd} {arg}".strip())
        return [p.strip() for p in re.split(r"\s+then\s+", cmd, flags=re.I) if p.strip()]


def parse_save(text: str) -> Optional[tuple[str, str]]:
    """'save shortcut /standup: what's on my calendar today' / 'create a shortcut called brief that ...'.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[tuple[str, str]]: The parsed save.
    """
    m = re.search(r"(?:save|create|make|add|set up|new)\s+(?:a\s+)?(?:shortcut|slash command|command)\s+(?:called\s+|named\s+)?/?"
                  r"([a-z][a-z0-9_-]{0,30})\s*(?:[:=,-]|that|to|which|for|as)?\s*(.+)$", text or "", re.I | re.S)
    if m:
        return m.group(1).lower(), m.group(2).strip().strip("\"'")
    m = re.search(r"^\s*/([a-z][a-z0-9_-]{0,30})\s*(?:=|:=|means|should)\s*(.+)$", text or "", re.I | re.S)
    if m:
        return m.group(1).lower(), m.group(2).strip().strip("\"'")
    return None
