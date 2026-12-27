"""
modules/metis/projects.py

Writing projects: a report, a thesis chapter, an article, with a word target
and a date. Log words as you write ("wrote 800 words on the thesis report"),
and Metis tells you where you stand: words so far, what's left, and how many
words a day the date now asks for. Fiction projects (word sprints, stories)
are Orpheus's; this is for non-fiction writing.

Kept in ``projects.db`` next to Metis's database.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path
from typing import Optional
from core.safe_sqlite import SafeConnection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS writing_projects (
    name_key TEXT PRIMARY KEY, name TEXT NOT NULL, target_words INTEGER NOT NULL DEFAULT 0,
    due TEXT, created TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS writing_log (
    id INTEGER PRIMARY KEY, name_key TEXT NOT NULL, day TEXT NOT NULL, words INTEGER NOT NULL
);
"""


def _key(name: str) -> str:
    """Normalise a project name.

    Args:
        name (str): The name.

    Returns:
        str: Lower-case, single-spaced.
    """
    return " ".join(re.sub(r"^(?:the|my)\s+", "", (name or "").strip(), flags=re.I).lower().split())


class ProjectStore:
    """SQLite store of writing projects and words logged."""

    def __init__(self, db_path: str | Path) -> None:
        """Open (and create) the store.

        Args:
            db_path (str | Path): SQLite file, or ``:memory:``.
        """
        path = str(db_path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def start(self, name: str, target_words: int = 0, due: Optional[date] = None) -> dict:
        """Start (or update) a project.

        Args:
            name (str): Project name.
            target_words (int): Word target. Defaults to ``0`` (none).
            due (Optional[date]): Deadline. Optional.

        Returns:
            dict: The project.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO writing_projects (name_key, name, target_words, due, created) VALUES (?,?,?,?,?) "
                "ON CONFLICT(name_key) DO UPDATE SET target_words=CASE WHEN excluded.target_words > 0 "
                "THEN excluded.target_words ELSE writing_projects.target_words END, "
                "due=COALESCE(excluded.due, writing_projects.due), status='active'",
                (_key(name), name.strip()[:80], int(target_words or 0), due.isoformat() if due else None,
                 datetime.now().isoformat(timespec="seconds")))
        return self.get(name) or {}

    def get(self, name: str) -> Optional[dict]:
        """Return a project with its words so far.

        Args:
            name (str): Project name.

        Returns:
            Optional[dict]: The project (``words`` included), or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM writing_projects WHERE name_key=?", (_key(name),)).fetchone()
            if row is None:
                return None
            words = self._conn.execute("SELECT COALESCE(SUM(words),0) FROM writing_log WHERE name_key=?",
                                       (row["name_key"],)).fetchone()[0]
        return dict(row, words=int(words))

    def active(self) -> list[dict]:
        """The projects you are working on.

        Returns:
            list[dict]: Projects with ``words``.
        """
        with self._lock:
            names = [r["name"] for r in self._conn.execute(
                "SELECT name FROM writing_projects WHERE status='active' ORDER BY COALESCE(due,'9999'), name")]
        return [p for p in (self.get(n) for n in names) if p]

    def match(self, words: str) -> Optional[dict]:
        """The project a phrase refers to (the only active one when the phrase names none).

        Args:
            words (str): What you said.

        Returns:
            Optional[dict]: The project, or None.
        """
        w = (words or "").lower()
        act = self.active()
        hits = [p for p in act if p["name_key"] in w]
        if hits:
            return max(hits, key=lambda p: len(p["name_key"]))
        return act[0] if len(act) == 1 else None

    def log(self, name: str, words: int, day: Optional[date] = None) -> Optional[dict]:
        """Add words written to a project.

        Args:
            name (str): Project name.
            words (int): Words written.
            day (Optional[date]): The day it is about. Optional.

        Returns:
            Optional[dict]: The project after logging, or None when it doesn't exist.
        """
        p = self.get(name)
        if p is None:
            return None
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO writing_log (name_key, day, words) VALUES (?,?,?)",
                               (p["name_key"], (day or date.today()).isoformat(), int(words)))
        return self.get(name)


def status_line(p: dict, today: date) -> str:
    """Where a project stands, in one sentence.

    Args:
        p (dict): A project with ``words``.
        today (date): The day that counts as today.

    Returns:
        str: The sentence.
    """
    words, target = int(p.get("words") or 0), int(p.get("target_words") or 0)
    text = f"{p['name']}: {words:,} words"
    if target:
        left = max(0, target - words)
        text += f" of {target:,} ({words / target:.0%})"
        if p.get("due") and left:
            days = (date.fromisoformat(p["due"]) - today).days
            text += (f"; {left:,} to go by {p['due']}, about {left // max(1, days):,} a day" if days > 0
                     else f"; {left:,} still to go and the date has passed")
        elif not left:
            text += "; target reached"
    elif p.get("due"):
        text += f", due {p['due']}"
    return text + "."
