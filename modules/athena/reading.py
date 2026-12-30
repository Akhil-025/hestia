"""
modules/athena/reading.py

Two things about your library that the index alone can't tell you:

* **Reading state.** Which documents you are reading, have finished or put
  aside, how far you got (a page or a percentage), and when you last opened
  them. "What am I reading?", "I'm on page 40 of the fuel cell review",
  "mark the PEM paper as read".
* **Disagreements.** "Do my documents disagree about membrane humidification?"
  Athena pulls the passages on that topic from several documents and asks the
  model to point out claims that conflict, each with the file it came from.
  A disagreement is only reported between two different documents, and only
  with the passages quoted, so you can check it yourself.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

STATES = ("reading", "read", "unread", "paused")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reading_state (
    file_name TEXT PRIMARY KEY, state TEXT NOT NULL, page INTEGER, percent REAL,
    started TEXT, updated TEXT NOT NULL, note TEXT NOT NULL DEFAULT ''
);
"""

_CONFLICT_PROMPT = """You compare passages from different documents about "{topic}".
List only claims that genuinely CONTRADICT each other (different numbers, opposite conclusions, incompatible
recommendations). Ignore differences in wording or scope. Each conflict must involve two DIFFERENT sources.

{passages}

Reply ONLY with JSON: {{"conflicts": [{{"a": <source number>, "claim_a": "...", "b": <source number>,
"claim_b": "...", "why": "one short sentence"}}]}}. Use an empty list when nothing conflicts."""


def _now() -> str:
    """Return the current UTC time as ISO text.

    Returns:
        str: The time.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ReadingStore:
    """SQLite store of what you are reading."""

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

    def set(self, file_name: str, state: Optional[str] = None, page: Optional[int] = None,
            percent: Optional[float] = None, note: str = "") -> dict:
        """Update one document's reading state.

        Args:
            file_name (str): The document.
            state (Optional[str]): One of ``STATES``. Optional; a page or percent alone means "reading".
            page (Optional[int]): Page you are on. Optional.
            percent (Optional[float]): How far, 0 to 100. Optional; 100 marks it read.
            note (str): A short note. Defaults to ``''``.

        Returns:
            dict: The stored state.
        """
        now = _now()
        if percent is not None:
            percent = max(0.0, min(100.0, float(percent)))
        if state is None:
            state = "read" if percent is not None and percent >= 100 else "reading"
        with self._lock, self._conn:
            old = self._conn.execute("SELECT * FROM reading_state WHERE file_name=?", (file_name,)).fetchone()
            started = (old["started"] if old and old["started"] else (now if state == "reading" else None))
            self._conn.execute(
                "INSERT INTO reading_state (file_name, state, page, percent, started, updated, note) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(file_name) DO UPDATE SET state=excluded.state, "
                "page=COALESCE(excluded.page, reading_state.page), "
                "percent=COALESCE(excluded.percent, reading_state.percent), started=excluded.started, "
                "updated=excluded.updated, note=CASE WHEN excluded.note != '' THEN excluded.note ELSE reading_state.note END",
                (file_name, state, page, percent, started, now, note[:200]))
        return self.get(file_name) or {}

    def get(self, file_name: str) -> Optional[dict]:
        """Return one document's state.

        Args:
            file_name (str): The document.

        Returns:
            Optional[dict]: The row, or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM reading_state WHERE file_name=?", (file_name,)).fetchone()
        return dict(row) if row else None

    def all(self) -> list[dict]:
        """Return every tracked document, most recently updated first.

        Returns:
            list[dict]: Rows.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM reading_state ORDER BY updated DESC").fetchall()
        return [dict(r) for r in rows]


def match_file(name: str, files: list[str]) -> Optional[str]:
    """Find the library file a spoken name refers to ("the PEM review" -> ``pem_review_2023.pdf``).

    Args:
        name (str): What you called it.
        files (list[str]): Library file names.

    Returns:
        Optional[str]: The file, or None when nothing (or more than one thing) matches.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", (name or "").lower()) if w not in {"the", "a", "my", "paper", "doc",
                                                                                     "document", "book", "pdf"}]
    if not words:
        return None
    exact = [f for f in files if Path(f).stem.lower() == "_".join(words) or f.lower() == name.lower()]
    if len(exact) == 1:
        return exact[0]
    hits = [f for f in files if all(w in f.lower() for w in words)]
    return hits[0] if len(hits) == 1 else None


def find_disagreements(topic: str, hits: list[tuple[str, str]], llm_json: Callable[[str], Any],
                       max_sources: int = 6) -> list[dict]:
    """Ask the model for contradictions between passages from different documents.

    Args:
        topic (str): What the passages are about.
        hits (list[tuple[str, str]]): ``(file_name, passage)`` pairs, best first.
        llm_json (Callable[[str], Any]): Sends a prompt, returns parsed JSON (or raises).
        max_sources (int): Most passages to compare. Defaults to ``6``.

    Returns:
        list[dict]: Conflicts with ``file_a``, ``claim_a``, ``file_b``, ``claim_b`` and ``why``; only pairs from
            two different files whose claims really appear in their passages.
    """
    picked, seen = [], {}
    for f, text in hits:
        if seen.get(f, 0) >= 2:
            continue
        seen[f] = seen.get(f, 0) + 1
        picked.append((f, text[:900]))
        if len(picked) >= max_sources:
            break
    if len({f for f, _ in picked}) < 2:
        return []
    block = "\n\n".join(f"[{i + 1}] ({f})\n{t}" for i, (f, t) in enumerate(picked))
    try:
        out = llm_json(_CONFLICT_PROMPT.format(topic=topic, passages=block))
    except Exception:
        logger.info("disagreement check: model call failed", exc_info=True)
        return []
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except ValueError:
            return []
    result = []
    found = out.get("conflicts") if isinstance(out, dict) else out
    for c in found if isinstance(found, list) else []:
        try:
            a, b = int(c["a"]) - 1, int(c["b"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= a < len(picked) and 0 <= b < len(picked)) or picked[a][0] == picked[b][0]:
            continue
        result.append({"file_a": picked[a][0], "claim_a": str(c.get("claim_a") or "")[:300],
                       "file_b": picked[b][0], "claim_b": str(c.get("claim_b") or "")[:300],
                       "why": str(c.get("why") or "")[:200],
                       "passage_a": picked[a][1][:400], "passage_b": picked[b][1][:400]})
    return result
