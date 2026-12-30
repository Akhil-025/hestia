"""
modules/orpheus/bible.py

Story bibles and continuity. A story bible keeps what is true in one of your
stories: its characters, places, rules of the world and events, each as a
short fact ("Mira: captain of the Gull, green eyes, afraid of deep water").
The continuity check reads a draft against that bible and points out where
the draft disagrees with it, quoting both, so you can decide which is right.

Kept in ``bible.db`` next to Orpheus's database.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional
from core.safe_sqlite import SafeConnection

KINDS = ("character", "place", "rule", "event", "note")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS bible (
    id INTEGER PRIMARY KEY, story_key TEXT NOT NULL, story TEXT NOT NULL, kind TEXT NOT NULL,
    subject TEXT NOT NULL, fact TEXT NOT NULL, added TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS bible_story ON bible (story_key);
"""

_CHECK_PROMPT = """You are a continuity editor for the story "{story}".
These facts are established in its story bible:
{facts}

Read the draft below and list ONLY places where the draft contradicts a bible fact (a character's appearance,
role, relationships or abilities, a place's description, a rule of the world, or the order of events).
Ignore anything the bible doesn't mention. Quote the draft exactly.

DRAFT:
{draft}

Reply ONLY with JSON: {{"issues": [{{"fact": "the bible fact", "draft": "the exact words from the draft",
"why": "one short sentence"}}]}}. Use an empty list when the draft is consistent."""


def _key(story: str) -> str:
    """Normalise a story name.

    Args:
        story (str): The name.

    Returns:
        str: Lower-case, single-spaced.
    """
    return " ".join(re.sub(r"^(?:the|my)\s+", "", (story or "").strip(), flags=re.I).lower().split())


def guess_kind(subject: str, fact: str) -> str:
    """Guess what a bible entry is about.

    Args:
        subject (str): What it's about.
        fact (str): The fact about the story.

    Returns:
        str: One of ``KINDS``.
    """
    t = f"{subject} {fact}".lower()
    if re.search(r"\b(?:city|town|village|kingdom|planet|castle|forest|river|ship|house|island|street)\b", t):
        return "place"
    if re.search(r"\b(?:magic|law|rule|can't|cannot|never|always|everyone|nobody)\b", t):
        return "rule"
    if re.search(r"\b(?:year|happened|before|after|chapter|when|died|born|war|battle)\b", t):
        return "event"
    if subject[:1].isupper():
        return "character"
    return "note"


class StoryBible:
    """SQLite store of story bibles."""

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

    def add(self, story: str, subject: str, fact: str, kind: Optional[str] = None) -> dict:
        """Add a fact to a story's bible.

        Args:
            story (str): The name of the story.
            subject (str): Who or what it's about ("Mira").
            fact (str): The fact ("captain of the Gull, green eyes").
            kind (Optional[str]): One of ``KINDS``. Optional; guessed.

        Returns:
            dict: The entry.
        """
        kind = kind if kind in KINDS else guess_kind(subject, fact)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO bible (story_key, story, kind, subject, fact, added) VALUES (?,?,?,?,?,?)",
                (_key(story), story.strip()[:80], kind, subject.strip()[:80], fact.strip()[:400],
                 datetime.now().isoformat(timespec="seconds")))
            rid = cur.lastrowid
        return {"id": rid, "story": story, "kind": kind, "subject": subject, "fact": fact}

    def entries(self, story: str) -> list[dict]:
        """Return a story's bible, grouped by kind then subject.

        Args:
            story (str): The name of the story.

        Returns:
            list[dict]: A story's bible.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM bible WHERE story_key=? ORDER BY kind, subject, id",
                                      (_key(story),)).fetchall()
        return [dict(r) for r in rows]

    def stories(self) -> list[str]:
        """Return the stories that have a bible, most recently added to first.

        Returns:
            list[str]: Story names.
        """
        with self._lock:
            rows = self._conn.execute("SELECT story, MAX(added) AS last FROM bible GROUP BY story_key "
                                      "ORDER BY last DESC").fetchall()
        return [r["story"] for r in rows]

    def find_story(self, words: str) -> Optional[str]:
        """The story a phrase names, or the most recent one when it names none.

        Args:
            words (str): What you said.

        Returns:
            Optional[str]: The story, or None when there are no bibles.
        """
        names = self.stories()
        w = (words or "").lower()
        for n in sorted(names, key=len, reverse=True):
            if _key(n) and _key(n) in w:
                return n
        return names[0] if names else None


def parse_entry(text: str) -> Optional[tuple[str, str, str]]:
    """Read "add to the bible for Ash Kingdom: Mira is the captain and has green eyes".

    Args:
        text (str): What you said.

    Returns:
        Optional[tuple[str, str, str]]: ``(story, subject, fact)``, or None.
    """
    m = re.search(r"(?:bible|canon)\s+(?:for|of)\s+(?:the\s+)?(.+?)\s*[:\-]\s*(.+)$", text or "", re.I)
    if not m:
        m = re.search(r"\bin\s+(?:the\s+)?(.+?)\s*[,:]\s*(.+)$", text or "", re.I)
    if not m:
        return None
    story, rest = m.group(1).strip(), m.group(2).strip()
    sm = re.match(r"([A-Z][\w'\-]+(?:\s[A-Z][\w'\-]+)?)\s+(?:is|was|has|had|can|lives|works|wears)\b", rest)
    subject = sm.group(1) if sm else rest.split()[0] if rest else ""
    return (story, subject, rest) if story and subject else None


def check_continuity(story: str, facts: list[dict], draft: str, llm_json: Callable[[str], Any]) -> list[dict]:
    """Find where a draft contradicts the bible.

    Args:
        story (str): The name of the story.
        facts (list[dict]): Bible entries.
        draft (str): The draft text.
        llm_json (Callable[[str], Any]): Sends a prompt and returns parsed JSON.

    Returns:
        list[dict]: Issues with ``fact``, ``draft`` (quoted words that really appear in the draft) and ``why``.
    """
    if not facts or not (draft or "").strip():
        return []
    block = "\n".join(f"- [{f['kind']}] {f['subject']}: {f['fact']}" for f in facts[:60])
    try:
        out = llm_json(_CHECK_PROMPT.format(story=story, facts=block, draft=draft[:6000]))
    except Exception:
        return []
    if isinstance(out, str):
        try:
            out = json.loads(out)
        except ValueError:
            return []
    issues = []
    low = draft.lower()
    found = out.get("issues") if isinstance(out, dict) else out
    for i in found if isinstance(found, list) else []:
        if not isinstance(i, dict):
            continue
        quote = str(i.get("draft") or "").strip().strip('"')
        if not quote or quote.lower() not in low:       # only issues that quote the draft for real
            continue
        issues.append({"fact": str(i.get("fact") or "")[:300], "draft": quote[:300], "why": str(i.get("why") or "")[:200]})
    return issues
