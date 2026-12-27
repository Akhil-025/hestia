"""
modules/mnemosyne/knowledge.py

Four things Mnemosyne keeps about what she knows:

* **Provenance.** Every change to a fact is recorded: the old value, the new
  one, where each came from and when. "How do you know my city is Pune?"
  answers from this.
* **Contradictions.** Something you said yourself is never overwritten by
  something a module inferred. When the two disagree the inferred value is
  set aside as a contradiction for you to settle ("keep the new one").
* **People.** Who someone is to you and what you've said about them ("Priya
  is my manager, she likes green tea").
* **Lifelog.** A dated line for the things you do that modules report
  (habits done, workouts, books finished, words written, reminders that
  fired, documents added, focus sessions), so "what did I do last week?" has
  an answer. Events marked secret (money) are never logged.

Kept in ``knowledge.db`` next to Mnemosyne's main database.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

KNOWLEDGE_INTENTS = frozenset({
    "fact_provenance", "contradictions", "resolve_contradiction",
    "person_note", "person_info", "people_list", "lifelog",
})

#: Contracted events that become lifelog lines (secret ones never do), with how to word each.
LIFELOG_EVENTS: dict[str, str] = {
    "habit.completed": "Did {name}" + "{streak_note}",
    "workout.logged": "Worked out: {type} for {minutes} min",
    "item.finished": "Finished the {kind} \"{title}\"",
    "words.logged": "Wrote {words} words{project_note}",
    "reminder.fired": "Reminder: {text}",
    "document.ingested": "Added documents to the library ({new_files} new)",
    "focus.ended": "Focused for {minutes} min{task_note}",
    "decision.made": "Decided: {topic}",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_history (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, old_value TEXT, new_value TEXT,
    old_source TEXT, new_source TEXT, changed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS fact_history_key ON fact_history (key);
CREATE TABLE IF NOT EXISTS fact_conflicts (
    id INTEGER PRIMARY KEY, key TEXT NOT NULL, kept_value TEXT, kept_source TEXT,
    other_value TEXT, other_source TEXT, found_at TEXT NOT NULL, resolved TEXT
);
CREATE TABLE IF NOT EXISTS people (
    name_key TEXT PRIMARY KEY, name TEXT NOT NULL, relation TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '[]', created TEXT NOT NULL, updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lifelog (
    id INTEGER PRIMARY KEY, day TEXT NOT NULL, at TEXT NOT NULL, module TEXT NOT NULL,
    kind TEXT NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS lifelog_day ON lifelog (day);
"""


def _now() -> str:
    """Return the current UTC time as ISO text.

    Returns:
        str: The time.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _name_key(name: str) -> str:
    """Normalise a person's name for lookup.

    Args:
        name (str): The name.

    Returns:
        str: Lower-case, single-spaced.
    """
    return " ".join(str(name or "").lower().split())


class KnowledgeStore:
    """SQLite store for fact history, contradictions, people and the lifelog."""

    def __init__(self, db_path: str | Path) -> None:
        """Open (and create) the store.

        Args:
            db_path (str | Path): The SQLite file, or ``:memory:``.
        """
        path = str(db_path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # -- facts ---------------------------------------------------------------------
    def record_change(self, key: str, old: Optional[str], old_source: Optional[str], new: str, new_source: str) -> None:
        """Record one change to a fact.

        Args:
            key (str): The fact key.
            old (Optional[str]): Previous value (None for a new fact).
            old_source (Optional[str]): Where the previous value came from.
            new (str): The new value.
            new_source (str): Where the new value came from.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO fact_history (key, old_value, new_value, old_source, new_source, changed_at) "
                "VALUES (?,?,?,?,?,?)", (key, old, new, old_source, new_source, _now()))

    def history(self, key: str, limit: int = 10) -> list[dict]:
        """Return a fact's changes, newest first.

        Args:
            key (str): The fact key.
            limit (int): How many. Defaults to ``10``.

        Returns:
            list[dict]: Change rows.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM fact_history WHERE key=? ORDER BY id DESC LIMIT ?",
                                      (key, limit)).fetchall()
        return [dict(r) for r in rows]

    def add_conflict(self, key: str, kept: str, kept_source: str, other: str, other_source: str) -> int:
        """Set aside a value that contradicts one you stated.

        Args:
            key (str): The fact key.
            kept (str): The value kept (yours).
            kept_source (str): Its source.
            other (str): The contradicting value.
            other_source (str): Where it came from.

        Returns:
            int: The conflict id (an open one for the same key and value is reused).
        """
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id FROM fact_conflicts WHERE key=? AND other_value=? AND resolved IS NULL",
                (key, other)).fetchone()
            if row:
                return int(row["id"])
            cur = self._conn.execute(
                "INSERT INTO fact_conflicts (key, kept_value, kept_source, other_value, other_source, found_at) "
                "VALUES (?,?,?,?,?,?)", (key, kept, kept_source, other, other_source, _now()))
            return int(cur.lastrowid)

    def open_conflicts(self) -> list[dict]:
        """Return unsettled contradictions, oldest first.

        Returns:
            list[dict]: Conflict rows.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM fact_conflicts WHERE resolved IS NULL ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def resolve(self, conflict_id: int, how: str) -> Optional[dict]:
        """Mark a contradiction settled.

        Args:
            conflict_id (int): Its id.
            how (str): ``kept`` or ``replaced``.

        Returns:
            Optional[dict]: The conflict, or None when there is no open one with that id.
        """
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM fact_conflicts WHERE id=? AND resolved IS NULL",
                                     (conflict_id,)).fetchone()
            if row is None:
                return None
            self._conn.execute("UPDATE fact_conflicts SET resolved=? WHERE id=?", (how, conflict_id))
        return dict(row)

    # -- people --------------------------------------------------------------------
    def note_person(self, name: str, relation: str = "", note: str = "") -> dict:
        """Add or update someone: who they are to you, and one more thing about them.

        Args:
            name (str): Their name.
            relation (str): Who they are to you ("my manager"). Defaults to ``''``.
            note (str): Something about them. Defaults to ``''``.

        Returns:
            dict: The person as stored.
        """
        key, now = _name_key(name), _now()
        with self._lock, self._conn:
            row = self._conn.execute("SELECT * FROM people WHERE name_key=?", (key,)).fetchone()
            notes = json.loads(row["notes"]) if row else []
            if note and note.lower() not in (n.lower() for n in notes):
                notes.append(note[:200])
            notes = notes[-30:]
            rel = relation or (row["relation"] if row else "")
            self._conn.execute(
                "INSERT INTO people (name_key, name, relation, notes, created, updated) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT(name_key) DO UPDATE SET relation=excluded.relation, notes=excluded.notes, "
                "updated=excluded.updated", (key, name.strip(), rel[:80], json.dumps(notes), now, now))
        return self.person(name) or {}

    def person(self, name: str) -> Optional[dict]:
        """Return one person.

        Args:
            name (str): Their name.

        Returns:
            Optional[dict]: ``name``, ``relation``, ``notes``, ``updated``, or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM people WHERE name_key=?", (_name_key(name),)).fetchone()
        if row is None:
            return None
        return {"name": row["name"], "relation": row["relation"], "notes": json.loads(row["notes"]),
                "updated": row["updated"]}

    def people(self) -> list[dict]:
        """Return everyone, most recently updated first.

        Returns:
            list[dict]: Everyone, most recently updated first.
        """
        with self._lock:
            rows = self._conn.execute("SELECT name FROM people ORDER BY updated DESC").fetchall()
        return [p for p in (self.person(r["name"]) for r in rows) if p]

    # -- lifelog -------------------------------------------------------------------
    def log(self, module: str, kind: str, text: str, at: Optional[datetime] = None) -> None:
        """Add a lifelog line.

        Args:
            module (str): The module that reported it.
            kind (str): Event type.
            text (str): What happened.
            at (Optional[datetime]): When (local time). Optional; now.
        """
        at = at or datetime.now().astimezone()
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO lifelog (day, at, module, kind, text) VALUES (?,?,?,?,?)",
                               (at.date().isoformat(), at.isoformat(timespec="minutes"), module, kind, text[:300]))

    def days(self, start: date, end: date) -> list[dict]:
        """Lifelog lines from *start* to *end* inclusive, oldest first.

        Args:
            start (date): First day.
            end (date): Last day.

        Returns:
            list[dict]: Lines (``day``, ``at``, ``module``, ``kind``, ``text``).
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM lifelog WHERE day BETWEEN ? AND ? ORDER BY at",
                                      (start.isoformat(), end.isoformat())).fetchall()
        return [dict(r) for r in rows]


def lifelog_line(etype: str, payload: dict) -> Optional[str]:
    """Word one event as a lifelog line.

    Args:
        etype (str): Event type.
        payload (dict): Its payload.

    Returns:
        Optional[str]: The line, or None when the event isn't one the lifelog keeps.
    """
    template = LIFELOG_EVENTS.get(etype)
    if template is None:
        return None
    p = {k: v for k, v in (payload or {}).items() if v not in (None, "")}
    fields = dict(p)
    streak = p.get("streak")
    fields["streak_note"] = f" (streak {streak})" if streak else ""
    fields["project_note"] = f" on {p['project']}" if p.get("project") else ""
    fields["task_note"] = f" on {p['task']}" if p.get("task") else ""
    fields["new_files"] = len(p["new_files"]) if isinstance(p.get("new_files"), list) else p.get("new_files", 0)
    try:
        return template.format_map(_Blank(fields))
    except (ValueError, KeyError):
        return None


class _Blank(dict):
    """A format map that leaves missing fields blank."""

    def __missing__(self, key: str) -> str:
        """Return an empty string for a missing field.

        Args:
            key (str): Field name.

        Returns:
            str: An empty string for a missing field.
        """
        return ""


def parse_period(text: str, today: date) -> tuple[date, date, str]:
    """Read the period a lifelog question asks about.

    Args:
        text (str): The question ("what did I do yesterday", "last week", "on 2026-03-02").
        today (date): The day that counts as today.

    Returns:
        tuple[date, date, str]: ``(start, end, label)``; today when no period is named.
    """
    t = (text or "").lower()
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", t)
    if m:
        d = date.fromisoformat(m.group(1))
        return d, d, d.strftime("%A %d %B")
    if "yesterday" in t:
        d = today - timedelta(days=1)
        return d, d, "yesterday"
    if "last week" in t:
        start = today - timedelta(days=today.weekday() + 7)
        return start, start + timedelta(days=6), "last week"
    if "this week" in t:
        return today - timedelta(days=today.weekday()), today, "this week"
    m = re.search(r"\b(?:last|past)\s+(\d{1,2})\s+days\b", t)
    if m:
        n = max(1, min(60, int(m.group(1))))
        return today - timedelta(days=n - 1), today, f"the last {n} days"
    return today, today, "today"


class KnowledgeMixin:
    """Provenance, contradiction, people and lifelog handlers for MnemosyneEngine (needs ``self.knowledge``).
    """

    def _knowledge_store(self) -> Optional[KnowledgeStore]:
        """Return the store, or None when it couldn't be opened.

        Returns:
            Optional[KnowledgeStore]: The store.
        """
        return getattr(self, "knowledge", None)

    def check_fact_change(self, key: str, value: str, source: str) -> str:
        """Decide what a new value does to a stored fact, and record it.

        Args:
            key (str): The fact key.
            value (str): The new value.
            source (str): Where it came from.

        Returns:
            str: ``new``, ``same``, ``changed`` or ``conflict`` (a non-user source contradicting a value you
                stated; the caller keeps yours).
        """
        store = self._knowledge_store()
        row = self.db.get_fact_row(key) if hasattr(self.db, "get_fact_row") else None
        if row is None:
            if store is not None:
                store.record_change(key, None, None, value, source)
            return "new"
        old, old_source = str(row.get("value") or ""), str(row.get("source") or "")
        if old.strip().lower() == str(value).strip().lower():
            return "same"
        if old_source == "user" and source != "user":
            if store is not None:
                store.add_conflict(key, old, old_source, value, source)
            return "conflict"
        if store is not None:
            store.record_change(key, old, old_source, value, source)
        return "changed"

    def on_life_event(self, envelope: dict) -> None:
        """Add a lifelog line for an activity another module reported.

        Args:
            envelope (dict): The event envelope.
        """
        store = self._knowledge_store()
        if store is None or envelope.get("sensitivity") == "secret":
            return
        line = lifelog_line(str(envelope.get("type") or ""), envelope.get("payload") or {})
        if line:
            store.log(str(envelope.get("source") or ""), str(envelope.get("type") or ""), line)

    def _dispatch_knowledge(self, intent: str, entities: dict, raw: str) -> dict:
        """Answer one of ``KNOWLEDGE_INTENTS``.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._knowledge_store() is None:
            return {"response": "That part of my memory isn't available right now.", "data": {}, "confidence": 0.3}
        return getattr(self, f"_k_{intent}")(entities, raw)

    def _k_fact_provenance(self, entities: dict, raw: str) -> dict:
        """Where a fact came from and how it has changed.

        Args:
            entities (dict): ``key`` (or ``topic``).
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        key = str(entities.get("key") or entities.get("topic") or "").strip().lower().replace(" ", "_")
        if not key:
            m = re.search(r"(?:know|learn|get)\s+(?:that\s+)?my\s+([a-z ]+?)(?:\s+is\b|\?|$)", raw or "", re.I)
            key = m.group(1).strip().replace(" ", "_") if m else ""
        row = self.db.get_fact_row(key) if key else None
        if row is None:
            return {"response": f"I don't have anything stored as \"{key.replace('_', ' ')}\"." if key
                    else "Which fact? For example: \"how do you know my city?\"", "data": {}, "confidence": 0.5}
        hist = self._knowledge_store().history(key, 5)
        src = {"user": "you told me", "device": "your device reported it", "imported": "it was imported",
               "obsidian": "it came from your Obsidian notes"}.get(row.get("source") or "", f"{row.get('source')} noted it")
        text = f"{key.replace('_', ' ').capitalize()} is \"{row['value']}\": {src} (stored {str(row.get('updated_at') or row.get('created_at') or '')[:10]})."
        changes = [h for h in hist if h.get("old_value")]
        if changes:
            text += " Before that: " + "; ".join(f"\"{h['old_value']}\" ({h['old_source']})" for h in changes[:3]) + "."
        return {"response": text, "data": {"fact": row, "history": hist}, "confidence": 0.9}

    def _k_contradictions(self, entities: dict, raw: str) -> dict:
        """List values modules reported that disagree with what you told me.

        Args:
            entities (dict): Unused.
            raw (str): Unused.

        Returns:
            dict: Response dict.
        """
        rows = self._knowledge_store().open_conflicts()
        if not rows:
            return {"response": "Nothing I know contradicts what you've told me.", "data": {"conflicts": []},
                    "confidence": 0.9}
        lines = [f"- {r['id']}: {r['key'].replace('_', ' ')}: you said \"{r['kept_value']}\", "
                 f"{r['other_source']} says \"{r['other_value']}\"" for r in rows[:10]]
        return {"response": "These disagree with what you told me:\n" + "\n".join(lines)
                + "\nSay \"keep mine for 3\" or \"use the new one for 3\".", "data": {"conflicts": rows},
                "confidence": 0.9}

    def _k_resolve_contradiction(self, entities: dict, raw: str) -> dict:
        """Settle a contradiction: keep your value, or take the new one.

        Args:
            entities (dict): ``id``; ``keep`` (``mine`` or ``new``).
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        store = self._knowledge_store()
        cid = entities.get("id") or entities.get("conflict_id")
        if cid is None:
            m = re.search(r"\b(\d{1,6})\b", raw or "")
            cid = m.group(1) if m else None
        open_rows = store.open_conflicts()
        if cid is None and len(open_rows) == 1:
            cid = open_rows[0]["id"]
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            return {"response": "Which one? Say \"show contradictions\" to see their numbers.", "data": {},
                    "confidence": 0.5}
        take_new = bool(re.search(r"\b(?:new|theirs|update|replace|use the)\b",
                                  f"{entities.get('keep', '')} {raw}", re.I)) and not re.search(r"\bmine\b", str(entities.get("keep") or ""), re.I)
        row = store.resolve(cid, "replaced" if take_new else "kept")
        if row is None:
            return {"response": f"There's no open contradiction {cid}.", "data": {}, "confidence": 0.5}
        if take_new:
            store.record_change(row["key"], row["kept_value"], row["kept_source"], row["other_value"], "user")
            self.db.set_fact(row["key"], row["other_value"], "user", 1.0)
            return {"response": f"Updated {row['key'].replace('_', ' ')} to \"{row['other_value']}\".",
                    "data": {"conflict": row}, "confidence": 0.9}
        return {"response": f"Kept \"{row['kept_value']}\" for {row['key'].replace('_', ' ')}.",
                "data": {"conflict": row}, "confidence": 0.9}

    def _k_person_note(self, entities: dict, raw: str) -> dict:
        """Remember who someone is to you, or something about them.

        Args:
            entities (dict): ``name``, ``relation`` and ``note``.
            raw (str): The user's words ("Priya is my manager", "remember Priya likes green tea").

        Returns:
            dict: Response dict.
        """
        name = str(entities.get("name") or entities.get("person") or "").strip()
        relation, note = str(entities.get("relation") or "").strip(), str(entities.get("note") or "").strip()
        text = re.sub(r"^(?:remember(?: that)?|note(?: that)?)\s+", "", (raw or "").strip(), flags=re.I)
        if not name:
            m = re.match(r"([A-Z][\w'-]+(?:\s[A-Z][\w'-]+)?)\b", text)
            name = m.group(1) if m else ""
        if not name:
            return {"response": "Who is this about?", "data": {}, "confidence": 0.4}
        if not relation:
            m = re.search(re.escape(name) + r"\s+is\s+my\s+([a-z' -]{2,40}?)(?:[,.;]|\s+and\b|$)", text, re.I)
            relation = f"my {m.group(1).strip()}" if m else ""
        if not note:
            rest = re.sub(re.escape(name) + r"\s+is\s+my\s+[a-z' -]{2,40}?(?:[,.;]|\s+and\b|$)", "", text, flags=re.I)
            rest = re.sub(r"^\s*(?:" + re.escape(name) + r"|she|he|they)\s+", "", rest.strip(" ,."), flags=re.I)
            note = rest.strip(" ,.") if rest.strip(" ,.") and rest.strip(" ,.").lower() != name.lower() else ""
        p = self._knowledge_store().note_person(name, relation, note)
        bits = [b for b in (p.get("relation"), note) if b]
        return {"response": f"Noted about {p['name']}: " + ("; ".join(bits) if bits else "saved") + ".",
                "data": {"person": p}, "confidence": 0.9}

    def _k_person_info(self, entities: dict, raw: str) -> dict:
        """What you've told me about someone.

        Args:
            entities (dict): ``name``.
            raw (str): The user's words ("who is Priya").

        Returns:
            dict: Response dict.
        """
        name = str(entities.get("name") or entities.get("person") or "").strip()
        if not name:
            m = re.search(r"(?:who is|who's|about)\s+([A-Za-z][\w'-]+(?:\s[A-Z][\w'-]+)?)", raw or "", re.I)
            name = m.group(1) if m else ""
        p = self._knowledge_store().person(name) if name else None
        if p is None:
            return {"response": f"You haven't told me about {name or 'them'} yet.", "data": {}, "confidence": 0.6}
        text = f"{p['name']}" + (" is " + re.sub(r"^my\b", "your", p["relation"]) if p["relation"] else "")
        if p["notes"]:
            text += (": " if p["relation"] else " ") + "; ".join(p["notes"][-5:])
        text += "."
        return {"response": text, "data": {"person": p}, "confidence": 0.9}

    def _k_people_list(self, entities: dict, raw: str) -> dict:
        """Everyone you've told me about.

        Args:
            entities (dict): Unused.
            raw (str): Unused.

        Returns:
            dict: Response dict.
        """
        people = self._knowledge_store().people()
        if not people:
            return {"response": "You haven't told me about anyone yet.", "data": {"people": []}, "confidence": 0.8}
        lines = [f"- {p['name']}" + (f" ({re.sub(r'^my ', 'your ', p['relation'])})" if p["relation"] else "") for p in people[:20]]
        return {"response": "People you've told me about:\n" + "\n".join(lines), "data": {"people": people},
                "confidence": 0.9}

    def _k_lifelog(self, entities: dict, raw: str) -> dict:
        """What you did on a day or over a period, from what modules reported.

        Args:
            entities (dict): ``period`` or ``date``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        today = datetime.now().astimezone().date()
        start, end, label = parse_period(f"{entities.get('period', '')} {entities.get('date', '')} {raw}", today)
        rows = self._knowledge_store().days(start, end)
        if not rows:
            return {"response": f"I have nothing logged for {label}.", "data": {"entries": []}, "confidence": 0.8}
        lines, current = [], None
        for r in rows[:60]:
            if start != end and r["day"] != current:
                current = r["day"]
                lines.append(date.fromisoformat(current).strftime("%A %d %B") + ":")
            lines.append(f"- {r['text']}")
        return {"response": f"What you did {label}:\n" + "\n".join(lines), "data": {"entries": rows},
                "confidence": 0.9}
