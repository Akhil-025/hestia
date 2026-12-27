"""
modules/hermes/workflows.py - email templates, follow-ups and meeting load

Three things Hermes keeps locally (``data/hermes/hermes.db``), none of which needs Google to work:

* **Templates**: reusable emails with ``{placeholders}`` ("Hi {name}, running {minutes} minutes late").
  ``fill_template`` fills what it can and lists what is still missing, instead of sending "{name}" to someone.
* **Follow-ups**: "remind me to follow up with Priya about the invoice in 3 days". When asked (or when the Hestia
  inbox is opened) Hermes looks in Gmail for a reply from that person since the follow-up was set; one that has been
  answered is closed automatically, one that is due and unanswered goes to the inbox.
* **Meeting load** (``meeting_load``): pure arithmetic over calendar events: hours in meetings against working
  hours, the busiest day, meeting-free days and the longest free block in working hours.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Iterable, Optional
from core.safe_sqlite import SafeConnection

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "data" / "hermes" / "hermes.db"
_PLACEHOLDER = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_ ]{0,30})\}")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS email_templates (
    name       TEXT PRIMARY KEY COLLATE NOCASE,
    subject    TEXT NOT NULL DEFAULT '',
    body       TEXT NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS follow_ups (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person     TEXT NOT NULL,
    address    TEXT NOT NULL DEFAULT '',
    about      TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    due        TEXT NOT NULL,
    closed_at  TEXT,
    closed_why TEXT
);
"""


class HermesStore:
    """Hermes store."""
    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        """Initialise the ``HermesStore``.

        Args:
            db_path (Optional[str | Path]): Path of the SQLite database file. Optional.
        """
        path = Path(db_path) if db_path else DEFAULT_DB
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock, self._conn:
            if str(path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(_SCHEMA)

    # -- templates ------------------------------------------------------------

    def save_template(self, name: str, body: str, subject: str = "") -> bool:
        """Save (or replace) a template. Returns True if it replaced one.

        Args:
            name (str): Name to use.
            body (str): Body text.
            subject (str): Subject line. Defaults to ``''``.

        Returns:
            bool: True if that was done, otherwise False.
        """
        with self._lock, self._conn:
            existed = self._conn.execute("SELECT 1 FROM email_templates WHERE name=?", (name,)).fetchone()
            self._conn.execute("INSERT OR REPLACE INTO email_templates (name, subject, body, updated_at) "
                               "VALUES (?, ?, ?, CURRENT_TIMESTAMP)", (name, subject, body))
        return existed is not None

    def get_template(self, name: str) -> Optional[dict]:
        """Read an e-mail template.

        Args:
            name (str): Name to use.

        Returns:
            Optional[dict]: An e-mail template.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM email_templates WHERE name=?", (name,)).fetchone()
            if row is None:
                rows = self._conn.execute("SELECT * FROM email_templates WHERE name LIKE ?",
                                          (f"%{name}%",)).fetchall()
                row = rows[0] if len(rows) == 1 else None
        return dict(row) if row else None

    def templates(self) -> list[dict]:
        """All e-mail templates.

        Returns:
            list[dict]: All e-mail templates.
        """
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT * FROM email_templates ORDER BY name")]

    # -- follow-ups -----------------------------------------------------------

    def add_follow_up(self, person: str, address: str, about: str, now: datetime, due: datetime) -> int:
        """Remember to ask again when somebody doesn't answer.

        Args:
            person (str): The person's name.
            address (str): The person's e-mail address.
            about (str): What it is about.
            now (datetime): Current time (injectable for tests).
            due (datetime): When to look at it again.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO follow_ups (person, address, about, created_at, due) VALUES (?, ?, ?, ?, ?)",
                (person, address, about, now.isoformat(timespec="seconds"), due.isoformat(timespec="seconds")))
            return cur.lastrowid

    def open_follow_ups(self) -> list[dict]:
        """The answers you are waiting for.

        Returns:
            list[dict]: The answers you are waiting for.
        """
        with self._lock:
            return [dict(r) for r in self._conn.execute(
                "SELECT * FROM follow_ups WHERE closed_at IS NULL ORDER BY due, id")]

    def close_follow_up(self, fid: int, why: str, now: datetime) -> None:
        """Stop waiting for an answer, and note why.

        Args:
            fid (int): The number of the reminder.
            why (str): Why it is closed.
            now (datetime): Current time (injectable for tests).
        """
        with self._lock, self._conn:
            self._conn.execute("UPDATE follow_ups SET closed_at=?, closed_why=? WHERE id=?",
                               (now.isoformat(timespec="seconds"), why, fid))


def placeholders(text: str) -> list[str]:
    """Find the gaps in a template, such as ``{name}``.

    Args:
        text (str): The text to work on.

    Returns:
        list[str]: The gaps in a template.
    """
    seen: list[str] = []
    for m in _PLACEHOLDER.finditer(text or ""):
        key = m.group(1).strip().lower()
        if key not in seen:
            seen.append(key)
    return seen


def fill_template(text: str, values: dict) -> tuple[str, list[str]]:
    """(*text* with every {placeholder} it has a value for filled in, placeholders still missing).

    Args:
        text (str): The text.
        values (dict): The values.

    Returns:
        tuple[str, list[str]]: (*text* with every {placeholder} it has a value for filled in,
            placeholders still missing).
    """
    vals = {str(k).strip().lower(): str(v) for k, v in (values or {}).items() if v not in (None, "")}
    missing: list[str] = []

    def sub(m: re.Match) -> str:
        """Fill a gap, or note that its value is missing.

        Args:
            m (re.Match): What was found in the text.

        Returns:
            str: The finished text.
        """
        key = m.group(1).strip().lower()
        if key in vals:
            return vals[key]
        if key not in missing:
            missing.append(key)
        return m.group(0)
    return _PLACEHOLDER.sub(sub, text or ""), missing


# ---------------------------------------------------------------------------
# Meeting load
# ---------------------------------------------------------------------------

@dataclass
class MeetingLoad:
    """Meeting load record."""
    days: list[date]
    meeting_minutes: dict[date, int] = field(default_factory=dict)
    meetings: dict[date, int] = field(default_factory=dict)
    work_minutes_per_day: int = 540
    longest_free: tuple[Optional[date], int] = (None, 0)

    @property
    def total_minutes(self) -> int:
        """The minutes in meetings altogether.

        Returns:
            int: The minutes in meetings altogether.
        """
        return sum(self.meeting_minutes.values())

    @property
    def share(self) -> float:
        """The share of your working time that goes into meetings.

        Returns:
            float: The share of your working time that goes into meetings.
        """
        cap = self.work_minutes_per_day * len(self.days)
        return self.total_minutes / cap if cap else 0.0

    def summary(self, label: str) -> str:
        """Say how full of meetings the days are.

        Args:
            label (str): Label text.

        Returns:
            str: The finished text.
        """
        if not self.total_minutes:
            return f"No meetings {label}: {len(self.days)} clear working day{'s' if len(self.days) != 1 else ''}."
        h = self.total_minutes / 60
        n = sum(self.meetings.values())
        text = (f"{n} meeting{'s' if n != 1 else ''} {label}: {h:.1f} hours, {self.share * 100:.0f}% of your working "
                f"hours.")
        if len(self.days) > 1:
            busiest = max(self.days, key=lambda d: self.meeting_minutes.get(d, 0))
            text += f" Busiest: {busiest:%A} ({self.meeting_minutes[busiest] / 60:.1f} h)."
            free = [d for d in self.days if not self.meeting_minutes.get(d)]
            if free:
                text += " Meeting-free: " + ", ".join(f"{d:%A}" for d in free) + "."
        d, mins = self.longest_free
        if d is not None and mins >= 30:
            text += f" Longest free block: {mins // 60} h {mins % 60:02d} min on {d:%A}."
        if self.share >= 0.5:
            text += " That's heavy; consider blocking focus time."
        return text


def _merge(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]:
    """Join stretches of time that overlap.

    Args:
        intervals (list[tuple[datetime, datetime]]): The busy times.

    Returns:
        list[tuple[datetime, datetime]]: The entries, each a ``tuple``.
    """
    out: list[tuple[datetime, datetime]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def meeting_load(bounds: Iterable[tuple[datetime, datetime]], days: list[date], work_hours: tuple[int, int],
                 tz=None) -> MeetingLoad:
    """Minutes of meetings per working day, clipped to working hours, with overlaps counted once; and the longest
    free block inside working hours. *bounds* are (start, end) of timed events (all-day events excluded).

    Args:
        bounds (Iterable[tuple[datetime, datetime]]): *bounds* are (start, end) of timed events (all-day
            events excluded).
        days (list[date]): Number of days.
        work_hours (tuple[int, int]): Your working hours.
        tz: Time zone to use. Optional.

    Returns:
        MeetingLoad: Minutes of meetings per working day, clipped to working hours, with overlaps
            counted once; and the longest free block inside working hours.
    """
    ws, we = work_hours
    load = MeetingLoad(days=list(days), work_minutes_per_day=(we - ws) * 60)
    bounds = list(bounds)
    best: tuple[Optional[date], int] = (None, 0)
    for d in days:
        day_start = datetime.combine(d, time(ws, 0), tzinfo=tz)
        day_end = datetime.combine(d, time(we, 0), tzinfo=tz) if we < 24 else \
            datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=tz)
        clipped = []
        count = 0
        for s, e in bounds:
            if tz is not None:
                s, e = s.astimezone(tz), e.astimezone(tz)
            if s.date() != d and e.date() != d:
                continue
            if s.date() == d:
                count += 1
            cs, ce = max(s, day_start), min(e, day_end)
            if ce > cs:
                clipped.append((cs, ce))
        merged = _merge(clipped)
        load.meeting_minutes[d] = int(sum((e - s).total_seconds() for s, e in merged) // 60)
        load.meetings[d] = count
        cursor = day_start
        for s, e in merged + [(day_end, day_end)]:
            gap = int((s - cursor).total_seconds() // 60)
            if gap > best[1]:
                best = (d, gap)
            cursor = max(cursor, e)
    load.longest_free = best
    return load
