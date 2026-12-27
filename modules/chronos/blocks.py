"""
modules/chronos/blocks.py

Time blocks: time you set aside for something ("block 2 to 4 tomorrow for
thesis writing"). They show in your agenda, count as busy when looking for
free time, and Chronos checks in when one ends ("done, or want more
time?").

Backward planning works from a deadline: "I need 6 hours for the report
before Friday" becomes blocks placed in your free time, latest first, so the
work sits as close to the deadline as it can without running into it, and
nothing lands on top of what is already booked.

Kept in the ``time_blocks`` table of Chronos's database.
"""
from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from core.safe_sqlite import SafeConnection

STATUSES = ("planned", "done", "cancelled")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS time_blocks (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, start TEXT NOT NULL, end TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'planned', plan TEXT NOT NULL DEFAULT '', checked_in INTEGER NOT NULL DEFAULT 0,
    created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS time_blocks_start ON time_blocks (start);
"""


@dataclass
class Busy:
    """A busy stretch, shaped like an agenda item for ``clock.free_slots``."""

    when: datetime
    end: datetime
    all_day: bool = False


class TimeBlocks:
    """SQLite store of time blocks."""

    def __init__(self, db_path: str | Path) -> None:
        """Open (and create) the table.

        Args:
            db_path (str | Path): Chronos's database file, or ``:memory:``.
        """
        path = str(db_path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def add(self, title: str, start: datetime, end: datetime, plan: str = "") -> int:
        """Add a block.

        Args:
            title (str): What the time is for.
            start (datetime): Start (aware).
            end (datetime): End (aware).
            plan (str): Name of the backward plan it belongs to. Defaults to ``''``.

        Returns:
            int: The block id.

        Raises:
            ValueError: When the end is not after the start.
        """
        if end <= start:
            raise ValueError("A block has to end after it starts.")
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO time_blocks (title, start, end, plan, created) VALUES (?,?,?,?,?)",
                (title.strip()[:120], start.isoformat(), end.isoformat(), plan[:120], datetime.now().isoformat()))
            return int(cur.lastrowid)

    def get(self, block_id: int) -> Optional[dict]:
        """Return one block.

        Args:
            block_id (int): Its id.

        Returns:
            Optional[dict]: The block, or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM time_blocks WHERE id=?", (block_id,)).fetchone()
        return _row(row) if row else None

    def between(self, start: datetime, end: datetime, status: Optional[str] = "planned") -> list[dict]:
        """Blocks overlapping [start, end), earliest first.

        Args:
            start (datetime): From.
            end (datetime): The end of the time.
            status (Optional[str]): Only this status; None for all. Defaults to ``'planned'``.

        Returns:
            list[dict]: Blocks.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM time_blocks ORDER BY start").fetchall()
        out = []
        for r in rows:
            b = _row(r)
            if (status is None or b["status"] == status) and b["start"] < end and b["end"] > start:
                out.append(b)
        return out

    def busy_for(self, day: date, tz: Any) -> list[Busy]:
        """Planned blocks on *day*, as busy stretches.

        Args:
            day (date): The day it is about.
            tz (Any): Time zone.

        Returns:
            list[Busy]: Busy stretches.
        """
        lo = datetime.combine(day, time(0, 0), tzinfo=tz)
        return [Busy(b["start"], b["end"]) for b in self.between(lo, lo + timedelta(days=1))]

    def agenda_items(self, day: date, tz: Any) -> list[Any]:
        """Planned blocks on *day* as agenda items.

        Args:
            day (date): The day it is about.
            tz (Any): Time zone.

        Returns:
            list[Any]: ``AgendaItem`` objects with source ``block``.
        """
        from .agenda import AgendaItem
        lo = datetime.combine(day, time(0, 0), tzinfo=tz)
        return [AgendaItem(when=b["start"], end=b["end"], source="block", text=b["title"],
                           detail="time block") for b in self.between(lo, lo + timedelta(days=1))]

    def set_status(self, block_id: int, status: str) -> bool:
        """Mark a block done or cancelled.

        Args:
            block_id (int): Its id.
            status (str): One of ``STATUSES``.

        Returns:
            bool: True when a block was changed.
        """
        if status not in STATUSES:
            return False
        with self._lock, self._conn:
            return self._conn.execute("UPDATE time_blocks SET status=? WHERE id=?", (status, block_id)).rowcount > 0

    def extend(self, block_id: int, minutes: int) -> Optional[dict]:
        """Move a block's end later.

        Args:
            block_id (int): Its id.
            minutes (int): How much longer.

        Returns:
            Optional[dict]: The block, or None.
        """
        b = self.get(block_id)
        if b is None:
            return None
        new_end = b["end"] + timedelta(minutes=max(5, int(minutes)))
        with self._lock, self._conn:
            self._conn.execute("UPDATE time_blocks SET end=?, checked_in=0, status='planned' WHERE id=?",
                               (new_end.isoformat(), block_id))
        return self.get(block_id)

    def just_ended(self, now: datetime, within_minutes: int = 30) -> list[dict]:
        """Planned blocks that ended in the last *within_minutes* and haven't been checked in on.

        Args:
            now (datetime): Now (aware).
            within_minutes (int): How recent. Defaults to ``30``.

        Returns:
            list[dict]: Blocks.
        """
        out = []
        for b in self.between(now - timedelta(minutes=within_minutes + 600), now):
            if not b["checked_in"] and now - timedelta(minutes=within_minutes) <= b["end"] <= now:
                out.append(b)
        return out

    def mark_checked_in(self, block_id: int) -> None:
        """Remember that Chronos asked about this block.

        Args:
            block_id (int): Its id.
        """
        with self._lock, self._conn:
            self._conn.execute("UPDATE time_blocks SET checked_in=1 WHERE id=?", (block_id,))

    def latest_today(self, now: datetime) -> Optional[dict]:
        """The block that ended most recently today, or is running now.

        Args:
            now (datetime): Now (aware).

        Returns:
            Optional[dict]: The block, or None.
        """
        lo = now.replace(hour=0, minute=0, second=0, microsecond=0)
        rows = [b for b in self.between(lo, now + timedelta(minutes=1)) if b["start"] <= now]
        return max(rows, key=lambda b: b["end"]) if rows else None


def _row(r: sqlite3.Row) -> dict:
    """Convert a row, parsing its times.

    Args:
        r (sqlite3.Row): The row.

    Returns:
        dict: The block.
    """
    d = dict(r)
    d["start"], d["end"] = datetime.fromisoformat(d["start"]), datetime.fromisoformat(d["end"])
    return d


def plan_backward(total_minutes: int, deadline: datetime, now: datetime,
                  busy_for: Callable[[date], Iterable[Any]], tz: Any, *, chunk_minutes: int = 90,
                  min_minutes: int = 30, window: tuple[int, int] = (9, 21),
                  max_per_day_minutes: int = 180) -> tuple[list[tuple[datetime, datetime]], int]:
    """Place *total_minutes* of work in free time before *deadline*, latest first.

    Args:
        total_minutes (int): How much work.
        deadline (datetime): When it must be done (aware).
        now (datetime): Now (aware); nothing is placed before it.
        busy_for (Callable[[date], Iterable[Any]]): Busy items for a day (agenda items and blocks).
        tz (Any): Time zone.
        chunk_minutes (int): Longest single block. Defaults to ``90``.
        min_minutes (int): Shortest block worth making. Defaults to ``30``.
        window (tuple[int, int]): Working hours. Defaults to ``(9, 21)``.
        max_per_day_minutes (int): Most work placed on one day, so it spreads out. Defaults to ``180``.

    Returns:
        tuple[list[tuple[datetime, datetime]], int]: The blocks (earliest first) and the minutes that didn't fit.
    """
    from .clock import free_slots
    left = max(0, int(total_minutes))
    placed: list[tuple[datetime, datetime]] = []
    day = deadline.astimezone(tz).date()
    first = now.astimezone(tz).date()
    while left > 0 and day >= first:
        items = list(busy_for(day)) + [Busy(s, e) for s, e in placed]
        slots = free_slots(items, day, tz, now, window=window, min_minutes=min_minutes)
        today_left = max_per_day_minutes
        for slot in sorted(slots, key=lambda s: s.start, reverse=True):
            end = min(slot.end, deadline.astimezone(tz))
            while left > 0 and today_left >= min(min_minutes, left) \
                    and (end - slot.start).total_seconds() / 60 >= min(min_minutes, left):
                length = min(chunk_minutes, left, today_left, int((end - slot.start).total_seconds() // 60))
                if length < min(min_minutes, left):
                    break
                start = end - timedelta(minutes=length)
                placed.append((start, end))
                left -= length
                today_left -= length
                end = start - timedelta(minutes=15)          # a break between blocks
        day -= timedelta(days=1)
    placed.sort()
    return placed, left


def next_free_start(busy: Iterable[Any], now: datetime, tz: Any, min_minutes: int = 15,
                    window: tuple[int, int] = (8, 22)) -> Optional[datetime]:
    """The start of the next free stretch today (for "snooze until I'm free").

    Args:
        busy (Iterable[Any]): Today's busy items.
        now (datetime): Now (aware).
        tz (Any): Time zone.
        min_minutes (int): Shortest gap that counts. Defaults to ``15``.
        window (tuple[int, int]): Hours to look in. Defaults to ``(8, 22)``.

    Returns:
        Optional[datetime]: When you are next free, or None when nothing is free today.
    """
    from .clock import free_slots
    slots = free_slots(list(busy), now.astimezone(tz).date(), tz, now, window=window, min_minutes=min_minutes)
    return slots[0].start if slots else None
