"""
modules/chronos/store.py

Chronos's own database: reminders (one-shot, recurring, snoozed, location and
holiday-aware), the days you mark as holidays, and named places for location
reminders. Lives at ``data/chronos/chronos.db``.

These tables used to sit in Mnemosyne's database. :func:`migrate_from` copies
existing rows across once, the first time Chronos opens its own store; the
old tables are left untouched.

The method names match the reminder API ``ReminderService`` and the Chronos
engine already use, so nothing above this layer changed.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Optional
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY,
    text TEXT,
    due_time TIMESTAMP,
    status TEXT DEFAULT 'pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    -- Chronos extended reminders. Every column below is
    -- nullable / defaulted so rows written by older code stay valid.
    recurrence TEXT,                    -- JSON rule; NULL = one-shot
    tz TEXT,                            -- per-reminder IANA zone
    skip_holidays INTEGER DEFAULT 0,    -- honour marked holidays
    place_label TEXT,                   -- location trigger
    place_lat REAL,
    place_lon REAL,
    radius_m REAL,
    armed INTEGER DEFAULT 0,            -- location reminder has left the area
    snooze_of INTEGER,                  -- id of the reminder this snoozes
    snooze_count INTEGER DEFAULT 0,     -- times snoozed
    fired_at TIMESTAMP,
    skipped_count INTEGER DEFAULT 0,    -- occurrences skipped for holidays
    missed INTEGER DEFAULT 0,           -- fired late after downtime
    ics_uid TEXT                        -- calendar UID for import dedupe
);

CREATE TABLE IF NOT EXISTS user_holidays (
    day TEXT PRIMARY KEY,               -- YYYY-MM-DD
    label TEXT
);

CREATE TABLE IF NOT EXISTS places (
    label TEXT PRIMARY KEY,             -- lower-cased name, e.g. "home"
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reminders_due_time ON reminders(due_time);
"""

_REMINDERS_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("recurrence", "TEXT"),
    ("tz", "TEXT"),
    ("skip_holidays", "INTEGER DEFAULT 0"),
    ("place_label", "TEXT"),
    ("place_lat", "REAL"),
    ("place_lon", "REAL"),
    ("radius_m", "REAL"),
    ("armed", "INTEGER DEFAULT 0"),
    ("snooze_of", "INTEGER"),
    ("snooze_count", "INTEGER DEFAULT 0"),
    ("fired_at", "TIMESTAMP"),
    ("skipped_count", "INTEGER DEFAULT 0"),
    ("missed", "INTEGER DEFAULT 0"),
    ("ics_uid", "TEXT"),
)


class ChronosStore:
    """SQLite store for reminders, holidays and places."""

    def __init__(self, db_path: str) -> None:
        """Open or create the store.

        Args:
            db_path (str): Path of the SQLite database file (``:memory:`` for tests).
        """
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(_SCHEMA)
            for column, coltype in _REMINDERS_MIGRATION_COLUMNS:
                try:
                    self._conn.execute(f"ALTER TABLE reminders ADD COLUMN {column} {coltype}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise

    def close(self) -> None:
        """Close the database."""
        with self._lock:
            self._conn.close()

    def add_reminder(self, text, due_time):
        """Legacy simple insert. Returns the new row id.

        Args:
            text: The text to work on.
            due_time: When the reminder is due.

        Returns:
            The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO reminders (text, due_time, status) VALUES (?, ?, 'pending')",
                (text, due_time)
            )
            return cur.lastrowid

    def add_reminder_full(
        self,
        text,
        due_time,
        *,
        recurrence=None,
        tz=None,
        skip_holidays=False,
        place_label=None,
        place_lat=None,
        place_lon=None,
        radius_m=None,
        armed=False,
        snooze_of=None,
        snooze_count=0,
        ics_uid=None,
    ) -> int:
        """Insert a reminder with the extended (Chronos) attributes.

        Args:
            text: The text to work on.
            due_time: When the reminder is due.
            recurrence: The rule for repeating. Optional.
            tz: Time zone to use. Optional.
            skip_holidays (bool): Whether to move on to the next day when it is a holiday. Defaults
                to ``False``.
            place_label: The place's name. Optional.
            place_lat: How far north the place is. Optional.
            place_lon: How far east the place is. Optional.
            radius_m: How close you must be, in metres. Optional.
            armed (bool): Whether it is ready to go off. Defaults to ``False``.
            snooze_of: The reminder that was put off. Optional.
            snooze_count (int): How often it was put off. Defaults to ``0``.
            ics_uid: The mark that the calendar gave the entry. Optional.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO reminders
                    (text, due_time, status, recurrence, tz, skip_holidays,
                     place_label, place_lat, place_lon, radius_m, armed,
                     snooze_of, snooze_count, ics_uid)
                VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    text, due_time, recurrence, tz, 1 if skip_holidays else 0,
                    place_label, place_lat, place_lon, radius_m,
                    1 if armed else 0, snooze_of, int(snooze_count or 0), ics_uid,
                ),
            )
            return cur.lastrowid

    def get_reminder(self, reminder_id):
        """Read one reminder.

        Args:
            reminder_id: Identifier of the reminder.

        Returns:
            One reminder.
        """
        row = self._conn.execute(
            "SELECT * FROM reminders WHERE id = ?", (reminder_id,)
        ).fetchone()
        return dict(row) if row else None

    def list_reminders(self, status="pending"):
        """Reminders with the given status (None = every status), soonest
        first; location-only reminders (no due time) sort last.

        Args:
            status (str): The state to look for or to set. Defaults to ``'pending'``.

        Returns:
            Reminders with the given status (None = every status), soonest first; location-only
                reminders (no due time) sort last.
        """
        if status is None:
            cur = self._conn.execute(
                "SELECT * FROM reminders ORDER BY due_time IS NULL, julianday(due_time), id"
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE status = ? "
                "ORDER BY due_time IS NULL, julianday(due_time), id",
                (status,),
            )
        return [dict(r) for r in cur.fetchall()]

    def get_due_reminders(self, now_iso=None):
        """Legacy view for callers that only understand ``(id, text)`` pairs
        (the pre-Chronos-scheduler heartbeat path).

        Deliberately EXCLUDES recurring and location reminders: a caller
        that just speaks the text and marks the row done would silently
        destroy a recurring series, so those are left for the Chronos
        scheduler (``get_due_reminders_full`` + ``advance_reminder``).

        Args:
            now_iso: The present time as text. Optional.

        Returns:
            Legacy view for callers that only understand ``(id, text)`` pairs (the
                pre-Chronos-scheduler heartbeat path).
        """
        if now_iso is None:
            from datetime import datetime, timezone
            now_iso = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "SELECT id, text FROM reminders "
            "WHERE status = 'pending' AND due_time IS NOT NULL "
            "AND recurrence IS NULL AND place_lat IS NULL "
            "AND julianday(due_time) <= julianday(?)",
            (now_iso,)
        )
        return [(row["id"], row["text"]) for row in cur.fetchall()]

    def get_due_reminders_full(self, now_iso=None):
        """Every pending time-based reminder that is due, as full row dicts,
        oldest due first.

        Args:
            now_iso: The present time as text. Optional.

        Returns:
            Every pending time-based reminder that is due, as full row dicts, oldest due first.
        """
        if now_iso is None:
            from datetime import datetime, timezone
            now_iso = datetime.now(timezone.utc).isoformat()
        cur = self._conn.execute(
            "SELECT * FROM reminders "
            "WHERE status = 'pending' AND due_time IS NOT NULL "
            "AND julianday(due_time) <= julianday(?) "
            "ORDER BY julianday(due_time), id",
            (now_iso,)
        )
        return [dict(r) for r in cur.fetchall()]

    def get_location_reminders(self):
        """Pending reminders triggered by arriving somewhere.

        Returns:
            Pending reminders triggered by arriving somewhere.
        """
        cur = self._conn.execute(
            "SELECT * FROM reminders WHERE status = 'pending' AND place_lat IS NOT NULL "
            "ORDER BY id"
        )
        return [dict(r) for r in cur.fetchall()]

    def mark_reminder_done(self, reminder_id, fired_at=None):
        """Mark a reminder as done.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: When the reminder was given. Optional.
        """
        from datetime import datetime, timezone
        fired_at = fired_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ? WHERE id = ?",
                (fired_at, reminder_id)
            )

    def claim_reminder(self, reminder_id, fired_at, *, missed=False):
        """Atomically move a *pending* one-shot reminder to 'done'.

        Returns True only for the caller that actually flipped it, so two
        concurrent schedulers (Chronos's thread and the heartbeat) can never
        both speak the same reminder.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: When the reminder was given.
            missed (bool): Whether it came too late. Defaults to ``False``.

        Returns:
            How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ?, missed = ? "
                "WHERE id = ? AND status = 'pending'",
                (fired_at, 1 if missed else 0, reminder_id),
            )
            return cur.rowcount == 1

    def advance_reminder(
        self, reminder_id, expected_due, new_due, new_recurrence, fired_at,
        *, skipped=0, fired=True, missed=False,
    ):
        """Move a recurring reminder to its next occurrence (compare-and-swap on
        the due time it was read with, so it can't double-advance).

        ``new_due=None`` ends the series (status -> 'done'). ``fired=False``
        is used when an occurrence was skipped (holiday) rather than spoken,
        so ``fired_at`` is left as it was.

        Args:
            reminder_id: Identifier of the reminder.
            expected_due: When it was due; the change is only made when that is still so.
            new_due: When it is due next.
            new_recurrence: The rule from now on.
            fired_at: ``fired=False`` is used when an occurrence was skipped (holiday) rather than spoken, so
                ``fired_at`` is left as it was.
            skipped (int): Whether it was passed over instead of given. Defaults to ``0``.
            fired (bool): Whether the reminder was really given. Defaults to ``True``.
            missed (bool): Whether it came too late. Defaults to ``False``.

        Returns:
            How many entries were changed.
        """
        status = "pending" if new_due is not None else "done"
        with self._lock, self._conn:
            if fired:
                cur = self._conn.execute(
                    "UPDATE reminders SET due_time = ?, recurrence = ?, status = ?, "
                    "fired_at = ?, skipped_count = skipped_count + ?, missed = ? "
                    "WHERE id = ? AND status = 'pending' AND due_time = ?",
                    (new_due, new_recurrence, status, fired_at, skipped,
                     1 if missed else 0, reminder_id, expected_due),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE reminders SET due_time = ?, recurrence = ?, status = ?, "
                    "skipped_count = skipped_count + ? "
                    "WHERE id = ? AND status = 'pending' AND due_time = ?",
                    (new_due, new_recurrence, status, skipped,
                     reminder_id, expected_due),
                )
            return cur.rowcount == 1

    def reschedule_reminder(self, reminder_id, due_time, *, skipped=0):
        """Set a new due time on a pending reminder (snooze / holiday roll).

        Args:
            reminder_id: Identifier of the reminder.
            due_time: When the reminder is due.
            skipped (int): Whether it was passed over instead of given. Defaults to ``0``.

        Returns:
            How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET due_time = ?, skipped_count = skipped_count + ? "
                "WHERE id = ? AND status = 'pending'",
                (due_time, skipped, reminder_id),
            )
            return cur.rowcount == 1

    def set_reminder_status(self, reminder_id, status):
        """Change a reminder's state.

        Args:
            reminder_id: Identifier of the reminder.
            status: The state to look for or to set.

        Returns:
            How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = ? WHERE id = ?", (status, reminder_id)
            )
            return cur.rowcount == 1

    def set_reminder_armed(self, reminder_id, armed=True):
        """Note whether a reminder is waiting for its time.

        Args:
            reminder_id: Identifier of the reminder.
            armed (bool): Whether it is ready to go off. Defaults to ``True``.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE reminders SET armed = ? WHERE id = ?",
                (1 if armed else 0, reminder_id),
            )

    def claim_location_reminder(self, reminder_id, fired_at):
        """Atomically fire an armed, pending location reminder.

        Args:
            reminder_id: Identifier of the reminder.
            fired_at: When the reminder was given.

        Returns:
            How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE reminders SET status = 'done', fired_at = ? "
                "WHERE id = ? AND status = 'pending' AND armed = 1",
                (fired_at, reminder_id),
            )
            return cur.rowcount == 1

    def most_recent_fired_reminder(self, since_iso=None):
        """The reminder that fired most recently (optionally not before
        *since_iso*) - what "snooze it" refers to.

        Args:
            since_iso: Only from this time on, as text. Optional.

        Returns:
            The reminder that fired most recently (optionally not before *since_iso*) - what "snooze
                it" refers to.
        """
        if since_iso:
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE fired_at IS NOT NULL "
                "AND julianday(fired_at) >= julianday(?) "
                "ORDER BY julianday(fired_at) DESC, id DESC LIMIT 1",
                (since_iso,),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM reminders WHERE fired_at IS NOT NULL "
                "ORDER BY julianday(fired_at) DESC, id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def find_reminders_by_text(self, needle, status="pending"):
        """Find reminders by their words.

        Args:
            needle: The words to look for.
            status (str): The state to look for or to set. Defaults to ``'pending'``.

        Returns:
            The value of ``[dict(r) for r in cur.fetchall()]``.
        """
        like = "%" + str(needle).strip().lower().replace("%", "").replace("_", "") + "%"
        if status is None:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE lower(text) LIKE ? "
                "ORDER BY julianday(fired_at) DESC, id DESC", (like,))
        else:
            cur = self._conn.execute(
                "SELECT * FROM reminders WHERE status = ? AND lower(text) LIKE ? "
                "ORDER BY due_time IS NULL, julianday(due_time), id",
                (status, like),
            )
        return [dict(r) for r in cur.fetchall()]

    def find_reminder_by_ics_uid(self, uid):
        """Find the reminder that came from a calendar entry.

        Args:
            uid: The mark that the calendar gave the entry.

        Returns:
            The reminder that came from a calendar entry.
        """
        row = self._conn.execute(
            "SELECT * FROM reminders WHERE ics_uid = ? ORDER BY id DESC LIMIT 1", (uid,)
        ).fetchone()
        return dict(row) if row else None

    def reminder_exists(self, text, due_time):
        """True if a *pending* reminder with this text and the same instant exists.

        Args:
            text: The text to work on.
            due_time: When the reminder is due.

        Returns:
            True if a *pending* reminder with this text and the same instant exists.
        """
        row = self._conn.execute(
            "SELECT 1 FROM reminders WHERE status = 'pending' AND lower(text) = lower(?) "
            "AND due_time IS NOT NULL AND julianday(due_time) = julianday(?) LIMIT 1",
            (text, due_time),
        ).fetchone()
        return row is not None

    def add_holiday(self, day_iso, label=None):
        """Returns True if newly added, False if it was already marked (the
        label is refreshed either way).

        Args:
            day_iso: The day as ``YYYY-MM-DD``.
            label: Label text. Optional.

        Returns:
            True if newly added, False if it was already marked (the label is refreshed either way).
        """
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM user_holidays WHERE day = ?", (day_iso,)
            ).fetchone()
            self._conn.execute(
                "INSERT INTO user_holidays (day, label) VALUES (?, ?) "
                "ON CONFLICT(day) DO UPDATE SET label = COALESCE(excluded.label, label)",
                (day_iso, label),
            )
            return existing is None

    def remove_holiday(self, day_iso):
        """Remove a holiday of yours.

        Args:
            day_iso: The day as ``YYYY-MM-DD``.

        Returns:
            How many entries were changed.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM user_holidays WHERE day = ?", (day_iso,)
            )
            return cur.rowcount == 1

    def list_holidays(self, from_day=None):
        """Your own holidays, perhaps only the coming ones.

        Args:
            from_day: Only from this day on. Optional.

        Returns:
            Your own holidays, perhaps only the coming ones.
        """
        if from_day:
            cur = self._conn.execute(
                "SELECT day, label FROM user_holidays WHERE day >= ? ORDER BY day",
                (from_day,),
            )
        else:
            cur = self._conn.execute("SELECT day, label FROM user_holidays ORDER BY day")
        return [{"day": r["day"], "label": r["label"]} for r in cur.fetchall()]

    def get_holiday(self, day_iso):
        """The user's label for *day_iso* ("" if marked without one), or
        None if it isn't marked.

        Args:
            day_iso: The day as ``YYYY-MM-DD``.

        Returns:
            The user's label for *day_iso* ("" if marked without one), or None if it isn't marked.
        """
        row = self._conn.execute(
            "SELECT label FROM user_holidays WHERE day = ?", (day_iso,)
        ).fetchone()
        if row is None:
            return None
        return row["label"] or ""

    def set_place(self, label, lat, lon):
        """Save a place with its coordinates.

        Args:
            label: Label text.
            lat: Latitude in degrees.
            lon: Longitude in degrees.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO places (label, lat, lon, updated_at) "
                "VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(label) DO UPDATE SET lat = excluded.lat, "
                "lon = excluded.lon, updated_at = CURRENT_TIMESTAMP",
                (str(label).strip().lower(), float(lat), float(lon)),
            )

    def get_place(self, label):
        """Read a place you saved.

        Args:
            label: Label text.

        Returns:
            A place you saved.
        """
        row = self._conn.execute(
            "SELECT label, lat, lon FROM places WHERE label = ?",
            (str(label).strip().lower(),),
        ).fetchone()
        return dict(row) if row else None

    def list_places(self):
        """The places you saved.

        Returns:
            The places you saved.
        """
        cur = self._conn.execute("SELECT label, lat, lon FROM places ORDER BY label")
        return [dict(r) for r in cur.fetchall()]


def migrate_from(old_db: str, store: ChronosStore) -> int:
    """Copy reminders, holidays and places from an older database, once.

    Rows are copied only when the store is empty (no reminders, holidays or
    places), so calling this on every start is safe.

    Args:
        old_db (str): Database that may hold the old tables (Mnemosyne's).
        store (ChronosStore): Chronos's store.

    Returns:
        int: Number of rows copied.
    """
    if not old_db or not Path(old_db).exists():
        return 0
    if store.db_path != ":memory:" and Path(old_db).resolve() == Path(store.db_path).resolve():
        return 0
    with store._lock:
        busy = sum(store._conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                   for t in ("reminders", "user_holidays", "places"))
    if busy:
        return 0
    copied = 0
    src = sqlite3.connect(f"file:{Path(old_db).as_posix()}?mode=ro", uri=True)
    try:
        have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        with store._lock, store._conn:
            for table in ("reminders", "user_holidays", "places"):
                if table not in have:
                    continue
                dst_cols = {r[1] for r in store._conn.execute(f'PRAGMA table_info("{table}")')}
                cols = [r[1] for r in src.execute(f'PRAGMA table_info("{table}")') if r[1] in dst_cols]
                if not cols:
                    continue
                q = ", ".join(f'"{c}"' for c in cols)
                rows = src.execute(f'SELECT {q} FROM "{table}"').fetchall()
                store._conn.executemany(
                    f'INSERT OR IGNORE INTO "{table}" ({q}) VALUES ({", ".join("?" * len(cols))})', rows)
                copied += len(rows)
    finally:
        src.close()
    if copied:
        logger.info("Moved %d reminder, holiday and place rows from %s into Chronos's own database.", copied, old_db)
    return copied
