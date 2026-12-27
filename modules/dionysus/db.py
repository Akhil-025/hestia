"""What you watched, heard and liked, your lists, routines and friends (SQLite)."""

# modules/dionysus/db.py

import sqlite3
import threading
from pathlib import Path
from typing import Optional
from core.safe_sqlite import SafeConnection


class DionysusDB:
    """Dionysus DB."""
    def __init__(self, db_path: str):
        """Initialise the ``DionysusDB``.

        Args:
            db_path (str): Path of the SQLite database file.
        """
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self):
        """Create the tables that don't exist yet, and add newer columns."""
        with self._conn:
            self._conn.executescript("""
CREATE TABLE IF NOT EXISTS recommendations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    type         TEXT    NOT NULL,
    title        TEXT    NOT NULL,
    detail       TEXT,
    rating       REAL,
    dismissed    BOOLEAN DEFAULT 0,
    seen         BOOLEAN DEFAULT 0,
    logged_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    dismissed_at TIMESTAMP,
    feedback     INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS my_list (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    kind        TEXT NOT NULL,                  -- watch | read | play | listen
    title       TEXT NOT NULL,
    note        TEXT NOT NULL DEFAULT '',
    added_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP,
    rating      REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS my_list_open ON my_list (kind, title COLLATE NOCASE) WHERE finished_at IS NULL;

CREATE TABLE IF NOT EXISTS recharge_routines (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT NOT NULL,
    schedule    TEXT NOT NULL,
    reminder_id TEXT,
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS outing_people (
    grp          TEXT NOT NULL COLLATE NOCASE,
    person       TEXT NOT NULL COLLATE NOCASE,
    availability TEXT NOT NULL DEFAULT '',
    likes        TEXT NOT NULL DEFAULT '',
    dislikes     TEXT NOT NULL DEFAULT '',
    budget       REAL,
    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (grp, person)
);

CREATE INDEX IF NOT EXISTS idx_recs_type      ON recommendations(type);
CREATE INDEX IF NOT EXISTS idx_recs_dismissed ON recommendations(dismissed);
CREATE INDEX IF NOT EXISTS idx_recs_seen      ON recommendations(seen);
""")
            # Migration path for pre-existing databases created before the
            # `seen` column existed.
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(recommendations)")}
            if "seen" not in cols:
                self._conn.execute(
                    "ALTER TABLE recommendations ADD COLUMN seen BOOLEAN DEFAULT 0"
                )
            # Dismissals can expire, so we need to know when they
            # happened. Dismissals made before this column existed are dated
            # "now" so an upgrade doesn't make them all expire at once.
            if "dismissed_at" not in cols:
                self._conn.execute(
                    "ALTER TABLE recommendations ADD COLUMN dismissed_at TIMESTAMP"
                )
                self._conn.execute(
                    "UPDATE recommendations SET dismissed_at = CURRENT_TIMESTAMP "
                    "WHERE dismissed = 1"
                )
            # +1 "more like this", -1 "less like this", 0 none.
            if "feedback" not in cols:
                self._conn.execute(
                    "ALTER TABLE recommendations ADD COLUMN feedback INTEGER DEFAULT 0"
                )

    def log(self, type_: str, title: str, detail: str = "", rating: float = None) -> int:
        """Save a recommendation.

        Args:
            type_ (str): Which kind it is.
            title (str): Title text.
            detail (str): More about it. Defaults to ``''``.
            rating (float): Your rating. Optional.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO recommendations (type, title, detail, rating) VALUES (?, ?, ?, ?)",
                (type_, title, detail, rating)
            )
            return cur.lastrowid

    def dismiss(self, title: str) -> None:
        """Note that you don't want a recommendation.

        Args:
            title (str): Title text.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE recommendations SET dismissed=1, dismissed_at=CURRENT_TIMESTAMP "
                "WHERE title=?",
                (title,),
            )

    def dismissed_titles(self, type_: str, expire_days: Optional[float] = None) -> list[str]:
        """Titles the user dismissed. With ``expire_days`` set, dismissals older
        than that many days no longer count, so a title can come
        back after a long enough gap. ``None`` or 0 means never expire.

        Args:
            type_ (str): Which kind it is.
            expire_days (Optional[float]): With ``expire_days`` set, dismissals older than that many days no
                longer count, so a title can come back after a long enough gap. Optional.

        Returns:
            list[str]: Titles the user dismissed.
        """
        sql = "SELECT title FROM recommendations WHERE type=? AND dismissed=1"
        params: list = [type_]
        if expire_days:
            sql += (
                " AND (dismissed_at IS NULL OR "
                "julianday('now') - julianday(dismissed_at) < ?)"
            )
            params.append(float(expire_days))
        with self._lock:
            cur = self._conn.execute(sql, params)
            return [r["title"] for r in cur.fetchall()]

    def mark_seen(self, title: str, type_: str = "movie") -> bool:
        """Mark the most recent matching recommendation as watched/seen.

        Returns True if a row was updated, False if no matching (type,
        title) recommendation exists. Matching is case-insensitive since
        the title usually round-trips through an LLM.

        Args:
            title (str): Title text.
            type_ (str): Which kind it is. Defaults to ``'movie'``.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                UPDATE recommendations SET seen=1
                WHERE id = (
                    SELECT id FROM recommendations
                    WHERE type = ? AND title = ? COLLATE NOCASE
                    ORDER BY logged_at DESC LIMIT 1
                )
                """,
                (type_, title),
            )
            return cur.rowcount > 0

    def seen_titles(self, type_: str) -> list[str]:
        """The titles that were suggested before.

        Args:
            type_ (str): Which kind it is.

        Returns:
            list[str]: The titles that were suggested before.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT title FROM recommendations WHERE type=? AND seen=1",
                (type_,)
            )
            return [r["title"] for r in cur.fetchall()]

    # -- more / less like this ----------------------------------------

    # ── my lists: watch / read / play / listen ───────────────────────────────

    def list_add(self, kind: str, title: str, note: str = "") -> Optional[int]:
        """Add *title* to the *kind* list. None if it is already there (and not finished).

        Args:
            kind (str): Which kind it is.
            title (str): The title.
            note (str): Note text. Defaults to ``''``.

        Returns:
            Optional[int]: The number of the new entry.
        """
        with self._lock, self._conn:
            try:
                cur = self._conn.execute("INSERT INTO my_list (kind, title, note) VALUES (?, ?, ?)", (kind, title, note))
                return cur.lastrowid
            except sqlite3.IntegrityError:
                return None

    def list_open(self, kind: Optional[str] = None) -> list[dict]:
        """What is still open on your list.

        Args:
            kind (Optional[str]): Kind of item. Optional.

        Returns:
            list[dict]: What is still open on your list.
        """
        sql = "SELECT * FROM my_list WHERE finished_at IS NULL"
        params: list = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY added_at, id", params)]

    def list_finished(self, kind: Optional[str] = None, since: Optional[str] = None) -> list[dict]:
        """What you finished, perhaps since a day.

        Args:
            kind (Optional[str]): Kind of item. Optional.
            since (Optional[str]): Only from this time on. Optional.

        Returns:
            list[dict]: What you finished, perhaps since a day.
        """
        sql = "SELECT * FROM my_list WHERE finished_at IS NOT NULL"
        params: list = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        if since:
            sql += " AND finished_at >= ?"
            params.append(since)
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY finished_at DESC, id DESC", params)]

    def list_find(self, title: str, kind: Optional[str] = None) -> Optional[dict]:
        """The open item best matching *title*: exact (case-insensitive), else the only one containing it.

        Args:
            title (str): The title.
            kind (Optional[str]): Kind of item. Optional.

        Returns:
            Optional[dict]: The open item best matching *title*: exact (case-insensitive), else the
                only one containing it.
        """
        items = self.list_open(kind)
        t = title.strip().lower()
        exact = [i for i in items if i["title"].lower() == t]
        if exact:
            return exact[0]
        partial = [i for i in items if t and t in i["title"].lower()]
        return partial[0] if len(partial) == 1 else None

    def list_finish(self, item_id: int, rating: Optional[float] = None) -> None:
        """Mark something as finished, with a rating if you gave one.

        Args:
            item_id (int): Identifier of the item.
            rating (Optional[float]): Your rating. Optional.
        """
        with self._lock, self._conn:
            self._conn.execute("UPDATE my_list SET finished_at=CURRENT_TIMESTAMP, rating=? WHERE id=?",
                               (rating, item_id))

    def set_feedback(self, title: str, value: int, type_: Optional[str] = None) -> Optional[dict]:
        """Record +1 (more like this) or -1 (less like this) on the most recent
        matching recommendation. Matching is case-insensitive. ``type_=None``
        matches any type. Returns ``{"title", "type"}`` of the row updated, or
        None if nothing matched.

        Args:
            title (str): Title text.
            value (int): The value to work on.
            type_ (Optional[str]): Which kind it is. Optional.

        Returns:
            Optional[dict]: A dictionary with ``title`` and ``type``. None if ``row is None``.
        """
        value = 1 if value > 0 else -1
        sql = "SELECT id, type, title FROM recommendations WHERE title = ? COLLATE NOCASE"
        params: list = [title]
        if type_:
            sql += " AND type = ?"
            params.append(type_)
        sql += " ORDER BY logged_at DESC, id DESC LIMIT 1"
        with self._lock, self._conn:
            row = self._conn.execute(sql, params).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE recommendations SET feedback=? WHERE id=?", (value, row["id"])
            )
            return {"title": row["title"], "type": row["type"]}

    def latest(self, type_: Optional[str] = None) -> Optional[dict]:
        """Most recently logged recommendation (optionally of one type).

        Args:
            type_ (Optional[str]): Which kind it is. Optional.

        Returns:
            Optional[dict]: Most recently logged recommendation (optionally of one type).
        """
        sql = "SELECT * FROM recommendations"
        params: list = []
        if type_:
            sql += " WHERE type = ?"
            params.append(type_)
        sql += " ORDER BY logged_at DESC, id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def feedback_titles(self, type_: str, value: int, limit: int = 8) -> list[str]:
        """Distinct titles with the given feedback (+1 / -1), newest first.

        Args:
            type_ (str): Which kind it is.
            value (int): The value to work on.
            limit (int): Maximum number of items to return. Defaults to ``8``.

        Returns:
            list[str]: Distinct titles with the given feedback (+1 / -1), newest first.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT title FROM recommendations WHERE type=? AND feedback=? "
                "ORDER BY logged_at DESC, id DESC",
                (type_, 1 if value > 0 else -1),
            )
            out: list[str] = []
            for r in cur.fetchall():
                if r["title"] not in out:
                    out.append(r["title"])
                if len(out) >= limit:
                    break
            return out

    def recent_titles(self, type_: str, limit: int = 10) -> list[str]:
        """Distinct recently logged titles, including dismissed ones, so
        "surprise me" can tell what the user's current taste looks like.

        Args:
            type_ (str): Which kind it is.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            list[str]: Distinct recently logged titles, including dismissed ones, so "surprise me"
                can tell what the user's current taste looks like.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT title FROM recommendations WHERE type=? "
                "ORDER BY logged_at DESC, id DESC LIMIT ?",
                (type_, limit * 3),
            )
            out: list[str] = []
            for r in cur.fetchall():
                if r["title"] not in out:
                    out.append(r["title"])
                if len(out) >= limit:
                    break
            return out

    # -- recharge routines --------------------------------------------

    def add_routine(self, label: str, schedule: str, reminder_id: Optional[str] = None) -> int:
        """Save a regular break.

        Args:
            label (str): Label text.
            schedule (str): When it is done.
            reminder_id (Optional[str]): Identifier of the reminder. Optional.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO recharge_routines (label, schedule, reminder_id) VALUES (?, ?, ?)",
                (label, schedule, None if reminder_id is None else str(reminder_id)),
            )
            return cur.lastrowid

    def list_routines(self) -> list[dict]:
        """Your regular breaks.

        Returns:
            list[dict]: Your regular breaks.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM recharge_routines ORDER BY id DESC"
            )
            return [dict(r) for r in cur.fetchall()]

    def get_history(self, type_: str, limit: int = 20) -> list[dict]:
        """The latest suggestions.

        Args:
            type_ (str): Which kind it is.
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: The latest suggestions.
        """
        with self._lock:
            cur = self._conn.execute(
                """
                SELECT * FROM recommendations
                WHERE type=? AND dismissed=0
                ORDER BY logged_at DESC LIMIT ?
                """,
                (type_, limit)
            )
            return [dict(r) for r in cur.fetchall()]

    # ---- group outings ----

    def upsert_person(self, grp: str, person: str, fields: dict) -> None:
        """Create or update one person; only the keys present in ``fields`` change.

        Args:
            grp (str): The group the person belongs to.
            person (str): The person's name.
            fields (dict): What to save about the person.
        """
        allowed = ("availability", "likes", "dislikes", "budget")
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO outing_people (grp, person) VALUES (?, ?)", (grp, person))
            for key in allowed:
                if key in fields:
                    self._conn.execute(
                        f"UPDATE outing_people SET {key} = ?, updated_at = CURRENT_TIMESTAMP "
                        "WHERE grp = ? AND person = ?", (fields[key], grp, person))

    def get_group(self, grp: str) -> list[dict]:
        """The people of a group with what they like.

        Args:
            grp (str): The group the person belongs to.

        Returns:
            list[dict]: The people of a group with what they like.
        """
        cur = self._conn.execute(
            "SELECT person, availability, likes, dislikes, budget FROM outing_people "
            "WHERE grp = ? ORDER BY person", (grp,))
        return [dict(r) for r in cur.fetchall()]

    def count_group_people(self, grp: str) -> int:
        """Count the people of a group.

        Args:
            grp (str): The group the person belongs to.

        Returns:
            int: The computed group people.
        """
        return self._conn.execute("SELECT COUNT(*) FROM outing_people WHERE grp = ?", (grp,)).fetchone()[0]

    def delete_person(self, grp: str, person: str) -> bool:
        """Remove a person from a group.

        Args:
            grp (str): The group the person belongs to.
            person (str): The person's name.

        Returns:
            bool: True if there was something to change, otherwise False.
        """
        with self._lock, self._conn:
            return self._conn.execute(
                "DELETE FROM outing_people WHERE grp = ? AND person = ?", (grp, person)).rowcount > 0

    def delete_group(self, grp: str) -> int:
        """Remove a whole group.

        Args:
            grp (str): The group the person belongs to.

        Returns:
            int: How many entries were changed.
        """
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM outing_people WHERE grp = ?", (grp,)).rowcount
