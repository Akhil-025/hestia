"""The health records: sleep, moods, workouts, weight, water, meals, pain and goals (SQLite)."""

# modules/apollo/db.py

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from core import crypto_store as _cs  # free-text notes encrypted at rest when enabled
from core.safe_sqlite import SafeConnection


# ── schema migrations ─────────────────────────────────────
# The base tables above use CREATE IF NOT EXISTS, which can't add columns to
# an existing apollo.db. Migrations are keyed off PRAGMA user_version: each
# runs once, in order, inside a transaction, and is written to be idempotent
# (columns are only added when missing) so a half-applied or re-run migration
# is harmless. Never edit a shipped migration; append a new one.

def _add_column_if_missing(conn, table: str, column: str, decl: str) -> None:
    """Add a column to an older database.

    Args:
        conn: Open database connection.
        table (str): The name of the table.
        column (str): The name of the column.
        decl (str): The type of the new column.
    """
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def _migrate_1(conn) -> None:
    """Sleep times/rating, goal pace, profile, meals,
    pain, imported steps, reminder state.

    Args:
        conn: Open database connection.
    """
    _add_column_if_missing(conn, "sleep_logs", "bed_time", "TEXT")
    _add_column_if_missing(conn, "sleep_logs", "wake_time", "TEXT")
    _add_column_if_missing(conn, "sleep_logs", "rating", "INTEGER")
    _add_column_if_missing(conn, "health_goals", "start_value", "REAL")
    _add_column_if_missing(conn, "health_goals", "deadline", "TEXT")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS profile (
            key        TEXT PRIMARY KEY,
            value      TEXT NOT NULL,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS meal_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            name      TEXT NOT NULL,
            kcal      REAL,
            protein_g REAL,
            grams     REAL,
            estimated INTEGER DEFAULT 0,
            source    TEXT,
            notes     TEXT,
            logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS pain_logs (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            area      TEXT NOT NULL,
            severity  INTEGER NOT NULL,
            notes     TEXT,
            logged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS step_logs (
            day         TEXT PRIMARY KEY,
            steps       INTEGER NOT NULL,
            source      TEXT,
            imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute(
        """CREATE TABLE IF NOT EXISTS reminder_state (
            key        TEXT PRIMARY KEY,
            value      TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_meal_logged_at ON meal_logs(logged_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_pain_logged_at ON pain_logs(logged_at)")


MIGRATIONS = [_migrate_1]


class ApolloDB:
    """Apollo DB."""
    def __init__(self, db_path: str):
        """Initialise the ``ApolloDB``.

        Args:
            db_path (str): Path of the SQLite database file.
        """
        self._lock = threading.Lock()
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, factory=SafeConnection)
        # Decrypts `notes` on read (plain rows pass through unchanged).
        self._conn.row_factory = _cs.DecryptingRow
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()
        self._migrate()

    def _migrate(self) -> None:
        """Bring an older database up to the present form."""
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        for target, step in enumerate(MIGRATIONS, start=1):
            if target <= version:
                continue
            with self._conn:
                step(self._conn)
                self._conn.execute(f"PRAGMA user_version = {target}")

    @property
    def schema_version(self) -> int:
        """The version of the database's structure.

        Returns:
            int: The version of the database's structure.
        """
        return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def _init_schema(self):
        """Create the tables that don't exist yet."""
        with self._conn:
            self._conn.executescript("""
CREATE TABLE IF NOT EXISTS workouts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    type        TEXT,
    duration    INTEGER,
    notes       TEXT,
    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sleep_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    hours       REAL    NOT NULL,
    quality     TEXT,
    notes       TEXT,
    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS device_health (
    device      TEXT    NOT NULL,
    what        TEXT    NOT NULL,
    day         TEXT    NOT NULL,
    entry       INTEGER NOT NULL,
    PRIMARY KEY (device, what, day)
);

CREATE TABLE IF NOT EXISTS mood_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mood        TEXT    NOT NULL,
    notes       TEXT,
    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS weight_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    weight_kg   REAL    NOT NULL,
    notes       TEXT,
    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS water_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    amount_ml   INTEGER NOT NULL,
    logged_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS health_goals (
    goal_type    TEXT PRIMARY KEY,
    target_value REAL NOT NULL,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_workouts_logged_at  ON workouts(logged_at);
CREATE INDEX IF NOT EXISTS idx_sleep_logged_at     ON sleep_logs(logged_at);
CREATE INDEX IF NOT EXISTS idx_mood_logged_at      ON mood_logs(logged_at);
CREATE INDEX IF NOT EXISTS idx_weight_logged_at    ON weight_logs(logged_at);
CREATE INDEX IF NOT EXISTS idx_water_logged_at     ON water_logs(logged_at);
""")

    # ── workouts ─────────────────────────────────────────

    def log_workout(self, type_: str, duration: int, notes: str,
                    logged_at: Optional[str] = None) -> int:
        """Save a workout.

        Args:
            type_ (str): Which kind it is.
            duration (int): How many minutes it took.
            notes (str): Notes text.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO workouts (type, duration, notes, logged_at) "
                "VALUES (?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (type_, duration, _cs.encrypt_text(notes), logged_at)
            )
            return cur.lastrowid

    def get_workouts(self, days: int = 7) -> list[dict]:
        """The workouts of the last days, the newest first.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            list[dict]: The workouts of the last days, the newest first.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM workouts
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    def workout_count(self, days: int = 7) -> int:
        """Count the workouts of the last days.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            int: How many workouts of the last days.
        """
        cur = self._conn.execute(
            """
            SELECT COUNT(*) FROM workouts
            WHERE logged_at >= datetime('now', ? || ' days')
            """,
            (f"-{days}",)
        )
        return cur.fetchone()[0]

    # ── sleep ─────────────────────────────────────────────

    def log_sleep(self, hours: float, quality: str, notes: str,
                  bed_time: Optional[str] = None,
                  wake_time: Optional[str] = None,
                  rating: Optional[int] = None,
                  logged_at: Optional[str] = None) -> int:
        """Save a night, with bed and wake times where known.

        Args:
            hours (float): Duration in hours.
            quality (str): How well you slept.
            notes (str): Notes text.
            bed_time (Optional[str]): When you went to bed. Optional.
            wake_time (Optional[str]): When you got up. Optional.
            rating (Optional[int]): How well you slept, from 1 to 10. Optional.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO sleep_logs "
                "(hours, quality, notes, bed_time, wake_time, rating, logged_at) "
                "VALUES (?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (hours, quality, _cs.encrypt_text(notes), bed_time, wake_time, rating, logged_at)
            )
            return cur.lastrowid

    def delete_sleep(self, entry: int) -> None:
        """Remove one night.

        Args:
            entry (int): The number of the entry.
        """
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM sleep_logs WHERE id = ?", (entry,))

    def get_sleep(self, days: int = 7) -> list[dict]:
        """The nights of the last days, the newest first.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            list[dict]: The nights of the last days, the newest first.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM sleep_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    def avg_sleep(self, days: int = 7) -> Optional[float]:
        """The average hours of sleep in the last days.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            Optional[float]: The average hours of sleep in the last days.
        """
        cur = self._conn.execute(
            """
            SELECT AVG(hours) FROM sleep_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            """,
            (f"-{days}",)
        )
        val = cur.fetchone()[0]
        return round(val, 1) if val else None

    # ── mood ──────────────────────────────────────────────

    def log_mood(self, mood: str, notes: str,
                 logged_at: Optional[str] = None) -> int:
        """Save a mood.

        Args:
            mood (str): How you felt.
            notes (str): Notes text.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO mood_logs (mood, notes, logged_at) "
                "VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (mood, _cs.encrypt_text(notes), logged_at)
            )
            return cur.lastrowid

    def get_mood(self, days: int = 7) -> list[dict]:
        """The moods of the last days, the newest first.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            list[dict]: The moods of the last days, the newest first.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM mood_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    def recent_moods(self, limit: int = 5) -> list[str]:
        """The latest moods, for noticing a run of bad ones.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``5``.

        Returns:
            list[str]: The latest moods, for noticing a run of bad ones.
        """
        cur = self._conn.execute(
            "SELECT mood FROM mood_logs ORDER BY logged_at DESC LIMIT ?",
            (limit,)
        )
        return [r["mood"] for r in cur.fetchall()]

    # ── weight ────────────────────────────────────────────

    def log_weight(self, weight_kg: float, notes: str,
                   logged_at: Optional[str] = None) -> int:
        """Weight is always persisted in kg; unit conversion happens in the engine.

        Args:
            weight_kg (float): The weight in kilograms.
            notes (str): Notes text.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO weight_logs (weight_kg, notes, logged_at) "
                "VALUES (?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (weight_kg, _cs.encrypt_text(notes), logged_at)
            )
            return cur.lastrowid

    def get_weight(self, days: int = 30) -> list[dict]:
        """The weights of the last days.

        Args:
            days (int): Number of days. Defaults to ``30``.

        Returns:
            list[dict]: The weights of the last days.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM weight_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    def latest_weight(self) -> Optional[dict]:
        """The latest weight.

        Returns:
            Optional[dict]: The latest weight.
        """
        cur = self._conn.execute(
            "SELECT * FROM weight_logs ORDER BY logged_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def previous_weight(self) -> Optional[dict]:
        """The second-most-recent entry, used to compute a log-to-log delta.

        Returns:
            Optional[dict]: The second-most-recent entry, used to compute a log-to-log delta.
        """
        cur = self._conn.execute(
            "SELECT * FROM weight_logs ORDER BY logged_at DESC LIMIT 1 OFFSET 1"
        )
        row = cur.fetchone()
        return dict(row) if row else None

    # ── water ─────────────────────────────────────────────

    def log_water(self, amount_ml: int, logged_at: Optional[str] = None) -> int:
        """Save a drink of water.

        Args:
            amount_ml (int): The amount in millilitres.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO water_logs (amount_ml, logged_at) "
                "VALUES (?, COALESCE(?, CURRENT_TIMESTAMP))",
                (amount_ml, logged_at)
            )
            return cur.lastrowid

    def water_today(self, since_utc: Optional[str] = None) -> int:
        """The water drunk since midnight, in ml.

        Args:
            since_utc (Optional[str]): Start of your day in UTC ("YYYY-MM-DD HH:MM:SS"). The UTC day when omitted.

        Returns:
            int: The water drunk since midnight, in ml.
        """
        cur = self._conn.execute(
            """
            SELECT COALESCE(SUM(amount_ml), 0) FROM water_logs
            WHERE datetime(logged_at) >= COALESCE(?, datetime('now', 'start of day'))
            """,
            (since_utc,),
        )
        return int(cur.fetchone()[0])

    def get_water(self, days: int = 7) -> list[dict]:
        """The drinks of the last days.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            list[dict]: The drinks of the last days.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM water_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    # ── health goals ──────────────────────────────────────

    def set_goal(self, goal_type: str, target_value: float,
                 start_value: Optional[float] = None,
                 deadline: Optional[str] = None) -> None:
        """Upsert a goal. ``start_value``/``deadline`` are kept from the
        previous row when not supplied, so re-setting a target doesn't wipe
        the pace baseline.

        Args:
            goal_type (str): The kind of goal, such as steps.
            target_value (float): What you want to reach.
            start_value (Optional[float]): ``start_value``/``deadline`` are kept from the previous row when
                not supplied, so re-setting a target doesn't wipe the pace baseline. Optional.
            deadline (Optional[str]): ``start_value``/``deadline`` are kept from the previous row when not
                supplied, so re-setting a target doesn't wipe the pace baseline. Optional.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO health_goals (goal_type, target_value, start_value, deadline)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(goal_type) DO UPDATE SET
                    target_value = excluded.target_value,
                    start_value  = COALESCE(excluded.start_value, health_goals.start_value),
                    deadline     = COALESCE(excluded.deadline, health_goals.deadline),
                    updated_at   = CURRENT_TIMESTAMP
                """,
                (goal_type, target_value, start_value, deadline)
            )

    def get_goal(self, goal_type: str) -> Optional[dict]:
        """Your goal of one kind, such as steps or sleep.

        Args:
            goal_type (str): The kind of goal, such as steps.

        Returns:
            Optional[dict]: Your goal of one kind, such as steps or sleep.
        """
        cur = self._conn.execute(
            "SELECT * FROM health_goals WHERE goal_type = ?", (goal_type,)
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def get_all_goals(self) -> list[dict]:
        """All your health goals.

        Returns:
            list[dict]: All your health goals.
        """
        cur = self._conn.execute("SELECT * FROM health_goals ORDER BY goal_type")
        return [dict(r) for r in cur.fetchall()]

    # ── streaks ───────────────────────────────────────────

    def workout_dates(self, days: int = 60) -> list[str]:
        """Distinct calendar dates (YYYY-MM-DD, newest first) with >=1 workout.

        Args:
            days (int): Number of days. Defaults to ``60``.

        Returns:
            list[str]: Distinct calendar dates (YYYY-MM-DD, newest first) with >=1 workout.
        """
        cur = self._conn.execute(
            """
            SELECT DISTINCT date(logged_at) AS d FROM workouts
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY d DESC
            """,
            (f"-{days}",)
        )
        return [r["d"] for r in cur.fetchall()]

    # ── profile (units and settings) ──────────────────────

    def get_profile(self) -> dict:
        """What you told Apollo about yourself, such as height and units.

        Returns:
            dict: What you told Apollo about yourself, such as height and units.
        """
        cur = self._conn.execute("SELECT key, value FROM profile")
        return {r["key"]: r["value"] for r in cur.fetchall()}

    def set_profile(self, key: str, value: str) -> None:
        """Remember something about you, such as height or units.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO profile (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value, updated_at = CURRENT_TIMESTAMP
                """,
                (key, str(value))
            )

    # ── meals ─────────────────────────────────────────────

    def log_meal(self, name: str, kcal: Optional[float],
                 protein_g: Optional[float] = None,
                 grams: Optional[float] = None, estimated: bool = False,
                 source: Optional[str] = None, notes: Optional[str] = None,
                 logged_at: Optional[str] = None) -> int:
        """Save a meal with its calories and whether they are an estimate.

        Args:
            name (str): Name to use.
            kcal (Optional[float]): The energy in kilocalories.
            protein_g (Optional[float]): The protein in grams. Optional.
            grams (Optional[float]): How much it was, in grams. Optional.
            estimated (bool): Whether the energy is only an estimate. Defaults to ``False``.
            source (Optional[str]): Where the data came from. Optional.
            notes (Optional[str]): Notes text. Optional.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO meal_logs "
                "(name, kcal, protein_g, grams, estimated, source, notes, logged_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (name, kcal, protein_g, grams, 1 if estimated else 0,
                 source, _cs.encrypt_text(notes), logged_at)
            )
            return cur.lastrowid

    def get_meals(self, days: int = 7) -> list[dict]:
        """The meals of the last days.

        Args:
            days (int): Number of days. Defaults to ``7``.

        Returns:
            list[dict]: The meals of the last days.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM meal_logs
            WHERE logged_at >= datetime('now', ? || ' days')
            ORDER BY logged_at DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    # ── pain / injury ─────────────────────────────────────

    def log_pain(self, area: str, severity: int, notes: Optional[str] = None,
                 logged_at: Optional[str] = None) -> int:
        """Save a pain with its place and strength.

        Args:
            area (str): The part of the body.
            severity (int): How strong the pain was, from 1 to 10.
            notes (Optional[str]): Notes text. Optional.
            logged_at (Optional[str]): When it happened; now when left out.

        Returns:
            int: The number of the new entry.
        """
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO pain_logs (area, severity, notes, logged_at) "
                "VALUES (?, ?, ?, COALESCE(?, CURRENT_TIMESTAMP))",
                (area, severity, _cs.encrypt_text(notes), logged_at)
            )
            return cur.lastrowid

    def get_pain(self, days: int = 30, area: Optional[str] = None) -> list[dict]:
        """The pains of the last days, perhaps only in one place.

        Args:
            days (int): Number of days. Defaults to ``30``.
            area (Optional[str]): Only pain in this part of the body. Optional.

        Returns:
            list[dict]: The pains of the last days, perhaps only in one place.
        """
        sql = ("SELECT * FROM pain_logs "
               "WHERE logged_at >= datetime('now', ? || ' days')")
        params: list = [f"-{days}"]
        if area:
            sql += " AND lower(area) = lower(?)"
            params.append(area)
        cur = self._conn.execute(sql + " ORDER BY logged_at DESC", params)
        return [dict(r) for r in cur.fetchall()]

    # ── imported steps ────────────────────────────────────

    #: What a device may hand in once a day: the table, its column, and the words for the entry.
    _FROM_DEVICE = {"sleep_hours": ("sleep_logs", "hours"), "weight_kg": ("weight_logs", "weight_kg"),
                    "workout_minutes": ("workouts", "duration"), "water_ml": ("water_logs", "amount_ml")}

    def from_device(self, device: str, name: str, what: str, value: float, day: str) -> str:
        """Keep a day's figure from a phone or watch. Sending the same day again corrects it instead of adding to it.

        Args:
            device (str): The device's id.
            name (str): Its name, for the note.
            what (str): ``sleep_hours``, ``weight_kg``, ``workout_minutes`` or ``water_ml``.
            value (float): The figure.
            day (str): The day, as YYYY-MM-DD.

        Returns:
            str: ``inserted``, ``updated``, ``unchanged`` or ``ignored``.
        """
        if what not in self._FROM_DEVICE or value <= 0:
            return "ignored"
        table, column = self._FROM_DEVICE[what]
        value = value if what in ("sleep_hours", "weight_kg") else int(round(value))
        row = self._conn.execute("SELECT entry FROM device_health WHERE device=? AND what=? AND day=?", (device, what, day)).fetchone()
        if row is not None:
            old = self._conn.execute(f"SELECT {column} FROM {table} WHERE id=?", (row[0],)).fetchone()
            if old is None:                                 # you deleted the entry; don't bring it back
                return "ignored"
            if old[0] == value:
                return "unchanged"
            with self._lock, self._conn:
                self._conn.execute(f"UPDATE {table} SET {column}=? WHERE id=?", (value, row[0]))
            return "updated"
        now = datetime.now(timezone.utc)
        at = None if day >= now.date().isoformat() else f"{day} 06:00:00"
        note = f"from {name}"
        entry = {"sleep_hours": lambda: self.log_sleep(float(value), "", note, logged_at=at), "weight_kg": lambda: self.log_weight(float(value), note, logged_at=at),
                 "workout_minutes": lambda: self.log_workout("workout", int(value), note, logged_at=at), "water_ml": lambda: self.log_water(int(value), logged_at=at)}[what]()
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO device_health (device, what, day, entry) VALUES (?, ?, ?, ?)", (device, what, day, entry))
        return "inserted"

    def upsert_steps(self, day: str, steps: int,
                     source: Optional[str] = None) -> str:
        """Insert or replace one day's steps. Returns inserted/updated/unchanged
        so re-importing the same file is idempotent and reports honestly.

        Args:
            day (str): The day to use.
            steps (int): How many steps you walked.
            source (Optional[str]): Where the data came from. Optional.

        Returns:
            str: The text.
        """
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT steps FROM step_logs WHERE day = ?", (day,)
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO step_logs (day, steps, source) VALUES (?, ?, ?)",
                    (day, steps, source)
                )
                return "inserted"
            if int(row["steps"]) == int(steps):
                return "unchanged"
            self._conn.execute(
                "UPDATE step_logs SET steps = ?, source = ?, "
                "imported_at = CURRENT_TIMESTAMP WHERE day = ?",
                (steps, source, day)
            )
            return "updated"

    def get_steps(self, days: int = 30) -> list[dict]:
        """The steps of each of the last days.

        Args:
            days (int): Number of days. Defaults to ``30``.

        Returns:
            list[dict]: The steps of each of the last days.
        """
        cur = self._conn.execute(
            """
            SELECT * FROM step_logs
            WHERE day >= date('now', ? || ' days')
            ORDER BY day DESC
            """,
            (f"-{days}",)
        )
        return [dict(r) for r in cur.fetchall()]

    # ── reminder state (heartbeat markers) ────────────────

    def get_state(self, key: str) -> Optional[str]:
        """Read a note that Apollo left for himself, such as when he last reminded you.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[str]: A note that Apollo left for himself.
        """
        row = self._conn.execute(
            "SELECT value FROM reminder_state WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    def set_state(self, key: str, value: str) -> None:
        """Leave a note, such as when Apollo last reminded you.

        Args:
            key (str): Lookup key.
            value (str): The value to work on.
        """
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO reminder_state (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value, updated_at = CURRENT_TIMESTAMP
                """,
                (key, value)
            )
