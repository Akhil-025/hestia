"""
modules/charon/store.py

Your trips: plans, bookings, documents, companions, loyalty accounts and what each trip cost. Lives at
``data/charon/charon.db``. Passport, membership and booking numbers are encrypted when ``security.encrypt_at_rest`` is on.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.crypto_store import decrypt_text, encrypt_text
from core.safe_sqlite import SafeConnection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trips (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, purpose TEXT NOT NULL DEFAULT 'leisure', starts TEXT NOT NULL DEFAULT '', ends TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'planned', origin TEXT NOT NULL DEFAULT '', people INTEGER NOT NULL DEFAULT 1, budget TEXT NOT NULL DEFAULT '{}', currency TEXT NOT NULL DEFAULT 'INR',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS trip_stops (
    id INTEGER PRIMARY KEY, trip INTEGER NOT NULL, seq INTEGER NOT NULL, place TEXT NOT NULL, country TEXT NOT NULL DEFAULT '', arrive TEXT NOT NULL DEFAULT '', leave TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS trip_bookings (
    id INTEGER PRIMARY KEY, trip INTEGER, kind TEXT NOT NULL, provider TEXT NOT NULL DEFAULT '', number TEXT NOT NULL DEFAULT '', ref TEXT NOT NULL DEFAULT '',
    origin TEXT NOT NULL DEFAULT '', dest TEXT NOT NULL DEFAULT '', starts TEXT NOT NULL DEFAULT '', ends TEXT NOT NULL DEFAULT '', price REAL, currency TEXT NOT NULL DEFAULT '',
    seat TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'booked', refund TEXT NOT NULL DEFAULT '', refund_amount REAL, delay_minutes INTEGER NOT NULL DEFAULT 0,
    who TEXT NOT NULL DEFAULT '', log TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS trip_options (
    id INTEGER PRIMARY KEY, trip INTEGER NOT NULL, kind TEXT NOT NULL, name TEXT NOT NULL, price REAL, currency TEXT NOT NULL DEFAULT '', per TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS trip_activities (
    id INTEGER PRIMARY KEY, trip INTEGER NOT NULL, day TEXT NOT NULL, at TEXT NOT NULL DEFAULT '', what TEXT NOT NULL, place TEXT NOT NULL DEFAULT '', lat REAL, lon REAL, planned_by TEXT NOT NULL DEFAULT 'you'
);
CREATE TABLE IF NOT EXISTS trip_expenses (
    id INTEGER PRIMARY KEY, trip INTEGER NOT NULL, day TEXT NOT NULL, category TEXT NOT NULL, amount REAL NOT NULL, currency TEXT NOT NULL, home_amount REAL, what TEXT NOT NULL DEFAULT '',
    paid_by TEXT NOT NULL DEFAULT 'me', shared TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS trip_people (
    trip INTEGER NOT NULL, name TEXT NOT NULL, PRIMARY KEY (trip, name)
);
CREATE TABLE IF NOT EXISTS travel_companions (
    name TEXT PRIMARY KEY, relation TEXT NOT NULL DEFAULT '', emergency TEXT NOT NULL DEFAULT '', diet TEXT NOT NULL DEFAULT '', needs TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS travel_documents (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'me', kind TEXT NOT NULL, number TEXT NOT NULL DEFAULT '', country TEXT NOT NULL DEFAULT '', issued TEXT NOT NULL DEFAULT '', expires TEXT NOT NULL DEFAULT '',
    trip INTEGER, file TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT '', log TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS loyalty_accounts (
    id INTEGER PRIMARY KEY, owner TEXT NOT NULL DEFAULT 'me', programme TEXT NOT NULL, kind TEXT NOT NULL DEFAULT '', number TEXT NOT NULL DEFAULT '', tier TEXT NOT NULL DEFAULT '', points REAL NOT NULL DEFAULT 0,
    points_expire TEXT NOT NULL DEFAULT '', benefits TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS loyalty_moves (
    id INTEGER PRIMARY KEY, account INTEGER NOT NULL, at REAL NOT NULL, points REAL NOT NULL, why TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS travel_preferences (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS travel_cache (
    key TEXT PRIMARY KEY, at REAL NOT NULL, body TEXT NOT NULL
);
"""
_SECRET = {"trip_bookings": ("ref",), "travel_documents": ("number",), "loyalty_accounts": ("number",)}
_JSON = {"trips": ("budget",), "trip_bookings": ("log",), "travel_documents": ("log",), "trip_expenses": ("shared",), "loyalty_accounts": ("benefits",)}
_TABLES = ("trips", "trip_stops", "trip_bookings", "trip_options", "trip_activities", "trip_expenses", "travel_companions", "travel_documents", "loyalty_accounts", "loyalty_moves")


class TripStore:
    """SQLite store for travel."""

    def __init__(self, path: str = ":memory:") -> None:
        """Open or create the store.

        Args:
            path (str): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.
        """
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._conn:
            self._conn.executescript(_SCHEMA)

    @staticmethod
    def _pack(table: str, fields: dict) -> dict:
        """Put values in the form they are stored in.

        Args:
            table (str): The name of the table.
            fields (dict): The values.

        Returns:
            dict: The stored values.
        """
        out = {}
        for k, v in fields.items():
            if not k.isidentifier():
                raise ValueError(f"bad column {k}")
            out[k] = encrypt_text(v) if k in _SECRET.get(table, ()) and v else json.dumps(v) if k in _JSON.get(table, ()) else v
        return out

    def add(self, table: str, **fields: Any) -> int:
        """Add a row.

        Args:
            table (str): One of the store's tables.
            **fields (Any): Its values.

        Returns:
            int: Its id.
        """
        assert table in _TABLES, table
        if table in ("trips", "trip_bookings"):
            fields.setdefault("created_at", time.time())
        f = self._pack(table, fields)
        with self._lock, self._conn:
            return int(self._conn.execute(f"INSERT INTO {table} ({', '.join(f)}) VALUES ({', '.join('?' * len(f))})", tuple(f.values())).lastrowid)      # noqa: S608 (names checked)

    def set(self, table: str, id: int, **fields: Any) -> None:
        """Change a row.

        Args:
            table (str): The name of the table.
            id (int): The row.
            **fields (Any): New values.
        """
        assert table in _TABLES, table
        f = self._pack(table, fields)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE {table} SET {', '.join(k + '=?' for k in f)} WHERE id=?", (*f.values(), id))                                    # noqa: S608

    def rows(self, table: str, order: str = "id", **where: Any) -> list[dict]:
        """Read rows.

        Args:
            table (str): The name of the table.
            order (str): Column to sort by. Defaults to ``'id'``.
            **where (Any): Columns that must have these values.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        assert table in _TABLES and all(p.isidentifier() for p in order.replace(" ", "").split(",")) and all(k.isidentifier() for k in where), (table, order)
        sql = f"SELECT * FROM {table}" + (" WHERE " + " AND ".join(f"{k} IS ?" for k in where) if where else "") + f" ORDER BY {order}"                 # noqa: S608
        with self._lock:
            out = [dict(r) for r in self._conn.execute(sql, tuple(where.values())).fetchall()]
        for r in out:
            for k in _SECRET.get(table, ()):
                r[k] = decrypt_text(r[k]) if r[k] else ""
            for k in _JSON.get(table, ()):
                r[k] = json.loads(r[k])
        return out

    def drop(self, table: str, id: Any, key: str = "id") -> int:
        """Delete rows.

        Args:
            table (str): The name of the table.
            id (Any): The value to match.
            key (str): The column to match. Defaults to ``'id'``.

        Returns:
            int: How many went.
        """
        assert (table in _TABLES or table == "trip_people") and key.isidentifier(), table
        with self._lock, self._conn:
            return self._conn.execute(f"DELETE FROM {table} WHERE {key}=?", (id,)).rowcount                                                              # noqa: S608

    def drop_trip(self, trip: int) -> None:
        """Delete a trip with everything planned in it. Documents and expenses' owners stay.

        Args:
            trip (int): The number of the trip.
        """
        for t in ("trip_stops", "trip_bookings", "trip_options", "trip_activities", "trip_expenses", "trip_people"):
            self.drop(t, trip, "trip")
        with self._lock, self._conn:
            self._conn.execute("UPDATE travel_documents SET trip=NULL WHERE trip=?", (trip,))
        self.drop("trips", trip)

    # -- people ----------------------------------------------------------------
    def travellers(self, trip: int) -> list[str]:
        """Who comes along on a trip, besides you.

        Args:
            trip (int): The number of the trip.

        Returns:
            list[str]: Names.
        """
        with self._lock:
            return [r["name"] for r in self._conn.execute("SELECT name FROM trip_people WHERE trip=? ORDER BY name", (trip,)).fetchall()]

    def add_traveller(self, trip: int, name: str) -> None:
        """Add someone to a trip.

        Args:
            trip (int): The number of the trip.
            name (str): The person.
        """
        self.companion(name)
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO trip_people (trip, name) VALUES (?,?)", (trip, name))

    def companion(self, name: str, **fields: str) -> dict:
        """A travel companion's profile, created or changed.

        Args:
            name (str): The person.
            **fields (str): Any of ``relation``, ``emergency``, ``diet`` and ``needs``.

        Returns:
            dict: The profile.
        """
        with self._lock, self._conn:
            self._conn.execute("INSERT OR IGNORE INTO travel_companions (name) VALUES (?)", (name,))
            for k, v in fields.items():
                assert k in ("relation", "emergency", "diet", "needs"), k
                self._conn.execute(f"UPDATE travel_companions SET {k}=? WHERE name=?", (encrypt_text(v) if k == "emergency" else v, name))                # noqa: S608
        return next(p for p in self.companions() if p["name"] == name)

    def companions(self) -> list[dict]:
        """Everyone you travel with.

        Returns:
            list[dict]: The profiles.
        """
        with self._lock:
            return [{**dict(r), "emergency": decrypt_text(r["emergency"]) if r["emergency"] else ""} for r in self._conn.execute("SELECT * FROM travel_companions ORDER BY name").fetchall()]

    # -- preferences and saved lookups -----------------------------------------------
    def preference(self, key: str, value: Optional[str] = None) -> str:
        """Read or set a preference.

        Args:
            key (str): Such as ``seat``.
            value (Optional[str]): The new value; only read when omitted. Optional.

        Returns:
            str: The value, or empty.
        """
        with self._lock, self._conn:
            if value is not None:
                self._conn.execute("INSERT OR REPLACE INTO travel_preferences (key, value) VALUES (?,?)", (key, value))
            row = self._conn.execute("SELECT value FROM travel_preferences WHERE key=?", (key,)).fetchone()
        return row["value"] if row else ""

    def preferences(self) -> dict[str, str]:
        """All preferences.

        Returns:
            dict[str, str]: Name -> value.
        """
        with self._lock:
            return {r["key"]: r["value"] for r in self._conn.execute("SELECT key, value FROM travel_preferences ORDER BY key").fetchall()}

    def cached(self, key: str) -> Optional[tuple[float, Any]]:
        """Something looked up earlier.

        Args:
            key (str): What.

        Returns:
            Optional[tuple[float, Any]]: When, and the answer; None if never.
        """
        with self._lock:
            row = self._conn.execute("SELECT at, body FROM travel_cache WHERE key=?", (key,)).fetchone()
        return (row["at"], json.loads(row["body"])) if row else None

    def cache(self, key: str, body: Any) -> None:
        """Keep something looked up, so it also works offline later.

        Args:
            key (str): What.
            body (Any): The answer.
        """
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO travel_cache (key, at, body) VALUES (?,?,?)", (key, time.time(), json.dumps(body)))
