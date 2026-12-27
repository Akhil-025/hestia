"""
modules/tethys/store.py

What Tethys did and saw: every change with its state before and after, snapshots of the laptop, and your saved
scripts and routines. Lives at ``data/tethys/tethys.db`` and never leaves the laptop.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.safe_sqlite import SafeConnection

_SCHEMA = """
CREATE TABLE IF NOT EXISTS admin_changes (
    id INTEGER PRIMARY KEY,
    plan TEXT NOT NULL,
    op TEXT NOT NULL,
    title TEXT NOT NULL,
    params TEXT NOT NULL,
    request TEXT NOT NULL,
    script TEXT NOT NULL,
    before TEXT,
    after TEXT,
    output TEXT,
    state TEXT NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    admin INTEGER NOT NULL DEFAULT 0,
    started_at REAL NOT NULL,
    finished_at REAL,
    undone_at REAL
);
CREATE TABLE IF NOT EXISTS system_snapshots (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    taken_at REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS admin_scripts (
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    body TEXT NOT NULL,
    saved_at REAL NOT NULL,
    PRIMARY KEY (kind, name)
);
CREATE TABLE IF NOT EXISTS disk_space (
    drive TEXT NOT NULL,
    at REAL NOT NULL,
    free INTEGER NOT NULL,
    total INTEGER NOT NULL,
    PRIMARY KEY (drive, at)
);
"""


class TethysStore:
    """SQLite store for changes, snapshots, scripts and routines."""

    def __init__(self, path: str = ":memory:") -> None:
        """Open or create the store.

        A change still marked as running belongs to a Hestia that has since closed, so its result is unknown.

        Args:
            path (str): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.
        """
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._conn:
            self._conn.executescript(_SCHEMA)
            self._conn.execute("UPDATE admin_changes SET state='unknown', error='Hestia closed before it finished.' WHERE state='running'")

    @staticmethod
    def _change(row: Any) -> dict:
        """Turn a row into a change.

        Args:
            row (Any): The row of the table.

        Returns:
            dict: The change, with its JSON columns read.
        """
        d = dict(row)
        for k in ("params", "before", "after", "output"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    # -- changes -------------------------------------------------------------
    def begin(self, plan: str, op: str, title: str, params: dict, request: str, script: str, admin: bool) -> int:
        """Record that a change is starting, before it runs.

        Args:
            plan (str): Groups the steps of one request.
            op (str): Operation id.
            title (str): What it does.
            params (dict): Its values.
            request (str): What you said.
            script (str): The PowerShell as shown to you.
            admin (bool): Whether it needs administrator rights.

        Returns:
            int: The change's number.
        """
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT INTO admin_changes (plan, op, title, params, request, script, state, admin, started_at) VALUES (?,?,?,?,?,?,?,?,?)",
                                     (plan, op, title, json.dumps(params), request, script, "running", int(admin), time.time()))
            return int(cur.lastrowid)

    def finish(self, change: int, state: str, result: Optional[dict] = None, error: str = "") -> None:
        """Record how a change ended.

        Args:
            change (int): Its number.
            state (str): ``done``, ``failed`` or ``unknown``.
            result (Optional[dict]): What the runner returned. Optional.
            error (str): What went wrong. Defaults to ``''``.
        """
        r = result or {}
        with self._lock, self._conn:
            self._conn.execute("UPDATE admin_changes SET state=?, error=?, before=?, after=?, output=?, finished_at=? WHERE id=?",
                               (state, error, json.dumps(r.get("before")), json.dumps(r.get("after")), json.dumps(r.get("output"))[:200_000]
                                if len(json.dumps(r.get("output"))) <= 200_000 else json.dumps(["(too long to keep)"]), time.time(), change))

    def mark_undone(self, change: int) -> None:
        """Record that a change was undone.

        Args:
            change (int): Its number.
        """
        with self._lock, self._conn:
            self._conn.execute("UPDATE admin_changes SET undone_at=? WHERE id=?", (time.time(), change))

    def change(self, number: int) -> Optional[dict]:
        """One change.

        Args:
            number (int): Its number.

        Returns:
            Optional[dict]: The change, or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT * FROM admin_changes WHERE id=?", (number,)).fetchone()
        return self._change(row) if row else None

    def changes(self, since: float = 0.0, limit: int = 20) -> list[dict]:
        """Recent changes.

        Args:
            since (float): Only those started after this time. Defaults to ``0.0``.
            limit (int): How many. Defaults to ``20``.

        Returns:
            list[dict]: The changes, newest first.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM admin_changes WHERE started_at>? ORDER BY id DESC LIMIT ?", (since, limit)).fetchall()
        return [self._change(r) for r in rows]

    def last_plan(self) -> list[dict]:
        """The changes of the newest request that can still be undone.

        Returns:
            list[dict]: Its finished changes, newest first.
        """
        with self._lock:
            row = self._conn.execute("SELECT plan FROM admin_changes WHERE state='done' AND undone_at IS NULL AND op<>'undo' ORDER BY id DESC LIMIT 1").fetchone()
            rows = self._conn.execute("SELECT * FROM admin_changes WHERE plan=? AND state='done' AND undone_at IS NULL ORDER BY id DESC",
                                      (row["plan"],)).fetchall() if row else []
        return [self._change(r) for r in rows]

    # -- snapshots -----------------------------------------------------------
    def save_snapshot(self, name: str, data: dict) -> None:
        """Keep a snapshot. A name can be used once.

        Args:
            name (str): Its name.
            data (dict): Section -> item -> value.

        Raises:
            ValueError: If the name is taken.
        """
        try:
            with self._lock, self._conn:
                self._conn.execute("INSERT INTO system_snapshots (name, taken_at, data) VALUES (?,?,?)", (name, time.time(), json.dumps(data)))
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"There is already a snapshot called {name}.") from exc

    def note_space(self, rows: list[tuple[str, int, int]]) -> None:
        """Keep how full the drives are, unless that was noted in the last six hours.

        Args:
            rows (list[tuple[str, int, int]]): Drive, free and total bytes.
        """
        now = time.time()
        with self._lock:
            for drive, free, total in rows:
                last = self._conn.execute("SELECT max(at) FROM disk_space WHERE drive=?", (drive,)).fetchone()[0]
                if last is None or now - last > 6 * 3600:
                    self._conn.execute("INSERT INTO disk_space VALUES (?, ?, ?, ?)", (drive, now, free, total))
            self._conn.execute("DELETE FROM disk_space WHERE at < ?", (now - 200 * 86400,))
            self._conn.commit()

    def space(self, drive: str) -> list[tuple[float, int]]:
        """Free space on a drive over time.

        Args:
            drive (str): The letter of the drive.

        Returns:
            list[tuple[float, int]]: Time and free bytes, oldest first.
        """
        with self._lock:
            return [(r[0], r[1]) for r in self._conn.execute("SELECT at, free FROM disk_space WHERE drive=? ORDER BY at", (drive,)).fetchall()]

    def snapshots(self) -> list[dict]:
        """The snapshots, without their contents.

        Returns:
            list[dict]: ``name`` and ``taken_at``, newest first.
        """
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT name, taken_at FROM system_snapshots ORDER BY id DESC").fetchall()]

    def snapshot(self, name: str = "") -> Optional[dict]:
        """One snapshot.

        Args:
            name (str): Its name; the newest when empty. Defaults to ``''``.

        Returns:
            Optional[dict]: ``name``, ``taken_at`` and ``data``, or None.
        """
        with self._lock:
            row = (self._conn.execute("SELECT * FROM system_snapshots WHERE lower(name)=lower(?)", (name,)) if name else
                   self._conn.execute("SELECT * FROM system_snapshots ORDER BY id DESC LIMIT 1")).fetchone()
        return {"name": row["name"], "taken_at": row["taken_at"], "data": json.loads(row["data"])} if row else None

    def delete_snapshot(self, name: str) -> bool:
        """Delete a snapshot.

        Args:
            name (str): Its name.

        Returns:
            bool: True if there was one.
        """
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM system_snapshots WHERE lower(name)=lower(?)", (name,)).rowcount > 0

    # -- scripts and routines --------------------------------------------------
    def save_script(self, kind: str, name: str, body: str) -> bool:
        """Save a script or routine.

        Args:
            kind (str): ``script`` or ``routine``.
            name (str): Its name; an existing one is replaced.
            body (str): Its text.

        Returns:
            bool: True if it replaced an older one.
        """
        with self._lock, self._conn:
            old = self._conn.execute("SELECT 1 FROM admin_scripts WHERE kind=? AND name=?", (kind, name.lower())).fetchone()
            self._conn.execute("INSERT OR REPLACE INTO admin_scripts (kind, name, body, saved_at) VALUES (?,?,?,?)", (kind, name.lower(), body, time.time()))
        return bool(old)

    def script(self, kind: str, name: str) -> Optional[str]:
        """A saved script's or routine's text.

        Args:
            kind (str): ``script`` or ``routine``.
            name (str): Its name.

        Returns:
            Optional[str]: The text, or None.
        """
        with self._lock:
            row = self._conn.execute("SELECT body FROM admin_scripts WHERE kind=? AND name=?", (kind, name.lower())).fetchone()
        return row["body"] if row else None

    def scripts(self, kind: str) -> list[str]:
        """The names of saved scripts or routines.

        Args:
            kind (str): ``script`` or ``routine``.

        Returns:
            list[str]: The names, in order.
        """
        with self._lock:
            return [r["name"] for r in self._conn.execute("SELECT name FROM admin_scripts WHERE kind=? ORDER BY name", (kind,)).fetchall()]

    def delete_script(self, kind: str, name: str) -> bool:
        """Delete a script or routine.

        Args:
            kind (str): ``script`` or ``routine``.
            name (str): Its name.

        Returns:
            bool: True if there was one.
        """
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM admin_scripts WHERE kind=? AND name=?", (kind, name.lower())).rowcount > 0
