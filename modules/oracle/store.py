"""
modules/oracle/store.py

The Oracle's own records: progress snapshots (for pace forecasts), every
forecast it made with its outcome (for calibration), and the insights it
raised. Lives at ``data/oracle/oracle.db``. The Oracle never writes any other
module's data.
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
CREATE TABLE IF NOT EXISTS progress_snapshots (
    goal TEXT NOT NULL,
    day TEXT NOT NULL,
    progress REAL NOT NULL,
    PRIMARY KEY (goal, day)
);
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    subject TEXT NOT NULL,
    made_on TEXT NOT NULL,
    predicted TEXT NOT NULL,
    low TEXT,
    high TEXT,
    due TEXT,
    actual TEXT,
    error_days REAL,
    UNIQUE (kind, subject, made_on)
);
CREATE TABLE IF NOT EXISTS insights (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    evidence TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY,
    what TEXT NOT NULL,
    metric TEXT NOT NULL,
    schedule TEXT NOT NULL,
    skipped TEXT NOT NULL DEFAULT '[]',
    state TEXT NOT NULL DEFAULT 'running'
);
"""


class OracleStore:
    """SQLite store for the Oracle's snapshots, forecasts and insights."""

    def __init__(self, path: str = ":memory:") -> None:
        """Open or create the store.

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

    def snapshot(self, goal: str, day: str, progress: float) -> None:
        """Record a goal's progress on a day (one value per goal per day).

        Args:
            goal (str): Goal name.
            day (str): ISO date.
            progress (float): Progress from 0 to 1.
        """
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO progress_snapshots (goal, day, progress) VALUES (?,?,?)",
                               (goal, day, float(progress)))

    def snapshots(self, goal: str) -> list[tuple[str, float]]:
        """Return a goal's progress history, oldest first.

        Args:
            goal (str): Goal name.

        Returns:
            list[tuple[str, float]]: ``(iso_day, progress)`` pairs.
        """
        with self._lock:
            rows = self._conn.execute("SELECT day, progress FROM progress_snapshots WHERE goal=? ORDER BY day",
                                      (goal,)).fetchall()
        return [(r["day"], r["progress"]) for r in rows]

    def record_forecast(self, kind: str, subject: str, made_on: str, predicted: str, low: Optional[str],
                        high: Optional[str], due: Optional[str]) -> None:
        """Record a forecast (one per kind, subject and day).

        Args:
            kind (str): Forecast kind, such as ``pace``.
            subject (str): What it is about (a goal name).
            made_on (str): ISO date it was made.
            predicted (str): Predicted ISO date.
            low (Optional[str]): Earliest likely ISO date.
            high (Optional[str]): Latest likely ISO date.
            due (Optional[str]): The deadline, if any.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO forecasts (kind, subject, made_on, predicted, low, high, due) "
                "VALUES (?,?,?,?,?,?,?)", (kind, subject, made_on, predicted, low, high, due))

    def resolve(self, kind: str, subject: str, actual: str) -> int:
        """Record what actually happened for every open forecast about *subject*.

        Args:
            kind (str): Forecast kind.
            subject (str): What it is about.
            actual (str): The actual ISO date.

        Returns:
            int: Number of forecasts resolved.
        """
        from datetime import date
        with self._lock, self._conn:
            rows = self._conn.execute("SELECT id, predicted FROM forecasts WHERE kind=? AND subject=? AND actual IS NULL",
                                      (kind, subject)).fetchall()
            for r in rows:
                err = (date.fromisoformat(actual) - date.fromisoformat(r["predicted"])).days
                self._conn.execute("UPDATE forecasts SET actual=?, error_days=? WHERE id=?", (actual, err, r["id"]))
        return len(rows)

    def forecasts(self, kind: Optional[str] = None, resolved: Optional[bool] = None) -> list[dict]:
        """List forecasts.

        Args:
            kind (Optional[str]): Only this kind. Optional.
            resolved (Optional[bool]): Only resolved (True) or open (False) ones. Optional.

        Returns:
            list[dict]: The forecasts, newest first.
        """
        sql, args = "SELECT * FROM forecasts WHERE 1=1", []
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        if resolved is not None:
            sql += " AND actual IS NOT NULL" if resolved else " AND actual IS NULL"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY made_on DESC, id DESC", args).fetchall()]

    def add_experiment(self, what: str, metric: str, schedule: dict[str, int]) -> int:
        """Keep a self-experiment.

        Args:
            what (str): What you do on the days that are on.
            metric (str): What is measured.
            schedule (dict[str, int]): ISO day -> 1 (on) or 0 (off).

        Returns:
            int: Its number.
        """
        with self._lock:
            cur = self._conn.execute("INSERT INTO experiments (what, metric, schedule) VALUES (?, ?, ?)", (what, metric, json.dumps(schedule)))
            self._conn.commit()
            return int(cur.lastrowid)

    def experiments(self) -> list[dict]:
        """Every self-experiment, newest first.

        Returns:
            list[dict]: ``id``, ``what``, ``metric``, ``schedule``, ``skipped`` and ``state``.
        """
        with self._lock:
            rows = self._conn.execute("SELECT id, what, metric, schedule, skipped, state FROM experiments ORDER BY id DESC").fetchall()
        return [{"id": r[0], "what": r[1], "metric": r[2], "schedule": json.loads(r[3]), "skipped": json.loads(r[4]), "state": r[5]} for r in rows]

    def update_experiment(self, number: int, skipped: Optional[list[str]] = None, state: Optional[str] = None) -> None:
        """Record a day that didn't go to plan, or the end of an experiment.

        Args:
            number (int): The experiment.
            skipped (Optional[list[str]]): ISO days to leave out. Optional.
            state (Optional[str]): ``running``, ``done`` or ``stopped``. Optional.
        """
        with self._lock:
            if skipped is not None:
                self._conn.execute("UPDATE experiments SET skipped=? WHERE id=?", (json.dumps(sorted(set(skipped))), number))
            if state is not None:
                self._conn.execute("UPDATE experiments SET state=? WHERE id=?", (state, number))
            self._conn.commit()

    def add_insight(self, kind: str, text: str, evidence: Any) -> int:
        """Save an insight with its evidence.

        Args:
            kind (str): Insight kind.
            text (str): The insight.
            evidence (Any): What it was based on (stores and dates); stored as JSON.

        Returns:
            int: The insight id.
        """
        with self._lock, self._conn:
            cur = self._conn.execute("INSERT INTO insights (kind, text, evidence, created_at) VALUES (?,?,?,?)",
                                     (kind, text, json.dumps(evidence, default=str), time.time()))
            return int(cur.lastrowid)

    def insights(self, limit: int = 20) -> list[dict]:
        """What Oracle found out, the latest first.

        Args:
            limit (int): Maximum number of insights. Defaults to ``20``.

        Returns:
            list[dict]: Newest first, with ``evidence`` decoded.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM insights ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["evidence"] = json.loads(d["evidence"])
            out.append(d)
        return out
