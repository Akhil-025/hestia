"""
modules/apollo/routine.py

Two health features built on what you already log:

* **Baselines.** What is normal *for you*: the median of the last four weeks
  for sleep, water, steps and weight, with a typical range (median ± 1.5 ×
  the median absolute deviation). The latest value is flagged when it falls
  outside your range, which says more than a population average would.
* **Regimen.** Things you mean to do on a schedule (stretches, physio
  exercises, a supplement your doctor suggested): add one with its schedule,
  say when you've done it, and see how consistently you keep to it.
  Reminders for it are set by Chronos, which owns reminders; Apollo only
  keeps the list and the log. Apollo never suggests what to take or how
  much.
"""
from __future__ import annotations

import statistics
import threading
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS regimen (
    name_key TEXT PRIMARY KEY, name TEXT NOT NULL, schedule TEXT NOT NULL DEFAULT 'daily',
    per_week INTEGER NOT NULL DEFAULT 7, active INTEGER NOT NULL DEFAULT 1, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS regimen_log (
    id INTEGER PRIMARY KEY, name_key TEXT NOT NULL, day TEXT NOT NULL, at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS regimen_log_key ON regimen_log (name_key, day);
"""

_UNITS = {"sleep": "h", "water": "ml", "steps": "steps", "weight": "kg"}


def _day(ts: Any) -> Optional[date]:
    """The local date of a logged row's timestamp.

    Args:
        ts (Any): Timestamp text or date.

    Returns:
        Optional[date]: The date, or None.
    """
    if isinstance(ts, date):
        return ts
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(ts)[:10])
        except ValueError:
            return None


def daily_series(db: Any, days: int = 28) -> dict[str, list[tuple[date, float]]]:
    """Per-day values of each metric over the last *days* days, oldest first.

    Args:
        db (Any): ApolloDB.
        days (int): How far back. Defaults to ``28``.

    Returns:
        dict[str, list[tuple[date, float]]]: Metric to ``(day, value)``.
    """
    out: dict[str, list[tuple[date, float]]] = {}
    sums: dict[str, dict[date, float]] = {"sleep": defaultdict(float), "water": defaultdict(float)}
    for r in db.get_sleep(days):
        d = _day(r.get("logged_at"))
        if d:
            sums["sleep"][d] += float(r.get("hours") or 0)
    for r in db.get_water(days):
        d = _day(r.get("logged_at"))
        if d:
            sums["water"][d] += float(r.get("amount_ml") or 0)
    for k, v in sums.items():
        out[k] = sorted(v.items())
    out["steps"] = sorted((d, float(r["steps"])) for r in db.get_steps(days) if (d := _day(r.get("day"))))
    last: dict[date, float] = {}
    for r in db.get_weight(days):
        d = _day(r.get("logged_at"))
        if d:
            last[d] = float(r.get("weight_kg") or 0)
    out["weight"] = sorted(last.items())
    return out


def baseline(values: list[float]) -> Optional[dict[str, float]]:
    """Median and typical range of a series.

    Args:
        values (list[float]): Values (at least 7).

    Returns:
        Optional[dict[str, float]]: ``median``, ``low``, ``high``, or None with fewer than 7 values.
    """
    if len(values) < 7:
        return None
    med = statistics.median(values)
    mad = statistics.median([abs(v - med) for v in values]) or (0.05 * abs(med) if med else 0.1)
    return {"median": med, "low": med - 1.5 * mad, "high": med + 1.5 * mad}


def baselines_report(db: Any, days: int = 28) -> tuple[str, dict]:
    """Your normal range for each metric, and whether the latest value is outside it.

    Args:
        db (Any): ApolloDB.
        days (int): Window. Defaults to ``28``.

    Returns:
        tuple[str, dict]: Text and data (metric to baseline plus ``latest`` and ``unusual``).
    """
    series = daily_series(db, days)
    lines, data = [], {}
    for metric, rows in series.items():
        b = baseline([v for _, v in rows[:-1]] if len(rows) > 7 else [v for _, v in rows])
        if b is None:
            continue
        latest = rows[-1][1]
        unusual = latest < b["low"] or latest > b["high"]
        unit = _UNITS[metric]
        fmt = (lambda x: f"{x:,.0f}") if metric in ("water", "steps") else (lambda x: f"{x:.1f}")
        line = f"{metric}: usually {fmt(b['median'])} {unit} ({fmt(b['low'])} to {fmt(b['high'])})"
        if unusual:
            line += f"; latest {fmt(latest)} is {'below' if latest < b['low'] else 'above'} your usual range"
        lines.append(line)
        data[metric] = dict(b, latest=latest, unusual=unusual, days=len(rows))
    if not lines:
        return "I need at least a week of logs for a metric before I can say what's normal for you.", {}
    return "What's normal for you (last four weeks):\n" + "\n".join(f"- {x}" for x in lines), data


def _per_week(schedule: str) -> int:
    """How many times a week a schedule means.

    Args:
        schedule (str): "daily", "every morning", "twice a day", "3 times a week", "weekdays", "mon wed fri".

    Returns:
        int: Times per week.
    """
    s = (schedule or "daily").lower()
    import re
    m = re.search(r"(\d+)\s*(?:x|times)\s*(?:a|per)\s*week", s)
    if m:
        return max(1, min(21, int(m.group(1))))
    if "twice a day" in s or "two times a day" in s:
        return 14
    if "weekday" in s:
        return 5
    days = re.findall(r"\b(mon|tue|wed|thu|fri|sat|sun)", s)
    if days:
        return len(set(days))
    if "week" in s:
        return 1
    return 7


class Regimen:
    """Your regimen and its log, in Apollo's database."""

    def __init__(self, db: Any) -> None:
        """Create the tables in Apollo's database.

        Args:
            db (Any): ApolloDB (``_conn`` and ``_lock``).
        """
        self._conn = db._conn
        self._lock = getattr(db, "_lock", None) or threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def add(self, name: str, schedule: str = "daily") -> dict:
        """Add (or update) an item.

        Args:
            name (str): What it is ("knee stretches").
            schedule (str): How often, in words. Defaults to ``'daily'``.

        Returns:
            dict: The item.
        """
        key = " ".join(name.lower().split())
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO regimen (name_key, name, schedule, per_week, active, created) VALUES (?,?,?,?,1,?) "
                "ON CONFLICT(name_key) DO UPDATE SET schedule=excluded.schedule, per_week=excluded.per_week, active=1",
                (key, name.strip()[:80], schedule[:80], _per_week(schedule), datetime.now().isoformat()))
        return {"name": name.strip(), "schedule": schedule, "per_week": _per_week(schedule)}

    def items(self) -> list[dict]:
        """The medicines and habits that are planned.

        Returns:
            list[dict]: The medicines and habits that are planned.
        """
        with self._lock:
            rows = self._conn.execute("SELECT * FROM regimen WHERE active=1 ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def match(self, words: str) -> Optional[dict]:
        """The item a phrase refers to.

        Args:
            words (str): What you said ("did my stretches").

        Returns:
            Optional[dict]: The item, or None.
        """
        w = (words or "").lower()
        items = self.items()
        hits = [i for i in items if i["name_key"] in w or any(t in w for t in i["name_key"].split() if len(t) > 3)]
        return hits[0] if len(hits) == 1 else (hits[0] if hits and hits[0]["name_key"] in w else None)

    def log(self, name_key: str, when: Optional[datetime] = None) -> None:
        """Record that you did it.

        Args:
            name_key (str): The item's key.
            when (Optional[datetime]): The time; now when left out.
        """
        when = when or datetime.now()
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO regimen_log (name_key, day, at) VALUES (?,?,?)",
                               (name_key, when.date().isoformat(), when.isoformat(timespec="minutes")))

    def adherence(self, today: date, days: int = 14) -> list[dict]:
        """How well each item has been kept over the last *days* days.

        Args:
            today (date): The day that counts as today.
            days (int): Window. Defaults to ``14``.

        Returns:
            list[dict]: ``name``, ``done``, ``expected`` and ``rate`` (0 to 1) per item.
        """
        start = today - timedelta(days=days - 1)
        out = []
        for it in self.items():
            with self._lock:
                done = self._conn.execute("SELECT COUNT(*) FROM regimen_log WHERE name_key=? AND day>=?",
                                          (it["name_key"], start.isoformat())).fetchone()[0]
            created = _day(it["created"]) or start
            span = max(1, (today - max(start, created)).days + 1)
            expected = max(1, round(it["per_week"] * span / 7))
            out.append({"name": it["name"], "schedule": it["schedule"], "done": int(done), "expected": expected,
                        "rate": min(1.0, done / expected)})
        return out
