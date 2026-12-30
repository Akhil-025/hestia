"""
Background tasks: research, deep research, web-agent jobs and recurring briefs run while you do other things.

* ``submit`` queues a task (optionally recurring: "every day at 8", "every monday at 9:30", "every 6 hours",
  "weekdays at 7") and returns at once; ``wait`` lets the caller give a quick answer when the task finishes fast.
* A task that needs your approval waits (in its own thread, keeping its browser session) until you say yes or no.
* Finished, failed and waiting tasks appear in the Hestia inbox; tasks survive restarts in ``data/web_tasks.db``
  (ones interrupted by a restart are marked so, and recurring ones carry on at their next time).
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_schedule(text: str) -> Optional[str]:
    """Normalise a recurrence phrase: 'daily 08:00', 'weekly mon 09:30', 'weekdays 07:00', 'hours 6'. None if none.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: The parsed schedule.
    """
    t = (text or "").lower()
    def hm(default="08:00"):
        """Read a time of day from the request.

        Args:
            default (str): Value to fall back to. Defaults to ``'08:00'``.

        Returns:
            A time of day from the request.
        """
        m = re.search(r"\bat\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", t) or re.search(r"\b(\d{1,2})(?::(\d{2}))\s*(am|pm)?\b", t) \
            or re.search(r"\b(\d{1,2})\s*(am|pm)\b", t)
        if not m:
            if re.search(r"\bnoon\b", t):
                return "12:00"
            if re.search(r"\bmidnight\b", t):
                return "00:00"
            if "morning" in t:
                return "08:00"
            if "evening" in t or "night" in t:
                return "19:00"
            if "afternoon" in t:
                return "13:00"
            return default
        g = m.groups()
        h = int(g[0])
        mi = int(g[1]) if len(g) > 2 and g[1] and g[1].isdigit() else 0
        ap = g[-1] if g[-1] in ("am", "pm") else None
        if mi >= 60 or (ap and not 1 <= h <= 12) or (not ap and h >= 24):
            raise ValueError("Give a valid clock time, e.g. 17:30.")
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        return f"{h:02d}:{mi:02d}"
    m = re.search(r"every\s+(\d+)\s+hours?", t)
    if m:
        if not 1 <= int(m[1]) <= 8760:
            raise ValueError("Choose an interval of 1 to 8760 hours.")
        return f"hours {int(m.group(1))}"
    if re.search(r"\b(?:every hour|hourly)\b", t):
        return "hours 1"
    if re.search(r"\b(?:weekdays|every weekday|on weekdays|working days)\b", t):
        return f"weekdays {hm()}"
    days = "|".join(_DAYS)
    group = re.search(rf"\b(?:every|each|on)\s+((?:{days})s?\b(?:\s*(?:,\s*(?:and\s+)?|and\s+)(?:{days})s?\b)*)", t)
    if group:
        chosen = [d[:3] for d in _DAYS if re.search(rf"\b{d}s?\b", group[1])]
        return f"weekly {','.join(chosen)} {hm('09:00')}"
    for d in _DAYS:
        if re.search(rf"\b{d}s\b", t):
            return f"weekly {d[:3]} {hm('09:00')}"
    if re.search(r"\b(?:every week|weekly)\b", t):
        return f"weekly mon {hm('09:00')}"
    if re.search(r"\b(?:every day|daily|each day|every morning|every evening|every night|each morning)\b", t):
        return f"daily {hm()}"
    return None


def next_run(schedule: str, after: datetime) -> datetime:
    """Work out when something is due next.

    Args:
        schedule (str): When it is repeated.
        after (datetime): The time after which the next run is wanted.

    Returns:
        datetime: When something is due next.

    Raises:
        ValueError: When nothing above fits.
    """
    parts = schedule.split()
    if not parts:
        raise ValueError("Missing schedule")
    if parts[0] == "hours":
        if len(parts) != 2 or not 1 <= int(parts[1]) <= 8760:
            raise ValueError("Invalid hourly interval")
        return after + timedelta(hours=int(parts[1]))
    hh, mm = (int(x) for x in parts[-1].split(":"))
    cand = after.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if parts[0] == "daily":
        return cand if cand > after else cand + timedelta(days=1)
    if parts[0] == "weekdays":
        while cand <= after or cand.weekday() >= 5:
            cand += timedelta(days=1)
        return cand
    if parts[0] == "weekly":
        targets = {[d[:3] for d in _DAYS].index(day) for day in parts[1].split(",")}
        while cand <= after or cand.weekday() not in targets:
            cand += timedelta(days=1)
        return cand
    raise ValueError(schedule)


def describe_schedule(s: Optional[str]) -> str:
    """Say in words how often something is done.

    Args:
        s (Optional[str]): The rule for repeating.

    Returns:
        str: The text.
    """
    if not s:
        return ""
    p = s.split()
    if p[0] == "hours":
        return "every hour" if p[1] == "1" else f"every {p[1]} hours"
    if p[0] == "daily":
        return f"every day at {p[1]}"
    if p[0] == "weekdays":
        return f"weekdays at {p[1]}"
    names = {d[:3]: d.capitalize() for d in _DAYS}
    return "every " + " and ".join(names[d] for d in p[1].split(",")) + " at " + p[2]


@dataclass
class Task:
    """Task record."""
    id: int
    kind: str
    title: str
    payload: dict
    status: str = "queued"     # queued running waiting done failed cancelled interrupted scheduled
    created: float = 0.0
    updated: float = 0.0
    result: str = ""
    data: dict = field(default_factory=dict)
    schedule: Optional[str] = None
    next_run: Optional[float] = None
    progress: str = ""
    question: str = ""
    seen: bool = False
    runs: int = 0


class TaskManager:
    """Task manager."""
    def __init__(self, db_path="data/web_tasks.db", runners: Optional[dict] = None, max_workers: int = 2,
                 clock: Callable[[], datetime] = datetime.now, start_scheduler: bool = True):
        """Initialise the ``TaskManager``.

        Args:
            db_path (str): Path of the SQLite database file. Defaults to ``'data/web_tasks.db'``.
            runners (Optional[dict]): What does each kind of task. Optional.
            max_workers (int): Maximum workers. Defaults to ``2``.
            clock (Callable[[], datetime]): Clock function returning the current time. Defaults to
                ``datetime.now``.
            start_scheduler (bool): Whether to look for planned tasks by itself; tests switch that
                off. Defaults to ``True``.
        """
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.runners: dict[str, Callable] = runners or {}
        self.clock = clock
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="hestia-task")
        self._events: dict[int, threading.Event] = {}
        self._decisions: dict[int, bool] = {}
        self._cancel: set[int] = set()
        self._done_events: dict[int, threading.Event] = {}
        with self._db() as c:
            c.execute("CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, title TEXT, "
                      "payload TEXT, status TEXT, created REAL, updated REAL, result TEXT, data TEXT, schedule TEXT, "
                      "next_run REAL, progress TEXT, question TEXT, seen INTEGER DEFAULT 0, runs INTEGER DEFAULT 0)")
            c.execute("UPDATE tasks SET status='interrupted', progress='Hestia restarted while this was running' "
                      "WHERE status IN ('running','waiting','queued') AND schedule IS NULL")
            c.execute("UPDATE tasks SET status='scheduled' WHERE status IN ('running','waiting','queued') AND schedule IS NOT NULL")
        self._stop = threading.Event()
        self._sched_thread = None
        if start_scheduler:
            self._sched_thread = threading.Thread(target=self._scheduler, daemon=True, name="hestia-task-scheduler")
            self._sched_thread.start()

    def _db(self):
        """Open the store of tasks.

        Returns:
            The store of tasks.
        """
        return sqlite3.connect(str(self.path), timeout=5)

    def _row(self, r) -> Task:
        """Turn a table row into a task.

        Args:
            r: The row of the table.

        Returns:
            Task: The ``Task``.
        """
        return Task(r[0], r[1], r[2], json.loads(r[3] or "{}"), r[4], r[5], r[6], r[7] or "", json.loads(r[8] or "{}"),
                    r[9], r[10], r[11] or "", r[12] or "", bool(r[13]), r[14] or 0)

    def get(self, tid: int) -> Optional[Task]:
        """Read one task.

        Args:
            tid (int): The number of the task.

        Returns:
            Optional[Task]: One task.
        """
        with self._db() as c:
            r = c.execute("SELECT * FROM tasks WHERE id=?", (tid,)).fetchone()
        return self._row(r) if r else None

    def list(self, limit: int = 20, include_old: bool = False) -> list[Task]:
        """The tasks, the latest first.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``20``.
            include_old (bool): Whether to add tasks that ended long ago. Defaults to ``False``.

        Returns:
            list[Task]: The tasks, the latest first.
        """
        with self._db() as c:
            if include_old:
                rows = c.execute("SELECT * FROM tasks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM tasks WHERE status IN ('queued','running','waiting','scheduled') OR seen=0 "
                                 "OR updated > ? ORDER BY id DESC LIMIT ?", (time.time() - 86400, limit)).fetchall()
        return [self._row(r) for r in rows]

    def _update(self, tid: int, **kw) -> None:
        """Save how far a task is.

        Args:
            tid (int): The number of the task.
            **kw: The fields to change.
        """
        if "data" in kw:
            kw["data"] = json.dumps(kw["data"], default=str)
        kw["updated"] = time.time()
        cols = ", ".join(f"{k}=?" for k in kw)
        with self._lock, self._db() as c:
            c.execute(f"UPDATE tasks SET {cols} WHERE id=?", (*kw.values(), tid))

    def submit(self, kind: str, title: str, payload: dict, schedule: Optional[str] = None) -> Task:
        """Take on a task, now or at certain times.

        Args:
            kind (str): Kind of item.
            title (str): Title text.
            payload (dict): Request or event payload.
            schedule (Optional[str]): When it is repeated. Optional.

        Returns:
            Task: The ``Task``.

        Raises:
            ValueError: If ``kind not in self.runners``.
        """
        if kind not in self.runners:
            raise ValueError(f"no runner for {kind}")
        now = time.time()
        nr = next_run(schedule, self.clock()).timestamp() if schedule else None
        with self._lock, self._db() as c:
            cur = c.execute("INSERT INTO tasks (kind, title, payload, status, created, updated, schedule, next_run, seen) "
                            "VALUES (?,?,?,?,?,?,?,?,1)",
                            (kind, title, json.dumps(payload), "scheduled" if schedule else "queued", now, now, schedule, nr))
            tid = cur.lastrowid
        if not schedule:
            self._start(tid)
        return self.get(tid)

    def _start(self, tid: int) -> None:
        """Give a task to a free worker.

        Args:
            tid (int): The number of the task.
        """
        self._done_events[tid] = threading.Event()
        self._pool.submit(self._run, tid)

    def _run(self, tid: int) -> None:
        """Do a task, and save its result or its error.

        Args:
            tid (int): The number of the task.
        """
        task = self.get(tid)
        if task is None or tid in self._cancel:
            return
        self._update(tid, status="running", progress="started", question="")
        ctx = TaskContext(self, tid)
        try:
            text, data = self.runners[task.kind](task, ctx)
            if tid in self._cancel:
                self._update(tid, status="cancelled", progress="cancelled")
            else:
                status = "scheduled" if task.schedule else "done"
                upd = dict(status=status, result=text, data=data or {}, progress="finished", seen=0, runs=task.runs + 1)
                if task.schedule:
                    upd["next_run"] = next_run(task.schedule, self.clock()).timestamp()
                self._update(tid, **upd)
        except Exception as exc:
            logger.exception("background task %s failed", tid)
            upd = dict(status="scheduled" if task.schedule else "failed", result=f"Failed: {type(exc).__name__}: {exc}",
                       progress="failed", seen=0)
            if task.schedule:
                try:
                    upd["next_run"] = next_run(task.schedule, self.clock()).timestamp()
                except (ValueError, OverflowError, IndexError):
                    upd.update(status="failed", next_run=None, schedule=None)
            self._update(tid, **upd)
        finally:
            ev = self._done_events.get(tid)
            if ev:
                ev.set()

    def wait(self, tid: int, timeout: float) -> Optional[Task]:
        """Wait a moment for a task.

        Args:
            tid (int): The number of the task.
            timeout (float): Timeout in seconds.

        Returns:
            Optional[Task]: The ``Task``.
        """
        ev = self._done_events.get(tid)
        waiting = self._events.get(tid)
        end = time.time() + timeout
        while time.time() < end:
            if ev is not None and ev.is_set():
                break
            t = self.get(tid)
            if t and t.status == "waiting":
                break
            time.sleep(0.05)
        return self.get(tid)

    # approvals (called from the task's own thread through TaskContext)
    def _ask(self, tid: int, question: str, timeout: float = 1800) -> bool:
        """Put the agent's question to you, and wait for your yes or no.

        Args:
            tid (int): The number of the task.
            question (str): The user's question.
            timeout (float): Timeout in seconds. Defaults to ``1800``.

        Returns:
            bool: True if that was done, otherwise False.
        """
        ev = threading.Event()
        self._events[tid] = ev
        self._update(tid, status="waiting", question=question, progress="waiting for your approval", seen=0)
        ok = ev.wait(timeout)
        decision = self._decisions.pop(tid, False) if ok else False
        self._events.pop(tid, None)
        if tid not in self._cancel:
            self._update(tid, status="running", question="", progress="approved" if decision else "declined")
        return decision

    def decide(self, tid: Optional[int], approve: bool) -> Optional[Task]:
        """Give a waiting task your yes or no.

        Args:
            tid (Optional[int]): The number of the task.
            approve (bool): Your answer: True for yes.

        Returns:
            Optional[Task]: A waiting task your yes or no. None if ``not waiting`` or ``ev is
                None``.
        """
        if tid is None:
            waiting = [t for t in self.list() if t.status == "waiting"]
            if not waiting:
                return None
            tid = waiting[0].id
        ev = self._events.get(tid)
        if ev is None:
            return None
        self._decisions[tid] = approve
        self._update(tid, status="running", question="", progress="approved" if approve else "declined")
        ev.set()
        return self.get(tid)

    def cancel(self, tid: int) -> Optional[Task]:
        """End a task.

        Args:
            tid (int): The number of the task.

        Returns:
            Optional[Task]: The ``Task``. None if ``t is None``.
        """
        t = self.get(tid)
        if t is None:
            return None
        self._cancel.add(tid)
        if tid in self._events:
            self._decisions[tid] = False
            self._events[tid].set()
        self._update(tid, status="cancelled", schedule=None, next_run=None, progress="cancelled")
        return self.get(tid)

    def mark_seen(self, tids) -> None:
        """Note that you saw the results.

        Args:
            tids: The numbers of the tasks.
        """
        with self._lock, self._db() as c:
            c.executemany("UPDATE tasks SET seen=1 WHERE id=?", [(t,) for t in tids])

    def tick(self) -> int:
        """Start recurring tasks that are due. Returns how many started.

        Returns:
            int: How many started.
        """
        now = self.clock().timestamp()
        with self._db() as c:
            due = c.execute("SELECT id, schedule FROM tasks WHERE status='scheduled' AND next_run IS NOT NULL AND next_run <= ?",
                            (now,)).fetchall()
        started = 0
        for tid, rule in due:
            try:
                next_run(rule or "", self.clock())
            except (ValueError, OverflowError, IndexError):
                self._update(tid, status="failed", next_run=None, schedule=None,
                             result="Invalid schedule. Please recreate this task.")
                continue
            self._update(tid, status="queued")
            self._start(tid)
            started += 1
        return started

    def _scheduler(self) -> None:
        """Look twice a minute for tasks that are due."""
        while not self._stop.wait(30):
            try:
                self.tick()
            except Exception:
                logger.exception("task scheduler tick failed")

    def close(self) -> None:
        """End all work."""
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


class TaskContext:
    """What a running task can do: report progress, ask for approval, see whether it was cancelled."""

    def __init__(self, mgr: TaskManager, tid: int):
        """Initialise the ``TaskContext``.

        Args:
            mgr (TaskManager): The task list.
            tid (int): The number of the task.
        """
        self.mgr = mgr
        self.tid = tid

    def progress(self, msg: str) -> None:
        """Say how far the task is.

        Args:
            msg (str): Message text.
        """
        self.mgr._update(self.tid, progress=msg[:300])

    def approve(self, question: str, action: Any = None) -> bool:
        """Ask you before something final is done, and wait.

        Args:
            question (str): The user's question.
            action (Any): The action to describe in the question, if any. Optional.

        Returns:
            bool: True if that was done, otherwise False.
        """
        return self.mgr._ask(self.tid, question)

    def cancelled(self) -> bool:
        """Whether you cancelled the task.

        Returns:
            bool: True if you cancelled the task, otherwise False.
        """
        return self.tid in self.mgr._cancel
