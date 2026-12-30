"""
core/jobs.py

Work that has to survive: a queue on disk for things done in the background.

A job is a named kind of work with its details. It is tried again with growing pauses when it fails, set aside after the
last try, and picked up again after a crash or restart. Work of several steps goes through ``Step.once``: a step that was
finished before the crash isn't done twice. Steps that don't depend on each other can run side by side (``Step.together``).
"""
from __future__ import annotations

import json
import logging
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from core.migrations import Step as Change
from core.migrations import migrate
from core.safe_sqlite import SafeConnection

logger = logging.getLogger(__name__)

LAYOUT: tuple[Change, ...] = (
    ("jobs", "CREATE TABLE job_queue (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, title TEXT NOT NULL, data TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'waiting', tries INTEGER NOT NULL DEFAULT 0,"
     " most INTEGER NOT NULL, due REAL NOT NULL, beat REAL NOT NULL DEFAULT 0, result TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '', once TEXT, made REAL NOT NULL, ended REAL);"
     "CREATE UNIQUE INDEX job_once ON job_queue (once) WHERE once IS NOT NULL AND state IN ('waiting', 'running');"
     "CREATE TABLE job_steps (job INTEGER NOT NULL, name TEXT NOT NULL, result TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY (job, name))", "DROP TABLE job_steps; DROP TABLE job_queue"),
    ("job turns", "ALTER TABLE job_queue ADD COLUMN turn INTEGER NOT NULL DEFAULT 0", "ALTER TABLE job_queue DROP COLUMN turn"),
)
LEASE = 120.0


class Halted(Exception):
    """The job was cancelled or everything was stopped."""


class GiveUp(Exception):
    """Trying again would not help."""


class Step:
    """What a running job uses to save its progress."""

    def __init__(self, jobs: "Jobs", number: int, data: dict, turn: Optional[int] = None) -> None:
        """Belong to a job.

        Args:
            jobs (Jobs): The queue.
            number (int): The job.
            data (dict): Its details.
            turn (Optional[int]): Which attempt this is. When another worker has taken the job over, this one's results are refused. Optional.
        """
        self.jobs, self.number, self.data, self.turn = jobs, number, data, turn

    def alive(self) -> None:
        """Say that the job is still being worked on.

        Raises:
            Halted: When it was cancelled or taken over in the meantime.
        """
        if not self.jobs._beat(self.number, self.turn):
            raise Halted()

    def begin(self, name: str) -> None:
        """Note that something which must not happen twice is about to start.

        Args:
            name (str): The step's name.

        Raises:
            GiveUp: When it was started before and no result was saved, so it may already have happened.
        """
        if self.jobs._saved(self.number, name + " started") is not None:
            raise GiveUp(f"\"{name}\" was started before and may have happened. Check it before running this again")
        self.jobs._save(self.number, name + " started", True, self.turn)

    def once(self, name: str, fn: Callable[[], Any]) -> Any:
        """Do a step, or give its saved result if it was finished before.

        Args:
            name (str): The step's name, unique in the job.
            fn (Callable[[], Any]): Does it; the result must fit in JSON.

        Returns:
            Any: The result of the step.
        """
        self.alive()
        have = self.jobs._saved(self.number, name)
        if have is not None:
            return have[0]
        out = fn()
        self.jobs._save(self.number, name, out, self.turn)
        return json.loads(json.dumps(out, default=str))

    def together(self, parts: dict[str, Callable[[], Any]], most: int = 4) -> dict[str, Any]:
        """Do several independent steps side by side.

        Args:
            parts (dict[str, Callable[[], Any]]): Name and work of each.
            most (int): How many at a time. Defaults to ``4``.

        Returns:
            dict[str, Any]: Their results; a failed one gives an ``Exception`` after the others were saved.
        """
        def one(name: str) -> Any:
            """Do one of them.

            Args:
                name (str): Its name.

            Returns:
                Any: The result, or what went wrong.
            """
            try:
                return self.once(name, parts[name])
            except Halted:
                raise
            except Exception as exc:
                return exc
        with ThreadPoolExecutor(max(1, min(most, len(parts) or 1)), thread_name_prefix="hestia-step") as pool:
            return dict(zip(parts, pool.map(one, parts)))


class Jobs:
    """The queue and the threads that work on it."""

    def __init__(self, path: str = "data/hecate/jobs.db", workers: int = 2, clock: Callable[[], float] = time.time, ready: Optional[Callable[[], str]] = None) -> None:
        """Open the queue.

        Args:
            path (str): The file. Defaults to ``'data/hecate/jobs.db'``.
            workers (int): Jobs at a time. Defaults to ``2``.
            clock (Callable[[], float]): The time. Defaults to the system's.
            ready (Optional[Callable[[], str]]): Gives a reason to wait, such as a busy computer; empty to go on. Optional.
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, factory=SafeConnection)
        self._db.execute("PRAGMA journal_mode=WAL")
        migrate(self._db, LAYOUT)
        self._lock, self._clock, self._ready, self._workers = threading.RLock(), clock, ready or (lambda: ""), workers
        self._kinds: dict[str, Callable[[Step], Any]] = {}
        self._wake, self._off, self._threads = threading.Event(), threading.Event(), []
        self.tell: Callable[[str], None] = lambda text: None

    def kind(self, name: str, fn: Callable[[Step], Any]) -> None:
        """Say how one kind of job is done.

        Args:
            name (str): The kind.
            fn (Callable[[Step], Any]): Does it; what it returns is kept, and spoken if it has ``say``.
        """
        self._kinds[name] = fn

    def add(self, kind: str, title: str = "", *, after: float = 0.0, tries: int = 4, once: Optional[str] = None, **data: Any) -> int:
        """Queue a job.

        Args:
            kind (str): What kind of work it is.
            title (str): What to call it. Defaults to ``''``.
            after (float): Seconds to wait first. Defaults to ``0.0``.
            tries (int): Most tries. Defaults to ``4``.
            once (Optional[str]): A key that keeps the same job from being queued twice. Optional.
            **data (Any): Its details.

        Returns:
            int: Its number; the waiting job's when ``once`` is already queued.
        """
        now = self._clock()
        with self._lock:
            try:
                with self._db:
                    n = int(self._db.execute("INSERT INTO job_queue (kind, title, data, most, due, once, made) VALUES (?,?,?,?,?,?,?)", (kind, title or kind, json.dumps(data, default=str), tries, now + after, once, now)).lastrowid)
            except sqlite3.IntegrityError:
                return int(self._db.execute("SELECT id FROM job_queue WHERE once=? AND state IN ('waiting','running')", (once,)).fetchone()[0])
        self._wake.set()
        return n

    def get(self, number: int) -> Optional[dict]:
        """One job.

        Args:
            number (int): Its number.

        Returns:
            Optional[dict]: The job.
        """
        return next(iter(self._rows("WHERE id=?", (number,))), None)

    def _rows(self, where: str = "", args: tuple = ()) -> list[dict]:
        """Jobs from the database.

        Args:
            where (str): The rest of the query. Defaults to ``''``.
            args (tuple): Its values. Defaults to none.

        Returns:
            list[dict]: The jobs.
        """
        names = ("id", "kind", "title", "data", "state", "tries", "turn", "most", "due", "beat", "result", "error", "made", "ended")
        with self._lock:
            rows = self._db.execute(f"SELECT {', '.join(names)} FROM job_queue {where}", args).fetchall()
        out = [dict(zip(names, r)) for r in rows]
        for r in out:
            r["data"], r["result"] = json.loads(r["data"]), json.loads(r["result"]) if r["result"] else None
        return out

    def list(self, state: str = "", most: int = 30) -> list[dict]:
        """Jobs, newest first.

        Args:
            state (str): ``waiting``, ``running``, ``done``, ``failed`` or ``cancelled``. Defaults to all.
            most (int): How many. Defaults to ``30``.

        Returns:
            list[dict]: The jobs.
        """
        return self._rows(("WHERE state=? " if state else "") + "ORDER BY id DESC LIMIT ?", (state, most) if state else (most,))

    def cancel(self, number: Optional[int] = None) -> int:
        """Cancel a job, or all.

        Args:
            number (Optional[int]): Which; every waiting and running one when omitted. Optional.

        Returns:
            int: How many.
        """
        with self._lock, self._db:
            return self._db.execute("UPDATE job_queue SET state='cancelled', ended=? WHERE state IN ('waiting','running')" + (" AND id=?" if number else ""), (self._clock(), *([number] if number else []))).rowcount

    def again(self, number: int) -> bool:
        """Try a failed or cancelled job again; its finished steps are kept.

        Args:
            number (int): Which.

        Returns:
            bool: Whether there was one.
        """
        with self._lock, self._db:
            n = self._db.execute("UPDATE job_queue SET state='waiting', tries=0, due=?, error='', ended=NULL WHERE id=? AND state IN ('failed','cancelled')", (self._clock(), number)).rowcount
        self._wake.set()
        return bool(n)

    # -- progress ------------------------------------------------------------------
    def _beat(self, number: int, turn: Optional[int] = None) -> bool:
        """Renew a job's lease.

        Args:
            number (int): The job.
            turn (Optional[int]): The attempt that asks; any when omitted. Optional.

        Returns:
            bool: Whether it is still wanted.
        """
        with self._lock, self._db:
            return bool(self._db.execute("UPDATE job_queue SET beat=? WHERE id=? AND state='running' AND (? IS NULL OR turn=?)", (self._clock(), number, turn, turn)).rowcount)

    def _saved(self, number: int, name: str) -> Optional[tuple]:
        """The saved result of a step.

        Args:
            number (int): The job.
            name (str): The step.

        Returns:
            Optional[tuple]: The result in a tuple, or None.
        """
        with self._lock:
            r = self._db.execute("SELECT result FROM job_steps WHERE job=? AND name=?", (number, name)).fetchone()
        return (json.loads(r[0]),) if r else None

    def _save(self, number: int, name: str, result: Any, turn: Optional[int] = None) -> None:
        """Save a step.

        Args:
            number (int): The job.
            name (str): The step.
            result (Any): Its result.
            turn (Optional[int]): The attempt that saves; any when omitted. Optional.

        Raises:
            Halted: When another worker has taken the job over, so this result is too late.
        """
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")                       # nobody can take the job over between the check and the write
            if turn is not None and self._db.execute("SELECT 1 FROM job_queue WHERE id=? AND turn=? AND state='running'", (number, turn)).fetchone() is None:
                raise Halted()
            self._db.execute("INSERT OR REPLACE INTO job_steps VALUES (?,?,?,?)", (number, name, json.dumps(result, default=str), self._clock()))

    # -- working -------------------------------------------------------------------
    def recover(self) -> int:
        """Take back jobs whose worker died.

        Returns:
            int: How many.
        """
        with self._lock, self._db:
            return self._db.execute("UPDATE job_queue SET state='waiting' WHERE state='running' AND beat < ?", (self._clock() - LEASE,)).rowcount

    def _take(self) -> Optional[dict]:
        """Claim the next job that is due.

        Returns:
            Optional[dict]: The job.
        """
        now, kinds = self._clock(), tuple(self._kinds)
        if not kinds:
            return None
        with self._lock, self._db:
            r = self._db.execute(f"SELECT id FROM job_queue WHERE state='waiting' AND due<=? AND kind IN ({','.join('?' * len(kinds))}) ORDER BY due, id LIMIT 1", (now, *kinds)).fetchone()
            if r is None or not self._db.execute("UPDATE job_queue SET state='running', tries=tries+1, turn=turn+1, beat=? WHERE id=? AND state='waiting'", (now, r[0])).rowcount:
                return None
        return self.get(r[0])

    def run_one(self) -> Optional[int]:
        """Do the next job in this thread.

        Returns:
            Optional[int]: Its number, or None when nothing is due.
        """
        self.recover()
        if self._ready():
            return None
        job = self._take()
        if job is None:
            return None
        n, turn, done = job["id"], job["turn"], threading.Event()

        def beat() -> None:
            """Keep the lease while one long step runs."""
            while not done.wait(LEASE / 4):
                self._beat(n, turn)
        threading.Thread(target=beat, name="hestia-job-beat", daemon=True).start()
        try:
            out = self._kinds[job["kind"]](Step(self, n, job["data"], turn))
            if not self._end(n, "done", result=out, turn=turn):
                return n                                               # taken over or cancelled: the other worker tells you
            if isinstance(out, dict) and out.get("say"):
                self.tell(str(out["say"]))
        except Halted:
            pass
        except Exception as exc:
            logger.warning("Job %s (%s) failed: %s", n, job["title"], exc, exc_info=not isinstance(exc, GiveUp))
            if isinstance(exc, GiveUp) or job["tries"] >= job["most"]:
                if self._end(n, "failed", error=str(exc) or type(exc).__name__, turn=turn):
                    self.tell(f"I couldn't finish \"{job['title']}\": {str(exc) or type(exc).__name__}. Say \"try job {n} again\" to repeat it.")
            else:
                wait = min(3600.0, 15.0 * 2 ** (job["tries"] - 1)) * random.uniform(0.8, 1.2)
                with self._lock, self._db:
                    self._db.execute("UPDATE job_queue SET state='waiting', due=?, error=? WHERE id=? AND state='running' AND turn=?", (self._clock() + wait, str(exc)[:500], n, turn))
        finally:
            done.set()
        return n

    def _end(self, number: int, state: str, result: Any = None, error: str = "", turn: Optional[int] = None) -> bool:
        """Finish a job.

        Args:
            number (int): The job.
            state (str): How.
            result (Any): What came of it.
            error (str): What went wrong. Defaults to ``''``.
            turn (Optional[int]): The attempt that ends it; any when omitted. Optional.

        Returns:
            bool: Whether it was still this attempt's to end.
        """
        now = self._clock()
        with self._lock, self._db:
            mine = bool(self._db.execute("UPDATE job_queue SET state=?, result=?, error=?, ended=? WHERE id=? AND state='running' AND (? IS NULL OR turn=?)", (state, json.dumps(result, default=str) if result is not None else "", error[:500], now, number, turn, turn)).rowcount)
            old = [r[0] for r in self._db.execute("SELECT id FROM job_queue WHERE ended IS NOT NULL AND ended < ?", (now - 90 * 86400,)).fetchall()]
            for o in old:
                self._db.execute("DELETE FROM job_steps WHERE job=?", (o,))
                self._db.execute("DELETE FROM job_queue WHERE id=?", (o,))
        return mine

    def start(self) -> None:
        """Work in the background from now on."""
        def loop() -> None:
            """Do one job after another."""
            while not self._off.is_set():
                try:
                    if self.run_one() is None:
                        self._wake.wait(5.0)
                        self._wake.clear()
                except Exception:
                    logger.exception("The job queue stumbled.")
                    self._off.wait(5.0)
        for i in range(self._workers):
            t = threading.Thread(target=loop, name=f"hestia-jobs-{i}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, wait: float = 3.0) -> None:
        """Stop working; unfinished jobs go on after the next start.

        Args:
            wait (float): Seconds to let them finish. Defaults to ``3.0``.
        """
        self._off.set()
        self._wake.set()
        for t in self._threads:
            t.join(wait)
        with self._lock, self._db:
            self._db.execute("UPDATE job_queue SET beat=0 WHERE state='running'")
