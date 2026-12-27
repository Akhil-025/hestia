"""Timers, stopwatches and countdowns.

Timers ring on the second (their own thread each, not the 30-second reminder poll) and are saved to disk, so a
timer still rings after a restart; one that ran out while Hestia was off is announced as such. A stopwatch keeps
laps. Countdowns are named dates ("my thesis defence, 20 January") you can ask about by name.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


def say_duration(seconds: float) -> str:
    """Write a duration in words, such as "2 minutes 30 seconds".

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: A duration in words.
    """
    s = int(round(seconds))
    if s < 60:
        return f"{s} second{'s' if s != 1 else ''}"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} hour{'s' if h != 1 else ''}")
    if m:
        parts.append(f"{m} minute{'s' if m != 1 else ''}")
    if sec and not h:
        parts.append(f"{sec} second{'s' if sec != 1 else ''}")
    return " ".join(parts)


def _atomic_write(path: Path, data) -> None:
    """Save JSON without ever leaving half a file.

    Args:
        path (Path): Filesystem path to work on.
        data: Input data.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class Timer:
    """Timer record."""
    id: int
    label: str
    seconds: float
    ends_at: float
    started_at: float
    paused_left: Optional[float] = None

    def left(self, now: float) -> float:
        """The seconds that are left; a paused timer stands still.

        Args:
            now (float): Current time (injectable for tests).

        Returns:
            float: The seconds that are left; a paused timer stands still.
        """
        return self.paused_left if self.paused_left is not None else max(0.0, self.ends_at - now)


class TimerBoard:
    """Running timers. *notify(text)* announces one that finished."""

    def __init__(self, path: Optional[str | Path], notify: Callable[[str], None],
                 clock: Callable[[], float] = time.time, arm: bool = True) -> None:
        """Initialise the ``TimerBoard``.

        Args:
            path (Optional[str | Path]): Filesystem path to work on.
            notify (Callable[[str], None]): Gets the messages.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to ``time.time``.
            arm (bool): Whether timers ring by themselves; tests switch that off. Defaults to
                ``True``.
        """
        self.path = Path(path) if path else None
        self.notify = notify
        self.clock = clock
        self._arm_threads = arm
        self._lock = threading.RLock()
        self._timers: dict[int, Timer] = {}
        self._threads: dict[int, threading.Timer] = {}
        self._next = 1
        self._load()

    # ---------------------------------------------------------- persistence
    def _load(self) -> None:
        """Read the timers, and note those that ended while Hestia was off."""
        if not self.path or not self.path.is_file():
            return
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("timers file unreadable; starting empty", exc_info=True)
            return
        now = self.clock()
        missed = []
        for r in rows if isinstance(rows, list) else []:
            try:
                t = Timer(**r)
            except TypeError:
                continue
            self._next = max(self._next, t.id + 1)
            if t.paused_left is None and t.ends_at <= now:
                missed.append(t)
                continue
            self._timers[t.id] = t
            self._arm(t)
        if missed:
            self._save()
            for t in missed:
                self._safe_notify(f"Your {t.label if t.label.endswith('timer') else t.label + ' timer'} ran out while I was off "
                                  f"({say_duration(now - t.ends_at)} ago).")

    def _save(self) -> None:
        """Save the timers."""
        if self.path:
            try:
                _atomic_write(self.path, [asdict(t) for t in self._timers.values()])
            except Exception:
                logger.warning("could not save timers", exc_info=True)

    # ---------------------------------------------------------- ringing
    def _safe_notify(self, text: str) -> None:
        """Announce something; an error in the voice doesn't stop the timers.

        Args:
            text (str): The text to work on.
        """
        try:
            self.notify(text)
        except Exception:
            logger.exception("timer notify failed")

    def _arm(self, t: Timer) -> None:
        """Let a timer ring when its time is over.

        Args:
            t (Timer): The timer.
        """
        if not self._arm_threads or t.paused_left is not None:
            return
        old = self._threads.pop(t.id, None)
        if old:
            old.cancel()
        th = threading.Timer(max(0.0, t.ends_at - self.clock()), self._ring, args=(t.id,))
        th.daemon = True
        th.name = f"chronos-timer-{t.id}"
        self._threads[t.id] = th
        th.start()

    def _ring(self, tid: int) -> None:
        """Announce that a timer is over, and forget it.

        Args:
            tid (int): The number of the timer.
        """
        with self._lock:
            t = self._timers.get(tid)
            if t is None or t.paused_left is not None:
                return
            if t.ends_at - self.clock() > 0.5:      # extended while waiting: wait again
                self._arm(t)
                return
            self._timers.pop(tid, None)
            self._threads.pop(tid, None)
            self._save()
        name = t.label if t.label.endswith("timer") else f"{t.label} timer"
        self._safe_notify(f"⏰ Time's up: your {name} ({say_duration(t.seconds)}) is done.")

    def ring_due(self) -> list[Timer]:
        """Ring every timer whose time has come (for callers that don't use threads, and for tests).

        Returns:
            list[Timer]: The entries, each a ``Timer``.
        """
        now = self.clock()
        due = [t for t in self.list() if t.paused_left is None and t.ends_at <= now]
        for t in due:
            self._ring(t.id)
        return due

    # ---------------------------------------------------------- the user's side
    def start(self, seconds: float, label: str = "") -> Timer:
        """Start a timer.

        Args:
            seconds (float): Duration in seconds.
            label (str): Label text. Defaults to ``''``.

        Returns:
            Timer: The ``Timer``.
        """
        with self._lock:
            now = self.clock()
            label = (label or "").strip() or say_duration(seconds)
            t = Timer(self._next, label, float(seconds), now + seconds, now)
            self._next += 1
            self._timers[t.id] = t
            self._save()
            self._arm(t)
            return t

    def list(self) -> list[Timer]:
        """The timers, the next one first.

        Returns:
            list[Timer]: The timers, the next one first.
        """
        with self._lock:
            return sorted(self._timers.values(), key=lambda t: t.left(self.clock()))

    def find(self, hint: str = "") -> list[Timer]:
        """Find timers by the words you use for them.

        Args:
            hint (str): How you named the timer. Defaults to ``''``.

        Returns:
            list[Timer]: The entries, each a ``Timer``.
        """
        timers = self.list()
        h = (hint or "").lower().strip()
        if not h:
            return timers
        words = [w for w in re.findall(r"[a-z0-9]+", h) if w not in ("timer", "the", "my", "for", "a")]
        hits = [t for t in timers if words and all(w in t.label.lower() for w in words)]
        return hits or [t for t in timers if any(w in t.label.lower() for w in words)]

    def cancel(self, t: Timer) -> None:
        """Stop a timer.

        Args:
            t (Timer): The timer.
        """
        with self._lock:
            self._timers.pop(t.id, None)
            th = self._threads.pop(t.id, None)
            if th:
                th.cancel()
            self._save()

    def extend(self, t: Timer, seconds: float) -> Timer:
        """Give a timer more time.

        Args:
            t (Timer): The timer.
            seconds (float): Duration in seconds.

        Returns:
            Timer: A timer more time.
        """
        with self._lock:
            if t.paused_left is not None:
                t.paused_left = max(1.0, t.paused_left + seconds)
            else:
                t.ends_at = max(self.clock() + 1, t.ends_at + seconds)
            t.seconds = max(1.0, t.seconds + seconds)
            self._save()
            self._arm(t)
            return t

    def pause(self, t: Timer) -> Timer:
        """Halt a timer and keep the time that is left.

        Args:
            t (Timer): The timer.

        Returns:
            Timer: The ``Timer``.
        """
        with self._lock:
            if t.paused_left is None:
                t.paused_left = t.left(self.clock())
                th = self._threads.pop(t.id, None)
                if th:
                    th.cancel()
                self._save()
            return t

    def resume(self, t: Timer) -> Timer:
        """Let a halted timer go on.

        Args:
            t (Timer): The timer.

        Returns:
            Timer: The ``Timer``.
        """
        with self._lock:
            if t.paused_left is not None:
                t.ends_at = self.clock() + t.paused_left
                t.paused_left = None
                self._save()
                self._arm(t)
            return t

    def close(self) -> None:
        """Stop all timers without ringing."""
        for th in list(self._threads.values()):
            th.cancel()
        self._threads.clear()


@dataclass
class Stopwatch:
    """Stopwatch record."""
    clock: Callable[[], float] = time.monotonic
    started: Optional[float] = None
    elapsed_before: float = 0.0
    laps: list = field(default_factory=list)

    @property
    def running(self) -> bool:
        """Whether the stopwatch runs.

        Returns:
            bool: True if the stopwatch runs, otherwise False.
        """
        return self.started is not None

    def elapsed(self) -> float:
        """The seconds measured so far, without the pauses.

        Returns:
            float: The seconds measured so far, without the pauses.
        """
        return self.elapsed_before + ((self.clock() - self.started) if self.started is not None else 0.0)

    def start(self) -> None:
        """Start the stopwatch; nothing happens when it runs already."""
        if self.started is None:
            self.started = self.clock()

    def stop(self) -> float:
        """Halt the stopwatch.

        Returns:
            float: The number.
        """
        if self.started is not None:
            self.elapsed_before = self.elapsed()
            self.started = None
        return self.elapsed_before

    def lap(self) -> tuple[int, float, float]:
        """Note a lap, with its own time and the total.

        Returns:
            tuple[int, float, float]: The values, in a fixed order: ``int``, ``float``, ``float``.
        """
        total = self.elapsed()
        split = total - (self.laps[-1] if self.laps else 0.0)
        self.laps.append(total)
        return len(self.laps), split, total

    def reset(self) -> None:
        """Set the stopwatch back to zero."""
        self.started, self.elapsed_before, self.laps = None, 0.0, []


def say_clock(seconds: float) -> str:
    """Write a duration as on a stopwatch.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: A duration as on a stopwatch.
    """
    s = float(seconds)
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    frac = s - int(s)
    return (f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}") + f".{int(frac * 10)}"


class CountdownBoard:
    """Named dates: 'count down to my thesis defence on 20 January'."""

    def __init__(self, path: Optional[str | Path]) -> None:
        """Initialise the ``CountdownBoard``.

        Args:
            path (Optional[str | Path]): Filesystem path to work on.
        """
        self.path = Path(path) if path else None
        self._items: dict[str, str] = {}
        if self.path and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._items = {str(k): str(v) for k, v in (data or {}).items()}
            except Exception:
                logger.warning("countdowns file unreadable; starting empty", exc_info=True)

    @staticmethod
    def _key(name: str) -> str:
        """Write the name of an occasion without "my" or "the", so that it is found again.

        Args:
            name (str): Name to use.

        Returns:
            str: The name of an occasion without "my" or "the", so that it is found again.
        """
        n = re.sub(r"^(?:my|the|our|a)\s+", "", (name or "").strip().lower())
        return re.sub(r"\s+", " ", n).strip(" ?.!'\"")

    def add(self, name: str, when: date) -> str:
        """Save a day to count down to.

        Args:
            name (str): Name to use.
            when (date): When it should happen.

        Returns:
            str: The text.
        """
        key = self._key(name)
        self._items[key] = when.isoformat()
        self._save()
        return key

    def remove(self, name: str) -> Optional[str]:
        """Remove a day to count down to.

        Args:
            name (str): Name to use.

        Returns:
            Optional[str]: The finished text.
        """
        k = self.match(name)
        if k:
            self._items.pop(k, None)
            self._save()
        return k

    def match(self, name: str) -> Optional[str]:
        """Find the saved day that your words mean.

        Args:
            name (str): Name to use.

        Returns:
            Optional[str]: The saved day that your words mean. None if ``not key``.
        """
        key = self._key(name)
        if not key:
            return None
        if key in self._items:
            return key
        words = set(re.findall(r"[a-z0-9]+", key)) - {"day", "the", "my", "of"}
        best, score = None, 0
        for k in self._items:
            kw = set(re.findall(r"[a-z0-9]+", k))
            s = len(words & kw)
            if s > score and s >= max(1, min(len(words), len(kw)) // 2 + (1 if len(words) > 2 else 0)):
                best, score = k, s
        return best

    def date_of(self, name: str) -> Optional[date]:
        """The day of an occasion.

        Args:
            name (str): Name to use.

        Returns:
            Optional[date]: The day of an occasion.
        """
        k = self.match(name)
        return date.fromisoformat(self._items[k]) if k else None

    def items(self) -> list[tuple[str, date]]:
        """All occasions, the nearest first.

        Returns:
            list[tuple[str, date]]: All occasions, the nearest first.
        """
        return sorted(((k, date.fromisoformat(v)) for k, v in self._items.items()), key=lambda kv: kv[1])

    def _save(self) -> None:
        """Save the days to count down to."""
        if self.path:
            try:
                _atomic_write(self.path, self._items)
            except Exception:
                logger.warning("could not save countdowns", exc_info=True)
