"""
artemis/tracker.py

Persistent tracker for habits and goals.
State is stored as JSON; all mutations are written atomically via a
temporary file so a crash mid-write never corrupts the state file.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from . import extras

try:  # stdlib on 3.9+, but tzdata may be missing on some Windows installs
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# A relative default path is anchored to the Hestia project root rather
# than Path.resolve()'s implicit cwd — otherwise where the state file lands
# depends on whether the process was launched via `python main.py`,
# `python web_ui.py`, or the Telegram bot subprocess, each of which may have
# a different working directory. Same convention as modules/pluto/config.py
# (db_path) and modules/orpheus/engine.py (_DB_PATH).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PATH = _PROJECT_ROOT / "data" / "artemis_state.json"
_EMPTY_STATE: dict[str, Any] = {"habits": {}, "goals": {}}

_MAX_HABIT_NAME_LEN = 256
_MAX_BREAK_NOTE_LEN = 280
_BREAKS_CAP = 50
_MAX_GOAL_NAME_LEN = 256
_PROGRESS_MIN = 0.0
_PROGRESS_MAX = 1.0

# Per-day completion history. Capped so the JSON
# state file can't grow without bound; ~13 months is plenty for heatmaps and
# correlations. Oldest dates are dropped first.
HISTORY_CAP_DAYS = 400

# Habit grace periods and pauses.
MAX_GRACE_DAYS = 7          # most missed days a streak may survive
_MAX_MILESTONES = 12        # per goal
_MAX_PAUSES = 24            # pause intervals remembered per habit; oldest dropped first

_VALID_PRIORITIES: frozenset[str] = frozenset({"low", "medium", "high"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TrackerError(Exception):
    """Base exception for ArtemisTracker failures."""


class HabitNotFoundError(TrackerError):
    """Raised when an operation targets a habit that does not exist."""


class GoalNotFoundError(TrackerError):
    """Raised when an operation targets a goal that does not exist."""


class StateCorruptedError(TrackerError):
    """Raised when the persisted state cannot be parsed or is structurally invalid."""


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------

class Habit:
    """In-memory representation of a single habit."""

    __slots__ = (
        "name", "streak", "last_done",
        "best_streak", "total_completions", "created_at",
        "history", "history_since", "grace_days", "pauses", "times", "breaks",
    )

    def __init__(
        self,
        name: str,
        streak: int = 0,
        last_done: str = "",
        best_streak: int = 0,
        total_completions: int = 0,
        created_at: str = "",
        history: Optional[list[str]] = None,
        history_since: str = "",
        grace_days: Optional[int] = None,
        pauses: Optional[list] = None,
        times: Optional[list] = None,
        breaks: Optional[list] = None,
    ) -> None:
        """Initialise the ``Habit``.

        Args:
            name (str): Name to use.
            streak (int): How many days in a row. Defaults to ``0``.
            last_done (str): The day on which it was last done. Defaults to ``''``.
            best_streak (int): The longest streak so far. Defaults to ``0``.
            total_completions (int): How often it was done altogether. Defaults to ``0``.
            created_at (str): When it was made. Defaults to ``''``.
            history (Optional[list[str]]): Conversation or value history. Optional.
            history_since (str): From which day on the days are known. Defaults to ``''``.
            grace_days (Optional[int]): How many days may be missed without losing the streak.
                Optional.
            pauses (Optional[list]): The times in which the habit rests. Optional.
            times (Optional[list]): When it was usually done. Optional.
            breaks (Optional[list]): Notes on why streaks ended. Optional.
        """
        self.name = name
        self.streak = streak
        self.last_done = last_done  # ISO date string or ""
        # Guard against legacy/corrupt data where best_streak wasn't
        # persisted yet but the current streak already exceeds it.
        self.best_streak = max(best_streak, streak)
        self.total_completions = total_completions
        self.created_at = created_at or _utc_now()
        # ISO dates of completion, oldest first. Empty for habits that
        # pre-date history recording; ``history_since`` is the first day we
        # can vouch for (days before it are unknown, not "missed").
        self.history: list[str] = _clean_history(history or [])
        self.history_since = history_since
        # Missed days a streak survives; None means "use the tracker's default".
        self.grace_days: Optional[int] = _clean_grace(grace_days)
        # [[start_iso, end_iso_or_""], ...]: the habit is paused on start <= day < end;
        # "" means open-ended.
        self.pauses: list[list[str]] = _clean_pauses(pauses or [])
        # Minute-of-day (local) of recent completions, for smart nudges.
        self.times: list[int] = _clean_times(times or [])
        # [{"date": iso, "streak": n, "note": str}, ...], oldest first; why a streak ended, in the
        # user's own words. Recorded automatically (without a note) when a streak of 2+ days resets.
        self.breaks: list[dict] = _clean_breaks(breaks or [])

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict[str, Any]: The fields by name.
        """
        out: dict[str, Any] = {
            "streak": self.streak,
            "last_done": self.last_done,
            "best_streak": self.best_streak,
            "total_completions": self.total_completions,
            "created_at": self.created_at,
        }
        # Only written once history exists, so untouched state files keep
        # their exact old shape.
        if self.history:
            out["history"] = list(self.history)
            out["history_since"] = self.history_since
        if self.grace_days is not None:
            out["grace_days"] = self.grace_days
        if self.pauses:
            out["pauses"] = [list(p) for p in self.pauses]
        if self.times:
            out["times"] = list(self.times)
        if self.breaks:
            out["breaks"] = [dict(b) for b in self.breaks]
        return out

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "Habit":
        """Build an instance from dict.

        Args:
            name (str): Name to use.
            raw (dict[str, Any]): The saved data.

        Returns:
            'Habit': An instance from dict.
        """
        return cls(
            name=name,
            streak=int(raw.get("streak", 0)),
            last_done=str(raw.get("last_done", "")),
            best_streak=int(raw.get("best_streak", 0)),
            total_completions=int(raw.get("total_completions", 0)),
            created_at=str(raw.get("created_at", "")),
            history=raw.get("history") if isinstance(raw.get("history"), list) else None,
            history_since=str(raw.get("history_since", "") or ""),
            grace_days=raw.get("grace_days"),
            pauses=raw.get("pauses") if isinstance(raw.get("pauses"), list) else None,
            times=raw.get("times") if isinstance(raw.get("times"), list) else None,
            breaks=raw.get("breaks") if isinstance(raw.get("breaks"), list) else None,
        )

    # ------------------------------------------------------------------
    # Business logic
    # ------------------------------------------------------------------

    def _record_history(self, day_iso: str) -> None:
        """Note that the habit was done on a day.

        Args:
            day_iso (str): The day as ``YYYY-MM-DD``.
        """
        if not self.history_since:
            self.history_since = day_iso
        if day_iso not in self.history:
            self.history.append(day_iso)
            self.history = _clean_history(self.history)

    # ------------------------------------------------------------------
    # Pauses and grace periods
    # ------------------------------------------------------------------

    def paused_on(self, day: date) -> bool:
        """Whether the habit was paused on a day.

        Args:
            day (date): The day to use.

        Returns:
            bool: True if the habit was paused on a day, otherwise False.
        """
        iso = day.isoformat()
        return any(start <= iso and (not end or iso < end) for start, end in self.pauses)

    def pause(self, today: date, days: Optional[int] = None) -> bool:
        """Pause from *today* (for *days* days, or until resumed). False if already paused today.

        Args:
            today (date): The day that counts as today.
            days (Optional[int]): For how many days. Optional.

        Returns:
            bool: True if that was done, otherwise False.
        """
        if self.paused_on(today):
            return False
        end = (today + timedelta(days=days)).isoformat() if days else ""
        self.pauses.append([today.isoformat(), end])
        self.pauses = _clean_pauses(self.pauses)
        return True

    def resume(self, today: date) -> bool:
        """End the pause covering *today*, so *today* counts as a normal day. False if not paused.

        Args:
            today (date): The day that counts as today.

        Returns:
            bool: True for yes, False for no.
        """
        iso = today.isoformat()
        for p in self.pauses:
            if p[0] <= iso and (not p[1] or iso < p[1]):
                p[1] = iso
                self.pauses = _clean_pauses(self.pauses)      # a zero-length pause is dropped
                return True
        return False

    def missed_days(self, today: date) -> int:
        """Days strictly between the last completion and *today* that were neither done nor paused.

        Args:
            today (date): The day that counts as today.

        Returns:
            int: Days strictly between the last completion and *today* that were neither done nor
                paused.
        """
        try:
            last = date.fromisoformat(self.last_done)
        except ValueError:
            return 0
        gap = (today - last).days - 1
        return sum(1 for i in range(1, gap + 1) if not self.paused_on(last + timedelta(days=i)))

    def streak_alive(self, today: date, default_grace: int = 0) -> bool:
        """Would completing the habit today continue the streak (rather than restart it)?

        Args:
            today (date): Today's date (injectable for tests).
            default_grace (int): How many days may be missed without losing the streak. Defaults to
                ``0``.

        Returns:
            bool: True for yes, False for no.
        """
        if self.streak <= 0 or not self.last_done:
            return False
        if self.last_done >= today.isoformat():
            return True
        return self.missed_days(today) <= self._grace(default_grace)

    def streak_ends_if_skipped_today(self, today: date, default_grace: int = 0) -> bool:
        """An alive streak that today's skip would break: no grace left, not paused, not done today.

        Args:
            today (date): Today's date (injectable for tests).
            default_grace (int): How many days may be missed without losing the streak. Defaults to
                ``0``.

        Returns:
            bool: True for yes, False for no.
        """
        return (self.streak > 0 and self.last_done < today.isoformat() and not self.paused_on(today)
                and self.streak_alive(today, default_grace)
                and self.missed_days(today) + 1 > self._grace(default_grace))

    def _grace(self, default_grace: int) -> int:
        """How many missed days don't break the streak.

        Args:
            default_grace (int): How many days may be missed without losing the streak.

        Returns:
            int: How many missed days don't break the streak.
        """
        return self.grace_days if self.grace_days is not None else max(0, int(default_grace))

    def window_stats(self, start: date, end: date, today: date) -> tuple[int, int]:
        """(days done, days possible) over start..end inclusive. A day is "possible" only if the
        habit's history covers it and it wasn't paused; today is possible only once done, since
        the day isn't over. (0, 0) when the habit has no history that reaches the window.

        Args:
            start (date): Start of the range.
            end (date): End of the range.
            today (date): Today's date (injectable for tests).

        Returns:
            tuple[int, int]: In this order: ``done`` and ``possible``.
        """
        if self.history_since:
            since = date.fromisoformat(self.history_since)
        elif self.total_completions == 0:
            try:
                since = date.fromisoformat(self.created_at[:10])
            except ValueError:
                return 0, 0
        else:
            return 0, 0                           # completed before history was recorded: unknown
        done_set = set(self.history)
        done = possible = 0
        d = max(start, since)
        while d <= end:
            iso = d.isoformat()
            if not self.paused_on(d) and (d != today or iso in done_set):
                possible += 1
                done += iso in done_set
            d += timedelta(days=1)
        return done, possible

    def complete(self, today: date, default_grace: int = 0, at_minute: Optional[int] = None) -> dict[str, Any]:
        """Mark the habit as completed for *today*, updating the streak,
        best streak, and completion count.

        Rules
        -----
        - Same day  → no-op (idempotent), reports the existing state.
        - Yesterday → extend streak.
        - Missed days → extend if they fit the habit's grace period (``grace_days``, else
          *default_grace*); days the habit was paused never count as missed.
        - Older / never done → reset streak to 1.
        - Completing a paused habit resumes it.

        Args:
            today (date): The day that counts as today.
            default_grace (int): - Missed days → extend if they fit the habit's grace period (``grace_days``,
                else *default_grace*); days the habit was paused never count as missed.
            at_minute (Optional[int]): The minute of the day at which it was done. Optional.

        Returns:
            dict with ``already_done``, ``streak``, ``best_streak``,
            ``is_new_best``, and ``total_completions`` — enough for the
            caller to build a milestone callout without re-reading state.
        """
        today_iso = today.isoformat()
        yesterday_iso = (today - timedelta(days=1)).isoformat()

        if self.last_done == today_iso:
            logger.debug("Habit %r already completed today; no-op.", self.name)
            # Completed before history existed: backfill today so the
            # heatmap doesn't show a done habit as blank.
            self._record_history(today_iso)
            return {
                "already_done": True,
                "streak": self.streak,
                "best_streak": self.best_streak,
                "is_new_best": False,
                "total_completions": self.total_completions,
            }

        resumed = self.resume(today)
        grace_used = 0
        if self.last_done == yesterday_iso:
            self.streak += 1
        elif self.last_done and self.last_done < today_iso and self.streak_alive(today, default_grace):
            grace_used = self.missed_days(today)
            self.streak += 1
        else:
            if self.streak >= 2:
                # A real streak just ended: remember when and how long it was, so "why did I break it" has a home.
                self.breaks = _clean_breaks(self.breaks + [{"date": today_iso, "streak": self.streak, "note": ""}])
            self.streak = 1

        self.last_done = today_iso
        self._record_history(today_iso)
        if at_minute is not None and 0 <= at_minute < 1440:
            self.times = _clean_times(self.times + [at_minute])
        self.total_completions += 1
        is_new_best = self.streak > self.best_streak
        if is_new_best:
            self.best_streak = self.streak

        logger.debug(
            "Habit %r completed. streak=%d best_streak=%d total=%d last_done=%s",
            self.name, self.streak, self.best_streak,
            self.total_completions, self.last_done,
        )
        return {
            "already_done": False,
            "streak": self.streak,
            "best_streak": self.best_streak,
            "is_new_best": is_new_best,
            "total_completions": self.total_completions,
            "grace_used": grace_used,
            "resumed": resumed,
            "broke_streak": self._just_broken(today_iso),
        }

    def _just_broken(self, today_iso: str) -> int:
        """The length of a streak that broke today and hasn't been talked about.

        Args:
            today_iso (str): The present day as text.

        Returns:
            int: The length of a streak that broke today and hasn't been talked about.
        """
        last = self.breaks[-1] if self.breaks else None
        return int(last["streak"]) if last and last["date"] == today_iso and not last["note"] else 0

    def add_break_note(self, note: str, today: date, default_grace: int = 0) -> dict[str, Any]:
        """Attach *note* to the most recent un-noted break from the last 30 days. If there is none but the streak
        has lapsed (missed days beyond the grace period), record the break now with the note. Raises ValueError when
        there is no broken streak to explain.

        Args:
            note (str): Why it was missed.
            today (date): Today's date (injectable for tests).
            default_grace (int): How many days may be missed without losing the streak. Defaults to
                ``0``.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.

        Raises:
            ValueError: If ``not note``.
        """
        note = " ".join(str(note or "").split())[:_MAX_BREAK_NOTE_LEN]
        if not note:
            raise ValueError("What should the note say?")
        cutoff = (today - timedelta(days=30)).isoformat()
        for b in reversed(self.breaks):
            if b["date"] < cutoff:
                break
            if not b["note"]:
                b["note"] = note
                return dict(b)
        if self.streak >= 1 and self.last_done and not self.streak_alive(today, default_grace):
            entry = {"date": today.isoformat(), "streak": self.streak, "note": note}
            self.breaks = _clean_breaks(self.breaks + [entry])
            return dict(entry)
        if self.breaks and self.breaks[-1]["date"] >= cutoff:
            self.breaks[-1]["note"] = note       # re-explaining the latest break replaces the old note
            return dict(self.breaks[-1])
        raise ValueError(f"Your '{self.name}' streak isn't broken, so there's nothing to explain.")

    def consistency_pct(self, today: date) -> float:
        """Percentage of days since this habit was added that it's been
        completed. Unlike ``streak`` (which a single missed day resets
        to zero), this doesn't erase history on a break — it's a
        best-effort figure since ``created_at`` may be absent on habits
        persisted before this field existed, in which case 0.0 is
        returned rather than guessing.

        Args:
            today (date): Today's date (injectable for tests).

        Returns:
            float: Percentage of days since this habit was added that it's been completed.
        """
        if not self.created_at:
            return 0.0
        try:
            created = date.fromisoformat(self.created_at[:10])
        except ValueError:
            return 0.0
        days_tracked = max(1, (today - created).days + 1)
        return round(min(1.0, self.total_completions / days_tracked) * 100, 1)


class Goal:
    """In-memory representation of a single goal."""

    __slots__ = (
        "name", "progress", "completed_at", "status", "created_at", "updated_at",
        "due_date", "priority", "milestones",
    )

    _VALID_STATUSES = frozenset({"active", "completed", "abandoned"})

    def __init__(
        self,
        name: str,
        progress: float = 0.0,
        status: str = "active",
        created_at: str = "",
        updated_at: str = "",
        due_date: Optional[str] = None,
        priority: Optional[str] = None,
        milestones: Optional[list] = None,
        completed_at: Optional[str] = None,
    ) -> None:
        """Initialise the ``Goal``.

        Args:
            name (str): Name to use.
            progress (float): How far it is, from 0 to 1. Defaults to ``0.0``.
            status (str): The state to look for or to set. Defaults to ``'active'``.
            created_at (str): When it was made. Defaults to ``''``.
            updated_at (str): When it was last changed. Defaults to ``''``.
            due_date (Optional[str]): The day by which it should be done. Optional.
            priority (Optional[str]): How urgent it is. Optional.
            milestones (Optional[list]): The steps on the way to the goal. Optional.
            completed_at (Optional[str]): When it was reached, if that is known. Optional.
        """
        self.name = name
        self.progress = progress
        self.status = status
        self.completed_at = completed_at if status == "completed" else None
        self.created_at = created_at or _utc_now()
        self.updated_at = updated_at or _utc_now()
        self.due_date = due_date or None      # ISO date string ("YYYY-MM-DD") or None
        self.priority = priority or None      # one of _VALID_PRIORITIES or None
        # Sub-steps: [{"title", "done"}]. When present, progress follows them.
        self.milestones: list[dict[str, Any]] = _clean_milestones(milestones or [])

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict[str, Any]: The fields by name.
        """
        out: dict[str, Any] = {
            "progress": self.progress,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "due_date": self.due_date,
            "priority": self.priority,
        }
        if self.completed_at:
            out["completed_at"] = self.completed_at
        if self.milestones:
            out["milestones"] = [dict(m) for m in self.milestones]
        return out

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> "Goal":
        """Build an instance from dict.

        Args:
            name (str): Name to use.
            raw (dict[str, Any]): The saved data.

        Returns:
            'Goal': An instance from dict.
        """
        return cls(
            milestones=raw.get("milestones") if isinstance(raw.get("milestones"), list) else None,
            name=name,
            progress=float(raw.get("progress", 0.0)),
            status=str(raw.get("status", "active")),
            created_at=str(raw.get("created_at", "")),
            updated_at=str(raw.get("updated_at", "")),
            due_date=raw.get("due_date") or None,
            priority=raw.get("priority") or None,
            completed_at=raw.get("completed_at"),
        )

    # ------------------------------------------------------------------
    # Business logic
    # ------------------------------------------------------------------

    def update_progress(self, progress: float) -> None:
        """Clamp *progress* to [0, 1] and update the goal.

        Args:
            progress (float): How far it is, from 0 to 1.
        """
        self.progress = max(_PROGRESS_MIN, min(_PROGRESS_MAX, progress))
        self.updated_at = _utc_now()

        if self.progress >= _PROGRESS_MAX:
            if self.status != "completed":
                self.set_status("completed")
        elif self.status == "completed":
            self.set_status("active")

    def set_milestones(self, titles: list[Any]) -> None:
        """Replace the milestones (keeping "done" for titles that survive) and re-derive progress.

        Args:
            titles (list[Any]): The names of the steps.
        """
        done = {m["title"].lower() for m in self.milestones if m["done"]}
        fresh = _clean_milestones(titles)
        for m in fresh:
            if isinstance(m, dict) and m["title"].lower() in done:
                m["done"] = True
        self.milestones = fresh
        self._sync_progress()

    def complete_milestone(self, ref: Any) -> Optional[dict[str, Any]]:
        """Tick a milestone by 1-based number or title fragment; None if nothing matches.

        Args:
            ref (Any): The number or name of the step.

        Returns:
            Optional[dict[str, Any]]: What was collected, with ``str`` keys.
        """
        idx = _match_milestone(self.milestones, ref)
        if idx is None:
            return None
        self.milestones[idx]["done"] = True
        self._sync_progress()
        return self.milestones[idx]

    def _sync_progress(self) -> None:
        """Work out the progress of a goal from its finished steps."""
        if not self.milestones:
            return
        self.update_progress(sum(m["done"] for m in self.milestones) / len(self.milestones))

    def set_status(self, status: str) -> None:
        """Change a goal's state, such as done or given up.

        Args:
            status (str): The state to look for or to set.

        Raises:
            ValueError: If ``status not in self._VALID_STATUSES``.
        """
        if status not in self._VALID_STATUSES:
            raise ValueError(
                f"Invalid status {status!r}. Valid: {self._VALID_STATUSES}"
            )
        self.updated_at = _utc_now()
        if status == "completed":
            if self.status != "completed":
                self.completed_at = self.updated_at
            self.progress = _PROGRESS_MAX
        else:
            self.completed_at = None
        self.status = status

    def days_until_due(self, today: date) -> Optional[int]:
        """Days remaining until ``due_date`` (negative if overdue), or
        ``None`` if no due date is set.

        Args:
            today (date): Today's date (injectable for tests).

        Returns:
            Optional[int]: Days remaining until ``due_date`` (negative if overdue), or ``None`` if
                no due date is set.
        """
        if not self.due_date:
            return None
        try:
            due = date.fromisoformat(self.due_date)
        except ValueError:
            return None
        return (due - today).days


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    """The present time in UTC, as text.

    Returns:
        str: The present time in UTC, as text.
    """
    return datetime.now(timezone.utc).isoformat()


def _clean_history(dates: list[Any]) -> list[str]:
    """Valid, unique ISO dates, oldest first, capped to HISTORY_CAP_DAYS.

    Args:
        dates (list[Any]): The days to tidy.

    Returns:
        list[str]: The cleaned history.
    """
    valid: set[str] = set()
    for item in dates:
        try:
            valid.add(date.fromisoformat(str(item)[:10]).isoformat())
        except ValueError:
            continue
    return sorted(valid)[-HISTORY_CAP_DAYS:]


def _clean_times(values: list[Any]) -> list[int]:
    """Valid minute-of-day ints, newest last, capped.

    Args:
        values (list[Any]): The values.

    Returns:
        list[int]: The cleaned times.
    """
    out: list[int] = []
    for v in values:
        try:
            m = int(v)
        except (TypeError, ValueError):
            continue
        if 0 <= m < 1440:
            out.append(m)
    return out[-extras.TIMES_CAP:]


def _clean_breaks(items: list[Any]) -> list[dict[str, Any]]:
    """[{"date": iso, "streak": int, "note": str}], malformed entries dropped, oldest first, newest 50 kept.

    Args:
        items (list[Any]): Items to work on.

    Returns:
        list[dict[str, Any]]: The cleaned breaks.
    """
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        day = str(it.get("date") or "")[:10]
        try:
            date.fromisoformat(day)
            n = max(0, int(it.get("streak", 0)))
        except (TypeError, ValueError):
            continue
        out.append({"date": day, "streak": n, "note": " ".join(str(it.get("note") or "").split())[:_MAX_BREAK_NOTE_LEN]})
    out.sort(key=lambda b: b["date"])
    return out[-_BREAKS_CAP:]


def _clean_milestones(items: list[Any]) -> list[dict[str, Any]]:
    """[{"title": str, "done": bool}], blank/duplicate titles dropped.

    Args:
        items (list[Any]): Items to work on.

    Returns:
        list[dict[str, Any]]: The cleaned milestones.
    """
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        title = str(it.get("title", "") if isinstance(it, dict) else it).strip()[:120]
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())
        out.append({"title": title, "done": bool(it.get("done")) if isinstance(it, dict) else False})
    return out[:_MAX_MILESTONES]


def _match_milestone(milestones: list[dict[str, Any]], ref: Any) -> Optional[int]:
    """Index of the first not-yet-done milestone matching *ref* (1-based number or title fragment).

    Args:
        milestones (list[dict[str, Any]]): The steps on the way to the goal.
        ref (Any): The number or name of the step.

    Returns:
        Optional[int]: Index of the first not-yet-done milestone matching *ref* (1-based number or
            title fragment). None when there is nothing to give.
    """
    text = str(ref or "").strip().lower()
    if not text or not milestones:
        return None
    if text.isdigit():
        n = int(text) - 1
        return n if 0 <= n < len(milestones) else None
    for i, m in enumerate(milestones):
        if not m["done"] and text in m["title"].lower():
            return i
    for i, m in enumerate(milestones):
        if text in m["title"].lower():
            return i
    return None


def _clean_grace(value: Any) -> Optional[int]:
    """A grace period in whole days within 0..MAX_GRACE_DAYS, or None (use the default).

    Args:
        value (Any): The value to work on.

    Returns:
        Optional[int]: The cleaned grace.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, min(MAX_GRACE_DAYS, int(value)))
    except (TypeError, ValueError):
        return None


def _clean_pauses(pauses: list[Any]) -> list[list[str]]:
    """Valid [start, end] pairs, oldest first; zero-length or inverted pauses are dropped.

    Args:
        pauses (list[Any]): The times in which the habit rests.

    Returns:
        list[list[str]]: The cleaned pauses.
    """
    out: list[list[str]] = []
    for p in pauses:
        try:
            start = date.fromisoformat(str(p[0])[:10]).isoformat()
            end = date.fromisoformat(str(p[1])[:10]).isoformat() if len(p) > 1 and p[1] else ""
        except (ValueError, TypeError, IndexError):
            continue
        if end and end <= start:
            continue
        out.append([start, end])
    return sorted(out)[-_MAX_PAUSES:]


def _load_tz(name: str):
    """Load a time zone; UTC when the name is unknown.

    Args:
        name (str): Name to use.

    Returns:
        A time zone.
    """
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name or "UTC")
        except Exception:
            logger.warning("Unknown timezone %r; using UTC.", name)
    return timezone.utc


def _validate_name(name: str, max_len: int, label: str) -> None:
    """Refuse an empty or overlong name.

    Args:
        name (str): Name to use.
        max_len (int): How many characters at most.
        label (str): Label text.

    Raises:
        ValueError: If ``len(name) > max_len``.
    """
    if not name or not name.strip():
        raise ValueError(f"{label} name must be a non-empty string.")
    if len(name) > max_len:
        raise ValueError(f"{label} name exceeds maximum length of {max_len}.")


def _validate_due_date(due_date: Optional[str]) -> Optional[str]:
    """Return a normalised ISO date string, or None. Raises ValueError if unparsable.

    Args:
        due_date (Optional[str]): The day by which it should be done.

    Returns:
        Optional[str]: A normalised ISO date string.

    Raises:
        ValueError: When the wrapped operation fails.
    """
    if due_date is None:
        return None
    try:
        return date.fromisoformat(str(due_date)).isoformat()
    except ValueError as exc:
        raise ValueError(
            f"due_date must be an ISO date (YYYY-MM-DD), got {due_date!r}."
        ) from exc


def _validate_priority(priority: Optional[str]) -> Optional[str]:
    """Return a normalised priority string, or None. Raises ValueError if invalid.

    Args:
        priority (Optional[str]): How urgent it is.

    Returns:
        Optional[str]: A normalised priority string.

    Raises:
        ValueError: If ``key not in _VALID_PRIORITIES``.
    """
    if priority is None:
        return None
    key = str(priority).strip().lower()
    if key not in _VALID_PRIORITIES:
        raise ValueError(
            f"priority must be one of {sorted(_VALID_PRIORITIES)}, got {priority!r}."
        )
    return key


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class ArtemisTracker:
    """
    Persistent, thread-safe tracker for habits and goals.

    All state is stored in a single JSON file. Writes are atomic: data is
    first written to a sibling temp file, then renamed over the target path.
    This ensures the state file is never left in a partial state after a
    crash or power loss.

    Parameters
    ----------
    path:
        Path to the JSON state file.
    timezone_name:
        IANA zone used to read the clock for completion times and focus sessions.
    default_grace_days:
        Missed days a habit's streak survives unless that habit sets its own.
        0 (the default) keeps the strict "miss a day and it resets" behaviour.
    """

    def __init__(self, path: str | Path = _DEFAULT_PATH, default_grace_days: int = 0,
                 timezone_name: str = "UTC") -> None:
        """Initialise the ``ArtemisTracker``.

        Args:
            path (str | Path): Path to the JSON state file. Defaults to ``_DEFAULT_PATH``.
            default_grace_days (int): Missed days a habit's streak survives unless that habit sets its own. 0
                (the default) keeps the strict "miss a day and it resets" behaviour.
            timezone_name (str): IANA zone used to read the clock for completion times and focus sessions.
                Defaults to ``'UTC'``.
        """
        self.default_grace_days = _clean_grace(default_grace_days) or 0
        self.tz = _load_tz(timezone_name)
        raw_path = Path(path)
        if raw_path.is_absolute():
            self._path = raw_path
        else:
            # Anchor relative paths (including any custom one a caller
            # passes in) to the project root instead of cwd — see the
            # note on _DEFAULT_PATH above.
            self._path = (_PROJECT_ROOT / raw_path).resolve()
        self._lock = threading.Lock()
        self._ensure_state_file()
        logger.info("ArtemisTracker initialised (path=%s)", self._path)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _ensure_state_file(self) -> None:
        """Create the state file and its parent directories if absent."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._write_raw(_EMPTY_STATE)
            logger.debug("Created new state file at %s", self._path)

    # ------------------------------------------------------------------
    # Persistence (private)
    # ------------------------------------------------------------------

    def _read_raw(self) -> dict[str, Any]:
        """Read and parse the state file.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.

        Raises:
            StateCorruptedError: If the file cannot be parsed or is missing required top-level keys.
        """
        try:
            text = self._path.read_text(encoding="utf-8")
            data: dict[str, Any] = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StateCorruptedError(
                f"State file {self._path} contains invalid JSON: {exc}"
            ) from exc
        except OSError as exc:
            raise TrackerError(
                f"Cannot read state file {self._path}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise StateCorruptedError("State file root must be a JSON object.")

        data.setdefault("habits", {})
        data.setdefault("goals", {})
        return data

    def _write_raw(self, data: dict[str, Any]) -> None:
        """Atomically write *data* to the state file.

        Writes to a temporary file in the same directory, then renames it
        over the target.  The rename is atomic on POSIX systems.

        Args:
            data (dict[str, Any]): Everything to save.

        Raises:
            TrackerError: When the wrapped operation fails.
        """
        parent = self._path.parent
        try:
            fd, tmp_path = tempfile.mkstemp(dir=parent, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
            except Exception:
                os.unlink(tmp_path)
                raise
            os.replace(tmp_path, self._path)
        except OSError as exc:
            raise TrackerError(
                f"Cannot write state file {self._path}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Habits – public API
    # ------------------------------------------------------------------

    def add_habit(self, name: str) -> None:
        """Register a new habit.  Silently no-ops if the habit already exists.

        Args:
            name (str): Raises: ValueError: If *name* is empty or too long.

        Raises:
            ValueError: If *name* is empty or too long.
        """
        _validate_name(name, _MAX_HABIT_NAME_LEN, "Habit")

        with self._lock:
            data = self._read_raw()
            if name in data["habits"]:
                logger.debug("Habit %r already exists; skipping.", name)
                return
            habit = Habit(name=name, created_at=self.now().isoformat())
            data["habits"][name] = habit.to_dict()
            self._write_raw(data)

        logger.info("Habit added: %r", name)

    def now(self) -> datetime:
        """The current moment in the tracker's timezone.

        Returns:
            datetime: The current moment in the tracker's timezone.
        """
        return datetime.now(self.tz)

    def today(self) -> date:
        """Today's date where you are. Habits used to be dated in UTC, which put anything ticked off before
        5:30 AM in India on the previous day.

        Returns:
            date: The local date.
        """
        return self.now().date()

    def complete_habit(self, name: str, today: Optional[date] = None,
                       at: Optional[datetime] = None) -> dict[str, Any]:
        """Mark *name* as completed for today (or an injected *today* for testing).

        Args:
            name (str): The name.
            today (Optional[date]): The day that counts as today. Optional.
            at (Optional[datetime]): When it was done; now when left out.

        Returns:
            The milestone dict from ``Habit.complete()`` — ``already_done``,
            ``streak``, ``best_streak``, ``is_new_best``, ``total_completions``.

        Raises:
            ValueError: If *name* is empty.
            HabitNotFoundError: If the habit does not exist.
        """
        _validate_name(name, _MAX_HABIT_NAME_LEN, "Habit")
        effective_today = today or self.today()
        # Time of day is only recorded for a real, live completion (or an explicit *at*), so a
        # back-dated or test completion never skews the "usually done by" estimate.
        if at is None and today is None:
            at = self.now()
        at_minute = None
        if at is not None:
            local = at.astimezone(self.tz) if at.tzinfo else at
            at_minute = local.hour * 60 + local.minute

        with self._lock:
            data = self._read_raw()
            raw = data["habits"].get(name)
            if raw is None:
                raise HabitNotFoundError(
                    f"Habit {name!r} not found. Add it first with add_habit()."
                )
            habit = Habit.from_dict(name, raw)
            result = habit.complete(effective_today, self.default_grace_days, at_minute)
            data["habits"][name] = habit.to_dict()
            self._write_raw(data)

        return result

    # -- grace periods, pauses, weekly review ------

    def _mutate_habit(self, name: str, fn) -> Any:
        """Change a habit and save it, with nobody else writing in between.

        Args:
            name (str): Name to use.
            fn: Function to call.

        Returns:
            Any: What came out of it.

        Raises:
            HabitNotFoundError: If ``raw is None``.
        """
        _validate_name(name, _MAX_HABIT_NAME_LEN, "Habit")
        with self._lock:
            data = self._read_raw()
            raw = data["habits"].get(name)
            if raw is None:
                raise HabitNotFoundError(f"Habit {name!r} not found.")
            habit = Habit.from_dict(name, raw)
            result = fn(habit)
            data["habits"][name] = habit.to_dict()
            self._write_raw(data)
        return result

    def set_habit_grace(self, name: str, days: Optional[int]) -> Optional[int]:
        """Set how many missed days *name*'s streak survives (0 = strict; None = use the default).
        Returns the value stored. Raises ValueError outside 0..MAX_GRACE_DAYS.

        Args:
            name (str): The name.
            days (Optional[int]): Number of days.

        Returns:
            Optional[int]: The value stored.

        Raises:
            ValueError: If ``days is not None and (isinstance(days, bool) or not 0 <= int(days) ...``.
        """
        if days is not None and (isinstance(days, bool) or not 0 <= int(days) <= MAX_GRACE_DAYS):
            raise ValueError(f"Grace period must be between 0 and {MAX_GRACE_DAYS} days.")
        value = None if days is None else int(days)

        def apply(h: Habit) -> Optional[int]:
            """Set the habit's grace days.

            Args:
                h (Habit): The habit.

            Returns:
                Optional[int]: The number.
            """
            h.grace_days = value
            return value
        return self._mutate_habit(name, apply)

    def pause_habit(self, name: str, days: Optional[int] = None, today: Optional[date] = None) -> dict[str, Any]:
        """Pause *name* from today for *days* days, or until it is resumed. Streak survives the break.

        Args:
            name (str): The name.
            days (Optional[int]): For how many days. Optional.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.

        Raises:
            ValueError: If ``days is not None and (not 1 <= int(days) <= 365)``.
        """
        if days is not None and not 1 <= int(days) <= 365:
            raise ValueError("A pause must last between 1 and 365 days.")
        t = today or self.today()

        def apply(h: Habit) -> dict[str, Any]:
            """Begin the pause and say until when.

            Args:
                h (Habit): The habit.

            Returns:
                dict[str, Any]: A dictionary with ``already_paused``, ``until`` and ``streak``.
            """
            changed = h.pause(t, int(days) if days else None)
            end = next((p[1] for p in h.pauses if p[0] <= t.isoformat() and (not p[1] or t.isoformat() < p[1])), "")
            return {"already_paused": not changed, "until": end or None, "streak": h.streak}
        return self._mutate_habit(name, apply)

    def resume_habit(self, name: str, today: Optional[date] = None) -> dict[str, Any]:
        """End a habit's pause.

        Args:
            name (str): Name to use.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.
        """
        t = today or self.today()

        def apply(h: Habit) -> dict[str, Any]:
            """End the pause.

            Args:
                h (Habit): The habit.

            Returns:
                dict[str, Any]: A dictionary with ``was_paused`` and ``streak``.
            """
            return {"was_paused": h.resume(t), "streak": h.streak}
        return self._mutate_habit(name, apply)

    def weekly_review(self, today: Optional[date] = None, days: int = 7) -> dict[str, Any]:
        """Consistency over the last *days* days against the *days* before. Paused days and
        days before a habit's history begins are left out of the denominator rather than counted
        as misses; a habit with no usable history is listed with ``pct`` None.

        Args:
            today (Optional[date]): Today's date (injectable for tests). Optional.
            days (int): How many days to look at. Defaults to ``7``.

        Returns:
            dict[str, Any]: A dictionary with ``start``, ``end``, ``habits``, ``overall_pct``,
                ``strongest`` and ``weakest``.
        """
        t = today or self.today()
        start, prev_end = t - timedelta(days=days - 1), t - timedelta(days=days)
        prev_start = prev_end - timedelta(days=days - 1)
        rows, tot_done, tot_poss = [], 0, 0
        for name, h in self.get_habits().items():
            done, poss = h.window_stats(start, t, t)
            pdone, pposs = h.window_stats(prev_start, prev_end, t)
            rows.append({
                "name": name, "done": done, "possible": poss,
                "pct": round(done / poss * 100) if poss else None,
                "prev_pct": round(pdone / pposs * 100) if pposs >= 3 else None,
                "streak": h.streak, "paused": h.paused_on(t),
            })
            tot_done, tot_poss = tot_done + done, tot_poss + poss
        scored = [r for r in rows if r["pct"] is not None]
        return {
            "start": start.isoformat(), "end": t.isoformat(), "habits": rows,
            "overall_pct": round(tot_done / tot_poss * 100) if tot_poss else None,
            "strongest": max(scored, key=lambda r: (r["pct"], r["done"]))["name"] if scored else None,
            "weakest": min(scored, key=lambda r: (r["pct"], r["done"]))["name"] if len(scored) > 1 else None,
        }

    def note_streak_break(self, name: str, note: str, today: Optional[date] = None) -> dict[str, Any]:
        """Record why *name*'s streak broke. Raises HabitNotFoundError, or ValueError when there is no
        broken streak (or no note).

        Args:
            name (str): Record why *name*'s streak broke.
            note (str): Note text.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.
        """
        t = today or self.today()
        return self._mutate_habit(name, lambda h: h.add_break_note(note, t, self.default_grace_days))

    def streak_breaks(self, name: Optional[str] = None, limit: int = 10) -> list[dict[str, Any]]:
        """Recorded streak breaks, newest first: [{"habit", "date", "streak", "note"}].

        Args:
            name (Optional[str]): Name to use. Optional.
            limit (int): Maximum number of items to return. Defaults to ``10``.

        Returns:
            list[dict[str, Any]]: Recorded streak breaks, newest first: [{"habit", "date", "streak",
                "note"}].
        """
        rows = []
        for hname, h in self.get_habits().items():
            if name and hname != name:
                continue
            rows += [dict(b, habit=hname) for b in h.breaks]
        rows.sort(key=lambda r: r["date"], reverse=True)
        return rows[:max(1, int(limit))]

    def remove_habit(self, name: str) -> None:
        """Delete a habit permanently.

        Args:
            name (str): Name to use.

        Raises:
            HabitNotFoundError: If the habit does not exist.
        """
        _validate_name(name, _MAX_HABIT_NAME_LEN, "Habit")

        with self._lock:
            data = self._read_raw()
            if name not in data["habits"]:
                raise HabitNotFoundError(f"Habit {name!r} not found.")
            del data["habits"][name]
            self._write_raw(data)

        logger.info("Habit removed: %r", name)

    def get_habits(self) -> dict[str, Habit]:
        """Return all habits as ``{name: Habit}``.

        Returns:
            dict[str, Habit]: All habits as ``{name.
        """
        with self._lock:
            data = self._read_raw()
        return {
            name: Habit.from_dict(name, raw)
            for name, raw in data["habits"].items()
        }

    def habit_history(self) -> dict[str, dict[str, Any]]:
        """Read-only per-habit completion history for correlations/heatmaps.

        ``{name: {"dates": [iso, ...], "since": iso-or-"", "streak": int,
        "last_done": iso-or-"", "paused": bool, "ends_if_skipped_today": bool}}``. Habits with no recorded history are
        still listed (empty ``dates``) so callers can say "not enough data
        yet" rather than silently omitting them.

        Returns:
            dict[str, dict[str, Any]]: What was collected, with ``str`` keys.
        """
        with self._lock:
            raw = self._read_raw()
        out: dict[str, dict[str, Any]] = {}
        for name, blob in raw.get("habits", {}).items():
            h = Habit.from_dict(name, blob)
            out[name] = {
                "dates": list(h.history), "since": h.history_since,
                "streak": h.streak, "last_done": h.last_done,
                "paused": h.paused_on(self.today()),
                "ends_if_skipped_today": h.streak_ends_if_skipped_today(self.today(), self.default_grace_days),
            }
        return out

    def get_habit(self, name: str) -> Habit:
        """Return a single habit by name.

        Args:
            name (str): Name to use.

        Returns:
            Habit: A single habit by name.

        Raises:
            HabitNotFoundError: If the habit does not exist.
        """
        _validate_name(name, _MAX_HABIT_NAME_LEN, "Habit")
        with self._lock:
            data = self._read_raw()
        raw = data["habits"].get(name)
        if raw is None:
            raise HabitNotFoundError(f"Habit {name!r} not found.")
        return Habit.from_dict(name, raw)

    # ------------------------------------------------------------------
    # Goals – public API
    # ------------------------------------------------------------------

    def add_goal(
        self,
        name: str,
        due_date: Optional[str] = None,
        priority: Optional[str] = None,
        milestones: Optional[list[str]] = None,
    ) -> None:
        """Register a new goal.  Silently no-ops if the goal already exists
        (its due_date/priority are left untouched — use
        ``set_goal_metadata()`` to change an existing goal).

        Args:
            name (str): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO date, or
                *priority* isn't one of the accepted values.
            due_date (Optional[str]): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO
                date, or *priority* isn't one of the accepted values. Optional.
            priority (Optional[str]): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO
                date, or *priority* isn't one of the accepted values. Optional.
            milestones (Optional[list[str]]): The steps on the way to the goal. Optional.

        Raises:
            ValueError: If *name* is empty/too long, *due_date* isn't an ISO date, or *priority* isn't one of
                the accepted values.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        due_date = _validate_due_date(due_date)
        priority = _validate_priority(priority)

        with self._lock:
            data = self._read_raw()
            if name in data["goals"]:
                logger.debug("Goal %r already exists; skipping.", name)
                return
            goal = Goal(name=name, due_date=due_date, priority=priority, milestones=milestones)
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)

        logger.info("Goal added: %r (due_date=%s, priority=%s)", name, due_date, priority)

    def update_goal(self, name: str, progress: float) -> None:
        """Set *progress* (0.0 – 1.0) for *name*, auto-completing at 1.0.

        Args:
            name (str): The name.
            progress (float): How far it is, from 0 to 1.

        Raises:
            ValueError: If *name* is empty or *progress* is not a finite number.
            GoalNotFoundError: If the goal does not exist.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        if not isinstance(progress, (int, float)) or not (
            _PROGRESS_MIN <= float(progress) <= _PROGRESS_MAX
        ):
            raise ValueError(
                f"progress must be a number between {_PROGRESS_MIN} and {_PROGRESS_MAX}."
            )

        with self._lock:
            data = self._read_raw()
            raw = data["goals"].get(name)
            if raw is None:
                raise GoalNotFoundError(
                    f"Goal {name!r} not found. Add it first with add_goal()."
                )
            goal = Goal.from_dict(name, raw)
            goal.update_progress(float(progress))
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)

        logger.debug("Goal %r updated: progress=%.2f", name, progress)

    def set_goal_status(self, name: str, status: str) -> None:
        """Manually set the status of a goal (``active``, ``completed``, ``abandoned``).

        Args:
            name (str): Name to use.
            status (str): ValueError: If *status* is not one of the accepted values.

        Raises:
            GoalNotFoundError: If the goal does not exist.
            ValueError: If *status* is not one of the accepted values.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")

        with self._lock:
            data = self._read_raw()
            raw = data["goals"].get(name)
            if raw is None:
                raise GoalNotFoundError(f"Goal {name!r} not found.")
            goal = Goal.from_dict(name, raw)
            goal.set_status(status)
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)

        logger.info("Goal %r status set to %r.", name, status)

    def set_goal_metadata(
        self,
        name: str,
        due_date: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> None:
        """Update ``due_date`` and/or ``priority`` on an existing goal. Pass
        ``None`` (the default) for a field to leave it as-is — there's no
        way to clear a value once set, matching ``update_goal()``'s
        no-partial-clear semantics. A call with both fields ``None`` is a
        no-op.

        Args:
            name (str): Name to use.
            due_date (Optional[str]): The day by which it should be done. Optional.
            priority (Optional[str]): How urgent it is. Optional.

        Raises:
            GoalNotFoundError: If the goal does not exist.
            ValueError: If *due_date* isn't an ISO date or *priority* is invalid.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        due_date = _validate_due_date(due_date)
        priority = _validate_priority(priority)
        if due_date is None and priority is None:
            return

        with self._lock:
            data = self._read_raw()
            raw = data["goals"].get(name)
            if raw is None:
                raise GoalNotFoundError(f"Goal {name!r} not found.")
            goal = Goal.from_dict(name, raw)
            if due_date is not None:
                goal.due_date = due_date
            if priority is not None:
                goal.priority = priority
            goal.updated_at = _utc_now()
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)

        logger.info("Goal %r metadata updated (due_date=%s, priority=%s).", name, due_date, priority)

    def get_at_risk_goals(
        self,
        days_threshold: int = 7,
        progress_threshold: float = 0.5,
        today: Optional[date] = None,
    ) -> dict[str, Goal]:
        """Return active goals that are due within *days_threshold* days
        (including already overdue ones) and below *progress_threshold*
        progress. Goals without a ``due_date`` are never at risk — there's
        nothing to measure them against.

        Args:
            days_threshold (int): How close the date must be, in days. Defaults to ``7``.
            progress_threshold (float): How far a goal must be to count as safe. Defaults to
                ``0.5``.
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            dict[str, Goal]: Active goals that are due within *days_threshold* days (including
                already overdue ones) and below *progress_threshold* progress.
        """
        effective_today = today or self.today()
        at_risk: dict[str, Goal] = {}
        for name, goal in self.get_goals().items():
            if goal.status != "active":
                continue
            days_left = goal.days_until_due(effective_today)
            if days_left is None:
                continue
            if days_left <= days_threshold and goal.progress < progress_threshold:
                at_risk[name] = goal
        return at_risk

    # -- milestones ----------------------------------------

    def set_goal_milestones(self, name: str, titles: list[str]) -> list[dict[str, Any]]:
        """Replace *name*'s milestones; progress is re-derived from them.

        Args:
            name (str): The name.
            titles (list[str]): The names of the steps.

        Returns:
            list[dict[str, Any]]: The entries, each a ``dict``.

        Raises:
            GoalNotFoundError: If ``raw is None``.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        with self._lock:
            data = self._read_raw()
            raw = data["goals"].get(name)
            if raw is None:
                raise GoalNotFoundError(f"Goal {name!r} not found.")
            goal = Goal.from_dict(name, raw)
            goal.set_milestones(titles)
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)
        return goal.milestones

    def complete_goal_milestone(self, name: str, ref: Any) -> Optional[dict[str, Any]]:
        """Tick a milestone (1-based number or title fragment). None when *ref* matches nothing.

        Args:
            name (str): Name to use.
            ref (Any): None when *ref* matches nothing.

        Returns:
            Optional[dict[str, Any]]: A dictionary with ``title``, ``done``, ``total``, ``progress``
                and ``goal_completed``. None if ``hit is None``.

        Raises:
            GoalNotFoundError: If ``raw is None``.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        with self._lock:
            data = self._read_raw()
            raw = data["goals"].get(name)
            if raw is None:
                raise GoalNotFoundError(f"Goal {name!r} not found.")
            goal = Goal.from_dict(name, raw)
            hit = goal.complete_milestone(ref)
            if hit is None:
                return None
            data["goals"][name] = goal.to_dict()
            self._write_raw(data)
        done = sum(m["done"] for m in goal.milestones)
        return {"title": hit["title"], "done": done, "total": len(goal.milestones),
                "progress": goal.progress, "goal_completed": goal.status == "completed"}

    def remove_goal(self, name: str) -> None:
        """Delete a goal permanently.

        Args:
            name (str): Name to use.

        Raises:
            GoalNotFoundError: If the goal does not exist.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")

        with self._lock:
            data = self._read_raw()
            if name not in data["goals"]:
                raise GoalNotFoundError(f"Goal {name!r} not found.")
            del data["goals"][name]
            self._write_raw(data)

        logger.info("Goal removed: %r", name)

    def get_goals(self) -> dict[str, Goal]:
        """Return all goals as ``{name: Goal}``.

        Returns:
            dict[str, Goal]: All goals as ``{name.
        """
        with self._lock:
            data = self._read_raw()
        return {
            name: Goal.from_dict(name, raw)
            for name, raw in data["goals"].items()
        }

    def get_goal(self, name: str) -> Goal:
        """Return a single goal by name.

        Args:
            name (str): Name to use.

        Returns:
            Goal: A single goal by name.

        Raises:
            GoalNotFoundError: If the goal does not exist.
        """
        _validate_name(name, _MAX_GOAL_NAME_LEN, "Goal")
        with self._lock:
            data = self._read_raw()
        raw = data["goals"].get(name)
        if raw is None:
            raise GoalNotFoundError(f"Goal {name!r} not found.")
        return Goal.from_dict(name, raw)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    # -- generic state access (focus, badges, nudges) -------------------

    def _update_state(self, fn: Callable[[dict[str, Any]], Any]) -> Any:
        """Run *fn(data)* under the lock and persist the result.

        Args:
            fn (Callable[[dict[str, Any]], Any]): Function to call.

        Returns:
            Any: What came out of it.
        """
        with self._lock:
            data = self._read_raw()
            result = fn(data)
            self._write_raw(data)
        return result

    def _peek_state(self) -> dict[str, Any]:
        """Read the saved state without changing it.

        Returns:
            dict[str, Any]: The saved state without changing it.
        """
        with self._lock:
            return self._read_raw()

    # -- focus sessions / Pomodoro --------------------------------

    def start_focus(self, minutes: int = extras.DEFAULT_FOCUS_MINUTES, task: str = "",
                    now: Optional[datetime] = None) -> dict[str, Any]:
        """Start a focus session. Raises ValueError on a bad length or if one is already running.

        Args:
            minutes (int): Duration in minutes. Defaults to ``extras.DEFAULT_FOCUS_MINUTES``.
            task (str): What you want to work on. Defaults to ``''``.
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.

        Raises:
            ValueError: If ``isinstance(minutes, bool) or not 1 <= int(minutes) <= extras.MAX_FO...``.
        """
        if isinstance(minutes, bool) or not 1 <= int(minutes) <= extras.MAX_FOCUS_MINUTES:
            raise ValueError(f"A focus session must be 1 to {extras.MAX_FOCUS_MINUTES} minutes.")
        moment = now or self.now()

        def apply(data: dict[str, Any]) -> dict[str, Any]:
            """Begin the session, unless one runs.

            Args:
                data (dict[str, Any]): Input data.

            Returns:
                dict[str, Any]: What was collected, with ``str`` keys.

            Raises:
                ValueError: If ``focus.get('active')``.
            """
            focus = data.setdefault("focus", {})
            if focus.get("active"):
                raise ValueError("A focus session is already running.")
            return extras.focus_start(focus, moment, int(minutes), task)
        return self._update_state(apply)

    def stop_focus(self, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """End the running session and log it; None when nothing was running.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[dict[str, Any]]: What was collected, with ``str`` keys.
        """
        moment = now or self.now()
        return self._update_state(lambda d: extras.focus_finish(d.setdefault("focus", {}), moment))

    def active_focus(self, now: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """The running session with ``remaining`` minutes added, or None.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            Optional[dict[str, Any]]: The running session with ``remaining`` minutes added, or None.
        """
        active = self._peek_state().get("focus", {}).get("active")
        if not active:
            return None
        return {**active, "remaining": extras.focus_remaining(active, now or self.now())}

    def completed_focus_today(self, now: Optional[datetime] = None) -> int:
        """Finished focus sessions that started today (local), for the long-break rule.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.

        Returns:
            int: Finished focus sessions that started today (local), for the long-break rule.
        """
        today = (now or self.now()).astimezone(self.tz).date().isoformat()
        sessions = self._peek_state().get("focus", {}).get("sessions", [])
        return sum(1 for s in sessions if s.get("completed") and str(s.get("start", ""))[:10] == today)

    def focus_stats(self, now: Optional[datetime] = None, days: int = 7) -> dict[str, Any]:
        """Add up your focus time of the last days.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.
            days (int): Number of days. Defaults to ``7``.

        Returns:
            dict[str, Any]: Your focus time of the last days.
        """
        return extras.focus_stats(self._peek_state().get("focus", {}), now or self.now(), days)

    # -- badges ---------------------------------------------------

    def earned_badges(self) -> dict[str, str]:
        """{badge id: ISO date earned}.

        Returns:
            dict[str, str]: What was collected, with ``str`` keys.
        """
        return dict(self._peek_state().get("badges", {}))

    def award_badges(self, today: Optional[date] = None) -> list[str]:
        """Record any newly earned badges and return their ids (empty when nothing is new).

        Args:
            today (Optional[date]): Today's date (injectable for tests). Optional.

        Returns:
            list[str]: The entries, each a ``str``.
        """
        stamp = (today or self.today()).isoformat()

        def apply(data: dict[str, Any]) -> list[str]:
            """Give every badge that is earned and wasn't given yet.

            Args:
                data (dict[str, Any]): Input data.

            Returns:
                list[str]: Every badge that is earned and wasn't given yet.
            """
            habits = {n: Habit.from_dict(n, r) for n, r in data["habits"].items()}
            goals = {n: Goal.from_dict(n, r) for n, r in data["goals"].items()}
            earned = extras.evaluate_badges(habits, goals, data.get("focus", {}))
            have = data.setdefault("badges", {})
            new = [b for b in extras.BADGES if b in earned and b not in have]
            for b in new:
                have[b] = stamp
            return new
        return self._update_state(apply)

    # -- smart nudges ---------------------------------------------

    def habits_due_for_nudge(self, now: Optional[datetime] = None, lateness_minutes: int = 60,
                             day_end_minute: int = 22 * 60) -> list[dict[str, Any]]:
        """Habits usually logged by a certain time that haven't been today, and haven't been
        nudged today. A habit is due once *lateness_minutes* have passed its usual time;
        nothing is due after *day_end_minute*. Paused habits are skipped.

        Args:
            now (Optional[datetime]): Current time (injectable for tests). Optional.
            lateness_minutes (int): A habit is due once *lateness_minutes* have passed its usual time; nothing
                is due after *day_end_minute*. Defaults to ``60``.
            day_end_minute (int): A habit is due once *lateness_minutes* have passed its usual time; nothing
                is due after *day_end_minute*. Defaults to ``22 * 60``.

        Returns:
            list[dict[str, Any]]: Habits usually logged by a certain time that haven't been today,
                and haven't been nudged today.
        """
        moment = (now or self.now()).astimezone(self.tz)
        today_local = moment.date()
        minute_now = moment.hour * 60 + moment.minute
        if minute_now >= day_end_minute:
            return []
        data = self._peek_state()
        nudged = data.get("nudges", {})
        due = []
        for name, raw in data["habits"].items():
            h = Habit.from_dict(name, raw)
            typical = extras.typical_minute(h.times)
            if typical is None or h.paused_on(today_local):
                continue
            if h.last_done == today_local.isoformat():
                continue
            if nudged.get(name) == today_local.isoformat():
                continue
            if minute_now >= typical + lateness_minutes:
                due.append({"name": name, "typical_minute": typical, "streak": h.streak})
        return due

    def mark_nudged(self, name: str, today: Optional[date] = None) -> None:
        """Note that you were reminded of a habit today, so that it happens once.

        Args:
            name (str): Name to use.
            today (Optional[date]): Today's date (injectable for tests). Optional.
        """
        day = (today or self.now().date()).isoformat()
        self._update_state(lambda d: d.setdefault("nudges", {}).__setitem__(name, day))

    def summary(self) -> dict[str, Any]:
        """Return a lightweight summary suitable for logging or a status API.

        Returns:
            dict[str, Any]: A dictionary with ``total_habits``, ``top_streak``, ``total_goals``,
                ``active_goals`` and ``completed_goals``.
        """
        with self._lock:
            data = self._read_raw()

        habits = data["habits"]
        goals = data["goals"]

        active_goals = sum(
            1 for g in goals.values() if g.get("status") == "active"
        )
        completed_goals = sum(
            1 for g in goals.values() if g.get("status") == "completed"
        )
        top_streak = max(
            (h.get("streak", 0) for h in habits.values()), default=0
        )

        return {
            "total_habits": len(habits),
            "top_streak": top_streak,
            "total_goals": len(goals),
            "active_goals": active_goals,
            "completed_goals": completed_goals,
        }
