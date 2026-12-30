"""
modules/apollo/schedule.py

Pure timing logic for Apollo's proactive features.
Nothing here reads the clock or the database: callers pass ``now`` and the
persisted state in, and get a decision (and the new state) back.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Optional

DEFAULT_WATER_GOAL_ML = 2000.0


def parse_hhmm(text: Any, default_min: int) -> int:
    """'07:30' -> 450. Falls back to *default_min* on anything malformed.

    Args:
        text (Any): The text to work on.
        default_min (int): Falls back to *default_min* on anything malformed.

    Returns:
        int: The parsed hhmm.
    """
    try:
        h, m = str(text).strip().split(":")
        h, m = int(h), int(m)
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h * 60 + m
    except (ValueError, AttributeError):
        pass
    return default_min


def expected_fraction(now_min: int, wake_min: int, sleep_min: int) -> float:
    """Fraction of the daily target expected by *now_min* (linear over the
    waking window; 0 before waking, 1 after bedtime).

    Args:
        now_min (int): The present minute of the day.
        wake_min (int): The minute of the day at which you get up.
        sleep_min (int): The minute of the day at which you go to bed.

    Returns:
        float: Fraction of the daily target expected by *now_min* (linear over the waking window; 0
            before waking, 1 after bedtime).
    """
    if sleep_min == wake_min:
        raise ValueError("Wake and bed times must differ")
    if sleep_min < wake_min:
        if now_min <= sleep_min:
            now_min += 1440
        sleep_min += 1440
    if now_min <= wake_min:
        return 0.0
    if now_min >= sleep_min:
        return 1.0
    return (now_min - wake_min) / (sleep_min - wake_min)


def hydration_status(
    total_ml: float, goal_ml: float, now_min: int, wake_min: int, sleep_min: int
) -> dict[str, Any]:
    """Actual intake vs the pace needed to reach *goal_ml* by bedtime.

    Args:
        total_ml (float): How much you drank, in millilitres.
        goal_ml (float): How much you want to drink in a day, in millilitres.
        now_min (int): The present minute of the day.
        wake_min (int): The minute of the day at which you get up.
        sleep_min (int): The minute of the day at which you go to bed.

    Returns:
        dict[str, Any]: A dictionary with ``total_ml``, ``goal_ml``, ``expected_ml``, ``behind_ml``,
            ``ahead_ml``, ``fraction_of_day`` and ``phase``.
    """
    duration = (sleep_min - wake_min) % 1440
    phase = "active" if (now_min - wake_min) % 1440 < duration else "quiet"
    frac = expected_fraction(now_min, wake_min, sleep_min)
    expected = goal_ml * frac
    return {
        "total_ml": total_ml,
        "goal_ml": goal_ml,
        "expected_ml": expected,
        "behind_ml": max(0.0, expected - total_ml),
        "ahead_ml": max(0.0, total_ml - expected),
        "fraction_of_day": frac,
        "phase": phase,
    }


def nudge_decision(
    status: dict[str, Any],
    state: dict[str, Any],
    now: datetime,
    *,
    threshold_ml: float = 400.0,
    cooldown_min: int = 90,
    daily_cap: int = 4,
) -> tuple[bool, str, dict[str, Any]]:
    """Should we nudge now? Returns (send, reason, new_state).

    Only nudges when the user is *behind* pace by at least ``threshold_ml``,
    inside waking hours (quiet hours never nudge), no more than ``daily_cap``
    per day, and not within ``cooldown_min`` of the previous nudge.

    Args:
        status (dict[str, Any]): How much you drank and should have.
        state (dict[str, Any]): Current state.
        now (datetime): Current time (injectable for tests).
        threshold_ml (float): How far behind you must be, in millilitres. Defaults to ``400.0``.
        cooldown_min (int): How many minutes to wait between two reminders. Defaults to ``90``.
        daily_cap (int): How many reminders a day are allowed. Defaults to ``4``.

    Returns:
        tuple[bool, str, dict[str, Any]]: The values, in a fixed order: ``bool``, ``str``,
            ``dict[str, Any]``.
    """
    today = now.date().isoformat()
    count = int(state.get("count", 0)) if state.get("date") == today else 0
    last_raw = state.get("last") if state.get("date") == today else None
    new_state = {"date": today, "count": count, "last": last_raw}

    if status["phase"] != "active":
        return False, "quiet_hours", new_state
    if status["behind_ml"] < threshold_ml:
        return False, "on_pace", new_state
    if count >= daily_cap:
        return False, "daily_cap", new_state
    if last_raw:
        try:
            last = datetime.fromisoformat(last_raw)
            if last.tzinfo is None and now.tzinfo is not None:
                last = last.replace(tzinfo=now.tzinfo)
            if now - last < timedelta(minutes=cooldown_min):
                return False, "cooldown", new_state
        except ValueError:
            pass
    return True, "behind", {"date": today, "count": count + 1, "last": now.isoformat()}


def iso_week_key(d: date) -> str:
    """Name a day's week, such as ``2026-W05``.

    Args:
        d (date): The day.

    Returns:
        str: A day's week.
    """
    year, week, _ = d.isocalendar()
    return f"{year}-W{week:02d}"


def weekly_due(
    now: datetime, last_key: Optional[str], weekday: int = 6, hour: int = 18
) -> bool:
    """True once per ISO week, on/after *weekday* at/after *hour*.

    Using "on or after" (not "on") means a machine that was off on Sunday
    still sends the summary when it comes back, rather than skipping a week.

    Args:
        now (datetime): Current time (injectable for tests).
        last_key (Optional[str]): The week in which it was last done.
        weekday (int): The day of the week; Monday is 0. Defaults to ``6``.
        hour (int): The hour, from 0 to 23. Defaults to ``18``.

    Returns:
        bool: True for yes, False for no.
    """
    if last_key == iso_week_key(now.date()):
        return False
    if now.weekday() > weekday:
        return True
    return now.weekday() == weekday and now.hour >= hour


def every_n_days_due(today: date, last_iso: Optional[str], n: int) -> bool:
    """Cadence check for reminders. ``n <= 0`` means off.

    Args:
        today (date): Today's date (injectable for tests).
        last_iso (Optional[str]): The day it was last done.
        n (int): After how many days it is due.

    Returns:
        bool: True for yes, False for no.
    """
    if n <= 0:
        return False
    if not last_iso:
        return True
    try:
        last = date.fromisoformat(last_iso)
    except ValueError:
        return True
    return (today - last).days >= n
