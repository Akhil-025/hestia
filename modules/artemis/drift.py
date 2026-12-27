"""
modules/artemis/drift.py

Is a goal on track? Three plain checks, each with its reason:

* **deadline**: due within a week (or overdue) with less than half done;
* **behind pace**: less done than the share of time already gone, by a clear
  margin (a goal three-quarters of the way to its date at 20% is behind);
* **stalled**: no progress recorded for three weeks.

Goals without a due date can still stall. Nothing here writes anything.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional

PACE_MARGIN = 0.25
STALL_DAYS = 21
DEADLINE_DAYS = 7
DEADLINE_PROGRESS = 0.5


def _day(text: str) -> Optional[date]:
    """Read the date part of an ISO date or timestamp.

    Args:
        text (str): ISO text.

    Returns:
        Optional[date]: The date, or None.
    """
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(str(text)[:10])
        except ValueError:
            return None


def expected_progress(goal: Any, today: date) -> Optional[float]:
    """The share of the goal that "should" be done by now, if it ran at an even pace.

    Args:
        goal (Any): An Artemis Goal (``created_at``, ``due_date``).
        today (date): The day that counts as today.

    Returns:
        Optional[float]: 0 to 1, or None without both dates.
    """
    start, due = _day(getattr(goal, "created_at", "")), _day(getattr(goal, "due_date", "") or "")
    if start is None or due is None or due <= start:
        return None
    return max(0.0, min(1.0, (today - start).days / (due - start).days))


def check_goal(goal: Any, today: date) -> Optional[str]:
    """Return why a goal is at risk, or None when it looks on track.

    Args:
        goal (Any): An Artemis Goal.
        today (date): The day that counts as today.

    Returns:
        Optional[str]: A short reason ("due in 3 days at 20%", "behind pace: 20% done, 60% of the time gone",
            "no progress in 25 days"), or None.
    """
    if getattr(goal, "status", "active") != "active":
        return None
    progress = float(getattr(goal, "progress", 0.0) or 0.0)
    left = goal.days_until_due(today) if hasattr(goal, "days_until_due") else None
    if left is not None and left <= DEADLINE_DAYS and progress < DEADLINE_PROGRESS:
        when = "overdue" if left < 0 else f"due in {left} day{'s' if left != 1 else ''}"
        return f"{when} at {progress:.0%}"
    exp = expected_progress(goal, today)
    if exp is not None and exp - progress >= PACE_MARGIN:
        return f"behind pace: {progress:.0%} done, {exp:.0%} of the time gone"
    last = _day(getattr(goal, "updated_at", "") or "") or _day(getattr(goal, "created_at", "") or "")
    if last is not None and progress < 1.0 and (today - last).days >= STALL_DAYS:
        return f"no progress in {(today - last).days} days"
    return None


def next_action(goal: Any) -> Optional[str]:
    """The goal's next undone milestone, if it has milestones.

    Args:
        goal (Any): An Artemis Goal.

    Returns:
        Optional[str]: The milestone title, or None.
    """
    for m in getattr(goal, "milestones", None) or []:
        if not m.get("done"):
            return str(m.get("title") or "").strip() or None
    return None
