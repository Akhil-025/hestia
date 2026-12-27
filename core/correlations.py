"""
core/correlations.py

Small, dependency-free statistics shared by Apollo (health-only insights) and
the Oracle (insights that combine several modules' data): habit rate by mood,
weekly spending spikes, and the local-date helper they rely on.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Optional


def parse_ts(ts: Any) -> Optional[datetime]:
    """Parse a stored timestamp (SQLite ``YYYY-MM-DD HH:MM:SS`` = UTC).

    Args:
        ts (Any): The time.

    Returns:
        Optional[datetime]: The parsed ts.
    """
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    if not ts:
        return None
    text = str(ts).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        try:
            dt = datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def local_date(ts: Any, tz: tzinfo) -> Optional[date]:
    """The calendar date of *ts* as seen in *tz*.

    Args:
        ts (Any): The time.
        tz (tzinfo): The time zone.

    Returns:
        Optional[date]: The calendar date of *ts* as seen in *tz*.
    """
    dt = parse_ts(ts)
    return dt.astimezone(tz).date() if dt else None


def habit_rate_by_mood(
    habit_days: set[date],
    since: Optional[date],
    mood_by_day: dict[date, float],
    today: date,
    high: float = 0.5,
    low: float = -0.5,
) -> dict[str, Any]:
    """How often a habit was kept on high-mood vs low-mood days.

    Only days on/after *since* (when completion dates started being
    recorded) count; earlier days are unknown, not "missed".

    Args:
        habit_days (set[date]): The days on which the habit was kept.
        since (Optional[date]): Only days on/after *since* (when completion dates started being recorded)
            count; earlier days are unknown, not "missed".
        mood_by_day (dict[date, float]): Your mood on each day.
        today (date): Today's date (injectable for tests).
        high (float): From which value a day counts as good. Defaults to ``0.5``.
        low (float): Up to which value a day counts as bad. Defaults to ``-0.5``.

    Returns:
        dict[str, Any]: A dictionary with ``n_high``, ``kept_high``, ``n_low``, ``kept_low``,
            ``rate_high`` and ``rate_low``.
    """
    kept_hi = n_hi = kept_lo = n_lo = 0
    for d, m in mood_by_day.items():
        if since is None or d < since or d > today:
            continue
        if m >= high:
            n_hi += 1
            kept_hi += d in habit_days
        elif m <= low:
            n_lo += 1
            kept_lo += d in habit_days
    return {
        "n_high": n_hi, "kept_high": kept_hi,
        "n_low": n_lo, "kept_low": kept_lo,
        "rate_high": (kept_hi / n_hi) if n_hi else None,
        "rate_low": (kept_lo / n_lo) if n_lo else None,
    }


def weekly_spend_spike(
    expenses: list[dict], today: date, tz: tzinfo,
    ratio_threshold: float = 1.5, min_baseline_weeks: int = 3,
) -> Optional[dict[str, Any]]:
    """Last 7 days of spend vs the average of the 4 weeks before.

    Returns None when there isn't enough history to call anything a spike.
    A weak signal by design: spending rises for many ordinary reasons.

    Args:
        expenses (list[dict]): The expenses.
        today (date): Today's date (injectable for tests).
        tz (tzinfo): Time zone to use.
        ratio_threshold (float): How many times the usual week counts as a jump. Defaults to
            ``1.5``.
        min_baseline_weeks (int): Minimum baseline weeks. Defaults to ``3``.

    Returns:
        Optional[dict[str, Any]]: A dictionary with ``recent``, ``baseline``, ``ratio`` and
            ``spike``. None if ``len(baseline_weeks) < min_baseline_weeks`` or ``baseline <= 0``.
    """
    weeks: dict[int, float] = defaultdict(float)
    for e in expenses:
        d = local_date(e.get("logged_at"), tz)
        try:
            amount = float(e.get("amount") or 0)
        except (TypeError, ValueError):
            continue
        if d is None or d > today:
            continue
        idx = (today - d).days // 7  # 0 = the last 7 days
        if idx <= 4:
            weeks[idx] += amount
    baseline_weeks = [weeks[i] for i in range(1, 5) if weeks.get(i, 0) > 0]
    if len(baseline_weeks) < min_baseline_weeks:
        return None
    baseline = sum(baseline_weeks) / len(baseline_weeks)
    if baseline <= 0:
        return None
    recent = weeks.get(0, 0.0)
    ratio = recent / baseline
    return {
        "recent": round(recent, 2), "baseline": round(baseline, 2),
        "ratio": round(ratio, 2), "spike": ratio >= ratio_threshold,
    }
