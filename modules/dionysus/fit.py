"""
modules/dionysus/fit.py

What fits right now. Before suggesting something to do, Dionysus asks the
modules that know: how much free time is left today (Chronos), how much is
left in your fun budgets this month (Pluto), and how rested and in what mood
you are (Apollo). Each answer is read-only and optional; whatever is missing
is simply not used.

The result is a short list of constraints ("about 1 h 30 free tonight",
"₹800 left for eating out", "short on sleep: keep it low-key") that steers
outing plans and suggestions, and a suggested kind of thing to do.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

#: Pluto budget categories that pay for leisure.
FUN_CATEGORIES = ("entertainment", "eating out", "dining", "restaurants", "food", "fun", "leisure", "outings",
                  "movies", "travel", "shopping")


def gather(ask: Callable[..., Any]) -> dict:
    """Ask the other modules what constrains a plan right now.

    Args:
        ask (Callable[..., Any]): ``ask(module, name, params, default=)`` (the Query Port).

    Returns:
        dict: ``free_minutes``, ``longest_free``, ``budget_left`` (category to amount), ``short_sleep`` and
            ``mood``, each present only when known.
    """
    out: dict = {}
    free = ask("chronos", "free_time_today", {"window": [8, 23]}, default=None)
    if isinstance(free, dict):
        out["free_minutes"], out["longest_free"] = int(free.get("minutes") or 0), int(free.get("longest") or 0)
    budgets = ask("pluto", "budget_left", {}, default=None)
    if isinstance(budgets, dict) and budgets:
        fun = {c: v["left"] for c, v in budgets.items() if any(f in c.lower() for f in FUN_CATEGORIES)}
        if fun:
            out["budget_left"] = fun
    signals = ask("apollo", "health_signals", {}, default=None)
    if isinstance(signals, dict):
        sleep = signals.get("avg_sleep_hours") or signals.get("sleep_hours")
        if isinstance(sleep, (int, float)) and sleep < 6.5:
            out["short_sleep"] = round(float(sleep), 1)
    mood = ask("apollo", "recent_mood", {"hours": 24}, default=None)
    if isinstance(mood, dict) and mood.get("mood"):
        out["mood"] = str(mood["mood"])
    return out


def describe(c: dict, currency: str = "\u20b9") -> list[str]:
    """Constraints as short phrases.

    Args:
        c (dict): Output of :func:`gather`.
        currency (str): Currency sign. Defaults to ``"₹"``.

    Returns:
        list[str]: Phrases, most limiting first.
    """
    out = []
    if "longest_free" in c:
        m = c["longest_free"]
        out.append("no real free time left today" if m < 45 else
                   f"about {m // 60} h {m % 60:02d} free in one stretch" if m >= 60 else f"about {m} minutes free")
    for cat, left in (c.get("budget_left") or {}).items():
        out.append(f"{currency}{max(0, left):,.0f} left for {cat} this month" if left > 0
                   else f"the {cat} budget is used up this month")
    if c.get("short_sleep"):
        out.append(f"short on sleep ({c['short_sleep']} h a night lately): keep it low-key")
    if c.get("mood"):
        out.append(f"mood: {c['mood']}")
    return out


def suggest_kind(c: dict) -> str:
    """The kind of thing that fits.

    Args:
        c (dict): Output of :func:`gather`.

    Returns:
        str: ``rest``, ``at_home``, ``short_outing`` or ``outing``.
    """
    money = c.get("budget_left") or {}
    broke = bool(money) and all(v <= 0 for v in money.values())
    if c.get("short_sleep") and c.get("longest_free", 999) < 120:
        return "rest"
    if c.get("longest_free", 999) < 90 or broke:
        return "at_home"
    if c.get("longest_free", 999) < 180 or c.get("short_sleep"):
        return "short_outing"
    return "outing"


def budget_cap(c: dict) -> Optional[float]:
    """The most a plan should cost, from the fun budgets (None when unknown).

    Args:
        c (dict): Output of :func:`gather`.

    Returns:
        Optional[float]: The amount left across fun budgets, at least 0.
    """
    money = c.get("budget_left") or {}
    return max(0.0, sum(money.values())) if money else None
