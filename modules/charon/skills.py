"""
modules/charon/skills.py

Charon's deeper planning: the best dates for a trip, weighing the weather against days of leave and what else is
going on, and a plan that shifts your body clock before a long flight.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from core.dates import resolve_range
from core.skills import Skills, plural
from core.skills import day as coming

SKILLS = Skills("charon")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")


def window(text: str, today: date) -> tuple[date, date]:
    """The period to look in.

    Args:
        text (str): Such as "between January and March" or "in February".
        today (date): The day that counts as today.

    Returns:
        tuple[date, date]: First and last day; the next year when no month is named.
    """
    named = [_MONTHS.index(m.lower()) + 1 for m in re.findall(r"\b(" + "|".join(_MONTHS) + r")\b", text, re.I)]
    if not named:
        r = resolve_range(text, today)
        return (max(r.start, today + timedelta(days=7)), r.end) if r and r.end > today + timedelta(days=7) else (today + timedelta(days=14), today + timedelta(days=365))
    y1 = today.year + (named[0] < today.month)
    start = max(date(y1, named[0], 1), today + timedelta(days=2))
    y2 = start.year + (named[-1] < start.month)
    return start, (date(y2 + (named[-1] == 12), named[-1] % 12 + 1, 1) - timedelta(days=1))


def blend(climate: dict[str, dict], d: date) -> dict[str, float]:
    """Usual weather on a date, between the middles of two months.

    Args:
        climate (dict[str, dict]): The months.
        d (date): The date.

    Returns:
        dict[str, float]: ``high``, ``low``, ``rain`` and ``wet``.
    """
    at = d.month - 1 + (d.day - 15.5) / 30.4
    a, f = int(at // 1), at % 1
    x, y = climate[str(a % 12 + 1)], climate[str((a + 1) % 12 + 1)]
    return {k: x[k] * (1 - f) + y[k] * f for k in ("high", "low", "rain", "wet")}


@SKILLS.add("charon_best_dates", r"(?:when should i (?:go|travel|fly) to|(?:what are |find )?(?:the )?best (?:dates|days|week|time) (?:to (?:go|travel|visit)|for a (?:trip|holiday|vacation)) (?:to )?) ?(?P<x>[A-Za-z][\w' .-]*?) for (?P<n>\d+|a) (?P<u>days?|weeks?|nights?)(?: (?P<when>(?:in|between|from|before|during|next|this) .+))?")
def best_dates(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best stretches for a trip: pleasant weather, few days of leave, nothing else in the way.

    Say, for example: "when should I go to Goa for 5 days between January and March".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``x`` the place, ``n`` and ``u`` the length, ``when`` the period.

    Returns:
        tuple[str, dict]: Three suggestions.
    """
    if not m.get("x"):
        raise ValueError("Where to, and for how long? For example \"when should I go to Goa for 5 days between January and March\"")
    today = ch._today()
    n = (1 if m["n"] == "a" else int(m["n"])) * (7 if m["u"].lower().startswith("week") else 1) + m["u"].lower().startswith("night")
    if not 1 <= n <= 45:
        raise ValueError("I can place trips of up to 45 days")
    a, b = window(m.get("when") or "", today)
    if (b - a).days + 1 < n:
        raise ValueError(f"That period is shorter than {plural(n, 'day')}")
    p = ch._place(m["x"])
    climate = ch.info.climate(p)
    busy: list[tuple[date, date, str]] = [(date.fromisoformat(t["starts"]), date.fromisoformat(t["ends"] or t["starts"]), f"your trip {t['name']}") for t in ch._trips() if t["starts"] and t["status"] != "cancelled"]
    for g in ch.queries.ask("artemis", "active_goals", {}, default=None) or []:
        if g.get("due_date"):
            try:
                due = date.fromisoformat(str(g["due_date"])[:10])
            except ValueError:
                continue
            busy.append((due - timedelta(days=5), due, f"the days before {g['name']} is due"))
    rows, d = [], a
    while d + timedelta(days=n - 1) <= b:
        z = d + timedelta(days=n - 1)
        days = [d + timedelta(days=i) for i in range(n)]
        sky = [ch.info.comfort(blend(climate, x)) for x in days]
        leave = sum(x.weekday() < 5 for x in days)
        clash = next((w for s, e, w in busy if s <= z and d <= e), "")
        score = sum(sky) / n - 7 * (leave - max(0, n - 2 * ((n + 6) // 7))) - (45 if clash else 0)
        rows.append({"start": d, "end": z, "score": score, "sky": sum(sky) / n, "leave": leave, "clash": clash})
        d += timedelta(days=1)
    pick: list[dict] = []
    for r in sorted(rows, key=lambda r: (-r["score"], r["start"])):
        if all(r["start"] > q["end"] + timedelta(days=5) or r["end"] < q["start"] - timedelta(days=5) for q in pick):
            pick.append(r)
        if len(pick) == 3:
            break
    lines = [f"Best {plural(n, 'day')} for {p['name']} between {a.day} {a:%b} and {b.day} {b:%b %Y}:"]
    for r in pick:
        w = blend(climate, r["start"] + timedelta(days=n // 2))
        lines.append(f"- {r['start']:%a} {r['start'].day} {r['start']:%b} to {r['end']:%a} {r['end'].day} {r['end']:%b}: usually {w['low']:.0f} to {w['high']:.0f} °C with rain on {w['wet'] * n / 30.4:.0f} of the {n} days, {plural(r['leave'], 'weekday')} off" + (f"; but it meets {r['clash']}" if r["clash"] else ""))
    low = min(rows, key=lambda r: r["sky"])
    if pick and low["sky"] < pick[0]["sky"] - 25:
        lines.append(f"Avoid {low['start']:%B}: {'hot' if blend(climate, low['start'])['high'] > 34 else 'cold' if blend(climate, low['start'])['high'] < 12 else 'wet'} there.")
    lines.append("Weather is the average of the last three years, not a forecast. I don't know public holidays or prices, which can change the choice.")
    return "\n".join(lines), {"options": [{**r, "start": r["start"].isoformat(), "end": r["end"].isoformat()} for r in pick], "place": p["name"]}


def shift_plan(hours: float, wake: int, bed: int, days: int) -> list[dict]:
    """Daily bed, wake and light times that move the body clock towards a new time zone.

    Args:
        hours (float): Time difference; positive is east (earlier).
        wake (int): Usual waking time in minutes, at home.
        bed (int): Usual bedtime in minutes, at home.
        days (int): Days before the flight to begin.

    Returns:
        list[dict]: For each day before leaving: ``bed``, ``wake``, ``light`` and ``dark`` as minutes, and ``moved`` hours.
    """
    # Clocks move later more easily than earlier, and more than 12 hours one way is less the other way.
    way = hours if abs(hours) <= 12 else hours - 24 * (1 if hours > 0 else -1)
    if way > 9:
        way -= 24
    step = 1.0 if way > 0 else 1.5
    out = []
    for i in range(days):
        moved = min(abs(way), step * (i + 1), 4.0) * (1 if way > 0 else -1)
        b, w = bed - moved * 60, wake - moved * 60
        out.append({"bed": int(b) % 1440, "wake": int(w) % 1440, "light": ((int(w)) % 1440, int(w + 120) % 1440) if way > 0 else (int(b - 180) % 1440, int(b - 60) % 1440),
                    "dark": (int(b - 180) % 1440, int(b) % 1440) if way > 0 else (int(w) % 1440, int(w + 120) % 1440), "moved": moved})
    return out


@SKILLS.add("charon_jet_lag", r"(?:make|give|plan|show) (?:me )?(?:a |my )?jet ?lag plan(?: (?:for|to) (?P<x>.+?))?(?: (?:on|leaving|flying on) (?P<when>.+))?", r"how (?:do|can|should) i (?:avoid|beat|reduce|handle|deal with) jet ?lag (?:in|for|to|on my way to) (?P<x2>.+?)(?: (?:on|leaving) (?P<when2>.+))?")
def jet_lag(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """When to sleep and see light before and after a long flight.

    Say, for example: "make me a jet lag plan for New York on 3 May".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``x`` the place and ``when`` the day.

    Returns:
        tuple[str, dict]: The plan.
    """
    today, x, when = ch._today(), m.get("x") or m.get("x2") or "", m.get("when") or m.get("when2") or ""
    leave = coming(when, today) if when else None
    trip: Optional[dict] = None
    if not x or re.match(r"(?:my|the|this|next)\b", x, re.I):
        trip = ch._trip(re.sub(r"\b(?:my|the|this|next|trip)\b", "", x, flags=re.I).strip())
        if not trip["stops"]:
            raise ValueError("Where are you going? For example \"jet lag plan for New York on 3 May\"")
        x = trip["stops"][0]["place"]
        leave = leave or (date.fromisoformat(trip["starts"]) if trip["starts"] else None)
    there = ch._place(x)
    try:
        zone = ZoneInfo(there["timezone"])
        home = ZoneInfo(ch._place(ch.home_city)["timezone"]) if ch.home_city else datetime.now().astimezone().tzinfo
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        raise ValueError(f"I couldn't find the time zone of {x}") from None
    day = datetime.combine(leave or today + timedelta(days=7), dtime(12))
    diff = (zone.utcoffset(day) - (home.utcoffset(day) or timedelta(0))).total_seconds() / 3600
    if abs(diff) < 3:
        return f"{there['name']} is only {plural(round(abs(diff), 1), 'hour')} {'ahead' if diff > 0 else 'behind' if diff < 0 else 'apart'}, so there is no need for a plan. Keep to local times from the start.", {"difference": diff}
    way = diff if abs(diff) <= 12 else diff - 24 * (1 if diff > 0 else -1)
    way = way - 24 if way > 9 else way                     # very far east is easier reached by going later
    east = way > 0
    before = min(3, (leave - today).days) if leave else 3
    rows = shift_plan(diff, 7 * 60, 23 * 60, max(0, before))
    clock = lambda t: f"{t // 60:02d}:{t % 60:02d}"          # noqa: E731
    lines = [f"{there['name']} is {plural(round(abs(diff), 1), 'hour')} {'ahead of' if diff > 0 else 'behind'} home. {'You have to fall asleep earlier, the harder direction' if east else 'You have to stay up later, the easier direction'}."]
    for i, r in enumerate(rows):
        d = leave - timedelta(days=len(rows) - i) if leave else None
        lines.append(f"- {f'{d:%a} {d.day} {d:%b}' if d else plural(len(rows) - i, 'day') + ' before'}: bed {clock(r['bed'])}, up {clock(r['wake'])}, bright light {clock(r['light'][0])} to {clock(r['light'][1])}, dim light {clock(r['dark'][0])} to {clock(r['dark'][1])}")
    moved = rows[-1]["moved"] if rows else 0.0
    # Light just after the body's lowest point, about three hours before waking, moves the clock earlier; just before it, later.
    low = ((7 * 60 - 180) + (way - moved) * 60) % 1440
    good, bad = ((low, low + 240), (low - 240, low)) if east else ((low - 240, low), (low, low + 240))
    left = max(1, round(abs(way - moved) / (1.0 if east else 1.5)))
    lines += [f"On the plane set your watch to {there['name']} and sleep only if it is night there. Coffee only in the local morning.",
              f"First day there: seek daylight around {clock(int(good[0]) % 1440)} to {clock(int(good[1]) % 1440)} local time, and wear sunglasses or stay in from {clock(int(bad[0]) % 1440)} to {clock(int(bad[1]) % 1440)}. Move both {'an hour earlier' if east else 'an hour and a half later'} each day; about {plural(left, 'day')} until you're adjusted."]
    if leave and trip and trip["ends"] and (date.fromisoformat(trip["ends"]) - leave).days <= 3:
        lines.append("For a stay of three days or less it is easier to keep your home hours and book meetings to suit.")
    lines.append("I assumed you sleep from 23:00 to 07:00. For sleeping pills or melatonin, ask a pharmacist or doctor.")
    return "\n".join(lines), {"difference": diff, "before": rows, "days": left}

from modules.charon import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)
