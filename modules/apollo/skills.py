"""
modules/apollo/skills.py

Apollo's deeper readings: how ready you are today, whether your training is building up too fast, and a training plan
that starts from what you really do. They describe your own logs; they don't diagnose anything.
"""
from __future__ import annotations

import math
import re
import statistics
from datetime import date, timedelta
from typing import Any, Optional

from core.skills import Skills, listed, plural
from core.skills import day as coming

SKILLS = Skills("apollo")
#: How hard a minute is, against easy walking.
_HARD = (("hiit|sprint|interval|crossfit|race", 9), ("run|jog|football|basketball|squash|boxing|skipping", 7), ("swim|row|tennis|badminton|cycl|bike|spin", 6), ("gym|weight|strength|lift|chest|legs|back|push|pull|calisthenic", 5),
         ("dance|hike|trek|aerobic", 5), ("yoga|stretch|pilates|mobility", 2.5), ("walk", 3))


def loads(workouts: list[dict], today: date, days: int = 84) -> list[float]:
    """Training load for each day.

    Args:
        workouts (list[dict]): Logged workouts.
        today (date): The day that counts as today.
        days (int): How far back. Defaults to ``84``.

    Returns:
        list[float]: Minutes times effort, oldest first, ending today.
    """
    from modules.apollo.routine import _day
    out = [0.0] * days
    for w in workouts:
        d = _day(w.get("logged_at"))
        i = days - 1 - (today - d).days if d else -1
        if 0 <= i < days:
            words = f"{w.get('type') or ''} {w.get('notes') or ''}".lower()
            hard = next((h for rx, h in _HARD if re.search(rf"\b(?:{rx})", words)), 5)
            hard *= 1.25 if re.search(r"\b(?:hard|tough|intense|heavy)\b", words) else 0.75 if re.search(r"\b(?:easy|light|gentle|recovery)\b", words) else 1
            out[i] += float(w.get("duration") or 0) * hard
    return out


def form(load: list[float]) -> dict[str, float]:
    """Fitness and tiredness from the load of past days.

    Args:
        load (list[float]): Daily load, oldest first.

    Returns:
        dict[str, float]: ``fitness`` (42-day average), ``tired`` (7-day average), ``ratio`` and ``week`` (the last 7 days together).
    """
    first = next((i for i, x in enumerate(load) if x > 0), len(load))      # before the first entry nothing is known, rather than zero
    load = load[first:]
    slow = fast = statistics.mean(load[:21]) if load else 0.0
    for x in load:
        slow += (x - slow) * (1 - math.exp(-1 / 42))
        fast += (x - fast) * (1 - math.exp(-1 / 7))
    return {"fitness": slow, "tired": fast, "ratio": fast / slow if slow > 1 else 0.0, "week": sum(load[-7:])}


@SKILLS.add("apollo_training_load", r"(?:what is|what's|show|how is) my training load|am i (?:training too (?:much|hard)|overtraining|training enough)|is my training (?:building up |increasing |ramping up )?too (?:fast|much|quickly)")
def training_load(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether your training is steady, growing safely, or jumping.

    Say, for example: "am I training too much".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The reading.
    """
    rows = ap.db.get_workouts(84)
    load = loads(rows, ap._now().date())
    active = sum(x > 0 for x in load)
    if active < 6 or sum(x > 0 for x in load[:-14]) < 3:
        raise ValueError("I need about a month of logged workouts to compare your training with. Keep logging, such as \"log a workout: running 30 minutes\"")
    f = form(load)
    before = sum(load[-35:-7]) / 4
    change = f["week"] / before - 1 if before else 0.0
    r = f["ratio"]
    verdict = ("Your training has jumped well above what you are used to. That is when strains happen most, so an easier week makes sense" if r > 1.5 else "You are building up quickly. Hold it here for a week before adding more" if r > 1.25
               else "You are building up steadily" if r > 1.05 else "Your training is steady" if r >= 0.8 else "You are doing clearly less than usual, so you are fresh but slowly losing fitness")
    lines = [f"{verdict}.", f"This week's load is {abs(change):.0%} {'above' if change >= 0 else 'below'} your average of the four weeks before; short-term against long-term load is {r:.2f} (0.8 to 1.3 is the usual comfortable range).",
             f"You trained on {sum(x > 0 for x in load[-7:])} of the last 7 days."]
    if all(x > 0 for x in load[-7:]):
        lines.append("There was no rest day in it.")
    sore = [p for p in ap.db.get_pain(7) if int(p.get("severity") or 0) >= 5]
    if sore:
        lines.append(f"You also logged {listed(sorted({p['area'] for p in sore}))} pain of 5 or more this week. Rest that, and see a clinician if it stays.")
    lines.append("Load is minutes times a typical effort for the kind of workout, so it is an estimate.")
    return "\n".join(lines), {k: round(v, 2) for k, v in f.items()}


def _against(value: float, usual: list[float], better_up: bool = True) -> Optional[float]:
    """Where a value stands against your own usual ones.

    Args:
        value (float): Today's.
        usual (list[float]): Earlier ones.
        better_up (bool): Whether more is better. Defaults to ``True``.

    Returns:
        Optional[float]: From 0 to 100, with 65 for a usual day; None with fewer than five earlier values.
    """
    if len(usual) < 5:
        return None
    mid = statistics.median(usual)
    spread = 1.48 * statistics.median([abs(x - mid) for x in usual]) or 0.08 * abs(mid) or 0.5
    z = (value - mid) / spread * (1 if better_up else -1)
    return min(100.0, max(0.0, 65 + 17 * z))


@SKILLS.add("apollo_readiness", r"(?:how ready am i|what(?:'s| is) my readiness(?: score)?|how recovered am i|am i (?:recovered|ready to train|ready for a hard (?:workout|day)))(?: today| for today)?", r"should i (?:train|work ?out|rest|exercise|take a rest day) today")
def readiness(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How ready you are for a demanding day, compared with your own usual.

    Say, for example: "how ready am I today" or "should I run today".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: A score from 0 to 100 and its reasons.
    """
    from modules.apollo.routine import daily_series
    today = ap._now().date()
    sleep = dict(daily_series(ap.db, 42)["sleep"])
    parts: dict[str, tuple[float, float, str]] = {}
    last = next((sleep[d] for d in (today, today - timedelta(days=1)) if d in sleep), None)
    old = [v for d, v in sleep.items() if d < today - timedelta(days=1)]
    if last is not None:
        s = _against(last, old)
        if s is not None:
            parts["sleep"] = (s, 0.4, f"you slept {last:g} h, against a usual {statistics.median(old):.1f} h")
        week = [v for d, v in sleep.items() if (today - d).days < 7]
        need = min(9.0, max(7.0, statistics.median(old))) if len(old) >= 5 else 7.5
        debt = sum(max(0.0, need - v) for v in week)
        if len(week) >= 4:
            parts["debt"] = (max(0.0, 85 - 9 * debt), 0.2, f"you are about {debt:.0f} h short of sleep over the week" if debt >= 2 else "you have slept enough this week")
    load = loads(ap.db.get_workouts(84), today)
    if sum(x > 0 for x in load) >= 6:
        f = form(load)
        parts["load"] = (min(100.0, max(0.0, 95 - 45 * max(0.0, f["ratio"] - 0.7))), 0.25, "your training is well above your usual" if f["ratio"] > 1.3 else "your recent training is within your usual" if f["ratio"] > 0.7 else "you are fresh from lighter training")
    mood = {date.fromisoformat(k): v for k, v in ap.query_mood_days({"rows": 90}).items()}
    now = next((mood[d] for d in (today, today - timedelta(days=1)) if d in mood), None)
    if now is not None:
        parts["mood"] = (min(100.0, max(0.0, 60 + 20 * now)), 0.15, "your mood is good" if now >= 0.5 else "your mood is low" if now <= -0.5 else "your mood is about even")
    if not parts or ("sleep" not in parts and "load" not in parts):
        raise ValueError("I need a week or so of sleep or workout logs first. Try \"I slept 7 hours\" each morning")
    score = sum(s * w for s, w, _ in parts.values()) / sum(w for _, w, _ in parts.values())
    sore = [p for p in ap.db.get_pain(3) if int(p.get("severity") or 0) >= 5]
    if sore:
        score = min(score, 45.0)
    say = "A good day for something hard" if score >= 72 else "Fine for a normal day" if score >= 52 else "Better an easy day" if score >= 35 else "Rest would do you good"
    order = sorted(parts.values(), key=lambda p: -abs(p[0] - 65) * p[1])
    lines = [f"Readiness {score:.0f} out of 100. {say}: {listed([w for *_, w in order[:3]])}."]
    if sore:
        lines.append(f"You logged {sore[0]['area']} pain of {sore[0]['severity']} out of 10, so leave that alone today.")
    missing = [n for k, n in (("sleep", "sleep"), ("load", "workouts"), ("mood", "mood")) if k not in parts]
    if missing:
        lines.append(f"I had no recent {listed(missing)} to go on.")
    return "\n".join(lines), {"score": round(score), "parts": {k: round(v[0]) for k, v in parts.items()}}


@SKILLS.add("apollo_training_plan", r"(?:make|build|give|write) me (?:a |an )?(?P<weeks>\d+)?[ -]?(?:weeks?)?\s*(?P<sport>running|walking|cycling|swimming|strength|gym|workout|training|fitness|5 ?k|10 ?k|half marathon)?\s*(?:training |workout )?plan(?: (?:for|to) (?P<aim>.+?))?(?: (?:by|on|before) (?P<when>.+))?")
def training_plan(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Weeks of training that grow from what you do now, with easier weeks and a taper.

    Say, for example: "make me an 8 week running plan".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``weeks``, ``sport``, ``aim`` and ``when``.

    Returns:
        tuple[str, dict]: Weeks of training that grow from what you do now, with easier weeks and a
            taper.
    """
    today = ap._now().date()
    words = f"{m.get('sport') or ''} {m.get('aim') or ''}".lower()
    when = coming(m["when"], today) if m.get("when") else None
    weeks = int(m["weeks"]) if m.get("weeks") else (when - today).days // 7 if when else 8
    if not 2 <= weeks <= 26:
        raise ValueError("I can plan 2 to 26 weeks")
    if ap.db.get_pain(7) and any(int(p.get("severity") or 0) >= 7 for p in ap.db.get_pain(7)):
        raise ValueError("You logged strong pain this week. Have that looked at first; I'll plan from there")
    endurance = bool(re.search(r"run|walk|cycl|swim|\bk\b|\d ?k|marathon", words))
    recent = [w for w in ap.db.get_workouts(28)]
    base = sum(float(w.get("duration") or 0) for w in recent) / 4
    start = max(60.0, min(300.0, base)) if recent else 60.0
    per = 3 if start < 150 else 4
    peak = start * min(1.8, 1.07 ** (weeks * 0.75))
    rows, now, top = [], start, start
    for w in range(1, weeks + 1):
        left = weeks - w
        if when and left == 0 or endurance and left == 0 and weeks >= 4:
            now, note = top * 0.5, "taper: short and easy, arrive fresh"
        elif w % 4 == 0 and left > 0:
            now, note = top * 0.7, "easier week, so that the work sinks in"
        else:
            now = start if w == 1 else min(peak, top * 1.08)
            top, note = max(top, now), ""
        long = now * (0.4 if endurance else 0)
        rest = (now - long) / (per - 1 if endurance else per)
        r5 = lambda x: int(round(x / 5) * 5)               # noqa: E731
        what = (f"1 long easy one of {r5(long)} min, {per - 2} easy of {r5(rest)} min, 1 of {r5(rest)} min with " + ("8 brisk minutes" if w <= weeks / 3 else "4 x 3 brisk minutes" if w <= 2 * weeks / 3 else "3 x 6 brisk minutes")) if endurance \
            else f"{per} sessions of {r5(rest)} min: " + ("learn the lifts, 2 x 12, light" if w <= weeks / 3 else "3 x 8 to 10, stop two short of failing" if w <= 2 * weeks / 3 else "4 x 5 to 6, heavier, long rests")
        rows.append({"week": w, "minutes": r5(now), "what": what, "note": note})
    lines = [f"{plural(weeks, 'week')} towards {(m.get('aim') or m.get('sport') or 'better fitness').strip()}, starting from {f'the {base:.0f} minutes a week you really do' if recent else 'an easy hour a week, because I have no recent workouts of yours'}:"]
    lines += [f"- Week {r['week']}: {r['minutes']} min. {r['what']}{' (' + r['note'] + ')' if r['note'] else ''}" for r in rows]
    lines.append("Each week adds at most 8%. Leave a day between hard sessions, and stop for pain. If you have a heart condition, an injury, or haven't exercised for long, ask a doctor before you start.")
    return "\n".join(lines), {"weeks": rows}


from modules.apollo import care_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(care_skills.SKILLS.items)

from modules.apollo import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.apollo import table_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(table_skills.SKILLS.items)

from modules.apollo import aid_skills, drug_skills, fit_skills, lab_skills, life_skills, mind_skills, track_skills, vital_skills  # noqa: E402  (these files use the frame above)

# What can't wait comes first, then the figures of the body, so that "my blood sugar level" isn't taken for a laboratory test.
_FIRST = {k: v for s in (aid_skills, vital_skills) for k, v in s.SKILLS.items.items()}
_LATER = {k: v for s in (track_skills, lab_skills, drug_skills, mind_skills, fit_skills, life_skills) for k, v in s.SKILLS.items.items()}
_OLD = dict(SKILLS.items)
SKILLS.items.clear()
SKILLS.items.update({**{k: _FIRST[k] for k in ("apollo_support",)}, **{k: _LATER[k] for k in ("apollo_mind_answer",)}, **_FIRST, **_OLD, **_LATER})
