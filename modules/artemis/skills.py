"""
modules/artemis/skills.py

Artemis's deeper planning: a project with steps that depend on each other (critical path, and thousands of simulated
runs for honest dates), and a reading of each habit's own pattern.
"""
from __future__ import annotations

import random
import re
from datetime import date, timedelta
from typing import Any

from core.skills import Skills, listed, plural
from core.skills import day as coming

SKILLS = Skills("artemis")
_UNIT = {"h": 0.125, "d": 1.0, "w": 5.0}
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def parse_steps(text: str) -> list[dict]:
    """Read "design 5 days; CAD 3-6 days after design; print 2 days after CAD".

    Args:
        text (str): The steps, separated by semicolons, commas or lines.

    Returns:
        list[dict]: ``name``, ``low``, ``likely``, ``high`` (working days) and ``after`` (names).

    Raises:
        ValueError: If a step has no duration or depends on something unknown.
    """
    parts = [p for p in re.split(r"\s*[;\n]\s*" if ";" in text or "\n" in text else r"\s*,\s*(?:then )?", text) if p.strip()]
    rows: list[dict] = []
    for p in parts:
        m = re.match(r"^(?:and |then )?(?P<name>.+?)\s*[:(]?\s*(?P<a>\d+(?:\.\d+)?)(?:\s*(?:-|to|–)\s*(?P<b>\d+(?:\.\d+)?))?\s*(?P<u>hours?|h|days?|d|weeks?|w)\b\)?(?:[, ]*(?:after|needs|once)\s+(?P<after>.+?)(?: (?:is|are) (?:done|ready|finished))?)?\s*$", p.strip(" ."), re.I)
        if not m:
            raise ValueError(f"I couldn't read \"{p.strip()}\". Write each step like \"CAD 3 to 6 days after design\"")
        by = _UNIT[m["u"][0].lower()]
        a, b = float(m["a"]) * by, float(m["b"] or m["a"]) * by
        a, b = min(a, b), max(a, b)
        # A single number is a hope: things take somewhat less or a good deal more.
        low, likely, high = (a, a + (b - a) * 0.4, b) if m["b"] else (a * 0.85, a, a * 1.6)
        rows.append({"name": m["name"].strip(), "low": low, "likely": likely, "high": high, "after": re.split(r"\s*(?:,|&|\band\b)\s*", m["after"].strip()) if m["after"] else None})
    names = {r["name"].lower(): r["name"] for r in rows}
    for i, r in enumerate(rows):
        need = []
        for w in r["after"] or []:
            hit = names.get(w.lower()) or next((n for k, n in names.items() if (w.lower() in k or k in w.lower()) and n != r["name"]), None)
            if w.lower() in ("that", "it", "the previous", "previous"):
                hit = rows[i - 1]["name"] if i else None
            if hit is None:
                raise ValueError(f"\"{r['name']}\" comes after \"{w}\", but there is no such step")
            need.append(hit)
        r["after"] = need
    return rows


def order(rows: list[dict]) -> list[dict]:
    """Put steps after the ones they need.

    Args:
        rows (list[dict]): The steps.

    Returns:
        list[dict]: In a workable order.

    Raises:
        ValueError: If steps wait for each other in a circle.
    """
    done, out, left = set(), [], list(rows)
    while left:
        ready = [r for r in left if all(a in done for a in r["after"])]
        if not ready:
            raise ValueError(f"{listed([r['name'] for r in left])} wait for each other in a circle")
        for r in ready:
            out.append(r)
            done.add(r["name"])
            left.remove(r)
    return out


def critical(rows: list[dict], length: dict[str, float]) -> tuple[float, dict[str, float], dict[str, float]]:
    """Earliest start and spare time of each step.

    Args:
        rows (list[dict]): Steps in order.
        length (dict[str, float]): How long each takes.

    Returns:
        tuple[float, dict[str, float], dict[str, float]]: Total length, starts and spare days (0 is critical).
    """
    start: dict[str, float] = {}
    for r in rows:
        start[r["name"]] = max((start[a] + length[a] for a in r["after"]), default=0.0)
    total = max(start[n] + length[n] for n in start)
    late = {n: total for n in start}                       # latest finish
    for r in reversed(rows):
        for a in r["after"]:
            late[a] = min(late[a], late[r["name"]] - length[r["name"]])
    return total, start, {n: late[n] - length[n] - start[n] for n in start}


def workday(first: date, n: float) -> date:
    """The date on which the n-th working day ends.

    Args:
        first (date): The first possible day.
        n (float): Working days of effort.

    Returns:
        date: Monday to Friday count.
    """
    d, left = first, max(1, int(-(-n // 1)))
    while True:
        if d.weekday() < 5:
            left -= 1
            if left <= 0:
                return d
        d += timedelta(days=1)


@SKILLS.add("artemis_project_plan", r"(?:plan|schedule) (?:a |the |my )?project(?: (?:called )?(?P<name>[^:]+?))?(?: (?:by|due|before) (?P<due>[^:]+?))?\s*:\s*(?P<steps>.+)", r"when will (?:my |the )?project (?:be (?:done|finished)|finish)\s*:\s*(?P<steps2>.+)")
def project_plan(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """A schedule with the critical path and realistic finish dates.

    Say, for example: "plan project gearbox by 5 February: design 5 days; CAD 3 to 6 days after
    design; print 2 days after CAD".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``steps``, and optionally ``name`` and ``due``.

    Returns:
        tuple[str, dict]: A schedule with the critical path and realistic finish dates.
    """
    said = m.get("steps") or m.get("steps2") or ""
    save = bool(re.search(r"\b(?:and|then) save (?:it|this)(?: as a goal)?\W*$", said, re.I))
    said = re.sub(r"[,;]?\s*\b(?:and|then) save (?:it|this)(?: as a goal)?\W*$", "", said, flags=re.I)
    if not said:
        raise ValueError("List the steps: \"plan project gearbox: design 5 days; CAD 3 to 6 days after design; print 2 days after CAD\"")
    rows = order(parse_steps(said))
    today = ar.tracker.today()
    due = coming(m["due"], today) if m.get("due") else None
    total, start, spare = critical(rows, {r["name"]: r["likely"] for r in rows})
    rng, ends, blame = random.Random(11), [], {r["name"]: 0 for r in rows}
    for _ in range(4000):
        # Steps in one project tend to run late together, so part of the luck is shared.
        shared = rng.random()
        length = {}
        for r in rows:
            u = min(0.999, max(0.001, 0.35 * shared + 0.65 * rng.random()))
            a, c, b = r["low"], r["likely"], r["high"]
            cut = (c - a) / (b - a) if b > a else 0.5
            length[r["name"]] = a if b <= a else a + ((b - a) * (c - a) * u) ** 0.5 if u < cut else b - ((b - a) * (b - c) * (1 - u)) ** 0.5
        t, _, s = critical(rows, length)
        ends.append(t)
        for n, x in s.items():
            blame[n] += x < 1e-9
    ends.sort()
    p50, p85 = workday(today, ends[2000]), workday(today, ends[3400])
    path = [r["name"] for r in rows if spare[r["name"]] < 1e-9]
    lines = [f"{(m.get('name') or 'The project').strip().capitalize()}: as likely as not done by {p50.day} {p50:%B}, and fairly safely by {p85.day} {p85:%B} {p85.year} (85%)."]
    if due:
        have = sum((today + timedelta(days=i)).weekday() < 5 for i in range((due - today).days + 1))
        chance = sum(e <= have for e in ends) / len(ends)
        lines.append(f"Chance of making {due.day} {due:%B}: {chance:.0%}.")
    lines.append(f"What decides the date: {' then '.join(path)}. A day lost there is a day lost overall.")
    for r in rows:
        a, z = workday(today, start[r["name"]] + 0.01), workday(today, start[r["name"]] + r["likely"])
        lines.append(f"- {r['name']}: {a.day} {a:%b}" + (f" to {z.day} {z:%b}" if z != a else "") + (f", can slip {plural(int(spare[r['name']]), 'day')}" if spare[r["name"]] >= 1 else ""))
    risky = max(rows, key=lambda r: (r["high"] - r["low"]) * blame[r["name"]])
    if len(rows) > 2:
        lines.append(f"The biggest unknown is {risky['name']}. Starting or splitting it early gains most.")
    data = {"p50": p50.isoformat(), "p85": p85.isoformat(), "path": path, "steps": rows}
    if save:
        name = (m.get("name") or "project").strip()
        ar.tracker.add_goal(name, due_date=(due or p85).isoformat(), milestones=[r["name"] for r in rows])
        lines.append(f"Saved as the goal \"{name}\" with {plural(len(rows), 'step')}, due {(due or p85).day} {(due or p85):%B}.")
    else:
        lines.append("It counts working days, one step at a time on each branch. Add \"and save it\" to keep it as a goal.")
    return "\n".join(lines), data


@SKILLS.add("artemis_habit_forecast", r"(?:analy[sz]e|what(?:'s| is) the pattern (?:in|of)|how strong is) my (?P<h>.+?) habits?", r"which (?:of my )?habits? (?:will|am) i (?:likely to |going to )?(?:miss|break|drop|slipping on|losing)(?: next)?|(?:forecast|analy[sz]e) my habits")
def habit_forecast(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """How each habit really goes: strong and weak weekdays, whether it is growing, and next week's odds.

    Say, for example: "which habits will I miss".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``h`` names one habit.

    Returns:
        tuple[str, dict]: The reading, weakest habit first.
    """
    today, habits = ar.tracker.today(), ar.tracker.get_habits()
    want = (m.get("h") or "").lower().strip()
    pick = {n: h for n, h in habits.items() if not want or want in n.lower() or n.lower() in want}
    if not pick:
        raise ValueError(f"You have no habit called \"{want}\"" if habits else "You have no habits yet. Say \"add habit meditate\"")
    out, few = [], []
    for name, h in pick.items():
        have = [(d, h.window_stats(d, d, today)) for d in (today - timedelta(days=i) for i in range(1, 91))]
        rows = [(d, done) for d, (done, possible) in have if possible]
        if len(rows) < 14:
            few.append(name)
            continue
        # Recent days count more: a day a month ago counts half.
        def rate(xs: list) -> float:
            """Weighted share of days done, pulled a little towards one half.

            Args:
                xs (list): Day and whether it was done.

            Returns:
                float: The share.
            """
            w = [0.5 ** ((today - d).days / 30) for d, _ in xs]
            return (sum(a * b for a, (_, b) in zip(w, xs)) + 0.5) / (sum(w) + 1)
        by = [rate([r for r in rows if r[0].weekday() == k]) for k in range(7)]
        now, old = rate(rows[:21]), rate(rows[21:]) if len(rows) > 35 else None
        ahead = [today + timedelta(days=i) for i in range(1, 8)]
        exp = sum(by[d.weekday()] * 0.5 + now * 0.5 for d in ahead)
        # After a miss, how often do you come back the next day?
        seq = {d: x for d, x in rows}
        after = [seq[d + timedelta(days=1)] for d, x in rows if not x and d + timedelta(days=1) in seq]
        times = sorted(getattr(h, "times", None) or [])
        out.append({"habit": name, "rate": now, "trend": None if old is None else now - old, "best": _DAYS[by.index(max(by))], "worst": _DAYS[by.index(min(by))], "gap": max(by) - min(by), "week": exp,
                    "back": sum(after) / len(after) if len(after) >= 4 else None, "time": times[len(times) // 2] if len(times) >= 5 else None, "streak": h.streak})
    if not out:
        raise ValueError(f"I need two weeks of history before I can read a pattern in {listed(few)}")
    out.sort(key=lambda r: r["rate"])
    lines = []
    for r in out[:6]:
        s = f"- {r['habit']}: kept on about {r['rate']:.0%} of days lately, so expect {r['week']:.0f} of the next 7."
        if r["trend"] is not None and abs(r["trend"]) >= 0.12:
            s += f" It is {'getting stronger' if r['trend'] > 0 else 'fading'}."
        if r["gap"] >= 0.3:
            s += f" {r['worst']}s are the weak spot, {r['best']}s go best."
        if r["back"] is not None:
            s += f" After a miss you come back the next day {r['back']:.0%} of the time" + ("; that is where to put your effort." if r["back"] < 0.5 else ".")
        if r["time"] is not None:
            s += f" You usually do it around {r['time'] // 60:02d}:{r['time'] % 60:02d}."
        lines.append(s)
    head = "The one most likely to slip is " + out[0]["habit"] + "." if len(out) > 1 and out[0]["rate"] < 0.75 else ""
    return "\n".join(([head] if head else []) + lines + ([f"Too little history yet: {listed(few)}."] if few else [])), {"habits": out}


from modules.artemis import okr_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(okr_skills.SKILLS.items)

from modules.artemis import career_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(career_skills.SKILLS.items)

from modules.artemis import todo_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(todo_skills.SKILLS.items)
