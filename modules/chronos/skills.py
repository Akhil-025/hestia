"""
modules/chronos/skills.py

Chronos's deeper abilities: planning a whole week of tasks into your free time, and showing where your time went.

The planner places every task in pieces of at most 90 minutes. It starts from a good guess (tightest deadline first,
demanding work in the morning) and then improves it by moving pieces about, thousands of times, against one score that
counts late work, unplaced work, split work, tiring days and hours that don't suit the task.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Optional

from core.skills import Skills, plural
from core.skills import day as coming

SKILLS = Skills("chronos")
_STEP = 15
_DEEP = re.compile(r"\b(?:thesis|write|writing|report|study|studying|code|coding|design|analysis|analy[sz]e|paper|research|calculat|simulat|exam|prepare|plan)\w*", re.I)
_LIGHT = re.compile(r"\b(?:gym|workout|run|walk|errand|shopping|groceries|laundry|clean|call|email|admin|read|yoga)\w*", re.I)


@dataclass
class Job:
    """One thing to fit into the week."""

    name: str
    minutes: int
    due: Optional[datetime] = None
    times: int = 1                      # "gym 3 times for 1 hour" stays as separate days
    weight: float = 1.0

    @property
    def deep(self) -> bool:
        """Whether it needs a fresh head.

        Returns:
            bool: True for writing, studying and design.
        """
        return bool(_DEEP.search(self.name)) and not _LIGHT.search(self.name)


def parse_jobs(text: str, now: datetime) -> list[Job]:
    """Read "report 6 hours by Friday, gym 3 times 1 hour, call mom 20 min".

    Args:
        text (str): The list.
        now (datetime): Now, for the deadlines.

    Returns:
        list[Job]: The tasks.
    """
    jobs = []
    for part in re.split(r"\s*(?:[,;\n]|\band\b(?=[^,;]*\d))\s*", text):
        rest, minutes, times, due, weight = part, 0.0, 1, None, 1.0
        t = re.search(r"\b(\d+|two|three|four|five|twice)\s*(?:x|times)?\b(?=.*(?:\d|half|an)\s*(?:an )?(?:h|m))|\b(\d+)\s*(?:x|times)\b", rest, re.I)
        if t and re.search(r"times|twice|\dx|\d x", t[0] + rest[t.end():t.end() + 6], re.I):
            times = {"twice": 2, "two": 2, "three": 3, "four": 4, "five": 5}.get(t[0].split()[0].lower()) or int(re.search(r"\d+", t[0])[0])
            rest = rest[:t.start()] + re.sub(r"^\s*(?:x|times)?\s*(?:a week|this week)?\s*(?:for|of)?", " ", rest[t.end():], flags=re.I)
        b = re.search(r"\b(?:by|before|due|until)\s+(.+)$", rest, re.I)
        if b:
            day = coming(b[1], now.date())
            if day:
                due = datetime.combine(day, dtime(21, 0) if re.match(r"by|until|due", b[0], re.I) else dtime(0, 0), tzinfo=now.tzinfo)
                rest = rest[:b.start()]
        for m in re.finditer(r"(\d+(?:\.\d+)?|half an?|an?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b", rest, re.I):
            n = 0.5 if m[1].lower().startswith("half") else 1.0 if m[1].lower() in ("a", "an") else float(m[1])
            minutes += n * (60 if m[2].lower().startswith("h") else 1)
        name = re.sub(r"(\d+(?:\.\d+)?|half an?|an?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b", " ", rest, flags=re.I)
        if re.search(r"\b(?:urgent|important|must)\b", name, re.I):
            weight, name = 3.0, re.sub(r"\b(?:urgent|important|must)\b", " ", name, flags=re.I)
        name = re.sub(r"^\W*(?:to |for |of |do |i need |i have )*|\s+(?:for|of|a week|this week|each|per week)\s*$|[()]", " ", " ".join(name.split()), flags=re.I)
        name = re.sub(r"\s+(?:for|of|each|at)$", "", " ".join(name.split()))
        if name and minutes >= 5:
            jobs.append(Job(name, int(math.ceil(minutes / _STEP) * _STEP), due, times, weight))
    return jobs


def pieces(jobs: list[Job], longest: int = 90) -> list[tuple[int, int]]:
    """Cut the tasks into blocks.

    Args:
        jobs (list[Job]): The tasks.
        longest (int): Longest block in minutes. Defaults to ``90``.

    Returns:
        list[tuple[int, int]]: Task number and minutes.
    """
    out = []
    for i, j in enumerate(jobs):
        for _ in range(j.times):
            left = j.minutes
            n = 1 if j.times > 1 else math.ceil(left / longest)
            for k in range(n):
                size = min(left, math.ceil(left / (n - k) / _STEP) * _STEP)
                out.append((i, size))
                left -= size
    return out


def solve(jobs: list[Job], slots: list[tuple[datetime, datetime]], rounds: int = 6000, seed: int = 1, day_limit: int = 360) -> tuple[list[tuple[datetime, datetime, int]], list[int]]:
    """Place the tasks in the free time.

    Args:
        jobs (list[Job]): The tasks.
        slots (list[tuple[datetime, datetime]]): Free time.
        rounds (int): Improvement steps. Defaults to ``6000``.
        seed (int): Random seed, so the same question gives the same plan. Defaults to ``1``.
        day_limit (int): Minutes of planned work a day beyond which a day counts as tiring. Defaults to ``360``.

    Returns:
        tuple[list[tuple[datetime, datetime, int]], list[int]]: Blocks with their task, and the minutes left over for each task.
    """
    grid: list[datetime] = []
    for a, b in slots:
        t = a + timedelta(minutes=(-(a.hour * 60 + a.minute)) % _STEP, seconds=-a.second, microseconds=-a.microsecond)
        while t + timedelta(minutes=_STEP) <= b:
            grid.append(t)
            t += timedelta(minutes=_STEP)
    n, cut = len(grid), pieces(jobs)
    joined = [i > 0 and grid[i] - grid[i - 1] == timedelta(minutes=_STEP) for i in range(n)]
    run = [0] * n                                         # free cells in a row from here
    for i in range(n - 1, -1, -1):
        run[i] = 1 + (run[i + 1] if i + 1 < n and joined[i + 1] else 0)
    days = [g.date() for g in grid]
    need = [size // _STEP for _, size in cut]
    spots: list[list[int]] = [[i for i in range(n) if run[i] >= need[p] and (jobs[j].due is None or grid[i] + timedelta(minutes=cut[p][1]) <= jobs[j].due)] for p, (j, _) in enumerate(cut)]
    fit = []                                              # how badly an hour suits a task
    for j in jobs:
        row = []
        for g in grid:
            h = g.hour + g.minute / 60
            row.append(((0.0 if 8 <= h < 12 else 0.5 if 15 <= h < 19 else 1.0) if j.deep else (0.7 if 9 <= h < 12 else 0.0)) + (0.8 if h >= 20.5 or h < 8 else 0))
        fit.append(row)
    place: list[Optional[int]] = [None] * len(cut)
    used = [-1] * n
    rng = random.Random(seed)

    def free(p: int, s: int) -> bool:
        """Whether a block fits, with a break next to other blocks.

        Args:
            p (int): The block.
            s (int): The first cell.

        Returns:
            bool: True if so.
        """
        if any(used[i] >= 0 for i in range(s, s + need[p])):
            return False
        before, after = s - 1, s + need[p]
        return not (joined[s] and used[before] >= 0) and not (after < n and joined[after] and used[after] >= 0)

    def put(p: int, s: Optional[int]) -> None:
        """Move a block.

        Args:
            p (int): The block.
            s (Optional[int]): Its first cell, or None to take it out.
        """
        if place[p] is not None:
            for i in range(place[p], place[p] + need[p]):
                used[i] = -1
        place[p] = s
        if s is not None:
            for i in range(s, s + need[p]):
                used[i] = p

    def cost() -> float:
        """How bad the plan is.

        Returns:
            float: Lower is better.
        """
        c, load, on = 0.0, {}, {}
        for p, (j, size) in enumerate(cut):
            s = place[p]
            if s is None:
                c += 40 * jobs[j].weight * size / 60
                continue
            c += fit[j][s] * size / 60 + 0.12 * (days[s] - days[0]).days * jobs[j].weight
            if jobs[j].due:
                c += max(0.0, 2.0 - (jobs[j].due - grid[s]).total_seconds() / 43200)      # some slack before the deadline
            load[days[s]] = load.get(days[s], 0) + size
            on.setdefault((j, days[s]), []).append(size)
        c += sum(((v - day_limit) / 60) ** 2 * 1.5 for v in load.values() if v > day_limit) + sum((v / 60) ** 2 * 0.06 for v in load.values())
        for (j, _), sizes in on.items():
            c += 6 * (len(sizes) - 1) if jobs[j].times > 1 else 2.0 * max(0, len(sizes) - 2)
        return c
    order = sorted(range(len(cut)), key=lambda p: (len(spots[p]), -cut[p][1]))
    for p in order:
        opts = [s for s in spots[p] if free(p, s)]
        if opts:
            put(p, min(opts, key=lambda s: (fit[cut[p][0]][s] + 0.3 * (days[s] - days[0]).days)))
    best, now, keep = cost(), cost(), list(place)
    movable = [p for p in range(len(cut)) if spots[p]]
    for r in range(rounds if movable else 0):
        heat = 3.0 * (1 - r / rounds) ** 2 + 0.01
        p = rng.choice(movable)
        old = place[p]
        s = rng.choice(spots[p])
        put(p, None)
        out = [q for q in {used[i] for i in range(max(0, s - 1), min(n, s + need[p] + 1))} if q >= 0]
        was = [(q, place[q]) for q in out]
        for q in out:
            put(q, None)
        if free(p, s):
            put(p, s)
            for q in out:                                  # find the pushed-out blocks a new place
                opts = [x for x in rng.sample(spots[q], min(25, len(spots[q]))) if free(q, x)]
                if opts:
                    put(q, min(opts, key=lambda x: fit[cut[q][0]][x]))
        c = cost()
        if c <= now or rng.random() < math.exp((now - c) / heat):
            now = c
            if c < best - 1e-9:
                best, keep = c, list(place)
        else:
            put(p, None)
            for q in out:
                put(q, None)
            for q, x in was:
                put(q, x)
            put(p, old)
    blocks = sorted((grid[s], grid[s] + timedelta(minutes=cut[p][1]), cut[p][0]) for p, s in enumerate(keep) if s is not None)
    left = [0] * len(jobs)
    for p, s in enumerate(keep):
        if s is None:
            left[cut[p][0]] += cut[p][1]
    return blocks, left


def _hm(minutes: float) -> str:
    """Minutes in words.

    Args:
        minutes (float): How many minutes.

    Returns:
        str: Such as "2 h 30 min".
    """
    h, m = divmod(int(round(minutes)), 60)
    return " ".join(x for x in (f"{h} h" if h else "", f"{m} min" if m or not h else "") if x)


@SKILLS.add("chronos_plan_week", r"(?:plan|schedule|organi[sz]e) (?:my|the) (?P<span>week|next (?:\d+|two|three) days|days?)\s*[:,]\s*(?P<jobs>.+)", r"fit (?:these|this) into my (?P<span2>week)\s*[:,]\s*(?P<jobs2>.+)")
def plan_week(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Fit a list of tasks into your free time. Only shows the plan; "block" saves it.

    Say, for example: "plan my week: thesis 6 hours by Friday, gym 3 times 1 hour, call the bank 20
    minutes".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``jobs`` and ``span``.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    from modules.chronos.clock import free_slots
    now = ch._now_in(ch._tz)
    save = bool(re.search(r"\b(?:and|then) (?:block|save|book) (?:it|them|the time)\b", text, re.I))
    said = re.sub(r"[,;]?\s*\b(?:and|then) (?:block|save|book) (?:it|them|the time)\b\W*$", "", m.get("jobs") or m.get("jobs2") or "", flags=re.I)
    jobs = parse_jobs(said, now)
    if not jobs:
        raise ValueError("Tell me each task and how long it takes: \"plan my week: thesis 6 hours by Friday, gym 3 times 1 hour, call the bank 20 minutes\"")
    span = (m.get("span") or m.get("span2") or "week").lower()
    k = re.search(r"\d+|two|three", span)
    days = 1 if span == "day" else {"two": 2, "three": 3}.get(k[0]) or min(14, int(k[0])) if k else 7
    slots, first = [], now + timedelta(minutes=10)
    for i in range(days):
        d = (now + timedelta(days=i)).date()
        slots += [(s.start, s.end) for s in free_slots(ch._busy_for(d), d, ch._tz, first, window=(8, 22), min_minutes=_STEP)]
    if not slots:
        raise ValueError("I see no free time in that period")
    blocks, left = solve(jobs, slots)
    free_min = sum((b - a).total_seconds() / 60 for a, b in slots)
    lines = [f"{_hm(sum((b - a).total_seconds() / 60 for a, b, _ in blocks))} of work placed in {_hm(free_min)} of free time:"]
    day: Optional[date] = None
    for a, b, j in blocks:
        if a.date() != day:
            day = a.date()
            lines.append(f"{a:%A} {a.day} {a:%B}")
        lines.append(f"- {a:%H:%M} to {b:%H:%M} {jobs[j].name}")
    for j, n in zip(jobs, left):
        if n:
            lines.append(f"No room for {_hm(n)} of {j.name}" + (f" before {j.due:%A} {j.due.day} {j.due:%B}" if j.due else "") + ".")
    if save and getattr(ch, "_blocks", None) is not None:
        for a, b, j in blocks:
            ch._blocks.add(jobs[j].name, a, b, plan="week")
        lines.append(f"I've blocked {plural(len(blocks), 'stretch')}." if len(blocks) == 1 else f"I've blocked all {len(blocks)} stretches.")
    else:
        lines.append("Nothing is saved yet. Say it again with \"and block it\" at the end to put it in your day.")
    return "\n".join(lines), {"blocks": [{"start": a.isoformat(), "end": b.isoformat(), "task": jobs[j].name} for a, b, j in blocks], "unplaced": {j.name: n for j, n in zip(jobs, left) if n}, "saved": save}


@SKILLS.add("chronos_time_audit", r"where (?:did|does) my time go(?: (?P<when>this|last) (?P<unit>week|month))?", r"(?:give me |show me )?(?:a |my )?time audit(?: (?:for|of) (?P<when2>this|last) (?P<unit2>week|month))?")
def time_audit(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Where your recorded time went: time blocks, focus sessions and calendar events.

    Say, for example: "where did my time go last week".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``when`` and ``unit``.

    Returns:
        tuple[str, dict]: Minutes by activity, and planned against kept.
    """
    now = ch._now_in(ch._tz)
    n = 30 if (m.get("unit") or m.get("unit2")) == "month" else 7
    last = (m.get("when") or m.get("when2") or "").lower() == "last"
    end = datetime.combine(now.date(), dtime(0), tzinfo=ch._tz) if last else now
    start = datetime.combine((end - timedelta(days=n)).date(), dtime(0), tzinfo=ch._tz)
    rows: dict[str, float] = {}
    kept = planned = 0
    store = getattr(ch, "_blocks", None)
    for b in store.between(start, end, status=None) if store else []:
        a, z = _dt(b, "start"), _dt(b, "end")
        if z > now or a < start:
            continue
        planned += 1
        if str(b.get("status") if isinstance(b, dict) else getattr(b, "status", "")) in ("done", "extended"):
            kept += 1
            rows[b["title"]] = rows.get(b["title"], 0) + (z - a).total_seconds() / 60
    for s in ch.ask("artemis", "focus_sessions", {"days": (now - start).days + 1}, default=[]) or []:
        if start.date().isoformat() <= s["day"] <= end.date().isoformat():
            rows[s["task"] or "focus time"] = rows.get(s["task"] or "focus time", 0) + s["minutes"]
    if not rows and not planned:
        raise ValueError("I have no finished time blocks or focus sessions in that period. \"Block 2 to 4 tomorrow for thesis writing\" and \"start a focus session\" build the record")
    total = sum(rows.values())
    lines = [f"{_hm(total)} recorded in {'the previous' if last else 'the last'} {plural(n, 'day')}:"]
    for name, mins in sorted(rows.items(), key=lambda r: -r[1])[:8]:
        lines.append(f"- {name}: {_hm(mins)}" + (f" ({mins / total:.0%})" if total else ""))
    if planned:
        lines.append(f"You finished {kept} of {plural(planned, 'planned block')}." + (" Plan less, or shorter blocks, and more of it will happen." if planned >= 5 and kept / planned < 0.5 else ""))
    lines.append("Only time blocks and focus sessions count; I don't watch what you do.")
    return "\n".join(lines), {"minutes": {k: round(v) for k, v in rows.items()}, "planned": planned, "kept": kept}


def _dt(row: Any, key: str) -> datetime:
    """A time from a block.

    Args:
        row (Any): The block.
        key (str): ``start`` or ``end``.

    Returns:
        datetime: The time.
    """
    v = row[key] if isinstance(row, dict) else getattr(row, key)
    return v if isinstance(v, datetime) else datetime.fromisoformat(str(v))


from modules.chronos import replan_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(replan_skills.SKILLS.items)

from modules.chronos import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)
