"""
modules/chronos/replan_skills.py

Finds a new place for time blocks that you didn't finish.
"""
from __future__ import annotations

import re
from datetime import timedelta
from typing import Any

from core.skills import Skills, confirm, plural

SKILLS = Skills("chronos")


@SKILLS.add("chronos_replan_missed", r"(?:reschedule|move|replan|find (?:a )?(?:new )?time for) (?:the |my )?(?:things|tasks|blocks|work|everything|what) (?:that )?(?:i )?(?:have )?(?:missed|did ?n[o']?t (?:do|finish)|unfinished|not finished)(?: (?:today|yesterday|this week))?", r"(?:reschedule|move|replan) (?:my |the )?(?:missed|unfinished|open) (?:tasks|blocks|things|work)")
def replan_missed(ch: Any, text: str, m: dict) -> Any:
    """Place the blocks of the last week that weren't done into the free time of the coming days, after a yes.

    Say, for example: "reschedule my missed tasks".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): Unused.

    Returns:
        Any: The plan with a question, or a confirmation.

    Raises:
        ValueError: When nothing was missed, or there is no room.
    """
    from modules.chronos.clock import free_slots
    from modules.chronos.skills import _dt, _hm, parse_jobs, solve
    now, store = ch._now_in(ch._tz), getattr(ch, "_blocks", None)
    rows = [b for b in (store.between(now - timedelta(days=7), now, status="planned") if store else []) if _dt(b, "end") <= now]
    if not rows:
        raise ValueError("No time block of the last week is unfinished. If you did one, say \"block done\"; I count the others as missed")
    need: dict[str, float] = {}
    for b in rows:
        need[b["title"]] = need.get(b["title"], 0) + (_dt(b, "end") - _dt(b, "start")).total_seconds() / 60
    jobs = parse_jobs(", ".join(f"{re.sub(r'[,;]', ' ', k)} {max(15, round(v))} minutes" for k, v in need.items()), now)
    slots = []
    for i in range(7):
        d = (now + timedelta(days=i)).date()
        slots += [(s.start, s.end) for s in free_slots(ch._busy_for(d), d, ch._tz, now + timedelta(minutes=10), window=(8, 22), min_minutes=15)]
    blocks, left = solve(jobs, slots) if slots else ([], [])
    if not blocks:
        raise ValueError("I see no free time in the next seven days")
    lines = []
    for a, b, j in blocks:
        lines.append(f"- {a:%a} {a.day} {a:%b}, {a:%H:%M} to {b:%H:%M}: {jobs[j].name}")
    if not m.get("sure"):
        return confirm("chronos_replan_missed", {}, f"You didn't finish {plural(len(rows), 'block')} ({_hm(sum(need.values()))}). I'd put {'it' if len(rows) == 1 else 'them'} here:\n" + "\n".join(lines) + "\n", f"reschedule {plural(len(rows), 'missed block')}")
    for b in rows:
        store.set_status(b["id"], "moved")
    for a, b, j in blocks:
        store.add(jobs[j].name, a, b, plan="moved")
    return f"I moved {plural(len(rows), 'block')}:\n" + "\n".join(lines) + ("\nThere was no room for all of it." if any(left) else ""), {"moved": len(rows), "blocks": len(blocks)}
