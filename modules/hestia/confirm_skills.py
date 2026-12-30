"""
modules/hestia/confirm_skills.py

A checklist of what can only be proved on your own hardware. Tests with pretended devices can't show that your television reacts, so each
item stays unconfirmed until you say what you saw.
"""
from __future__ import annotations

import time
from typing import Any

from core.book import book
from core.skills import Skills, plural

SKILLS = Skills("hestia")
#: Group, what to say, and what should happen.
ITEMS = (
    ("Laptop", "in C:\\lab\\readings.ods sheet Data set C1 to =A1/B1", "a changed copy and a one-page summary; your file is as before"),
    ("Laptop", "undo the last workbook change", "both new files are gone"),
    ("Laptop", "run the pv project on C:\\lab\\readings.csv", "a workbook with live formulas, a report, slides and an email draft; nothing is sent"),
    ("Laptop", "enable clipboard history", "after your yes: \"Done and checked\"; Windows shows it under Settings, Clipboard"),
    ("Laptop", "close Hestia during a PV project and start it again", "the project ends by itself, with one set of files"),
    ("Phone", "ring my phone", "the phone rings, and the laptop does nothing"),
    ("Phone", "switch the phone off, then say: ring my phone", "Hestia says that it can't be reached; nothing else rings"),
    ("Phone", "on the phone, say: Hey Hestia, what is on my agenda today", "the answer comes on the phone"),
    ("TV", "pause the tv", "the film stops; the laptop's sound is unchanged"),
    ("TV", "set the tv volume to 15", "the television shows 15; the laptop's volume is unchanged"),
    ("TV", "open netflix on the tv", "Netflix opens, or Hestia says it isn't confirmed"),
    ("TV", "press home on the tv", "the television's home screen appears"),
    ("TV", "switch the tv off at the wall, then say: pause the tv", "Hestia says it is offline and does nothing else"),
    ("Alexa", "Alexa, ask Hestia what time it is", "an answer from the Echo"),
    ("Alexa", "Alexa, ask Hestia how much money I can spend", "a refusal: nothing private is said in the room"),
)


def _seen() -> dict[int, dict]:
    """What you reported so far.

    Returns:
        dict[int, dict]: Item number to its record.
    """
    return {int(r["name"]): r for r in book("hestia").all("hardware")}


@SKILLS.add("hardware_checks", r"(?:show|open|start)(?: me)? (?:the |my )?(?:hardware|device) (?:checklist|checks|check)", r"what (?:is|have i) (?:still )?(?:not |un)confirmed(?: yet)?(?: on my (?:devices|hardware))?")
def checks(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """What to try on your own devices, and what you confirmed so far.

    Say, for example: "show the hardware checklist".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list with your results.
    """
    seen, lines, last = _seen(), [], ""
    for n, (group, say, sees) in enumerate(ITEMS, 1):
        if group != last:
            lines.append(group)
            last = group
        r = seen.get(n)
        mark = "unconfirmed" if r is None else ("works" if r["ok"] else "doesn't work") + f", {time.strftime('%d %b', time.localtime(r['at']))}" + (f": {r['note']}" if r.get("note") else "")
        lines.append(f"{n}. {say}\n   Expect: {sees}. [{mark}]")
    good = sum(1 for r in seen.values() if r["ok"])
    return f"{good} of {len(ITEMS)} confirmed by you.\n" + "\n".join(lines) + "\nTell me what you saw: \"check 9 works\" or \"check 9 fails: the tv only beeped\".", {"confirmed": good, "open": [n for n in range(1, len(ITEMS) + 1) if n not in seen]}


@SKILLS.add("hardware_check_set", r"(?:hardware )?check (?P<n>\d{1,2}) (?P<how>works|worked|passed|passes|ok|fails|failed|doesn'?t work|didn'?t work)(?:\s*[:,]\s*(?P<note>.+))?")
def check_set(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep what you saw on a real device.

    Say, for example: "check 9 works".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n`` the item, ``how`` it went and a ``note``.

    Returns:
        tuple[str, dict]: What was kept and what is left.

    Raises:
        ValueError: When there is no such item.
    """
    if not m.get("n") or not m.get("how"):
        raise ValueError("Say, for example, \"check 9 works\" or \"check 9 fails: the tv only beeped\"")
    n = int(m["n"])
    if not 1 <= n <= len(ITEMS):
        raise ValueError(f"The checklist goes from 1 to {len(ITEMS)}. Say \"show the hardware checklist\"")
    ok = m["how"].lower() in ("works", "worked", "passed", "passes", "ok")
    book("hestia").put("hardware", str(n), ok=ok, note=(m.get("note") or "").strip()[:300], at=time.time())
    left = len(ITEMS) - len(_seen())
    return f"Noted: {ITEMS[n - 1][1]} {'works' if ok else 'does not work'}. {plural(left, 'item is', 'items are')} still open.", {"item": n, "ok": ok, "open": left}
