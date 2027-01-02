"""
modules/artemis/todo_skills.py

A plain to-do list that stays on this computer. Reminders have a time and belong to Chronos; Todoist, when connected, keeps its own list.
"""
from __future__ import annotations

import re
import time
from typing import Any

from core.book import book
from core.skills import Skills, plural

SKILLS = Skills("artemis")
_LIST = r"(?:my |the )?(?:to[- ]?do(?:s| list)?|tasks?(?: list)?)"


def _open() -> list[dict]:
    """What is still to be done, oldest first.

    Returns:
        list[dict]: The records.
    """
    return [r for r in book("artemis").all("todo") if not r.get("done")]


def _find(what: str) -> list[dict]:
    """The open entry that some words or a number mean.

    Args:
        what (str): Such as "bolts", or "2" for the second in the list.

    Returns:
        list[dict]: One when it is clear, several when it could be any of them, or none.
    """
    rows, w = _open(), re.sub(r"^(?:the|my|number|task) ", "", what.strip().lower())
    if w.isdigit():
        return rows[int(w) - 1:int(w)] if int(w) else []
    same = [r for r in rows if r["name"].lower() == w]
    return same[:1] or [r for r in rows if re.search(rf"\b{re.escape(w)}", r["name"].lower())]


@SKILLS.add("artemis_todo_add", rf"(?:add|put) (?P<w>.+?) (?:to|on|in|into) {_LIST}", r"(?:add|new|create)(?: a| an)?(?: new)? (?:task|to[- ]?do)(?: called| named|:| to)? (?P<w2>.+)", r"i (?:need|have) to (?P<w3>.+?),? (?:add|put) (?:it|that) (?:to|on) " + _LIST, r"to[- ]?do: ?(?P<w4>.+)",
            check=lambda m: "todoist" not in " ".join(str(v) for v in m.values()).lower())
def todo_add(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put something on your to-do list.

    Say, for example: "add buy bolts to my to do list".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``w`` is what is to be done.

    Returns:
        tuple[str, dict]: What was added.
    """
    what = (m.get("w") or m.get("w2") or m.get("w3") or m.get("w4") or "").strip(" .\"'")
    if any(r["name"].lower() == what.lower() for r in _open()):
        return f"\"{what}\" is on your list already.", {"added": False}
    n = book("artemis").add("todo", what, done=None)
    return f"On your list: {what}. That makes {plural(len(_open()), 'thing')} to do.", {"id": n, "added": True}


@SKILLS.add("artemis_todo_show", rf"(?:show|list|read|open|see|check)(?: me)? {_LIST}", rf"what(?:'s| is| are)(?: there)?(?: left)? (?:on )?{_LIST}(?: (?:for )?today)?", r"what (?:do i (?:still )?(?:have|need) to do|is left to do|tasks do i have)(?: today)?", r"my (?:tasks|to[- ]?do(?: list)?)")
def todo_show(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is on your to-do list.

    Say, for example: "what's on my to do list".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list, numbered.
    """
    rows = _open()
    if not rows:
        return "Your to-do list is empty. Say \"add ... to my to do list\".", {"todo": []}
    return f"You have {plural(len(rows), 'thing')} to do:\n" + "\n".join(f"{i}. {r['name']}" for i, r in enumerate(rows, 1)), {"todo": [r["name"] for r in rows]}


@SKILLS.add("artemis_todo_done", rf"(?:mark|tick|check|cross)(?: off)? (?P<w>.+?) (?:as )?(?:done|complete|completed|finished|off)(?: (?:on|from|in) {_LIST})?", rf"(?P<drop>remove|delete|take) (?P<w2>.+?) (?:from|off) {_LIST}", r"(?:i(?:'ve| have)? )?(?:finished|completed|done with) (?:task |to[- ]?do )?(?P<w3>.+)",
            check=lambda m: bool(m.get("drop")) or bool(_find(m.get("w") or m.get("w3") or "")))
def todo_done(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Tick something off your to-do list, or take it away.

    Say, for example: "remove buy bolts from my to do list".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``w`` is the entry or its number; ``drop`` takes it away.

    Returns:
        tuple[str, dict]: What is left.

    Raises:
        ValueError: When it isn't clear which one is meant.
    """
    what = (m.get("w") or m.get("w2") or m.get("w3") or "").strip(" .\"'")
    rows = _find(what)
    if not rows:
        raise ValueError(f"\"{what}\" isn't on your to-do list")
    if len(rows) > 1:
        raise ValueError(f"Which one: {', '.join(r['name'] for r in rows[:5])}?")
    if m.get("drop"):
        book("artemis").drop(rows[0]["id"])
    else:
        book("artemis").change(rows[0]["id"], done=time.time())
    left = _open()
    return f"{'Removed' if m.get('drop') else 'Done'}: {rows[0]['name']}. " + (f"{plural(len(left), 'thing')} left." if left else "Your list is empty."), {"left": [r["name"] for r in left]}
