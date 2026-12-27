"""
modules/artemis/okr_skills.py

Objectives with measurable key results: set them, report numbers, and see at any time whether you are on course.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from core.book import book
from core.skills import Skills, listed, plural
from core.skills import day as coming

SKILLS = Skills("artemis")
_N = r"-?\d+(?:[.,]\d+)?"


def share(k: dict) -> float:
    """How much of a key result is reached.

    Args:
        k (dict): ``start``, ``goal`` and ``now``.

    Returns:
        float: 0 to 1.
    """
    return 1.0 if k["goal"] == k["start"] else max(0.0, min(1.0, (k["now"] - k["start"]) / (k["goal"] - k["start"])))


@SKILLS.add("artemis_okr_set", r"(?:set |add |my |new )*(?:okr|objective)\s*:?\s*(?P<o>[^:]+?)(?: (?:by|until) (?P<by>[^:]+?))?\s*(?::|with key results?:?|measured by)\s*(?P<k>.*\d.*)")
def okr_set(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Set an objective with key results such as "papers read from 5 to 30".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``o``, ``by`` and ``k``.

    Returns:
        tuple[str, dict]: The objective.

    Raises:
        ValueError: When a key result has no number to reach.
    """
    today = date.today()
    due = coming(m["by"], today) if m.get("by") else None
    if m.get("by") and due is None:
        raise ValueError(f"I can't read the date \"{m['by']}\"")
    if due is None:                                                          # the end of this quarter, or of the next when it is almost over
        q = (today.month - 1) // 3 + 1
        q, y = (q, today.year) if (date(today.year + (q == 4), q * 3 % 12 + 1, 1) - today).days > 21 else (q % 4 + 1, today.year + (q == 4))
        due = date.fromordinal(date(y + (q == 4), q * 3 % 12 + 1, 1).toordinal() - 1)
    out = []
    for p in re.split(r"[;,]|\band\b", m["k"]):
        x = re.fullmatch(rf"\s*(?P<n>.+?)\s+(?:from\s+(?P<a>{_N})\s*\S{{0,3}}\s+)?(?:to|=|:)\s*(?P<b>{_N})\s*(?P<u>.*?)\s*", p) or re.fullmatch(rf"\s*(?P<b>{_N})\s+(?P<n>.+?)\s*", p)
        if not x:
            if p.strip():
                raise ValueError(f"\"{p.strip()}\" has no number to reach. Write it like \"papers read from 5 to 30\"")
            continue
        g = x.groupdict()
        a = float((g.get("a") or "0").replace(",", "."))
        out.append({"name": g["n"].strip(), "start": a, "now": a, "goal": float(g["b"].replace(",", ".")), "unit": (g.get("u") or "").strip()})
    book("artemis").put("okr", m["o"].strip(), due=due.isoformat(), began=today.isoformat(), keys=out)
    said = [f"{k['name']} ({k['start']:g} to {k['goal']:g}{' ' + k['unit'] if k['unit'] else ''})" for k in out]
    return f"Objective until {due.day} {due:%B %Y}: {m['o'].strip()}, measured by {listed(said)}. Report with \"{out[0]['name']} is now ...\"." + (" More than five key results are hard to keep in view." if len(out) > 5 else ""), {"due": due.isoformat(), "keys": out}


def _hit(name: str) -> list[tuple[dict, dict]]:
    """The key results a name fits.

    Args:
        name (str): What you called it.

    Returns:
        list[tuple[dict, dict]]: Objective and key result.
    """
    w = name.lower().strip()
    rows = [(r, k) for r in book("artemis").all("okr") if r["due"] >= date.today().isoformat() for k in r["keys"]]
    return [x for x in rows if x[1]["name"].lower() == w] or [x for x in rows if len(w) > 3 and (w in x[1]["name"].lower() or x[1]["name"].lower() in w)]


@SKILLS.add("artemis_okr_update", rf"(?:my )?(?P<k>.+?) (?:is|are) (?:now |at )+(?P<v>{_N})\b.*", check=lambda m: bool(_hit(m.get("k", ""))))
def okr_update(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Report the present value of a key result.

    Say, for example: "papers read is now 20".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): ``k`` and ``v``.

    Returns:
        tuple[str, dict]: How far you are.

    Raises:
        ValueError: When nothing or more than one fits.
    """
    hit = _hit(m["k"])
    if len(hit) != 1:
        raise ValueError(f"Which one: {listed([k['name'] for _, k in hit])}?" if hit else f"No key result is called {m['k']}")
    r, k = hit[0]
    k["now"] = float(m["v"].replace(",", "."))
    k.setdefault("log", []).append([date.today().isoformat(), k["now"]])
    book("artemis").change(r["id"], keys=r["keys"])
    return f"{k['name']}: {k['now']:g} of {k['goal']:g}, {share(k):.0%}." + (" Reached!" if share(k) >= 1 else ""), {"share": share(k)}


@SKILLS.add("artemis_okr_show", r"(?:show|how are|review|list)(?: me)? (?:my |the )?(?:okrs?|objectives(?: and key results)?)(?: doing| going)?", r"am i on (?:track|course) with my (?:okrs?|objectives)")
def okr_show(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your objectives against the time that has passed.

    Say, for example: "show my okrs".

    Args:
        ar (Any): Artemis.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The review.

    Raises:
        ValueError: Without objectives.
    """
    today = date.today()
    rows = [r for r in book("artemis").all("okr") if (today - date.fromisoformat(r["due"])).days < 30]
    if not rows:
        raise ValueError("You have no objectives. Say \"objective: finish the thesis by 30 April: chapters written to 6, papers read from 12 to 40\"")
    out, data = [], []
    for r in rows:
        a, b = date.fromisoformat(r["began"]), date.fromisoformat(r["due"])
        gone = max(0.0, min(1.0, (today - a).days / max(1, (b - a).days)))
        done = sum(share(k) for k in r["keys"]) / len(r["keys"])
        say = "over" if b < today else "reached" if done >= 0.999 else "on course" if done >= gone - 0.1 else "behind"
        out.append(f"{r['name']} ({say}): {done:.0%} done, {gone:.0%} of the time gone, " + (f"{plural((b - today).days, 'day')} left" if b >= today else f"ended {b:%d %b}"))
        for k in r["keys"]:
            left = k["goal"] - k["now"]
            out.append(f"- {k['name']}: {k['now']:g} of {k['goal']:g} ({share(k):.0%})" + (f"; needs {abs(left) / max(1, (b - today).days) * 7:.3g} a week" if share(k) < gone - 0.1 and b > today else ""))
        data.append({"name": r["name"], "done": done, "time": gone, "state": say})
    return "\n".join(out), {"objectives": data}
