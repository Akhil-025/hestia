"""
modules/ares/criteria_skills.py

Comparing things on several criteria with weights by their real numbers, such as job offers or universities (the decision matrix in
``matrix.py`` takes marks from 0 to 10), in two ways at once: the weighted sum and TOPSIS,
which looks for the option nearest to the best and furthest from the worst of everything. Then it tries how firm the winner is.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from core.skills import Skills, listed

SKILLS = Skills("ares")
#: Criteria of which less is better, unless you say otherwise.
_LESS = re.compile(r"\b(?:cost|costs|price|fees?|rent|commute|distance|travel|time|hours|risk|weight|rank|ranking|noise|tax|interest|emi|expenses?|power draw|emissions?|deposit|notice|loss|losses|delay)\b", re.I)
_NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_SCALE = {"k": 1e3, "thousand": 1e3, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lpa": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7}


def values(text: str) -> dict[str, float]:
    """Criteria with a number each.

    Args:
        text (str): "salary 12 lakh, commute 40 min, growth 8/10".

    Returns:
        dict[str, float]: By name, in lower case.
    """
    out: dict[str, float] = {}
    for part in re.split(r",\s+|,(?!\d)|\band\b|\n", text):
        m = re.fullmatch(rf"\s*(?P<k>[A-Za-z][A-Za-z /_-]*?)\s*(?:[:=]|is|of)?\s*(?:₹|rs\.?|\$|€)?\s*(?P<v>{_NUMBER})\s*(?P<u>[A-Za-z%/]+)?(?:\s*/?\s*\d*)?[\w /%.]*", part, re.I)
        if m:
            out[" ".join(m["k"].lower().split())] = float(m["v"].replace(",", "")) * _SCALE.get((m["u"] or "").lower(), 1)
    return out


def read(text: str) -> tuple[dict[str, dict[str, float]], dict[str, float], set[str], set[str]]:
    """Options, weights and directions in a sentence.

    Args:
        text (str): "A: salary 12, commute 40; B: salary 15, commute 90; weights: salary 3, commute 1; less commute is better".

    Returns:
        tuple[dict[str, dict[str, float]], dict[str, float], set[str], set[str]]: Options with their values, weights, and the criteria of which you want less or more.
    """
    options: dict[str, dict[str, float]] = {}
    weights: dict[str, float] = {}
    less, more = set(), set()
    for part in re.split(r"[;\n]+", text):
        if w := re.match(r"\s*(?:with )?(?:the )?weights?\s*[:=]?\s*(.+)", part, re.I):
            weights = values(w[1])
        elif d := re.match(r"\s*(?P<d>less|lower|smaller|more|higher|larger)\s+(?P<k>[\w ,/-]+?)(?:\s+(?:is|are)\s+(?:better|best))?\s*[.]?\s*$", part, re.I):
            (less if d["d"].lower() in ("less", "lower", "smaller") else more).update(k.strip().lower() for k in re.split(r",|\band\b", d["k"]) if k.strip())
        elif (o := re.match(r"\s*(?P<n>[^:=]{1,60}?)\s*[:=]\s*(?P<v>.+)", part)) and (v := values(o["v"])):
            options[o["n"].strip()] = v
    return options, weights, less, more


def topsis(x: np.ndarray, w: np.ndarray, up: np.ndarray) -> np.ndarray:
    """How near each option is to the best of everything, against the worst.

    Args:
        x (np.ndarray): Options in rows, criteria in columns.
        w (np.ndarray): Weights that add up to 1.
        up (np.ndarray): Whether more is better, for each criterion.

    Returns:
        np.ndarray: From 0 to 1 for each option.
    """
    size = np.linalg.norm(x, axis=0)
    v = x / np.where(size > 0, size, 1) * w
    best, worst = np.where(up, v.max(0), v.min(0)), np.where(up, v.min(0), v.max(0))
    near, far = np.linalg.norm(v - best, axis=1), np.linalg.norm(v - worst, axis=1)
    return np.where(near + far > 0, far / np.where(near + far > 0, near + far, 1), 0.5)


def weighted(x: np.ndarray, w: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The weighted sum, with each criterion stretched from its worst (0) to its best (1).

    Args:
        x (np.ndarray): Options in rows, criteria in columns.
        w (np.ndarray): Weights that add up to 1.
        up (np.ndarray): Whether more is better.

    Returns:
        np.ndarray: From 0 to 1 for each option.
    """
    gap = np.ptp(x, axis=0)
    z = (x - x.min(0)) / np.where(gap > 0, gap, 1)
    return np.where(gap > 0, np.where(up, z, 1 - z), 0.5) @ w


def firm(x: np.ndarray, w: np.ndarray, up: np.ndarray, runs: int = 4000) -> tuple[np.ndarray, list[Optional[float]]]:
    """How often each option wins when the weights are only roughly right, and what it takes to turn the result.

    Args:
        x (np.ndarray): Options in rows, criteria in columns.
        w (np.ndarray): Weights that add up to 1.
        up (np.ndarray): Whether more is better.
        runs (int): How many sets of weights to try. Defaults to ``4000``.

    Returns:
        tuple[np.ndarray, list[Optional[float]]]: Share of wins for each option with weights up to half more or less, and for each criterion the nearest share of the weight at which another option wins (None when none does).
    """
    best = int(np.argmax(topsis(x, w, up)))
    tries = w * np.random.default_rng(7).uniform(0.5, 1.5, (runs, len(w)))
    tries /= tries.sum(1, keepdims=True)
    wins = np.bincount([int(np.argmax(topsis(x, t, up))) for t in tries], minlength=len(x)) / runs
    turn: list[Optional[float]] = []
    for j in range(len(w)):
        hit = []
        rest = np.where(np.arange(len(w)) == j, 0, w)
        for s in np.linspace(0, 1, 201):
            if rest.sum() <= 0:
                break
            t = rest / rest.sum() * (1 - s)
            t[j] = s
            if int(np.argmax(topsis(x, t, up))) != best:
                hit.append(float(s))
        turn.append(min(hit, key=lambda s: abs(s - w[j])) if hit else None)
    return wins, turn


_THINGS = r"(?:job offers?|offers?|jobs|universit(?:y|ies)|colleges?|courses|phones?|laptops?|cars|bikes|flats?|houses|apartments|cit(?:y|ies)|materials?|suppliers?|vendors?|products?|plans|alternatives|motors|batteries|companies|designs|concepts)"


@SKILLS.add("ares_compare_criteria", rf"(?:i want to |help me |can you )?(?:compare|rank|score|weigh|choose between|decide between|pick between) (?:(?:my|the|these|some|two|three) )?{_THINGS}(?: (?P<r>(?:by|on|with|using|based on|for)\b.+))?(?:\s*[:,]\s*(?P<q>.+))?",
            r"(?:compare|rank|score) (?:these|this|with weights|by criteria|on criteria|(?:the )?options (?:by|on|with) [\w ,]+?)\s*:\s*(?P<q2>.+;.+)", r"(?:topsis|weighted (?:comparison|scoring)|trade ?study)(?: for)?\s*[:,]?\s*(?P<q3>.*)")
def compare(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Compare options on several criteria with weights, and say how firm the winner is.

    Say, for example: "compare job offers: Pune: salary 12, commute 40; Chennai: salary 15, commute 90; weights: salary 3, commute 1".

    Args:
        ar (Any): Ares.
        text (str): "compare job offers: Pune: salary 12, commute 40; Chennai: salary 15, commute 90; weights: salary 3, commute 1".
        m (dict): ``q`` holds the options.

    Returns:
        tuple[str, dict]: The ranking; or how to give the numbers when there are none yet.

    Raises:
        ValueError: When the options don't have the same criteria.
    """
    q = m.get("q") or m.get("q2") or m.get("q3") or ""
    if ":" in text and not re.search(r"[:=].*;", q):
        q = text[text.index(":") + 1:]
    options, weights, less, more = read(q)
    if len(options) < 2:
        named_ = [w.strip() for w in re.split(r",|\band\b", re.sub(r"^(?:by|on|with|using|based on|for)\s+", "", m.get("r") or "", flags=re.I)) if w.strip() and not re.search(r"weight|criteri", w, re.I)]
        ks = named_[:6] or ["salary", "commute", "growth"]
        show = lambda n, s: f"{n}: " + ", ".join(f"{k} {(i * 2 + s * 5) % 9 + 1}" for i, k in enumerate(ks))
        return ("Give each option its numbers, and say what matters most. Marks from 1 to 10 are fine for things without a number. For example:\n"
                f"compare these: {show('first', 0)}; {show('second', 1)}; weights: {', '.join(f'{k} {len(ks) - i}' for i, k in enumerate(ks))}\n"
                f"Less counts as better for costs, fees, distances, times and ranks; for others add \"; less {ks[0]}\"."), {"criteria": ks, "need": "numbers"}
    names = list(options)
    crit = list(dict.fromkeys(k for o in options.values() for k in o))
    if gaps := [f"{n} has no {k}" for n in names for k in crit if k not in options[n]]:
        raise ValueError(f"Every option needs the same criteria: {listed(gaps[:4])}")
    if odd := [k for k in weights if k not in crit]:
        raise ValueError(f"There is a weight for {listed(odd)}, but no option has that")
    if any(v < 0 for v in weights.values()):
        raise ValueError("A weight can't be negative")
    w = np.array([weights.get(k, 1.0 if not weights else 0.0) for k in crit], float)
    if w.sum() <= 0:
        raise ValueError("All the weights are zero")
    w /= w.sum()
    hit = lambda k, s: any(k == y or y in k.split() for y in s)
    up = np.array([True if hit(k, more) else False if hit(k, less) else not _LESS.search(k) for k in crit])
    x = np.array([[options[n][k] for k in crit] for n in names], float)
    a, b = topsis(x, w, up), weighted(x, w, up)
    order = np.argsort(-a, kind="stable")
    wins, turn = firm(x, w, up)
    first, second = order[0], order[1]
    lines = [f"{names[first]} comes first" + (f", closely before {names[second]}." if a[first] - a[second] < 0.05 else f", before {names[second]}.")]
    for i in order:
        lines.append(f"- {names[i]}: {a[i]:.0%} (weighted sum {b[i]:.0%})")
    if int(np.argmax(b)) != first:
        lines.append(f"The plain weighted sum prefers {names[int(np.argmax(b))]}, so it is a close call and the numbers don't settle it.")
    lines.append(f"Weights: {listed([f'{k} {v:.0%}' + ('' if u else ' (less is better)') for k, v, u in zip(crit, w, up)])}.")
    beaten = [names[i] for i in range(len(names)) for j in range(len(names)) if i != j and np.all(np.where(up, x[j] >= x[i], x[j] <= x[i])) and np.any(x[j] != x[i])]
    if beaten:
        lines.append(f"{listed(list(dict.fromkeys(beaten)))} can be dropped: another option is at least as good in everything.")
    near = min(((abs(t - w[j]), j, t) for j, t in enumerate(turn) if t is not None), default=None)
    lines.append(f"If your weights are off by up to half, {names[first]} still wins {wins[first]:.0%} of the time." + (f" It turns when {crit[near[1]]} weighs {near[2]:.0%} instead of {w[near[1]]:.0%}." if near else " No change of a single weight turns it."))
    return "\n".join(lines), {"ranking": [names[i] for i in order], "topsis": {names[i]: round(float(a[i]), 4) for i in order}, "sum": {names[i]: round(float(b[i]), 4) for i in order}, "wins": round(float(wins[first]), 3)}
