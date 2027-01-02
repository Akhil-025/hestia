"""
modules/ares/skills.py

Ares's decision mathematics: what an option is worth to someone who dislikes risk and what better information would be
worth, weights from comparisons in pairs, updating a belief on evidence, and choices that depend on someone else's.
Everything is worked out from your own numbers; no language model is involved.
"""
from __future__ import annotations

import math
import re
from itertools import product
from typing import Any

import numpy as np

from core.skills import Skills, listed, number

SKILLS = Skills("ares")


def _money(x: float) -> str:
    """An amount in short words.

    Args:
        x (float): The amount.

    Returns:
        str: With lakh and crore for large ones.
    """
    a, s = abs(x), "-" if x < 0 else ""
    return s + (f"{a / 1e7:.3g} crore" if a >= 1e7 else f"{a / 1e5:.3g} lakh" if a >= 1e5 else f"{a:,.0f}" if a >= 100 else f"{a:.3g}")


def parse_options(text: str) -> dict[str, list[tuple[float, float]]]:
    """Read "launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait: gain 3 lakh".

    Args:
        text (str): Options separated by semicolons or lines.

    Returns:
        dict[str, list[tuple[float, float]]]: Option -> chance and value of each outcome.

    Raises:
        ValueError: If chances don't add up or an outcome has no value.
    """
    out: dict[str, list[tuple[float, float]]] = {}
    for part in re.split(r"\s*(?:;|\n)\s*(?:or |and )?", text):
        m = re.match(r"\s*(?P<name>[^:=]{1,60}?)\s*[:=]\s*(?P<rest>.+)", part)
        if not m:
            continue
        rows = []
        for bit in re.split(r"\s*(?:,(?!\d{2,3}\b)|\bor\b|\band\b)\s*(?=[^,]*\d)", m["rest"]):
            p = re.search(r"(\d+(?:\.\d+)?)\s*%", bit)
            rest = bit.replace(p[0], " ") if p else bit
            v = number(rest)
            if v is None:
                if re.search(r"\b(?:nothing|zero|no (?:gain|loss|change))\b", rest, re.I):
                    v = 0.0
                else:
                    raise ValueError(f"\"{bit.strip()}\" has no amount")
            if re.search(r"\b(?:los[est]|losing|loss|cost|down|minus|pay)", rest, re.I):
                v = -abs(v)
            rows.append((float(p[1]) / 100 if p else None, v))
        known = sum(p for p, _ in rows if p is not None)
        blank = [i for i, (p, _) in enumerate(rows) if p is None]
        if known > 1.001 or not blank and known < 0.999:
            raise ValueError(f"The chances for {m['name'].strip()} add up to {known:.0%}, not 100%")
        out[m["name"].strip()] = [(p if p is not None else (1 - known) / len(blank), v) for p, v in rows]
    return out


def equivalent(rows: list[tuple[float, float]], tolerance: float) -> float:
    """The sure amount that is worth as much as a gamble to someone cautious (exponential utility).

    Args:
        rows (list[tuple[float, float]]): Chance and value.
        tolerance (float): Risk tolerance: about the amount you would stake on an even chance to win it or lose half of it.

    Returns:
        float: The sure amount.
    """
    worst = min(v for _, v in rows)
    return worst - tolerance * math.log(sum(p * math.exp(-(v - worst) / tolerance) for p, v in rows))


@SKILLS.add("ares_decision_value", r"(?:value|weigh|compare|which is worth more)(?: (?:these|the|my))? (?:options|gambles|bets|choices)\s*[:,]\s*(?P<q>.+)", r"what (?:is|would) (?:more|better|perfect) information (?:be )?worth\s*[:,]\s*(?P<q2>.+)")
def decision_value(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Expected value, worth after risk, and what knowing the outcome first would be worth.

    Say, for example: "value these options: launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait:
    gain 3 lakh".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``q``, the options.

    Returns:
        tuple[str, dict]: The comparison.
    """
    q = m.get("q") or m.get("q2") or ""
    t = re.search(r"[;,]?\s*(?:my )?risk tolerance\s*(?:is|of|=|:)?\s*([\d.,]+\s*(?:lakhs?|crores?|k)?)", q, re.I)
    opts = parse_options(q.replace(t[0], "") if t else q)
    if len(opts) < 2:
        raise ValueError("Give at least two options with their chances: \"value these options: launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait: gain 3 lakh\"")
    size = max(abs(v) for rows in opts.values() for _, v in rows) or 1.0
    tol = number(t[1]) if t else size
    rows = sorted(({"option": n, "mean": sum(p * v for p, v in r), "sure": equivalent(r, tol), "worst": min(v for _, v in r), "loss": sum(p for p, v in r if v < 0)} for n, r in opts.items()), key=lambda r: -r["sure"])
    top, plain = rows[0], max(rows, key=lambda r: r["mean"])
    # Perfect information, taking the options' outcomes as independent: choose after seeing what each would bring.
    informed = 0.0
    for combo in product(*opts.values()):
        informed += math.prod(p for p, _ in combo) * max(v for _, v in combo)
    worth = informed - plain["mean"]
    lines = [f"- {r['option']}: {_money(r['mean'])} on average; worth a sure {_money(r['sure'])} to someone cautious; at worst {_money(r['worst'])}" + (f", with a {r['loss']:.0%} chance of losing" if r["loss"] else "") for r in rows]
    if top is plain:
        head = f"{top['option'].capitalize()} comes out ahead, both on average and after allowing for risk."
    else:
        head = f"{plain['option'].capitalize()} pays more on average, but {top['option']} is worth more once risk counts."
    out = [head, *lines, f"Knowing beforehand how things turn out would be worth {_money(worth)} at most, so spend less than that on finding out." if worth > 0.001 * size else "Finding out more beforehand wouldn't change the choice."]
    flip = _flip(opts, top["option"], tol)
    if flip:
        out.append(flip)
    out.append(f"I assumed a risk tolerance of {_money(tol)}" + ("." if t else ", the largest amount at stake. Add \"risk tolerance 2 lakh\" to use yours."))
    return "\n".join(out), {"options": rows, "information": worth, "tolerance": tol}


def _flip(opts: dict[str, list[tuple[float, float]]], best: str, tol: float) -> str:
    """How wrong a chance may be before the choice changes.

    Args:
        opts (dict[str, list[tuple[float, float]]]): The options.
        best (str): The preferred one.
        tol (float): Risk tolerance.

    Returns:
        str: A sentence, or empty.
    """
    r = opts[best]
    if len(r) != 2:
        return ""
    rival = max((equivalent(x, tol), n) for n, x in opts.items() if n != best)
    good, bad = (0, 1) if r[0][1] > r[1][1] else (1, 0)
    for k in range(int(r[good][0] * 100), -1, -1):
        if equivalent([(k / 100, r[good][1]), (1 - k / 100, r[bad][1])], tol) < rival[0]:
            return f"It stays ahead as long as the chance of the good outcome is above {k}% (you said {r[good][0]:.0%}); below that, {rival[1]} is better."
    return ""


@SKILLS.add("ares_pairwise_ranking", r"(?:rank|weigh) my (?:priorities|criteria)\s*[:,]\s*(?P<q>.+)", r"(?P<q2>(?=.*\btimes (?:as|more) important).+)")
def pairwise(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """Weights from "price is 3 times as important as quality", with a check that the answers fit together.

    Say, for example: "rank my priorities: salary is 3 times as important as location, location is
    twice as important as title".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``q``, the comparisons.

    Returns:
        tuple[str, dict]: The weights and any contradiction.
    """
    q = m.get("q") or m.get("q2") or ""
    words = {"twice": "2 times", "two": "2", "three": "3", "four": "4", "five": "5", "half": "0.5 times", "equally": "1 times"}
    for a, b in words.items():
        q = re.sub(rf"\b{a}\b", b, q, flags=re.I)
    pairs = []
    for bit in re.split(r"\s*(?:[;,]|\band\b)\s*(?=[^;,]*(?:times|important))", q):
        k = re.match(r"(?P<a>.+?)\s+(?:is|are|matters)?\s*(?:about )?(?P<n>\d+(?:\.\d+)?)\s*(?:times|x)?\s*(?:as|more)?\s*(?:important|much)?\s*(?:as|than|to)\s+(?P<b>.+)", bit.strip(), re.I)
        if k:
            pairs.append((k["a"].strip().lower(), k["b"].strip(" .").lower(), float(k["n"])))
    names = list(dict.fromkeys(x for a, b, _ in pairs for x in (a, b)))
    if len(names) < 2:
        raise ValueError("Compare them in pairs: \"rank my priorities: salary is 3 times as important as location, location is twice as important as title\"")
    # The best fit to every ratio at once: least squares on logarithms.
    a, y = np.zeros((len(pairs) + 1, len(names))), np.zeros(len(pairs) + 1)
    for i, (p, r, n) in enumerate(pairs):
        if n <= 0:
            raise ValueError("The factors must be above zero")
        a[i, names.index(p)], a[i, names.index(r)], y[i] = 1, -1, math.log(n)
    a[-1] = 1
    if np.linalg.matrix_rank(a) < len(names):
        raise ValueError("Some of these aren't connected by any comparison. Compare one from each group")
    x = np.linalg.lstsq(a, y, rcond=None)[0]
    w = np.exp(x) / np.exp(x).sum()
    rows = sorted(zip(names, (float(v) for v in w)), key=lambda r: -r[1])
    off = sorted(((abs(math.log(n) - (x[names.index(p)] - x[names.index(r)])), p, r, n, math.exp(x[names.index(p)] - x[names.index(r)])) for p, r, n in pairs), reverse=True)
    lines = ["Your weights: " + listed([f"{n} {v:.0%}" for n, v in rows]) + "."]
    if off[0][0] > 0.35:
        _, p, r, n, fit = off[0]
        lines.append(f"Your answers don't quite fit together. You said {p} is {n:g} times {r}, but the others imply about {fit:.1f}. Look at that one again.")
    elif len(pairs) >= len(names):
        lines.append("Your answers fit together well.")
    lines.append("Use them in a decision matrix: \"" + "; ".join(f"{n}: A 8, B 6 (weight {max(1, round(v * 10))})" for n, v in rows[:2]) + "\".")
    return "\n".join(lines), {"weights": dict(rows), "misfit": round(float(off[0][0]), 3)}


@SKILLS.add("ares_update_belief", r"(?:update my belief|bayes(?:ian update)?|how sure should i be)\s*[:,]\s*(?P<q>.+)")
def update_belief(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """How sure to be after evidence.

    Say, for example: "update my belief: I was 1% sure it is cracked; if it is, the test shows it
    90% of the time, if not, 9%".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``q``: how sure you were, and how likely the evidence is if you are right and if you are wrong.

    Returns:
        tuple[str, dict]: The new belief.
    """
    n = [float(x) / 100 for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", m.get("q") or text)]
    if len(n) < 3 or len(n) % 2 == 0:
        raise ValueError("Give three percentages: \"update my belief: I was 30% sure the bearing is faulty; if it is, I'd hear this noise 80% of the time, if not, 10%\". Add two more for each further piece of evidence")
    if not 0 < n[0] < 1:
        raise ValueError("If you start at 0% or 100%, no evidence can change it. Start a little less certain")
    odds, steps = n[0] / (1 - n[0]), [n[0]]
    for a, b in zip(n[1::2], n[2::2]):
        if a <= 0 and b <= 0:
            raise ValueError("Evidence that can't happen either way says nothing")
        odds = math.inf if b == 0 else odds * a / b
        steps.append(1.0 if odds == math.inf else odds / (1 + odds))
    ratio = n[1] / n[2] if n[2] else math.inf
    power = "decisive" if ratio >= 100 or ratio <= 0.01 else "strong" if ratio >= 10 or ratio <= 0.1 else "moderate" if ratio >= 3 or ratio <= 1 / 3 else "weak"
    lines = [f"Go from {n[0]:.0%} to {steps[-1]:.0%}." + (f" (Step by step: {', '.join(format(s, '.0%') for s in steps)}.)" if len(steps) > 2 else ""),
             f"The first piece is {power} evidence: " + ("it can only happen if you are right." if ratio == math.inf else f"{ratio:.3g} times as likely if you are right as if you are wrong."),]
    if steps[-1] < 0.5 < n[1] and n[0] < 0.5:
        lines.append("It is still more likely that you're wrong, because it was unlikely to begin with. That is the step people most often miss.")
    if len(steps) > 2:
        lines.append("This counts the pieces as separate. If one follows from the other, count it once.")
    return "\n".join(lines), {"before": n[0], "after": steps[-1], "ratio": None if ratio == math.inf else ratio}


def equilibria(a: np.ndarray, b: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[np.ndarray, np.ndarray]]]:
    """Stable outcomes of a two-sided choice.

    Args:
        a (np.ndarray): Your payoffs, your choices by theirs.
        b (np.ndarray): Their payoffs, the same way round.

    Returns:
        tuple[list[tuple[int, int]], list[tuple[np.ndarray, np.ndarray]]]: Pure ones, and mixed ones as chances for each side.
    """
    from itertools import combinations
    pure = [(i, j) for i in range(a.shape[0]) for j in range(a.shape[1]) if a[i, j] >= a[:, j].max() and b[i, j] >= b[i].max()]
    mixed = []
    for k in range(2, min(a.shape) + 1):
        for r in combinations(range(a.shape[0]), k):
            for c in combinations(range(a.shape[1]), k):
                got = []
                for mat, own, other in ((a[np.ix_(r, c)], c, a.shape[1]), (b[np.ix_(r, c)].T, r, a.shape[0])):
                    # The other side's mix that makes every choice here equally good.
                    lhs = np.vstack([np.hstack([mat, -np.ones((k, 1))]), np.hstack([np.ones((1, k)), [[0]]])])
                    try:
                        sol = np.linalg.solve(lhs, np.array([0.0] * k + [1.0]))
                    except np.linalg.LinAlgError:
                        break
                    p = np.zeros(other)
                    p[list(own)] = sol[:k]
                    got.append(p)
                if len(got) == 2 and all((p >= 0).all() and p.max() < 1 - 1e-9 for p in got):
                    q, p = got
                    if (a @ q).max() <= p @ a @ q + 1e-9 and (p @ b).max() <= p @ b @ q + 1e-9 and (p > 1e-9).sum() == k:
                        mixed.append((p, q))
    return pure, mixed


@SKILLS.add("ares_game_theory", r"(?:game theory|analy[sz]e (?:this|the) (?:game|standoff|negotiation)|strategic game)\s*[:,]\s*(?P<q>.+)")
def game(ar: Any, text: str, m: dict) -> tuple[str, dict]:
    """The stable outcomes when the result depends on both sides, written as "I cut, they cut: 2, 2".

    Say, for example: "game theory: I cut, they cut: 2, 2; I cut, they hold: 5, 1; I hold, they cut:
    1, 5; I hold, they hold: 4, 4".

    Args:
        ar (Any): Ares.
        text (str): The request.
        m (dict): ``q``, the outcomes with my value and theirs.

    Returns:
        tuple[str, dict]: Advice and the reasoning.
    """
    cells: dict[tuple[str, str], tuple[float, float]] = {}
    for bit in re.split(r"\s*(?:;|\n)\s*", m.get("q") or ""):
        k = re.match(r"(?:if )?(?:i |me |we )?(?P<a>.+?)\s*(?:,|/|and|&)\s*(?:they |them |he |she |rival )?(?P<b>.+?)\s*(?::|=|->|gives?)\s*(?P<x>-?\d+(?:\.\d+)?)\s*(?:,|/|and| )\s*(?P<y>-?\d+(?:\.\d+)?)\s*\.?$", bit.strip(), re.I)
        if k:
            cells[(k["a"].strip().lower(), k["b"].strip().lower())] = (float(k["x"]), float(k["y"]))
    mine, theirs = (list(dict.fromkeys(c[i] for c in cells)) for i in (0, 1))
    if len(mine) < 2 or len(theirs) < 2:
        raise ValueError("Write every outcome with your value and theirs: \"game theory: I cut, they cut: 2, 2; I cut, they hold: 5, 1; I hold, they cut: 1, 5; I hold, they hold: 4, 4\"")
    gone = [f"{x} against {y}" for x in mine for y in theirs if (x, y) not in cells]
    if gone:
        raise ValueError(f"The result is missing for {listed(gone[:4])}")
    if max(len(mine), len(theirs)) > 5:
        raise ValueError("I can work with up to five choices on each side")
    a, b = (np.array([[cells[(x, y)][i] for y in theirs] for x in mine]) for i in (0, 1))
    pure, mixed = equilibria(a, b)
    lines = []
    best = next((i for i in range(len(mine)) if all((a[i] >= a[k]).all() for k in range(len(mine)) if k != i)), None)
    rival = next((j for j in range(len(theirs)) if all((b[:, j] >= b[:, k]).all() for k in range(len(theirs)) if k != j)), None)
    if best is not None:
        lines.append(f"\"{mine[best].capitalize()}\" is at least as good for you whatever they do.")
    if rival is not None:
        lines.append(f"They do best with \"{theirs[rival]}\" whatever you do, so expect it; your best answer is \"{mine[int(np.argmax(a[:, rival]))]}\".")
    for i, j in pure:
        lines.append(f"Stable: you {mine[i]}, they {theirs[j]} ({a[i, j]:g} for you, {b[i, j]:g} for them). Neither gains by changing alone.")
    joint = np.unravel_index(int(np.argmax(a + b)), a.shape)
    if pure and all(a[i, j] < a[joint] and b[i, j] < b[joint] for i, j in pure):
        lines.append(f"Both would do better with you {mine[joint[0]]}, they {theirs[joint[1]]}, but each is tempted to leave it. A binding promise, or meeting again and again, is what makes it hold.")
    if len(pure) > 1:
        lines.append("With more than one stable outcome, moving first or saying clearly what you'll do decides which one happens.")
    if not pure and mixed:
        p, q = mixed[0]
        lines.append("There is no steady choice here; being predictable loses. Vary at random: " + listed([f"{mine[i]} {x:.0%}" for i, x in enumerate(p) if x > 0.005]) + ". Theirs would be " + listed([f"{theirs[i]} {x:.0%}" for i, x in enumerate(q) if x > 0.005]) + ".")
    safe = int(np.argmax(a.min(axis=1)))
    lines.append(f"If you don't trust them to act sensibly, \"{mine[safe]}\" is the safest: at least {a[safe].min():g}.")
    return "\n".join(lines), {"stable": [[mine[i], theirs[j]] for i, j in pure], "mixed": [[[round(float(x), 3) for x in p], [round(float(x), 3) for x in q]] for p, q in mixed], "safest": mine[safe]}

from modules.ares import criteria_skills, verdict_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(verdict_skills.SKILLS.items)
SKILLS.items.update(criteria_skills.SKILLS.items)
