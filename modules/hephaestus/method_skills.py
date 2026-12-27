"""
modules/hephaestus/method_skills.py

Methods around a design: plans for experiments and what they show, how long parts last, and what can fail.
"""
from __future__ import annotations

import itertools
import math
import re
from typing import Any

import numpy as np

from core.local_files import need, new
from core.skills import Skills, listed, plural
from modules.hephaestus.science_skills import _plt, _save, table

SKILLS = Skills("hephaestus")


def orthogonal(p: int, k: int) -> np.ndarray:
    """An orthogonal array with p levels (a prime) in p to the k runs: the arrays Taguchi made popular.

    Args:
        p (int): Levels.
        k (int): Its size: 2 for L4 and L9, 3 for L8 and L27.

    Returns:
        np.ndarray: Runs × columns, levels from 0.
    """
    runs = np.array(list(itertools.product(range(p), repeat=k)))
    cols = [c for c in itertools.product(range(p), repeat=k) if any(c) and next(x for x in c if x) == 1]
    return (runs @ np.array(cols).T) % p


@SKILLS.add("hephaestus_experiment_plan", r"(?:make|create|design|plan)(?: me)? (?:a |an |the )?(?:(?:taguchi|doe|orthogonal array|full factorial|factorial)(?: (?:plan|design|experiments?|table))?|(?:experiment(?:al)? (?:plan|design))|design of experiments|experiments?)(?: plan)? (?:for|with|of):? (?P<f>.+)", r"(?:taguchi|doe)(?: plan)?(?: for)?:? (?P<f2>.*\d.*;.*)")
def experiment_plan(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The fewest runs that still separate the effects of several factors, as a table to fill in.

    Say, for example: "make a taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3".

    Args:
        engine (Any): Hephaestus.
        text (str): "make a taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3".
        m (dict): ``f`` lists the factors.

    Returns:
        tuple[str, dict]: The fewest runs that still separate the effects of several factors, as a
            table to fill in.

    Raises:
        ValueError: When the factors can't be read or need too many runs.
    """
    raw = m.get("f") or m.get("f2") or ""
    factors: list[tuple[str, list[str]]] = []
    for part in re.split(r"[;\n]", raw):
        q = re.match(r"\s*([A-Za-z][\w /%°-]*?)\s*[:=]?\s+(-?[\d.].*|(?:\w+(?:\s*[,/]\s*|\s+))+\w+)\s*$", part)
        if q:
            levels = [x for x in re.split(r"\s*[,/]\s*|\s+", q[2].strip()) if x]
            if len(levels) >= 2:
                factors.append((q[1].strip(), levels[:6]))
    if len(factors) < 2:
        raise ValueError("Name at least two factors with their levels: \"taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3\"")
    names, n = [f[0] for f in factors], [len(f[1]) for f in factors]
    full = math.prod(n)
    want_full = bool(re.search(r"factorial", text, re.I))
    grid, kind = None, ""
    if not want_full and len(set(n)) == 1 and n[0] in (2, 3, 5):
        p = n[0]
        k = next((k for k in (2, 3, 4) if (p ** k - 1) // (p - 1) >= len(n)), 0)
        if k and p ** k < full:
            whole = orthogonal(p, k)
            grid, kind = whole[:, : len(n)], f"L{p ** k}"
            if p == 2 and k == 3 and len(n) == 4:
                grid = whole[:, [3, 1, 0, 6]]                                      # keeps main effects apart from pairs of factors
    if grid is None:
        if full > 128:
            raise ValueError(f"All combinations would be {full} runs. Give every factor the same number of levels (2, 3 or 5) and I can do it with far fewer")
        grid, kind = np.array(list(itertools.product(*map(range, n)))), "full factorial"
    order = np.random.default_rng().permutation(len(grid))
    from openpyxl import Workbook
    from openpyxl.styles import Font
    wb = Workbook()
    ws = wb.active
    ws.title = "Plan"
    ws.append(["Order", "Run", *names, "Result"])
    num = lambda t: float(t) if re.fullmatch(r"-?\d+(?:\.\d+)?", t) else t
    place = {r: i + 1 for i, r in enumerate(order)}
    for i, row in enumerate(grid):
        ws.append([place[i], i + 1, *[num(factors[j][1][lv]) for j, lv in enumerate(row)], None])
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    f = new("hephaestus", "experiment plan.xlsx")
    wb.save(f)
    note = ""
    if kind.startswith("L"):
        note = " It assumes that factors hardly influence each other; where they do, run the combinations of those two in full."
    return f"{kind}: {len(grid)} runs instead of {full}." * (kind.startswith("L")) + f"All {len(grid)} combinations." * (not kind.startswith("L")) + f" The table is {f}.\nDo the runs in the column Order, which is shuffled so that drift doesn't pose as an effect, write what you measure under Result, then say \"evaluate the experiments in {f.name}, smaller is better\" (or larger, or as close to 5 as possible).{note}", {"file": str(f), "runs": len(grid), "kind": kind, "factors": names}


@SKILLS.add("hephaestus_doe_effects", r"(?:evaluate|analy[sz]e) (?:the |my )?(?:experiments?|taguchi|doe)(?: results?| plan| runs)?(?: in| from| of)? (?P<f>.+\.(?:xlsx|csv)\b.*)")
def experiment_result(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which factor matters, how much, and the best setting.

    Say, for example: "evaluate the experiments in plan.xlsx, smaller is better".

    Args:
        engine (Any): Hephaestus.
        text (str): "evaluate the experiments in plan.xlsx, smaller is better".
        m (dict): ``f`` names the table.

    Returns:
        tuple[str, dict]: Effects in the order of their weight.

    Raises:
        ValueError: When results are missing.
    """
    import pandas as pd
    p = need(text, (".xlsx", ".csv"), "table")
    df = table(p) if p.suffix.lower() == ".csv" else pd.read_excel(p)
    df.columns = [str(c).strip() for c in df.columns]
    res = [c for c in df.columns if re.match(r"(?:result|response|y\b|measured)", c, re.I)] or [df.columns[-1]]
    fac = [c for c in df.columns if c not in res and not re.fullmatch(r"(?:order|run|no\.?|nr\.?|#|trial|date|note)", c, re.I) and 2 <= df[c].nunique() <= 8]
    y = df[res].apply(pd.to_numeric, errors="coerce")
    if y.isna().any().any() or not fac or len(df) < 4:
        raise ValueError(f"{int(y.isna().any(axis=1).sum())} of the {len(df)} runs have no result yet in the column {res[0]}" if y.isna().any().any() else "I need a table with one column for each factor and a column Result")
    goal = re.search(r"(?:close to|near|target|nominal)\D{0,12}(-?\d+(?:\.\d+)?)", text, re.I)
    small = bool(re.search(r"small|low|less|minimi", text, re.I))
    v = y.to_numpy(float)
    if goal:
        score = -10 * np.log10(np.mean((v - float(goal[1])) ** 2, axis=1) + 1e-12)
    elif small:
        score = -10 * np.log10(np.mean(v ** 2, axis=1) + 1e-12)
    else:
        score = -10 * np.log10(np.mean(1 / np.where(np.abs(v) < 1e-12, 1e-12, v) ** 2, axis=1))
    mean = v.mean(axis=1)
    total = float(((score - score.mean()) ** 2).sum()) or 1e-12
    rows, best = [], {}
    for c in fac:
        g = pd.Series(score).groupby(df[c].to_numpy()).mean()
        cnt = pd.Series(score).groupby(df[c].to_numpy()).size()
        ss = float((cnt * (g - score.mean()) ** 2).sum())
        lv = g.idxmax()
        best[c] = lv
        mm = pd.Series(mean).groupby(df[c].to_numpy()).mean()
        rows.append((ss / total, c, lv, mm))
    rows.sort(key=lambda r: -r[0])
    pred = float(mean.mean() + sum(mm[lv] - mean.mean() for _, _, lv, mm in rows))
    rest = max(0.0, 1 - sum(r[0] for r in rows))
    plt = _plt()
    fig, axs = plt.subplots(1, len(rows), figsize=(max(5, 1.9 * len(rows) + 1), 3.2), sharey=True, squeeze=False)
    for ax, (_, c, _, mm) in zip(axs[0], rows):
        ax.plot([str(i) for i in mm.index], mm.to_numpy(), "o-")
        ax.set_title(c, fontsize=10)
    axs[0][0].set_ylabel(res[0])
    pic = _save(fig, "effects")
    tell = f"as close to {goal[1]} as possible" if goal else "as small as possible" if small else "as large as possible"
    return f"You want {res[0]} {tell}. Weight of each factor:\n" + "\n".join(f"- {c}: {s:.0%}, best at {lv} (averages {', '.join(f'{i}: {x:.4g}' for i, x in mm.items())})" for s, c, lv, mm in rows) + f"\nBest setting: {listed([f'{c} {lv}' for c, lv in best.items()])}; I expect about {pred:.4g} there. {rest:.0%} stays unexplained" + (", which is a lot: a factor is missing, or two of them act together." if rest > 0.3 else ".") + f" Run the best setting once more to confirm it. Picture: {pic}", {"weights": {c: s for s, c, _, _ in rows}, "best": {k: (x.item() if hasattr(x, "item") else x) for k, x in best.items()}, "expected": pred, "unexplained": rest, "file": pic}


@SKILLS.add("hephaestus_reliability", r"(?:weibull|life|reliability)(?: analysis| fit| plot)? (?:of|for|from):? (?P<d>.*\d.*)", r"how long (?:do|will) (?:they|these|parts|the parts) last(?: if| when)?(?: they failed (?:at|after))?:? (?P<d2>.*\d.*)")
def reliability(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """How long parts last, from the lives of some of them; those still running count too (written 400+).

    Say, for example: "weibull of 120, 190, 230, 310, 400+ hours".

    Args:
        engine (Any): Hephaestus.
        text (str): "weibull of 120, 190, 230, 310, 400+ hours".
        m (dict): ``d`` holds the lives.

    Returns:
        tuple[str, dict]: Shape, typical life, early failures and the picture.

    Raises:
        ValueError: When there are too few failures.
    """
    from scipy.optimize import brentq
    from scipy.stats import norm
    raw = m.get("d") or m.get("d2") or ""
    data = [(float(a.replace(",", "")), bool(b)) for a, b in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(\+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", raw))]
    t = np.array([x for x, _ in data])
    ran = np.array([r for _, r in data])
    if (~ran).sum() < 3 or t.min() <= 0:
        raise ValueError("I need at least three failures, for example \"weibull of 120, 190, 230, 310, 400+ hours\" (a plus means: still running)")
    if len(set(t[~ran])) < 2:
        raise ValueError("All failed at the same time; there is nothing to fit")
    unit = next((u for u in ("hours", "cycles", "km", "days", "years", "months", "minutes") if u in raw.lower()), "")
    x = t / t.max()
    r = (~ran).sum()
    g = lambda b: float((x ** b * np.log(x)).sum() / (x ** b).sum() - 1 / b - np.log(x[~ran]).sum() / r)
    beta = brentq(g, 0.02, 200)
    eta = float((x ** beta).sum() / r) ** (1 / beta) * t.max()
    life = lambda q: eta * (-math.log(1 - q)) ** (1 / beta)
    spread = norm.ppf(0.95) * 0.7797 / math.sqrt(r)
    kind = "they fail early: look at assembly, material or running in" if beta < 0.9 else "they fail by chance, whatever their age, so replacing them early doesn't help" if beta < 1.15 else "they wear out, so replacing them in time helps" if beta < 4.5 else "they wear out at almost the same age"
    order = np.argsort(t)
    ranks, prev, n = [], 0.0, len(t)
    for pos, i in enumerate(order):                                                # median ranks, with those still running taken into account
        if not ran[i]:
            prev += (n + 1 - prev) / (n - pos + 1)
            ranks.append((t[i], (prev - 0.3) / (n + 0.4)))
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 4))
    ax.plot([a for a, _ in ranks], [math.log(-math.log(1 - q)) for _, q in ranks], "o")
    tt = np.geomspace(min(t.min(), life(0.01)), max(t.max(), life(0.99)), 50)
    ax.plot(tt, beta * np.log(tt / eta))
    ticks = [0.01, 0.05, 0.1, 0.2, 0.5, 0.632, 0.9, 0.99]
    ax.set_yticks([math.log(-math.log(1 - q)) for q in ticks], [f"{q:.0%}" if q != 0.632 else "63.2%" for q in ticks])
    ax.set_xscale("log")
    ax.set(xlabel="Life" + (f" ({unit})" if unit else ""), ylabel="Failed")
    p = _save(fig, "weibull")
    u = f" {unit}" if unit else ""
    mean = eta * math.gamma(1 + 1 / beta)
    return f"Shape {beta:.2f} (90% sure: {beta * math.exp(-spread):.2f} to {beta * math.exp(spread):.2f}): {kind}.\n63% have failed by {eta:.4g}{u}, half by {life(0.5):.4g}{u}, the first 10% by {life(0.1):.4g}{u} (B10) and 1% by {life(0.01):.3g}{u}. The average life is {mean:.4g}{u}.\nFrom {plural(int(r), 'failure')}" + (f" and {plural(int(ran.sum()), 'part')} still running" if ran.any() else "") + f". Picture: {p}" + ("\nWith so few failures the early figures are a guess." if r < 10 else ""), {"shape": beta, "scale": eta, "b10": life(0.1), "b1": life(0.01), "mean": mean, "file": p}


#: What usually fails in common parts: how, what follows, why, how to notice; severity, occurrence and detection from 1 to 10 as a start.
FAILS: dict[str, list[tuple]] = {
    "pump": [("Cavitation", "Flow drops, impeller is eaten away", "Suction pressure too low, inlet blocked", "Noise, pressure sensor", 7, 5, 5), ("Shaft seal leaks", "Fluid escapes", "Wear, dry running", "Look, leak sensor", 6, 6, 4), ("Motor doesn't start", "No flow", "Winding, controller, blocked rotor", "Current, flow switch", 9, 3, 3)],
    "bearing": [("Fatigue of the raceway", "Noise, play, then seizure", "Overload, end of life", "Vibration", 7, 4, 4), ("Runs dry", "Heat, seizure", "Grease lost or old", "Temperature, noise", 8, 4, 5), ("Dirt gets in", "Early wear", "Seal damaged", "Vibration", 6, 5, 5)],
    "shaft": [("Fatigue crack", "Breaks without warning", "Sharp shoulder, keyway, bending", "Dye test, vibration", 9, 3, 7), ("Bends", "Vibration, bearing load", "Overload, bad handling", "Run-out measurement", 6, 3, 4)],
    "gear": [("Tooth breaks at its root", "No torque, parts in the housing", "Overload, fatigue", "Noise, oil debris", 9, 3, 5), ("Pitting of the flanks", "Noise, wear", "Contact pressure, poor oil", "Inspection, oil sample", 6, 5, 5), ("Scuffing", "Heat, fast wear", "Too little oil, wrong oil", "Oil temperature", 7, 3, 5)],
    "seal": [("Hardens and leaks", "Fluid or gas escapes", "Heat, age, wrong material", "Leak test", 7, 5, 5), ("Pinched at assembly", "Leaks from the start", "Sharp edge, no lead-in", "Pressure test", 7, 4, 2)],
    "bolt": [("Works loose", "Parts move, then fall off", "Vibration, too little preload", "Torque check, paint mark", 8, 5, 5), ("Fatigue under the head", "Breaks", "Too little preload, bending", "Hard to see", 9, 3, 7), ("Thread strips", "Clamping lost", "Too short engagement, overtightened", "Torque curve", 7, 3, 3)],
    "motor": [("Winding burns out", "Stops, smoke", "Overload, no cooling", "Temperature, current", 8, 3, 3), ("Bearing wears", "Noise, then blocks", "Life, side load", "Vibration", 7, 4, 4)],
    "battery": [("Thermal runaway", "Fire", "Overcharge, short circuit, damage", "Cell voltage and temperature", 10, 2, 4), ("Loses capacity", "Short running time", "Cycles, heat", "Capacity test", 5, 7, 3), ("Cells drift apart", "Early cut-off", "No balancing", "Cell voltages", 6, 5, 3)],
    "fan": [("Blocked", "Overheating", "Dust, cable", "Speed signal", 7, 5, 3), ("Imbalance", "Noise, bearing wear", "Dirt on the blades", "Vibration", 5, 5, 4)],
    "weld": [("Cracks at its toe", "Leak or fracture", "Fatigue, notch", "Dye or ultrasonic test", 9, 4, 6), ("Lack of fusion", "Low strength", "Too little heat, dirty joint", "Ultrasonic, X-ray", 9, 3, 7)],
    "valve": [("Sticks", "No opening or no closing", "Dirt, corrosion", "Position feedback", 8, 4, 4), ("Leaks inside", "Pressure doesn't hold", "Worn seat", "Leak test", 6, 5, 5)],
    "hose": [("Bursts", "Fluid escapes under pressure", "Age, pressure peaks, kink", "Inspection", 9, 3, 5), ("Slips off its fitting", "Sudden loss of fluid", "Clamp loose", "Pull test", 8, 3, 3)],
    "heat exchanger": [("Fouls", "Too little heat moved", "Lime, dirt", "Outlet temperatures", 5, 6, 3), ("Leaks between the sides", "Fluids mix", "Corrosion, vibration", "Pressure test, analysis", 8, 3, 6)],
    "fuel cell stack": [("Membrane dries out", "Voltage falls, pinholes", "Too little humidity, too hot", "Cell voltage, impedance", 8, 4, 4), ("Flooding", "Voltage collapses", "Too much water, low gas speed", "Cell voltage, pressure drop", 7, 5, 4), ("Hydrogen leaks", "Fire or explosion", "Seal or membrane damaged", "Hydrogen sensor, pressure decay", 10, 2, 3), ("Hydrogen starvation", "Carbon corrodes, lasting damage", "Load jumps faster than the supply", "Cell voltage", 9, 3, 5)],
    "hydrogen tank": [("Valve leaks", "Hydrogen escapes", "Seal, dirt", "Sensor, pressure decay", 10, 2, 3), ("Damaged by impact", "Bursts", "Crash, fall", "Inspection after every fall", 10, 1, 6)],
    "sensor": [("Drifts", "Wrong control", "Age, heat", "Compare with a second one", 6, 5, 7), ("Cable breaks", "No signal", "Movement, vibration", "Signal range check", 6, 5, 2)],
    "controller": [("Program hangs", "No control", "Fault in the program, disturbance", "Watchdog", 8, 3, 3), ("Supply fails", "Everything stops", "Loose plug, fuse", "Voltage monitor", 8, 3, 2)],
    "propeller": [("Breaks", "Loss of lift, crash", "Impact, fatigue", "Look before each flight", 10, 3, 4), ("Imbalance", "Vibration, blurred sensors", "Damage, production", "Balancer", 5, 5, 3)],
    "frame": [("Cracks at a joint", "Loses stiffness, then breaks", "Fatigue, notch", "Inspection", 9, 3, 5), ("Bends", "Parts out of line", "Overload", "Measurement", 6, 3, 3)],
    "spring": [("Breaks", "No force", "Fatigue, corrosion", "Function test", 7, 3, 4), ("Sets", "Force falls", "Heat, overload", "Force test", 5, 4, 4)],
}
_SAME = {"fuel cell": "fuel cell stack", "stack": "fuel cell stack", "screw": "bolt", "wheel": "bearing", "cooler": "heat exchanger", "radiator": "heat exchanger", "rotor": "propeller", "chassis": "frame", "housing": "frame", "o-ring": "seal", "gasket": "seal", "electronics": "controller", "pcb": "controller", "compressor": "pump", "tank": "hydrogen tank"}


@SKILLS.add("hephaestus_fmea", r"(?:make|create|write|start)(?: me)? (?:a |an |the )?(?:fmea|failure mode(?:s)?(?: and effects)?(?: analysis)?) (?:for|of|with):? (?P<w>.+)", r"what can (?:fail|go wrong|break) (?:in|on|with) (?:a |an |the |my )?(?P<w2>.+)", check=lambda m: bool(m.get("w")) or _parts(m.get("w2", "")) != [])
def fmea(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A failure mode table with usual failures filled in and risk numbers that calculate themselves.

    Say, for example: "make an fmea for a pump with bearing, seal and motor".

    Args:
        engine (Any): Hephaestus.
        text (str): "make an fmea for a drone with fuel cell stack, battery, motor and propeller".
        m (dict): ``w`` names the thing and its parts.

    Returns:
        tuple[str, dict]: The table and the worst rows.

    Raises:
        ValueError: When I know none of the parts.
    """
    from openpyxl import Workbook
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Font, PatternFill
    w = m.get("w") or m.get("w2") or ""
    parts = _parts(w)
    if not parts:
        raise ValueError(f"Name the parts, for example \"make an fmea for a pump with bearing, seal and motor\". I know {listed(sorted(FAILS))}")
    rows = sorted(((p, *r) for p in parts for r in FAILS[p]), key=lambda r: -r[5] * r[6] * r[7])
    if m.get("w2") and not re.search(r"\b(?:table|sheet|fmea)\b", text, re.I):
        return "\n".join(f"- {p.capitalize()}: {how[0].lower() + how[1:]} ({why[0].lower() + why[1:]}). {after}. Notice it by: {see[0].lower() + see[1:]}." for p, how, after, why, see, *_ in rows[:12]) + "\nSay \"make an fmea for\" these for a table with risk numbers.", {"rows": rows}
    wb = Workbook()
    ws = wb.active
    ws.title = "FMEA"
    ws.append(["Part", "How it fails", "What follows", "Why", "How it is noticed", "Severity", "Occurrence", "Detection", "RPN", "Action", "Who", "By when", "Severity after", "Occurrence after", "Detection after", "RPN after"])
    for i, r in enumerate(rows, 2):
        ws.append([r[0].capitalize(), *r[1:], f"=F{i}*G{i}*H{i}", None, None, None, None, None, None, f'=IF(COUNT(M{i}:O{i})=3,M{i}*N{i}*O{i},"")'])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, wide in zip("ABCDEFGHIJKLMNOP", (18, 24, 30, 30, 26, 9, 11, 10, 8, 32, 12, 12, 10, 12, 11, 10)):
        ws.column_dimensions[col].width = wide
        for c in ws[col]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.conditional_formatting.add(f"I2:I{len(rows) + 1}", CellIsRule(operator="greaterThanOrEqual", formula=["120"], fill=PatternFill("solid", bgColor="F4C7B8")))
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = f"A1:P{len(rows) + 1}"
    p = new("hephaestus", "fmea.xlsx")
    wb.save(p)
    return f"Here is the table with {plural(len(rows), 'failure')} of {listed(parts)}: {p}\nHighest risk numbers to begin with:\n" + "\n".join(f"- {r[0].capitalize()}, {r[1].lower()}: {r[5] * r[6] * r[7]}" for r in rows[:5]) + "\nThe failures are the usual ones and the ratings a start, not a judgement of your design. Go through them with someone who knows the machine, add what is special about it, and act on every severity of 9 or 10 whatever its number.", {"file": str(p), "parts": parts, "rows": len(rows)}


def _parts(words: str) -> list[str]:
    """The parts in some words for which failures are known.

    Args:
        words (str): Such as "a pump with bearing and seal".

    Returns:
        list[str]: Their names, each once.
    """
    t = " " + re.sub(r"[^a-z -]", " ", words.lower()) + " "
    out = []
    for name in sorted([*FAILS, *_SAME], key=lambda n: -len(n)):
        if re.search(rf"\b{re.escape(name)}(?:s|es)?\b", t):
            t = re.sub(rf"\b{re.escape(name)}(?:s|es)?\b", " ", t)
            out.append(_SAME.get(name, name))
    return list(dict.fromkeys(out))
