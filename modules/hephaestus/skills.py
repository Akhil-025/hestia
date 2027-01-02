"""
modules/hephaestus/skills.py

Hephaestus's deeper engineering: finding the lightest design that meets your limits, tolerances carried through any
calculator by simulation, fatigue life from a load history, and topology optimisation that writes a printable part.

The first two are built on the calculators in ``mech/``: they change the numbers in your request and run the same
checked formulas again, thousands of times, so they can't drift away from what "calculate" would tell you.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from core.skills import Skills, listed, plural

SKILLS = Skills("hephaestus")
_TOL = re.compile(r"(?P<v>\d[\d,]*(?:\.\d+)?)\s*(?P<u>[^\W\d_][\w/·²³°^]*|%)?\s*(?:±|\+/-|\+-|plus or minus)\s*(?P<t>\d+(?:\.\d+)?)\s*(?P<tu>%|percent|[^\W\d_][\w/·²³°^]*)?", re.U)
_SCALE = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "um": 1e-6, "µm": 1e-6, "n": 1.0, "kn": 1e3, "mn": 1e6, "pa": 1.0, "kpa": 1e3, "mpa": 1e6, "gpa": 1e9, "bar": 1e5}
#: What each result means, its unit, its scale, and whether more is better (1), less is better (-1).
_OUT = {"safety_factor": ("safety factor", "", 1.0, 1), "stress_Pa": ("stress", "MPa", 1e-6, -1), "deflection_m": ("deflection", "mm", 1e3, -1), "von_mises_Pa": ("von Mises stress", "MPa", 1e-6, -1), "hoop_Pa": ("hoop stress", "MPa", 1e-6, -1),
        "shear_Pa": ("shear stress", "MPa", 1e-6, -1), "dp_Pa": ("pressure drop", "kPa", 1e-3, -1), "goodman": ("Goodman safety factor", "", 1.0, 1), "power_W": ("power", "W", 1.0, -1), "life_h": ("life", "h", 1.0, 1), "Re": ("Reynolds number", "", 1.0, 0)}


def _solve(text: str) -> dict:
    """Run a calculator.

    Args:
        text (str): The calculation in words.

    Returns:
        dict: Its results.

    Raises:
        ValueError: If nothing fits or values are missing.
    """
    import modules.hephaestus.mech.workshop                # noqa: F401  (registers the calculators)
    from modules.hephaestus.mech import core
    out = core.solve(text)
    if out is None:
        raise ValueError("I don't know which calculation that is. Say it like \"cantilever beam 2 m long, 5 kN at the tip, 50x100 mm steel\"")
    if out.clarify or out.data.get("error"):
        raise ValueError(out.text)
    return out.data


# ------------------------------------------------------------------ tolerances
def simulate(text: str, runs: int = 1500, seed: int = 7) -> dict:
    """Vary every value that carries a tolerance and run the calculation again and again.

    Args:
        text (str): The calculation, with "±" after the values that vary.
        runs (int): How many times. Defaults to ``1500``.
        seed (int): Random seed. Defaults to ``7``.

    Returns:
        dict: ``nominal``, ``rows`` (result name -> values), ``inputs`` (name and samples) and ``failed``, runs that gave no result.

    Raises:
        ValueError: If no value has a tolerance.
    """
    spots = list(_TOL.finditer(text))
    if not spots:
        raise ValueError("Give at least one value a tolerance, such as \"2 m ± 5 mm\" or \"5 kN ± 10%\"")
    rng, inputs, parts, at = np.random.default_rng(seed), [], [], 0
    for m in spots:
        v, t, u, tu = float(m["v"].replace(",", "")), float(m["t"]), m["u"] or "", (m["tu"] or "").lower()
        if tu in ("%", "percent"):
            spread = v * t / 100
        elif tu and tu != u.lower():
            if tu not in _SCALE or u.lower() not in _SCALE:
                raise ValueError(f"I can't compare {tu} with {u}. Give the tolerance in {u} or in percent")
            spread = t * _SCALE[tu] / _SCALE[u.lower()]
        else:
            spread = t
        # A stated tolerance is read as two standard deviations and cut off at three.
        inputs.append((f"{m['v']} {u}".strip(), v + spread / 2 * np.clip(rng.standard_normal(runs), -3, 3)))
        parts += [text[at:m.start()], (len(inputs) - 1, u)]
        at = m.end()
    parts.append(text[at:])

    def write(values: list[float]) -> str:
        """The request with these values in it.

        Args:
            values (list[float]): One for each tolerance.

        Returns:
            str: The request.
        """
        return "".join(p if isinstance(p, str) else f"{values[p[0]]:.8g} {p[1]}" for p in parts)
    nominal = _solve(write([float(m["v"].replace(",", "")) for m in spots]))
    keys = [k for k in _OUT if isinstance(nominal.get(k), (int, float))] or [k for k, v in nominal.items() if isinstance(v, (int, float)) and k != "calc"][:3]
    rows: dict[str, list] = {k: [] for k in keys}
    used, failed = [], 0
    for i in range(runs):
        try:
            r = _solve(write([float(s[i]) for _, s in inputs]))
            vals = [float(r[k]) for k in keys]
        except (ValueError, KeyError, TypeError):
            failed += 1
            continue
        used.append(i)
        for k, x in zip(keys, vals):
            rows[k].append(x)
    if len(used) < runs / 2:
        raise ValueError("Most variations gave no result, so I can't say how the tolerances matter")
    return {"nominal": nominal, "rows": {k: np.array(v) for k, v in rows.items()}, "inputs": [(n, s[used]) for n, s in inputs], "failed": failed}


def _shares(inputs: list, y: np.ndarray) -> list[tuple[str, float]]:
    """How much of a result's scatter each input causes.

    Args:
        inputs (list): Name and samples.
        y (np.ndarray): How strong each part is.

    Returns:
        list[tuple[str, float]]: Name and share, largest first.
    """
    def rank(a: np.ndarray) -> np.ndarray:
        """Ranks, which catch any steady relation.

        Args:
            a (np.ndarray): Values.

        Returns:
            np.ndarray: Their order.
        """
        return np.argsort(np.argsort(a)).astype(float)
    r2 = [(n, float(np.corrcoef(rank(x), rank(y))[0, 1] ** 2) if x.std() and y.std() else 0.0) for n, x in inputs]
    total = sum(v for _, v in r2) or 1.0
    return sorted(((n, v / total) for n, v in r2), key=lambda r: -r[1])


@SKILLS.add("hephaestus_uncertainty", r"(?P<q>(?=.*(?:±|\+/-|\+-|plus or minus))(?=.*(?:beam|cantilever|shaft|column|vessel|pipe|spring|bolt|gear|weld|press ?fit|fatigue|bearing|pressure drop|drag|stress)).+)", r"(?:how uncertain is|run a tolerance simulation (?:for|of|on)|how reliable is)\s*:?\s*(?P<q2>.*\d.*)")
def uncertainty(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Carry tolerances through a calculation.

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q``, the calculation.

    Returns:
        tuple[str, dict]: The spread of each result, what causes it, and the chance of failure.
    """
    s = simulate(m.get("q") or m.get("q2") or text)
    lines, data = [f"With those tolerances ({len(next(iter(s['rows'].values())))} variations):"], {}
    first = None
    for k, y in s["rows"].items():
        label, unit, by, better = _OUT.get(k, (k, "", 1.0, 0))
        lo, mid, hi = (float(x) * by for x in np.percentile(y, [2.5, 50, 97.5]))
        lines.append(f"- {label}: {mid:.4g} {unit}".rstrip() + f", 95% between {lo:.4g} and {hi:.4g}")
        data[k] = {"low": lo, "median": mid, "high": hi, "unit": unit}
        if first is None and better:
            first = (label, y)
    if first:
        causes = _shares(s["inputs"], first[1])
        if len(causes) > 1:
            lines.append(f"The scatter in {first[0]} comes from " + listed([f"{n} ({v:.0%})" for n, v in causes[:4]]) + ". Tighten the first to gain most.")
            data["causes"] = causes
    sf = s["rows"].get("safety_factor", s["rows"].get("goodman"))
    if sf is not None:
        p = float((sf < 1).mean())
        lines.append(f"Chance of falling below a safety factor of 1: {'under ' + format(3 / len(sf), '.1%') if p == 0 else format(p, '.1%')}. The material's own strength isn't varied.")
        data["failure"] = p
    lines.append("I read each tolerance as two standard deviations of a normal distribution.")
    return "\n".join(lines), data


# ------------------------------------------------------------------ the lightest design
_ROUND = [5, 6, 8, 10, 12, 14, 15, 16, 18, 20, 22, 25, 28, 30, 32, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 110, 120, 140, 160, 180, 200, 250, 300]
_FLAT = [5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250, 300]
_WALL = [1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20]
_TRY = ("Structural steel S235", "steel"), ("6061", "6061 aluminium"), ("7075", "7075 aluminium"), ("304", "304 stainless steel"), ("Ti", "Ti-6Al-4V")


def _sections(kind: str) -> list[tuple[str, float]]:
    """Stock sections to try.

    Args:
        kind (str): ``round``, ``tube``, ``bar`` or ``box``.

    Returns:
        list[tuple[str, float]]: The section in the calculators' words, and its area in mm².
    """
    if kind == "round":
        return [(f"Ø{d} mm round", math.pi * d * d / 4) for d in _ROUND]
    if kind == "tube":
        return [(f"Ø{d}x{t} mm tube", math.pi * (d - t) * t) for d in _ROUND if d >= 10 for t in _WALL if t <= d / 5 and d / t <= 60]
    if kind == "bar":
        return [(f"{b}x{h} mm", float(b * h)) for b in _FLAT for h in _FLAT if b <= h <= 6 * b]
    return [(f"{b}x{h}x{t} mm box", 2.0 * t * (b + h - 2 * t)) for b in _FLAT if b >= 20 for h in _FLAT if b <= h <= 3 * b for t in _WALL if 1.5 <= t <= b / 5 and h / t <= 60]


def limits(text: str) -> dict[str, float]:
    """The limits a design must meet.

    Args:
        text (str): The request.

    Returns:
        dict[str, float]: ``deflection_m`` and ``safety_factor``.
    """
    out = {"safety_factor": 1.5}
    m = re.search(r"safety factor (?:of |at least |above |over |>=? ?)*(\d+(?:\.\d+)?)|(?:SF|FoS)\s*(?:of|=|>=?)?\s*(\d+(?:\.\d+)?)", text, re.I)
    if m:
        out["safety_factor"] = float(m[1] or m[2])
    m = re.search(r"(?:deflection|deflect|sag|bend(?:ing)?)\w* (?:of |by |is |stays |must be |no |not )*(?:under|below|less than|at most|max(?:imum)?|more than|within|<=?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\b", text, re.I) or re.search(r"(?:under|below|less than|at most|max(?:imum)?)\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)\s*(?:of )?(?:deflection|sag)", text, re.I)
    if m:
        out["deflection_m"] = float(m[1]) * _SCALE[m[2].lower()]
    return out


@SKILLS.add("hephaestus_optimize_design", r"(?:optimi[sz]e|minimi[sz]e the (?:mass|weight) of|find the lightest|design the lightest|(?:what is|what's) the lightest)\s*(?:design (?:for|of) )?(?:a |an |the |my )?\s*:?\s*(?P<q>.*(?:beam|cantilever|shaft|column|strut).*)")
def optimize(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """The lightest stock section, and material, that meets the limits.

    Say, for example: "find the lightest cantilever beam 1.5 m long with 2 kN at the tip, deflection
    under 5 mm".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q``, the part and its load without a section.

    Returns:
        tuple[str, dict]: The best design of each shape.
    """
    from modules.hephaestus.mech import materials as mats
    want, body = limits(text), m.get("q") or text
    # Take the limits out, so "deflection under 5 mm" isn't read as a size.
    clean = re.sub(r"[,;]?\s*(?:and |with |for )?(?:a |the )?(?:maximum |max )?(?:safety factor|deflection|sag|deflect\w*|fos\b|sf\b)[^,;]*|[,;]?\s*(?:under|below|less than|at most)\s*\d+(?:\.\d+)?\s*(?:mm|cm|m)\s*(?:of )?(?:deflection|sag)", "", body, flags=re.I)
    named = mats.find(body)
    shaft = bool(re.search(r"\bshaft\b", clean, re.I))
    kinds = [k for k, w in (("tube", r"tubes?|pipes?|hollow"), ("round", r"rounds?|solid rod"), ("box", r"box|square hollow"), ("bar", r"rectang\w*|flat bar")) if re.search(rf"\b(?:{w})\b", clean, re.I)] or (["round"] if shaft else ["bar", "round", "tube", "box"])
    if shaft:
        kinds = [k for k in kinds if k == "round"] or ["round"]
    clean = re.sub(r"\b(?:tube|pipe|hollow|round|box|rectangular|flat|bar|solid|square)\b", " ", clean, flags=re.I)
    span = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)\b", clean)
    length = float(span[1]) * _SCALE[span[2].lower()] if span else 1.0
    choices = [(named, "")] if named else [(x, w) for k, w in _TRY if (x := mats.find(k)) is not None]
    best: list[dict] = []
    tried, problem = 0, ""
    for mat, word in choices:
        for kind in kinds:
            rows = sorted(_sections(kind), key=lambda s: s[1])
            for name, area in rows:                        # lightest first: the first that passes is the best of its kind
                try:
                    r = _solve(f"{clean}, {name.replace(' round', ' diameter shaft') if shaft else name} {word}")
                except ValueError as exc:
                    problem = str(exc)
                    if tried == 0 and kind == kinds[-1] and mat is choices[-1][0]:
                        raise
                    break
                tried += 1
                sf = r.get("safety_factor", r.get("n", 0.0)) or 0.0
                if sf >= want["safety_factor"] and r.get("deflection_m", 0.0) <= want.get("deflection_m", math.inf):
                    best.append({"section": name, "material": mat.name, "mass": area * 1e-6 * length * mat.density, "safety_factor": sf, "deflection_m": r.get("deflection_m")})
                    break
    if not tried:
        raise ValueError(problem or "I couldn't run that calculation")
    if not best:
        raise ValueError(f"No stock section up to 300 mm meets a safety factor of {want['safety_factor']:g}" + (f" with at most {want['deflection_m'] * 1e3:g} mm of deflection" if "deflection_m" in want else ""))
    best.sort(key=lambda b: b["mass"])
    top = best[0]

    def say(b: dict) -> str:
        """One design in words.

        Args:
            b (dict): The design.

        Returns:
            str: The line.
        """
        return f"{b['section']}, {b['material']}: {b['mass']:.3g} kg" + ("" if span else " a metre") + f", safety factor {b['safety_factor']:.2f}" + (f", deflection {b['deflection_m'] * 1e3:.2f} mm" if b["deflection_m"] is not None else "")
    lines = [f"Lightest that holds (safety factor at least {want['safety_factor']:g}" + (f", deflection at most {want['deflection_m'] * 1e3:g} mm" if "deflection_m" in want else "") + f"): {say(top)}."]
    if len(best) > 1:
        lines += ["Next best:"] + [f"- {say(b)} (+{b['mass'] / top['mass'] - 1:.0%})" for b in best[1:5]]
    lines.append(f"I checked {tried} stock sections with the same formulas as a normal calculation. Local buckling of thin walls, joints, fatigue and price aren't included.")
    return "\n".join(lines), {"best": best[:8], "tried": tried}


# ------------------------------------------------------------------ fatigue
def rainflow(series: list[float]) -> list[tuple[float, float, float]]:
    """Count the cycles in a load history (ASTM E1049 rainflow).

    Args:
        series (list[float]): The history.

    Returns:
        list[tuple[float, float, float]]: Range, mean and count (1 or 0.5).
    """
    turns: list[float] = []
    for x in series:
        if len(turns) >= 2 and (turns[-1] - turns[-2]) * (x - turns[-1]) >= 0:
            turns[-1] = x
        elif not turns or x != turns[-1]:
            turns.append(x)
    out, stack = [], []
    for x in turns:
        stack.append(x)
        while len(stack) >= 3:
            a, b = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if a < b:
                break
            if len(stack) == 3:
                out.append((b, (stack[0] + stack[1]) / 2, 0.5))
                stack.pop(0)
            else:
                out.append((b, (stack[-2] + stack[-3]) / 2, 1.0))
                del stack[-3:-1]
    out += [(abs(b - a), (a + b) / 2, 0.5) for a, b in zip(stack, stack[1:])]
    return out


def damage(cycles: list[tuple[float, float, float]], sut: float, se: float) -> list[tuple[float, float, float, float]]:
    """Miner damage of each cycle, with Goodman's mean-stress correction and a line from 0.9 Sut at 1000 to Se at a million cycles.

    Args:
        cycles (list[tuple[float, float, float]]): From ``rainflow``.
        sut (float): Tensile strength, in the unit of the history.
        se (float): Endurance limit.

    Returns:
        list[tuple[float, float, float, float]]: Damage, amplitude, mean and count, worst first.

    Raises:
        ValueError: If a peak exceeds the strength.
    """
    b = -math.log10(0.9 * sut / se) / 3
    rows = []
    for rng, mean, n in cycles:
        amp = rng / 2
        if amp + abs(mean) >= sut:
            raise ValueError(f"The stress reaches {amp + abs(mean):.0f} MPa, which is over the tensile strength of {sut:.0f} MPa, so it would break at once")
        eq = amp / (1 - max(0.0, mean) / sut)
        # Small cycles do harm too once larger ones have started a crack, so the line goes on below Se with half its slope (Haibach).
        life = 1e6 * (eq / se) ** (1 / b if eq >= se else 2 / b - 1) if eq > 0 else math.inf
        rows.append((n / max(life, 1.0), amp, mean, n))
    return sorted(rows, reverse=True)


@SKILLS.add("hephaestus_fatigue_life", r"(?:what is the |estimate the |calculate the )?fatigue life (?:for|of|from|under) (?P<q>.+)", r"rainflow (?:count|analysis)?\s*(?:for|of|on)?\s*:?\s*(?P<q2>.+)")
def fatigue_life(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Life under a varying load, from typed stresses or a CSV file.

    Say, for example: "fatigue life for stress 0, 180, -60, 220, 0 MPa in steel".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q``, the history and the material.

    Returns:
        tuple[str, dict]: Repeats of the history until failure is expected.
    """
    from modules.hephaestus.mech import materials as mats
    q = m.get("q") or m.get("q2") or text
    f = re.search(r"([^\s\"']+\.(?:csv|txt)|\"[^\"]+\.(?:csv|txt)\")", q, re.I)
    if f:
        series = _column(he, f[1].strip("\""))
    else:
        run = re.search(r"-?\d+(?:\.\d+)?(?:\s*(?:MPa)?\s*(?:,|;|\bto\b|\band\b)\s*-?\d+(?:\.\d+)?){2,}", q, re.I)
        if not run:
            raise ValueError("Give the stresses in MPa in order, or a CSV file: \"fatigue life for stress 0, 180, -60, 220, 0 MPa in steel\"")
        series = [float(x) for x in re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?", run[0])]
    mat = mats.find(q.replace(f[1], " ") if f else q)
    s = re.search(r"(?:Sut|UTS|tensile strength)\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)", q, re.I)
    if mat is None and not s:
        raise ValueError("Which material? Name it (\"in steel\") or give the tensile strength (\"UTS 520 MPa\")")
    sut = float(s[1]) if s else mat.uts / 1e6
    e = re.search(r"(?:\bSe\b|endurance limit)\s*(?:of|=|is)?\s*(\d+(?:\.\d+)?)", q)
    steel = mat is None or "steel" in mat.name.lower() or "iron" in mat.name.lower()
    se = float(e[1]) if e else (min(0.5 * sut, 700.0) if steel else 0.4 * sut if "Ti" in (mat.name if mat else "") else 0.35 * sut) * 0.75
    cyc = rainflow(series)
    rows = damage(cyc, sut, se)
    total = sum(r[0] for r in rows)
    if total <= 0:
        raise ValueError("That history doesn't vary, so there is no fatigue")
    life = 1 / total
    top = rows[0]
    small = life > 1e8
    lines = [f"{plural(round(sum(c for *_, c in cyc), 1), 'cycle')} in the history, from {min(series):g} to {max(series):g} MPa.",
             "Expected life: " + ("more than 100 million repeats; fatigue is unlikely to be what ends it." if small else f"about {float(f'{life:.2g}'):,.0f} repeats of this history."),
             f"The worst cycle (±{top[1]:.0f} MPa about {top[2]:.0f} MPa) causes {top[0] / total:.0%} of the damage.",
             f"Used: tensile strength {sut:.0f} MPa, endurance limit {se:.0f} MPa{' as you gave it' if e else ' (estimated, for a machined surface)'}, rainflow counting, Goodman and Miner. Lives from this method scatter by a factor of three or more, and notches must already be in the stresses."]
    return "\n".join(lines), {"life": life, "damage": total, "cycles": len(cyc), "sut": sut, "se": se}


def _column(he: Any, name: str) -> list[float]:
    """The first numeric column of a file.

    Args:
        he (Any): Hephaestus.
        name (str): The file.

    Returns:
        list[float]: Up to 200,000 values.

    Raises:
        ValueError: If it can't be used.
    """
    import csv
    shop = _shop(he)
    p = Path(name).expanduser()
    p = p if p.is_absolute() else next((d / name for d in shop.search_dirs if (d / name).exists()), p)
    if not p.is_file() or not shop._allowed(p):
        raise ValueError(f"I can't open {name}. Give its full path, inside a folder I may use")
    rows = list(csv.reader(p.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:200001]))
    for c in range(max((len(r) for r in rows), default=0)):
        out = []
        for r in rows:
            try:
                out.append(float(r[c]))
            except (ValueError, IndexError):
                pass
        steady = len(out) > 2 and all(b > a for a, b in zip(out, out[1:]))          # that is the time column
        if len(out) >= max(3, 0.8 * (len(rows) - 2)) and not steady:
            return out
    raise ValueError(f"I found no column of changing numbers in {p.name}")


def _shop(he: Any) -> Any:
    """The engineering workshop, for its folders.

    Args:
        he (Any): Hephaestus.

    Returns:
        Any: The workshop.
    """
    if getattr(he, "_workshop", None) is None:
        from modules.hephaestus.mech.workshop import Workshop
        he._workshop = Workshop(getattr(he, "_engineering_cfg", None), getattr(he, "_repo_roots", None))
    return he._workshop


# ------------------------------------------------------------------ topology
def topology(nx: int, ny: int, keep: float, case: str = "cantilever", rounds: int = 60) -> tuple[np.ndarray, list[float], float]:
    """Find the stiffest layout of a limited amount of material in a rectangle (SIMP with a density filter).

    Args:
        nx (int): Elements along the length.
        ny (int): Elements along the height.
        keep (float): Share of material to keep.
        case (str): ``cantilever`` (held left, loaded at the right middle), ``bridge`` (supported at both lower corners, loaded along the top)
            or ``beam`` (supported at both lower corners, loaded at the top middle). Defaults to ``'cantilever'``.
        rounds (int): Most iterations. Defaults to ``60``.

    Returns:
        tuple[np.ndarray, list[float], float]: Densities (ny by nx, top row first), the compliance of each iteration, and that of the full block.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    nu = 0.3
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8, -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    ke = 1 / (1 - nu ** 2) * k[np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4], [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6], [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]])]
    ex, ey = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    n1, n2 = ((ny + 1) * ex + ey).ravel(), ((ny + 1) * (ex + 1) + ey).ravel()
    dof = np.stack([2 * n1 + 2, 2 * n1 + 3, 2 * n2 + 2, 2 * n2 + 3, 2 * n2, 2 * n2 + 1, 2 * n1, 2 * n1 + 1], axis=1)
    ik, jk = np.kron(dof, np.ones((8, 1))).ravel(), np.kron(dof, np.ones((1, 8))).ravel()
    size = 2 * (nx + 1) * (ny + 1)
    f = np.zeros(size)
    if case == "cantilever":
        fixed = np.arange(2 * (ny + 1))
        f[2 * ((ny + 1) * nx + ny // 2) + 1] = 1.0
    else:
        left, right = 2 * ny, 2 * ((ny + 1) * nx + ny)
        fixed = np.array([left, left + 1, right + 1])
        if case == "bridge":
            f[2 * (ny + 1) * np.arange(nx + 1) + 1] = 1.0 / (nx + 1)
        else:
            f[2 * (ny + 1) * (nx // 2) + 1] = 1.0
    free = np.setdiff1d(np.arange(size), fixed)
    r = max(1.5, 0.04 * nx)
    reach = int(math.ceil(r))
    pad = [(i, j, r - math.hypot(i, j)) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) if math.hypot(i, j) < r]

    def blur(a: np.ndarray) -> np.ndarray:
        """Weighted average over neighbours.

        Args:
            a (np.ndarray): nx by ny.

        Returns:
            np.ndarray: The average, times the weights' sum.
        """
        out = np.zeros_like(a)
        for i, j, w in pad:
            out[max(0, i):nx + min(0, i), max(0, j):ny + min(0, j)] += w * a[max(0, -i):nx - max(0, i), max(0, -j):ny - max(0, j)]
        return out
    weight = blur(np.ones((nx, ny)))
    x = np.full((nx, ny), keep)
    solid = np.zeros((nx, ny), bool)
    if case == "bridge":
        solid[:, 0] = True                                 # the road stays
    rho, history = x.copy(), []

    def bend(young: np.ndarray) -> np.ndarray:
        """Load the part and measure the strain energy of each element at full stiffness.

        Args:
            young (np.ndarray): Stiffness of each element.

        Returns:
            np.ndarray: The energies, nx by ny.
        """
        kk = coo_matrix(((ke.ravel()[None] * young.ravel()[:, None]).ravel(), (ik, jk)), shape=(size, size)).tocsc()
        u = np.zeros(size)
        u[free] = spsolve(kk[free][:, free], f[free])
        return np.einsum("ij,jk,ik->i", u[dof], ke, u[dof]).reshape(nx, ny)
    full = float(bend(np.ones((nx, ny))).sum())
    for it in range(rounds):
        p = min(3.0, 1.5 + it * 0.1)
        young = 1e-9 + rho ** p
        ce = bend(young)
        history.append(float((young * ce).sum()))
        dc, dv = blur(-p * rho ** (p - 1) * ce / weight), blur(np.ones((nx, ny)) / weight)
        lo, hi = 0.0, 1e9
        while (hi - lo) / (hi + lo + 1e-30) > 1e-4:
            mid = (lo + hi) / 2
            new = np.clip(x * np.sqrt(np.maximum(0, -dc / dv / mid)), np.maximum(0, x - 0.2), np.minimum(1, x + 0.2))
            new[solid] = 1
            rho2 = blur(new) / weight
            rho2[solid] = 1
            lo, hi = (mid, hi) if rho2.mean() > keep else (lo, mid)
        change, x, rho = float(np.abs(new - x).max()), new, rho2
        if change < 0.01 and p >= 3:
            break
    return rho.T, history, full


def voxels(solid: np.ndarray, cell: float, depth: float) -> np.ndarray:
    """A closed surface around the filled cells, pushed out to a thickness.

    Args:
        solid (np.ndarray): Filled cells, top row first.
        cell (float): Cell size in mm.
        depth (float): Thickness in mm.

    Returns:
        np.ndarray: Triangles, n by 3 by 3.
    """
    ny, nx = solid.shape
    s = np.pad(solid.astype(bool), 1)
    tris: list = []

    def quad(a: tuple, b: tuple, c: tuple, d: tuple) -> None:
        """Add a rectangle.

        Args:
            a (tuple): Corner.
            b (tuple): Corner.
            c (tuple): Corner.
            d (tuple): Corner.
        """
        tris.extend([(a, b, c), (a, c, d)])
    for i in range(ny):
        for j in range(nx):
            if not s[i + 1, j + 1]:
                continue
            x0, x1, y1, y0 = j * cell, (j + 1) * cell, (ny - i) * cell, (ny - i - 1) * cell
            quad((x0, y0, depth), (x1, y0, depth), (x1, y1, depth), (x0, y1, depth))
            quad((x0, y0, 0), (x0, y1, 0), (x1, y1, 0), (x1, y0, 0))
            if not s[i + 1, j]:
                quad((x0, y0, 0), (x0, y0, depth), (x0, y1, depth), (x0, y1, 0))
            if not s[i + 1, j + 2]:
                quad((x1, y0, 0), (x1, y1, 0), (x1, y1, depth), (x1, y0, depth))
            if not s[i, j + 1]:
                quad((x0, y1, 0), (x0, y1, depth), (x1, y1, depth), (x1, y1, 0))
            if not s[i + 2, j + 1]:
                quad((x0, y0, 0), (x1, y0, 0), (x1, y0, depth), (x0, y0, depth))
    return np.array(tris, dtype=float)


@SKILLS.add("hephaestus_topology", r"(?:topology optimi[sz]e|run (?:a )?topology optimi[sz]ation (?:for|of|on)|generative design (?:for|of))\s*:?\s*(?P<q>.+)")
def topology_part(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Shape a bracket, bridge or beam from a limited amount of material, and save it as an STL and a picture.

    Say, for example: "topology optimise a cantilever 120x60x10 mm with 40% material".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``q``: the case, the size and how much material to keep.

    Returns:
        tuple[str, dict]: What was made and where it is.
    """
    q = m.get("q") or text
    d = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:x|×|by)\s*(\d+(?:\.\d+)?)(?:\s*(?:mm)?\s*(?:x|×|by)\s*(\d+(?:\.\d+)?))?\s*(mm|cm|m)?", q, re.I)
    if not d:
        raise ValueError("Give the space it may use: \"topology optimise a cantilever 120x60x10 mm with 40% material\"")
    by = {"cm": 10.0, "m": 1000.0}.get((d[4] or "").lower(), 1.0)
    w, h = float(d[1]) * by, float(d[2]) * by
    t = float(d[3]) * by if d[3] else max(3.0, h / 8)
    if not 1 / 8 <= h / w <= 4:
        raise ValueError("That is too narrow for this method. The longer side may be at most eight times the other")
    k = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", q)
    keep = min(0.8, max(0.15, float(k[1]) / 100)) if k else 0.4
    if k and re.search(r"(?:remove|less|lighter|save)", q, re.I):
        keep = min(0.8, max(0.15, 1 - float(k[1]) / 100))
    case = "bridge" if re.search(r"\bbridge\b", q, re.I) else "beam" if re.search(r"simply supported|\bbeam\b", q, re.I) and not re.search(r"cantilever", q, re.I) else "cantilever"
    cells = 3600
    nx = max(12, round(math.sqrt(cells * w / h)))
    ny = max(8, round(nx * h / w))
    try:
        rho, history, full = topology(nx, ny, keep, case)
    except ImportError:
        raise ValueError("This needs the scipy package: pip install scipy") from None
    from modules.hephaestus.mech.geometry import save_stl
    from modules.hephaestus.mech.toolchain import unique_path
    level = float(np.sort(rho.ravel())[::-1][max(1, round(keep * rho.size)) - 1])
    solid = _joined(rho >= level)
    out = _shop(he).output_dir / "topology"
    out.mkdir(parents=True, exist_ok=True)
    stl = unique_path(out / f"{case}_{w:g}x{h:g}x{t:g}.stl")
    save_stl(voxels(solid, w / nx, t), stl, case)
    png = None
    try:
        from PIL import Image
        png = stl.with_suffix(".png")
        Image.fromarray((255 - 225 * np.clip(rho, 0, 1)).astype(np.uint8)).resize((nx * 10, ny * 10), Image.BICUBIC).save(png)
    except ImportError:
        png = None
    held = {"cantilever": "held along the left edge and loaded downwards at the middle of the right edge", "bridge": "supported at both lower corners and loaded along the top", "beam": "supported at both lower corners and loaded at the top middle"}[case]
    text_ = (f"Shaped a {w:g} by {h:g} by {t:g} mm {case}, {held}, from {solid.mean():.0%} of the material. For that load it keeps about {full / history[-1]:.0%} of the full block's stiffness.\n"
             f"Saved {stl}" + (f" and a picture of it, {png.name}" if png else "") + ".\nThe edges are stepped, so smooth it or trace it in CAD, then check stresses with your real load: this finds the stiffest layout, not a safe size.")
    return text_, {"stl": str(stl), "png": str(png) if png else "", "kept": float(solid.mean()), "stiffness": full / history[-1]}


def _joined(solid: np.ndarray) -> np.ndarray:
    """Keep only the largest connected piece, so no loose crumbs are printed.

    Args:
        solid (np.ndarray): Filled cells.

    Returns:
        np.ndarray: The main piece.
    """
    left, best = {(int(i), int(j)) for i, j in np.argwhere(solid)}, set()
    while left:
        todo, piece = [left.pop()], set()
        while todo:
            i, j = todo.pop()
            piece.add((i, j))
            for c in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if c in left:
                    left.remove(c)
                    todo.append(c)
        best = piece if len(piece) > len(best) else best
    out = np.zeros_like(solid, dtype=bool)
    for i, j in best:
        out[i, j] = True
    return out


from modules.hephaestus import science_skills  # noqa: E402  (these files use the frame above)
from modules.hephaestus import software_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(science_skills.SKILLS.items)
SKILLS.items.update(software_skills.SKILLS.items)

from modules.hephaestus import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.hephaestus import bench_skills, dynamics_skills, impeller_skills, locus_skills, method_skills, plant_skills, power_skills, sun_skills  # noqa: E402  (these files use the frame above)

for _more in (impeller_skills, plant_skills, dynamics_skills, locus_skills, power_skills, sun_skills, bench_skills, method_skills):
    SKILLS.items.update(_more.SKILLS.items)

from modules.hephaestus import maker_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(maker_skills.SKILLS.items)

from modules.hephaestus import sum_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(sum_skills.SKILLS.items)
