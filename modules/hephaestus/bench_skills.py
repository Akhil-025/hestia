"""
modules/hephaestus/bench_skills.py

The workbench: circuits, resistors, gear trains, drawings of parts, the 3D printer and boards on the serial port.
"""
from __future__ import annotations

import itertools
import math
import os
import re
import time
from fractions import Fraction
from typing import Any, Optional

import numpy as np

from core.local_files import need, new
from core.skills import Skills, confirm, listed, plural
from modules.hephaestus.science_skills import _plt

SKILLS = Skills("hephaestus")
_SI = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "meg": 1e6, "G": 1e9, "R": 1.0}


def si(text: str) -> float:
    """A value as electronics people write it.

    Args:
        text (str): "4.7k", "4k7", "100n", "10uF", "2.2MΩ".

    Returns:
        float: The number.

    Raises:
        ValueError: When it is none.
    """
    t = re.sub(r"(?:ohms?|Ω|F|H|V|A|Hz)$", "", text.strip())
    m = re.fullmatch(r"(-?\d+)([kKMRunpmµ])(\d+)", t)
    if m:
        return float(f"{m[1]}.{m[3]}") * _SI[m[2]]
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*(meg|[kKMGRunpmµ]?)", t)
    if not m:
        raise ValueError(f"I can't read the value {text}")
    return float(m[1]) * _SI[m[2]]


def eng(x: float, unit: str) -> str:
    """A value with a fitting prefix.

    Args:
        x (float): The value.
        unit (str): Its unit.

    Returns:
        str: Such as "4.7 kΩ".
    """
    if x == 0 or not math.isfinite(x):
        return f"{x:g} {unit}"
    e = max(-12, min(9, 3 * math.floor(math.log10(abs(x)) / 3 + 1e-12)))
    return f"{x / 10 ** e:.4g} {({-12: 'p', -9: 'n', -6: 'µ', -3: 'm', 0: '', 3: 'k', 6: 'M', 9: 'G'})[e]}{unit}"


def solve_circuit(parts: list[tuple[str, str, str, float]], w: float = 0.0) -> tuple[dict[str, complex], dict[str, complex]]:
    """Modified nodal analysis of resistors, capacitors, coils and sources.

    Args:
        parts (list[tuple[str, str, str, float]]): Name, two nodes, value. The first letter of the name is its kind.
        w (float): Angular frequency; 0 for direct current. Defaults to 0.

    Returns:
        tuple[dict[str, complex], dict[str, complex]]: Voltage of each node and current through each part, from its first node to its second.

    Raises:
        ValueError: When it has no single answer.
    """
    nodes = sorted({n for _, a, b, _ in parts for n in (a, b)} - {"0"})
    extra = [p for p in parts if p[0][0] == "V" or (p[0][0] == "L" and not w)]
    n = len(nodes)
    at = {k: i for i, k in enumerate(nodes)}
    A, z = np.zeros((n + len(extra),) * 2, complex), np.zeros(n + len(extra), complex)
    adm = lambda k, v: 1 / v if k == "R" else 1j * w * v if k == "C" else 1 / (1j * w * v)
    for name, a, b, v in parts:
        if name[0] == "I":
            if a in at:
                z[at[a]] -= v
            if b in at:
                z[at[b]] += v
        elif (name, a, b, v) not in extra:
            y = adm(name[0], v)
            for p, q, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                if p in at and q in at:
                    A[at[p], at[q]] += s * y
    for j, (name, a, b, v) in enumerate(extra, n):
        for node, s in ((a, 1), (b, -1)):
            if node in at:
                A[at[node], j] += s
                A[j, at[node]] += s
        z[j] = v if name[0] == "V" else 0
    if np.linalg.matrix_rank(A) < len(A):
        raise ValueError("That circuit has no single answer: a node hangs in the air, or sources fight each other. Is there a node called 0 (ground)?")
    x = np.linalg.solve(A, z)
    volts = {"0": 0j, **{k: x[i] for k, i in at.items()}}
    amps = {}
    for name, a, b, v in parts:
        j = next((j for j, p in enumerate(extra, n) if p[0] == name), None)
        amps[name] = x[j] if j is not None else complex(v) if name[0] == "I" else (volts[a] - volts[b]) * adm(name[0], v)
    return volts, amps


@SKILLS.add("hephaestus_circuit", r"(?:solve|analy[sz]e|calculate) (?:the |this )?circuit:? (?P<c>.+)")
def circuit(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Voltages, currents and power in a circuit, direct or alternating.

    Say, for example: "solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k".

    Args:
        engine (Any): Hephaestus.
        text (str): "solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k".
        m (dict): ``c`` is the list of parts.

    Returns:
        tuple[str, dict]: Every node and part.

    Raises:
        ValueError: When a line can't be read.
    """
    raw = m.get("c") or ""
    hz = re.search(r"\bat\s+(\d+(?:\.\d+)?)\s*(k|M)?\s*Hz", raw)
    f = float(hz[1]) * {"k": 1e3, "M": 1e6, None: 1}[hz[2]] if hz else 0.0
    parts = []
    for line in re.split(r"[;\n]|,(?=\s*[VIRCL]\w*\s)", raw.replace(hz[0], "") if hz else raw):
        if not line.strip():
            continue
        q = re.fullmatch(r"\s*([VIRCL]\w*)\s+(\w+)\s+(\w+)\s+(\S+(?:\s?(?:ohms?|Ω|[kMmunpµ]?[FHVA]))?)\s*", line, re.I)
        if not q:
            raise ValueError(f"I can't read \"{line.strip()}\". Each part is a name, two nodes and a value: \"R1 a b 1k\". Ground is node 0")
        v = si(q[4].replace(" ", ""))
        if q[1][0].upper() in "RLC" and v <= 0:
            raise ValueError(f"{q[1]} needs a value above zero")
        gnd = lambda x: "0" if x.lower() in ("0", "gnd", "ground") else x
        parts.append((q[1][0].upper() + q[1][1:], gnd(q[2]), gnd(q[3]), v))
    if len({p[0] for p in parts}) != len(parts):
        raise ValueError("Two parts have the same name")
    if not f:
        parts_ = [p for p in parts if p[0][0] != "C"]                                 # a capacitor lets no direct current through
    else:
        parts_ = parts
    volts, amps = solve_circuit(parts_, 2 * math.pi * f)
    show = lambda z, u: eng(z.real, u) if not f else f"{eng(abs(z), u)} ∠ {(round(math.degrees(math.atan2(z.imag, z.real)), 1) + 0.0):.1f}°"
    out = ["Voltages: " + ", ".join(f"{k} = {show(v, 'V')}" for k, v in volts.items() if k != "0") + "."]
    power = 0.0
    for name, a, b, v in parts_:
        s = (volts[a] - volts[b]) * amps[name].conjugate()
        if name[0] == "R":
            power += s.real
        out.append(f"- {name}: {show(amps[name], 'A')}" + (f", {eng(s.real, 'W')}" if name[0] == "R" else f", gives {eng(-s.real, 'W')}" if name[0] in "VI" else ""))
    left = [p[0] for p in parts if p not in parts_]
    return "\n".join(out) + (f"\n{listed(left)} {'carries' if len(left) == 1 else 'carry'} no direct current." if left else "") + (f"\nAll values are effective (rms) at {f:g} Hz." if f else ""), {"nodes": {k: [v.real, v.imag] for k, v in volts.items()}, "currents": {k: [v.real, v.imag] for k, v in amps.items()}, "resistor_power": power}


_COL = "black brown red orange yellow green blue violet grey white".split()
_TOL = {"brown": 1, "red": 2, "green": 0.5, "blue": 0.25, "violet": 0.1, "gold": 5, "silver": 10}
_E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)


@SKILLS.add("hephaestus_resistor", r"(?:what (?:is|resistor is) |read )?(?:a |the )?(?:resistor )?(?P<c>(?:(?:black|brown|red|orange|yellow|green|blue|violet|purple|gr[ae]y|white|gold|silver)[ ,-]+){2,4}(?:black|brown|red|orange|yellow|green|blue|violet|purple|gr[ae]y|white|gold|silver))(?: resistor)?", r"(?:colou?r (?:code|bands)|bands) (?:of|for) (?:a )?(?P<v>\d[\d.]*\s*[kKMR]?\d*)\s*(?:ohms?|Ω)?(?: resistor)?", r"(?:closest|nearest) (?:standard )?resistors? (?:to|for) (?P<n>\d[\d.]*\s*[kKMR]?\d*)\s*(?:ohms?|Ω)?")
def resistor(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Colour bands to a value and back, and the closest standard resistors.

    Say, for example: "colour code of 4.7k".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``c`` are colours, ``v`` or ``n`` a value.

    Returns:
        tuple[str, dict]: The other form.

    Raises:
        ValueError: When the bands make no value.
    """
    if m.get("c"):
        b = [x.replace("gray", "grey").replace("purple", "violet") for x in re.findall(r"[a-z]+", m["c"].lower())]
        k = 3 if len(b) == 5 else 2
        if any(x not in _COL for x in b[:k]):
            raise ValueError("Gold and silver only stand at the end. Turn the resistor round")
        mul = {"gold": 0.1, "silver": 0.01}.get(b[k], 10.0 ** _COL.index(b[k]) if b[k] in _COL else 1)
        v = int("".join(str(_COL.index(x)) for x in b[:k])) * mul
        tol = _TOL.get(b[k + 1], 20) if len(b) > k + 1 else 20
        return f"{eng(v, 'Ω')} ± {tol:g}% ({eng(v * (1 - tol / 100), 'Ω')} to {eng(v * (1 + tol / 100), 'Ω')}).", {"ohm": v, "tolerance": tol}
    v = si((m.get("v") or m.get("n") or "0").replace(" ", ""))
    if v < 0.1:
        raise ValueError("Which value? For example \"colour code of 4.7k\"")
    e = math.floor(math.log10(v) + 1e-12)
    near = sorted((x * 10.0 ** (e + d) for x in _E24 for d in (-1, 0, 1)), key=lambda x: abs(x / v - 1))
    std = near[0]
    if m.get("n"):
        pool = [x * 10.0 ** (e + d) for x in _E24 for d in (-1, 0, 1, 2)]
        a, b = min(itertools.combinations_with_replacement(pool, 2), key=lambda p: min(abs(p[0] + p[1] - v), abs(p[0] * p[1] / (p[0] + p[1]) - v)))
        row = abs(a + b - v) <= abs(a * b / (a + b) - v)
        got = a + b if row else a * b / (a + b)
        return f"The closest single one is {eng(std, 'Ω')} ({std / v - 1:+.1%}). {eng(a, 'Ω')} and {eng(b, 'Ω')} {'in series' if row else 'in parallel'} make {eng(got, 'Ω')} ({got / v - 1:+.2%}).", {"single": std, "pair": [a, b], "series": row}
    digits = f"{std / 10.0 ** e:.1f}".replace(".", "")
    ten = e - 1
    bands = [_COL[int(digits[0])], _COL[int(digits[1])], {-1: "gold", -2: "silver"}.get(ten) or _COL[ten], "gold"]
    return ("" if abs(std / v - 1) < 1e-3 else f"{eng(v, 'Ω')} isn't a standard value; the closest is {eng(std, 'Ω')}. ") + f"{', '.join(bands)} (gold at the end means 5%).", {"bands": bands, "ohm": std}


@SKILLS.add("hephaestus_gear_train", r"(?:design |find |make )?(?:a |the )?(?P<p>planetary )?gear(?: ?train|box|set|s)? (?:for|with) (?:a )?(?:ratio (?:of )?)?(?P<r>\d+(?:\.\d+)?)(?:\s*(?::|to)\s*(?P<r2>\d+(?:\.\d+)?))?(?: ratio)?(?P<w>.*)")
def gear_train(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Tooth numbers that make a ratio, in one to three stages, or a planetary set.

    Say, for example: "gear train for ratio 12.5".

    Args:
        engine (Any): Hephaestus.
        text (str): "gear train for ratio 12.5".
        m (dict): ``r`` is the ratio.

    Returns:
        tuple[str, dict]: The best sets.

    Raises:
        ValueError: When no set reaches it.
    """
    want = float(m["r"]) / float(m.get("r2") or 1) if m.get("r") else 0.0
    if want < 1:
        want = 1 / want if want > 0 else 0.0
    if not 1 <= want <= 1000:
        raise ValueError("Give a ratio from 1 to 1000, for example \"gear train for ratio 12.5\"")
    if m.get("p"):
        best = []
        for sun in range(12, 61):
            for planet in range(12, 81):
                ring = sun + 2 * planet
                n = next((k for k in (4, 3) if (sun + ring) % k == 0 and (sun + planet) * math.sin(math.pi / k) > planet + 2), 0)
                if n:
                    best.append((abs((1 + ring / sun) / want - 1), sun + ring, sun, planet, ring, n))
        err, _, sun, planet, ring, n = min(best, key=lambda b: (round(b[0], 4), b[1]))
        if err > 0.05:
            raise ValueError("One planetary stage makes ratios from about 2.8 to 12. Use two stages, or a plain gear train")
        i = 1 + ring / sun
        return f"Sun {sun}, {n} planets of {planet}, ring {ring} teeth: {i:.4g}:1 with the ring held and the carrier driving out ({i / want - 1:+.2%}).\nWith the carrier held the ring turns backwards at {ring / sun:.4g}:1; with the sun held it is {1 + sun / ring:.4g}:1.", {"sun": sun, "planet": planet, "ring": ring, "planets": n, "ratio": i}
    stages = 1 if want <= 6 else 2 if want <= 36 else 3 if want <= 216 else 4
    each = want ** (1 / stages)
    pairs = [(Fraction(g, p), p, g) for p in range(17, 31) for g in range(math.ceil(p * max(1, each * 0.72)), min(121, math.floor(p * each * 1.35) + 1))]
    if not pairs:
        raise ValueError("I find no teeth for that ratio")
    found: list[tuple] = []
    if stages == 1:
        found = [(abs(float(r) / want - 1), p + g, ((p, g),)) for r, p, g in pairs]
    else:
        by = sorted({float(r): (p, g) for r, p, g in sorted(pairs, key=lambda x: -(x[1] + x[2]))}.items())
        vals = np.array([b[0] for b in by])
        rng = np.random.default_rng(1)
        firsts = itertools.product(range(len(by)), repeat=stages - 1) if len(by) ** (stages - 1) <= 40_000 else rng.integers(0, len(by), (40_000, stages - 1))
        for idx in firsts:
            left = want / float(np.prod(vals[list(idx)]))
            k = int(np.clip(np.searchsorted(vals, left), 1, len(vals) - 1))
            k = k if abs(vals[k] - left) < abs(vals[k - 1] - left) else k - 1
            sets = tuple(sorted((by[i][1] for i in (*idx, k)), key=lambda s: -s[1] / s[0]))
            found.append((abs(float(np.prod(vals[list(idx)])) * vals[k] / want - 1), sum(map(sum, sets)), sets))
    found.sort(key=lambda x: (round(x[0], 6), x[1]))
    top = list({f[2]: f for f in found[:200]}.values())[:4]
    module = re.search(r"module (\d+(?:\.\d+)?)", m.get("w") or "", re.I)
    mod = float(module[1]) if module else 0.0
    real = lambda s: math.prod(g / p for p, g in s)
    lines = [f"- {' then '.join(f'{p}:{g}' for p, g in s)} = {real(s):.6g}" + (" exactly" if abs(real(s) / want - 1) < 1e-12 else f" ({real(s) / want - 1:+.3%})") + (f", centre distances {', '.join(f'{mod * (p + g) / 2:g}' for p, g in s)} mm" if mod else "") for _, _, s in top]
    return f"For {want:g}:1 in {plural(stages, 'stage')} (pinion : wheel):\n" + "\n".join(lines) + "\nAll pinions have at least 17 teeth, so nothing is undercut at 20°." + ("" if mod else " Add \"module 2\" for the distances.") + (" The last wheel turns the same way as the first." if stages % 2 == 0 else " The last wheel turns the other way."), {"sets": [[list(x) for x in s] for _, _, s in top], "ratios": [real(s) for _, _, s in top]}


# -- drawings -----------------------------------------------------------------------------------------------------------------------------
def edges(tris: np.ndarray, look: np.ndarray, sharp: float = 25.0) -> tuple[np.ndarray, np.ndarray]:
    """The lines of a body seen from one side: sharp edges and outlines, each visible or hidden.

    Args:
        tris (np.ndarray): Triangles, n × 3 × 3.
        look (np.ndarray): Direction from the body to the eye.
        sharp (float): Smallest angle between two faces that counts as an edge, in degrees. Defaults to 25.

    Returns:
        tuple[np.ndarray, np.ndarray]: Lines as m × 2 × 3, and whether each can be seen.
    """
    size = float(np.ptp(tris.reshape(-1, 3), axis=0).max()) or 1.0
    keys = np.round(tris.reshape(-1, 3) / size * 1e6).astype(np.int64)
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    long = np.linalg.norm(normal, axis=1)
    ok = long > 1e-12 * size * size
    tris, ids, normal = tris[ok], ids[ok], normal[ok] / long[ok][:, None]
    joined: dict[tuple[int, int], list[int]] = {}
    spot: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for t, (a, b, c) in enumerate(ids):
        for i, j, p, q in ((a, b, 0, 1), (b, c, 1, 2), (c, a, 2, 0)):
            k = (int(min(i, j)), int(max(i, j)))
            joined.setdefault(k, []).append(t)
            spot.setdefault(k, (tris[t, p], tris[t, q]))
    side = np.cross(look, [0.0, 0.0, 1.0] if abs(look[2]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(look, side)
    lean = look + 1.3e-4 * side + 0.7e-4 * up                                     # a face seen exactly from its edge must count for one side
    lim, lines = math.cos(math.radians(sharp)), []
    for k, f in joined.items():
        if len(f) != 2 or normal[f[0]] @ normal[f[1]] < lim or (normal[f[0]] @ lean) * (normal[f[1]] @ lean) < 0:
            lines.append(spot[k])
    if not lines:
        return np.zeros((0, 2, 3)), np.zeros(0, bool)
    seg = np.array(lines)
    flat = np.linalg.norm(np.cross(seg[:, 1] - seg[:, 0], look), axis=1) > 1e-6 * size
    seg = seg[flat]
    cuts = np.maximum(1, np.ceil(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1) / size * 30).astype(int))      # a line may be hidden in part
    seg = np.array([[a + (b - a) * i / n, a + (b - a) * (i + 1) / n] for (a, b), n in zip(seg, cuts) for i in range(n)]).reshape(-1, 2, 3)
    mid = seg.mean(axis=1) + look * size * 1e-4
    hidden = np.ones(len(seg), bool)
    v0, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    h = np.cross(look, e2)
    det = np.einsum("ij,ij->i", e1, h)
    use = np.abs(det) > 1e-14 * size * size
    v0, e1, e2, h, det = v0[use], e1[use], e2[use], h[use], det[use]
    for turn in (0.3, 0.3 + 2 * math.pi / 3, 0.3 + 4 * math.pi / 3):             # hidden only if a face covers it whichever way it is nudged
        near = mid + 3e-4 * size * (math.cos(turn) * side + math.sin(turn) * up)
        for s in range(0, len(near), 64):
            d = near[s:s + 64, None] - v0[None]
            u = np.einsum("nmj,mj->nm", d, h) / det
            q = np.cross(d, e1[None])
            v = np.einsum("nmj,j->nm", q, look) / det
            t = np.einsum("nmj,mj->nm", q, e2) / det
            hidden[s:s + 64] &= ((u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > size * 2e-3)).any(axis=1)
    return seg, ~hidden


@SKILLS.add("hephaestus_drawing", r"(?:make|create|generate|draw)(?: me)? (?:a |an |the )?(?:2d |technical |engineering |workshop |dimensioned )*(?:drawing|views)(?: sheet)? (?:of|from|for) (?P<f>.+\.(?:stl|obj|3mf|step|stp)\b.*)")
def drawing(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A sheet with front, top and side view in first-angle projection, a view from the corner, and the overall sizes.

    Say, for example: "make a drawing of bracket.stl".

    Args:
        engine (Any): Hephaestus.
        text (str): "make a drawing of bracket.stl".
        m (dict): ``f`` names the part.

    Returns:
        tuple[str, dict]: The PDF and SVG.

    Raises:
        ValueError: When the part is too fine or can't be read.
    """
    from matplotlib.collections import LineCollection
    from modules.hephaestus.mech import geometry as geo
    f = need(text, (".stl", ".obj", ".3mf", ".step", ".stp"), "part")
    if f.suffix.lower() in (".step", ".stp"):
        raise ValueError("I draw from meshes. Export the part as STL, or say \"mesh\" and its name if FreeCAD or Gmsh is installed")
    tris = np.asarray(geo.load(f), float).reshape(-1, 3, 3)
    if len(tris) > 60_000:
        raise ValueError(f"That mesh has {len(tris):,} triangles; up to 60,000 I can draw. Export it a little coarser")
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    dim = hi - lo
    tris = tris - (lo + hi) / 2
    corner = np.array([1, -1, 1]) / math.sqrt(3)
    right = np.array([1, 1, 0]) / math.sqrt(2)
    views = {"Front": (np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])), "Top": (np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), "Left": (np.array([-1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])), "Corner": (corner, right, np.cross(corner, right))}
    w, h = float(dim[0] + dim[1]), float(dim[2] + dim[1])
    scale = min(190 / max(w, 1e-9), 130 / max(h, 1e-9))
    nice = [s for s in (100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001) if s <= scale]
    k = nice[0] if nice else scale
    plt = _plt()
    fig = plt.figure(figsize=(297 / 25.4, 210 / 25.4))
    fig.set_layout_engine("none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 297), ylim=(0, 210), aspect="equal")
    ax.axis("off")
    ax.plot([10, 287, 287, 10, 10], [10, 10, 200, 200, 10], color="#1d2b2e", lw=1.2)
    gap = 32
    x1, y1 = 32 + dim[0] * k / 2, 200 - 22 - dim[2] * k / 2                       # first angle: the top view stands below, the view from the left stands right
    where = {"Front": (x1, y1), "Top": (x1, y1 - (dim[2] + dim[1]) * k / 2 - gap), "Left": (x1 + (dim[0] + dim[1]) * k / 2 + gap, y1)}
    where["Corner"] = (where["Left"][0] + 6, max(where["Top"][1], 62))
    hidden_any = False
    for name, (look, rx, ry) in views.items():
        seg, seen = edges(tris, look)
        p = np.stack([seg @ rx, seg @ ry], axis=-1)
        s = k if name != "Corner" else min(k, 60 / max(float(np.ptp(p[..., 0])) or 1, float(np.ptp(p[..., 1])) or 1))
        p = p * s + np.array(where[name])
        if name != "Corner":
            ax.add_collection(LineCollection(list(p[~seen]), colors="#7d8a8c", linewidths=0.5, linestyles=(0, (4, 2))))
            hidden_any |= bool((~seen).any())
        ax.add_collection(LineCollection(list(p[seen]), colors="#1d2b2e", linewidths=1.0 if name != "Corner" else 0.7, capstyle="round"))
    num = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")

    def size_line(a: tuple, b: tuple, value: float, up: bool) -> None:
        """One dimension.

        Args:
            a (tuple): Its start.
            b (tuple): Its end.
            value (float): Millimetres.
            up (bool): Whether it stands upright.
        """
        ax.annotate("", a, b, arrowprops={"arrowstyle": "<|-|>", "lw": 0.6, "color": "#1d2b2e", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
        ax.text((a[0] + b[0]) / 2 - (1.5 if up else 0), (a[1] + b[1]) / 2 + (0 if up else 1.2), num(value), ha="right" if up else "center", va="center" if up else "bottom", rotation=90 if up else 0, fontsize=8)
    fx, fy = where["Front"]
    a, b, c = (dim * k / 2)
    size_line((fx - a, fy + c + 8), (fx + a, fy + c + 8), dim[0], False)
    size_line((fx - a - 9, fy - c), (fx - a - 9, fy + c), dim[2], True)
    lx = where["Left"][0]
    size_line((lx - b, fy + c + 8), (lx + b, fy + c + 8), dim[1], False)
    vol = abs(float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum()) / 6)
    ax.plot([177, 287, 287, 177, 177], [10, 10, 38, 38, 10], color="#1d2b2e", lw=0.8)
    ax.plot([177, 287], [28, 28], color="#1d2b2e", lw=0.5)
    ax.text(180, 33, f.stem[:44], fontsize=11, va="center", fontweight="bold")
    ax.text(180, 24, f"Scale {f'{k:g}:1' if k >= 1 else f'1:{1 / k:g}'}    First angle    mm    A4", fontsize=7.5, va="center")
    ax.text(180, 18.5, f"{num(dim[0])} × {num(dim[1])} × {num(dim[2])}    {vol / 1000:.4g} cm³    {vol / 1e6 * 7.85:.3g} kg in steel", fontsize=7.5, va="center")
    ax.text(180, 13.5, f"Hestia, {time.strftime('%d %B %Y')}. Add tolerances, holes and finish by hand.", fontsize=6.5, va="center", color="#5b6b6e")
    p = new("hephaestus", f"{f.stem} drawing.pdf")
    fig.savefig(p)
    fig.savefig(p.with_suffix(".svg"))
    plt.close(fig)
    return f"Here is the sheet: {p} (and as SVG for your CAD program). {num(dim[0])} × {num(dim[1])} × {num(dim[2])} mm at {f'{k:g}:1' if k >= 1 else f'1:{1 / k:g}'}, first angle" + (", hidden edges dashed" if hidden_any else "") + ". Only the overall sizes are written; holes, tolerances and finish need your eye.", {"file": str(p), "size": [float(x) for x in dim], "scale": k}


# -- machines on the bench ------------------------------------------------------------------------------------------------------------------
@SKILLS.add("hephaestus_printer", r"how(?:'s| is) (?:my |the )?(?:3d )?print(?:er|ing)?(?: job)?(?: doing| going| coming along)?", r"(?:3d )?print(?:er)? (?:status|progress)", r"when (?:is|will) (?:my |the )?(?:3d )?print (?:be )?(?:done|finished|ready)", r"(?P<do>pause|resume|cancel|stop) (?:my |the )?(?:3d )?print(?:er|ing)?(?: job)?")
def printer(engine: Any, text: str, m: dict) -> Any:
    """State of a 3D printer in your network with Klipper (Moonraker) or OctoPrint; pausing and cancelling after a yes.

    Say, for example: "how is my 3d print doing".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``do`` is something to change.

    Returns:
        Any: How far it is.

    Raises:
        ValueError: When no printer is set up or it doesn't answer.
    """
    import requests
    cfg = (getattr(engine, "_engineering_cfg", None) or {}).get("printer") or {}
    base, key = str(cfg.get("url") or "").rstrip("/"), os.environ.get("OCTOPRINT_API_KEY", "")
    if not base:
        raise ValueError("No printer is set up. In config/laptop_config.yaml put its address under hephaestus: engineering: printer: url, for example http://192.168.1.50:7125 for Klipper or http://octopi.local for OctoPrint (whose key goes into .env as OCTOPRINT_API_KEY)")
    octo = str(cfg.get("kind") or ("octoprint" if key else "klipper")).lower().startswith("octo")
    head = {"X-Api-Key": key} if octo else {}
    do = {"stop": "cancel"}.get((m.get("do") or "").lower(), (m.get("do") or "").lower())
    if do and not m.get("sure"):
        return confirm("hephaestus_printer", {"do": do}, f"I'll {do} the print." + (" It can't be taken up again." if do == "cancel" else ""), f"{do} the print")
    try:
        if do:
            r = requests.post(f"{base}/api/job", json={"command": "cancel"} if do == "cancel" else {"command": "pause", "action": do}, headers=head, timeout=10) if octo else requests.post(f"{base}/printer/print/{do}", timeout=30)
            if r.status_code >= 400:
                raise ValueError(f"The printer refused ({r.status_code})")
            return f"Done: the print is {'cancelled' if do == 'cancel' else do + 'd'}.", {"did": do}
        if octo:
            j, t = requests.get(f"{base}/api/job", headers=head, timeout=8).json(), requests.get(f"{base}/api/printer", headers=head, timeout=8)
            temps = t.json().get("temperature", {}) if t.status_code < 400 else {}
            state, name = str(j.get("state", "?")).lower(), ((j.get("job") or {}).get("file") or {}).get("name") or ""
            part, left = ((j.get("progress") or {}).get("completion") or 0) / 100, (j.get("progress") or {}).get("printTimeLeft")
            hot, bed = (temps.get("tool0") or {}).get("actual"), (temps.get("bed") or {}).get("actual")
        else:
            d = requests.get(f"{base}/printer/objects/query?print_stats&display_status&extruder&heater_bed", timeout=8).json()["result"]["status"]
            state, name = d["print_stats"]["state"], d["print_stats"].get("filename") or ""
            part, ran = (d.get("display_status") or {}).get("progress") or 0, d["print_stats"].get("print_duration") or 0
            left = ran / part - ran if part > 0.01 else None
            hot, bed = (d.get("extruder") or {}).get("temperature"), (d.get("heater_bed") or {}).get("temperature")
    except (requests.RequestException, KeyError, TypeError) as exc:
        raise ValueError(f"The printer at {base} doesn't answer. Is it on, and is the address right?") from exc
    warm = f" Nozzle {hot:.0f} °C, bed {bed:.0f} °C." if hot is not None and bed is not None else ""
    if not name or state in ("standby", "operational", "ready", "complete"):
        return (f"{name} is finished." if state == "complete" and name else "The printer is idle.") + warm, {"state": state}
    when = time.strftime("%H:%M", time.localtime(time.time() + left)) if left else ""
    return f"{name}: {part:.0%}, {state}" + (f", about {left / 3600:.1f} hours left (done around {when})" if left and left > 5400 else f", about {left / 60:.0f} minutes left (done around {when})" if left else "") + "." + warm, {"state": state, "progress": part, "left_seconds": left, "file_name": name}


@SKILLS.add("hephaestus_serial", r"(?:list|show|which|what)(?: are)?(?: my| the)? (?:serial|com) ports?(?: are there| do i have)?", r"(?:read|listen to|log|record)(?: from)? (?:the )?(?:serial(?: port)?|arduino|esp32|board|port) ?(?P<p>COM\d+|/dev/\S+)?(?P<w>.*)", r"send (?P<s>.+?) to (?:the )?(?:serial(?: port)?|arduino|esp32|board|port) ?(?P<p2>COM\d+|/dev/\S+)?(?P<w2>.*)")
def serial_port(engine: Any, text: str, m: dict) -> Any:
    """Boards on USB: list them, record what they say into a table, or send them a line after a yes.

    Say, for example: "read the arduino COM3 at 115200 for 20 seconds".

    Args:
        engine (Any): Hephaestus.
        text (str): "read the arduino COM3 at 115200 for 20 seconds".
        m (dict): ``p`` is the port, ``s`` what to send.

    Returns:
        Any: The ports, or what came.

    Raises:
        ValueError: When there is no board or it is silent.
    """
    import serial
    from serial.tools import list_ports
    ports = [(p.device, p.description or "", p.vid) for p in list_ports.comports()]
    if re.match(r"(?:list|show|which|what)\b", text, re.I):
        return ("\n".join(f"- {d}: {n}" for d, n, _ in ports) if ports else "No serial port is there. Is the board plugged in with a cable that carries data?"), {"ports": [p[0] for p in ports]}
    port: Optional[str] = m.get("p") or m.get("p2") or next((d for d, _, vid in ports if vid), None)
    if not port:
        raise ValueError("I see no board on USB. Say \"list serial ports\", or name one, such as COM3")
    more = (m.get("w") or m.get("w2") or "")
    baud = re.search(r"(?:at )?\b(\d{4,7})\b(?: baud)?", more)
    long = re.search(r"for (\d+) ?(s|sec|seconds?|min|minutes?)\b", more, re.I)
    speed, secs = int(baud[1]) if baud else 115200, min(600, int(long[1]) * (60 if long[2].lower().startswith("m") else 1)) if long else 10
    if m.get("s") and not m.get("sure"):
        return confirm("hephaestus_serial", {k: v for k, v in m.items() if k in ("s", "p2", "w2")}, f"I'll send \"{m['s']}\" to {port}.", f"send to {port}")
    lines: list[tuple[float, str]] = []
    try:
        with serial.Serial(port, speed, timeout=0.5) as s:
            if m.get("s"):
                time.sleep(2)                                                        # opening the port restarts most Arduinos
                s.reset_input_buffer()
                s.write(m["s"].strip("\"'").encode() + b"\n")
                secs = 3
            t0 = time.monotonic()
            while time.monotonic() - t0 < secs and len(lines) < 200_000:
                raw = s.readline()
                if raw.strip():
                    lines.append((time.monotonic() - t0, raw.decode("utf-8", errors="replace").strip()))
    except serial.SerialException as exc:
        raise ValueError(f"I can't open {port}. Another program, such as the Arduino IDE's monitor, may hold it") from exc
    if m.get("s"):
        return f"Sent. {port} says: " + ("\n".join(x for _, x in lines[:20]) if lines else "nothing."), {"port": port, "answer": [x for _, x in lines[:50]]}
    if not lines:
        raise ValueError(f"{port} said nothing in {secs} seconds at {speed} baud. The speed must match Serial.begin() in the sketch")
    rows = [[float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", re.sub(r"[A-Za-z_]\w*", " ", x))] for _, x in lines]
    wide = max(set(map(len, rows)), key=[len(r) for r in rows].count)
    if not wide:
        return f"{plural(len(lines), 'line')} from {port}, the last ones:\n" + "\n".join(x for _, x in lines[-10:]), {"port": port, "lines": len(lines)}
    names = [n for n in re.findall(r"([A-Za-z_]\w*)\s*[:=]", lines[-1][1])]
    names = names if len(names) == wide else [f"value {i + 1}" for i in range(wide)]
    keep = [(t, r) for (t, _), r in zip(lines, rows) if len(r) == wide]
    p = new("hephaestus", f"serial {time.strftime('%Y-%m-%d %H%M')}.csv")
    p.write_text("time," + ",".join(names) + "\n" + "\n".join(f"{t:.3f}," + ",".join(f"{v:g}" for v in r) for t, r in keep) + "\n", encoding="utf-8")
    a = np.array([r for _, r in keep])
    return f"{plural(len(keep), 'reading')} from {port} in {secs} seconds:\n" + "\n".join(f"- {n}: from {a[:, i].min():g} to {a[:, i].max():g}, average {a[:, i].mean():.4g}, last {a[-1, i]:g}" for i, n in enumerate(names)) + f"\nTable: {p}. Say \"plot {p.name}\" to see it.", {"port": port, "file": str(p), "rows": len(keep)}
