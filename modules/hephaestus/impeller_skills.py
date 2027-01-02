"""
modules/hephaestus/impeller_skills.py

A first design of a radial pump impeller from flow, head and speed, with the correlations of Gülich ("Centrifugal Pumps") and his form of
Wiesner's slip, and a model to print: back plate with hub and bore, and blades whose angle changes evenly from inlet to outlet.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from core.local_files import new
from core.meshes import save
from core.skills import Skills
from modules.hephaestus.dynamics_skills import _NUM, named
from modules.hephaestus.science_skills import _plt, _save

SKILLS = Skills("hephaestus")
_G = 9.81


def design(flow: float, head: float, rpm: float, blades: int = 6, thick: float = 0.0) -> dict[str, float]:
    """The main sizes of an impeller for its best point.

    Args:
        flow (float): m³/s.
        head (float): m.
        rpm (float): Speed.
        blades (int): How many. Defaults to ``6``.
        thick (float): Blade thickness in m; chosen by size when 0. Defaults to ``0.0``.

    Returns:
        dict[str, float]: Lengths in m, angles in degrees: ``nq``, ``eta``, ``power`` (W), ``d1``, ``d2``, ``b1``, ``b2``, ``beta1``, ``beta2``, ``shaft``, ``hub``, ``u2``, ``npsh``, ``thick``, ``head`` (what the chosen angle gives).

    Raises:
        ValueError: When a radial impeller isn't the right machine.
    """
    nq = rpm * math.sqrt(flow) / head ** 0.75
    if nq < 8:
        raise ValueError(f"The specific speed is {nq:.1f}, too low for one impeller: turn faster, or share the head between several stages")
    if nq > 90:
        raise ValueError(f"The specific speed is {nq:.0f}, which asks for a mixed-flow or axial pump: turn slower, or split the flow")
    m = 0.1 * flow ** -0.15 * (45 / nq) ** 0.06
    eta = 1 - 0.095 * flow ** -m - 0.3 * (0.35 - math.log10(nq / 23)) ** 2 * flow ** -0.05
    eta_h = 1 - 0.055 * flow ** -m - 0.2 * (0.26 - math.log10(nq / 25)) ** 2 * flow ** -0.1
    if eta < 0.2:
        raise ValueError("That flow is too small for a centrifugal pump; a gear or diaphragm pump fits better")
    power, omega = 1000 * _G * flow * head / eta, rpm * math.pi / 30
    shaft = max(0.008, (16 * 1.5 * power / omega / (math.pi * 25e6)) ** (1 / 3))       # twist alone at 25 MPa, half as much again for bending
    hub, d2 = 1.5 * shaft, 84.6 / rpm * math.sqrt(head / (1.21 * math.exp(-0.77 * nq / 100)))
    x = nq / 100
    u = lambda d: math.pi * d * rpm / 60
    best = (math.inf, 0.0)
    for d in np.linspace(hub * 1.15, 0.75 * d2, 300):              # the eye with the lowest relative speed at its edge
        c = flow / (math.pi / 4 * (d * d - hub * hub))
        best = min(best, (1.1 * c * c / 2 / _G + 0.2 * (c * c + u(d) ** 2) / 2 / _G, float(d)))
    npsh, d1 = best
    c1 = flow / (math.pi / 4 * (d1 * d1 - hub * hub))
    b1 = (d1 * d1 - hub * hub) / (4 * d1)
    thick = thick or min(0.006, max(0.002, 0.016 * d2))

    def gives(angle: float, d: float) -> float:
        """The head with one outlet angle.

        Args:
            angle (float): Degrees.
            d (float): Outer diameter in m.

        Returns:
            float: m.
        """
        s, b = math.sin(math.radians(angle)), d * (0.017 + 0.262 * x - 0.08 * x * x + 0.0093 * x ** 3)
        block = 1 / (1 - blades * thick / (math.pi * d * s))
        slip = 0.98 * (1 - math.sqrt(s) / blades ** 0.7)
        return eta_h * u(d) / _G * (slip * u(d) - flow / (math.pi * d * b) * block / math.tan(math.radians(angle)))
    for _ in range(60):                                            # keep the outlet between 18° and 35° by moving the diameter
        if gives(35, d2) < head:
            d2 *= 1.01
        elif gives(18, d2) > head:
            d2 *= 0.99
        else:
            break
    lo, hi = 18.0, 35.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gives(mid, d2) < head else (lo, mid)
    beta1 = min(40.0, max(14.0, math.degrees(math.atan(c1 * 1.15 / u(d1))) + 3))         # the blades narrow the way by some 15%, and 3° against shock
    return {"nq": nq, "eta": eta, "power": power, "d1": d1, "d2": d2, "b1": b1, "b2": d2 * (0.017 + 0.262 * x - 0.08 * x * x + 0.0093 * x ** 3), "beta1": beta1, "beta2": lo, "shaft": shaft, "hub": hub, "u2": u(d2), "npsh": npsh, "thick": thick, "head": gives(lo, d2), "blades": blades}


def camber(d: dict[str, float], n: int = 60) -> np.ndarray:
    """The middle line of one blade.

    Args:
        d (dict[str, float]): From ``design``.
        n (int): Points. Defaults to ``60``.

    Returns:
        np.ndarray: Radius in m, and the angle around the shaft in radians, from inlet to outlet.
    """
    r = np.linspace(d["d1"] / 2, d["d2"] / 2, n)
    angle = np.radians(d["beta1"] + (d["beta2"] - d["beta1"]) * (r - r[0]) / (r[-1] - r[0]))
    f = 1 / (r * np.tan(angle))
    return np.column_stack([r, np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(r))])])


def _ring(profile: list[tuple[float, float]], n: int = 144) -> np.ndarray:
    """A solid turned around the z axis.

    Args:
        profile (list[tuple[float, float]]): Radius and height of its outline, anticlockwise when seen with the radius to the right.
        n (int): Sides. Defaults to ``144``.

    Returns:
        np.ndarray: Triangles.
    """
    a, out = np.linspace(0, 2 * np.pi, n + 1), []
    a[-1] = 0.0
    for (r0, z0), (r1, z1) in zip(profile, profile[1:] + profile[:1]):
        for p, q in zip(a[:-1], a[1:]):
            A, B, C, D = ((r * math.cos(t), r * math.sin(t), z) for r, z, t in ((r0, z0, p), (r0, z0, q), (r1, z1, q), (r1, z1, p)))
            out += [[A, B, C], [A, C, D]]
    return np.array(out)


def model(d: dict[str, float]) -> list[tuple[str, str, np.ndarray]]:
    """The impeller as solids, in millimetres.

    Args:
        d (dict[str, float]): From ``design``.

    Returns:
        list[tuple[str, str, np.ndarray]]: Name, colour and triangles of the plate and of each blade.
    """
    mm = {k: 1000 * d[k] for k in ("d1", "d2", "b1", "b2", "shaft", "hub", "thick")}
    plate = max(3.0, 1.3 * mm["thick"])
    bore, hub, rim, top = mm["shaft"] / 2, mm["hub"] / 2, mm["d2"] / 2, 0.9 * mm["b1"]
    parts = [("plate", "#8a97a6", _ring([(bore, -plate), (rim, -plate), (rim, 0), (hub, 0), (hub, top), (bore, top)]))]
    line = camber(d)
    r, t = 1000 * line[:, 0], line[:, 1]
    xy = np.column_stack([r * np.cos(t), r * np.sin(t)])
    way = np.gradient(xy, axis=0)
    side = np.column_stack([-way[:, 1], way[:, 0]]) / np.linalg.norm(way, axis=1, keepdims=True)
    share = (r - r[0]) / (r[-1] - r[0])
    half = mm["thick"] / 2 * np.clip(np.minimum(0.35 + share * 8, 1) * np.minimum(0.5 + (1 - share) * 5, 1), 0.35, 1)
    left, right, high = xy + side * half[:, None], xy - side * half[:, None], mm["b1"] + (mm["b2"] - mm["b1"]) * share
    edge = np.concatenate([right, left[::-1]])
    tall = np.concatenate([high, high[::-1]])
    low, up = np.column_stack([edge, np.full(len(edge), -plate / 2)]), np.column_stack([edge, tall])      # it reaches into the plate, so the two are one when printed
    k, n = len(edge), len(r)
    tri = []
    for i in range(k):
        j = (i + 1) % k
        tri += [[low[i], low[j], up[j]], [low[i], up[j], up[i]]]
    for i in range(n - 1):
        a, b, c, e = i, i + 1, k - 2 - i, k - 1 - i
        tri += [[up[a], up[b], up[c]], [up[a], up[c], up[e]], [low[a], low[c], low[b]], [low[a], low[e], low[c]]]
    one = np.array(tri)
    for i in range(int(d["blades"])):
        q = 2 * np.pi * i / d["blades"]
        parts.append((f"blade {i + 1}", "#2a78d6", one @ np.array([[math.cos(q), math.sin(q), 0], [-math.sin(q), math.cos(q), 0], [0, 0, 1]])))
    return parts


@SKILLS.add("hephaestus_impeller", r"(?:generate|design|make|create|draw|calculate|model)(?: me)? (?:an? |the )?(?:parametric |centrifugal |radial )*(?:pump )?impeller\b(?P<w>.*)", r"(?:an? |the )?(?:parametric |centrifugal |radial )*(?:pump )?impeller (?:for|with|of) (?P<w2>.*\d.*)")
def impeller(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A first design of a centrifugal pump impeller for a flow, head and speed, with a model to print and a drawing of its blades.

    Say, for example: "design a pump impeller for 50 m3/h 20 m 2900 rpm".

    Args:
        engine (Any): Hephaestus.
        text (str): "design a pump impeller for 50 m3/h 20 m 2900 rpm with 7 blades".
        m (dict): Nothing more.

    Returns:
        tuple[str, dict]: The sizes and the files.
    """
    q = re.search(rf"({_NUM})\s*(m3/h|m³/h|m\^3/h|cmh|l/s|lps|lpm|l/min|m3/s|m³/s)\b", text, re.I)
    unit = {"m3/h": 3600, "m³/h": 3600, "m^3/h": 3600, "cmh": 3600, "l/s": 1000, "lps": 1000, "lpm": 60000, "l/min": 60000, "m3/s": 1, "m³/s": 1}
    rest = text.replace(q[0], " ") if q else text
    h = re.search(rf"({_NUM})\s*(?:m|met(?:er|re)s?)\b(?!\s*/)", rest, re.I)
    rpm = named(text, "rpm", unit=True)
    given = [bool(q), bool(h), bool(rpm)]
    flow, head, rpm = float(q[1]) / unit[q[2].lower()] if q else 50 / 3600, float(h[1]) if h else 20.0, rpm or 2900.0
    z = int(named(text, "blades?|vanes?", unit=True) or 6)
    d = design(flow, head, rpm, min(9, max(5, z)))
    parts = model(d)
    at = save(parts, new("hephaestus", "impeller.stl"))
    save(parts, at.with_suffix(".3mf"))
    fig, ax = _plt().subplots(figsize=(5.2, 5.2))
    line = camber(d)
    for i in range(int(d["blades"])):
        ax.plot(1000 * line[:, 0] * np.cos(line[:, 1] + 2 * np.pi * i / d["blades"]), 1000 * line[:, 0] * np.sin(line[:, 1] + 2 * np.pi * i / d["blades"]), color="#2a78d6", lw=2.5)
    for k in ("shaft", "hub", "d1", "d2"):
        ax.add_patch(_plt().Circle((0, 0), 500 * d[k], fill=False, color="#8a8a8a", lw=0.9))
    ax.set(aspect="equal", xlabel="mm", ylabel="mm", xlim=(-540 * d["d2"], 540 * d["d2"]), ylim=(-540 * d["d2"], 540 * d["d2"]))
    pic = _save(fig, "impeller")
    wrap, mm = math.degrees(line[-1, 1]), {k: 1000 * d[k] for k in ("d1", "d2", "b1", "b2", "shaft", "hub", "thick")}
    lead = "" if all(given) else "You gave " + ("no numbers" if not any(given) else "only part of the numbers") + f", so I took {flow * 3600:g} m³/h, {head:g} m and {rpm:g} rpm. "
    return (f"{lead}For {flow * 3600:.3g} m³/h, {head:g} m and {rpm:g} rpm (specific speed nq {d['nq']:.0f}): outer diameter {mm['d2']:.0f} mm, outlet width {mm['b2']:.1f} mm, eye {mm['d1']:.0f} mm, {d['blades']} blades of {mm['thick']:.1f} mm.\n"
            f"Blade angle {d['beta1']:.0f}° at the inlet and {d['beta2']:.0f}° at the outlet, wrapped over {wrap:.0f}°; shaft at least {mm['shaft']:.0f} mm.\n"
            f"Expect about {d['eta']:.0%} efficiency, so {d['power'] / 1000:.3g} kW with water, and give it at least {d['npsh'] * 1.3:.1f} m NPSH. The rim moves at {d['u2']:.0f} m/s" + ("; that is too fast for a plastic print." if d["u2"] > 15 else ".") +
            f"\nModel: {at} (and .3mf), open at the front; seen from there it turns clockwise. Blades: {pic}\nThese are correlations for the best point, good for a first try. Check it with CFD and a test before you rely on it."), {**{k: round(float(v), 5) for k, v in d.items()}, "wrap": round(wrap, 1), "file": str(at), "picture": pic}
