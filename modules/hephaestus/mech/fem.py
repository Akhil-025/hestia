"""
2D finite-element solver for trusses (pin-jointed bars) and frames (Euler-Bernoulli beams), from a plain-text model:

    truss
    nodes: A 0 0, B 4 0, C 2 3
    members: A-B, B-C, A-C
    supports: A pin, B roller
    loads: C 0 -10 kN
    steel, area 500 mm2

    frame
    nodes: A 0 0, B 0 3, C 4 3
    members: A-B, B-C
    supports: A fixed
    loads: C 0 -5 kN; udl B-C -2 kN/m; moment B 1 kN·m
    E 200 GPa, A 3000 mm2, I 8e6 mm4, depth 200 mm

Coordinates are metres unless the text says mm. Supports: fixed, pin, roller (vertical reaction; 'roller x' for a
horizontal one). Signs: +x right, +y up. Results: displacements, reactions, member forces (tension +), bending moments,
stresses and the safety factor against the material's yield.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import materials as mats
from .units import find_dims, find_quantities, sig

_KW = {"nodes": r"nodes?|joints?|points?|coordinates", "members": r"members?|elements?|bars?|links?|beams?|connectivity",
       "supports": r"supports?|restraints?|boundary(?: conditions)?|bcs?|fixit(?:y|ies)",
       "loads": r"loads?|forces?|loading", "props": r"properties|section|material|e\s*=|young"}


class ModelError(ValueError):
    """Raised for model errors."""
    pass


@dataclass
class Model:
    """Model record."""
    kind: str
    nodes: dict                      # name -> (x, y) m
    members: list                    # (i, j)
    supports: dict                   # name -> (rx, ry, rz)
    loads: dict                      # name -> [fx, fy, mz]
    udl: list                        # (i, j, wy N/m global)
    E: float
    A: float
    I: Optional[float]
    c: Optional[float]
    material: Optional[mats.Material]
    notes: list = field(default_factory=list)


def _segments(text: str) -> dict:
    """Cut the description of a truss into nodes, members, supports and loads.

    Args:
        text (str): The text to work on.

    Returns:
        dict: A dictionary with the details.
    """
    marks = []
    for key, rx in _KW.items():
        for m in re.finditer(rf"(?im)(?:^|[\n;.]|\s)({rx})\s*[:=]", text):
            marks.append((m.start(1), m.end(), key))
    marks.sort()
    segs: dict[str, str] = {}
    for n, (s, e, key) in enumerate(marks):
        end = marks[n + 1][0] if n + 1 < len(marks) else len(text)
        segs[key] = segs.get(key, "") + " " + text[e:end]
    return segs


def _force(value: float, unit: Optional[str]) -> float:
    """Convert a force into newtons.

    Args:
        value (float): The value to work on.
        unit (Optional[str]): The unit.

    Returns:
        float: The converted value.
    """
    unit = (unit or "kN").lower()
    return value * {"kn": 1e3, "n": 1.0, "lbf": 4.4482216, "kip": 4448.2216, "kips": 4448.2216, "mn": 1e6}.get(unit, 1e3)


def parse(text: str) -> Model:
    """Read a truss or frame from words.

    Args:
        text (str): The text to work on.

    Returns:
        Model: The parsed value.

    Raises:
        ModelError: If ``kind == 'truss' and udl``.
    """
    segs = _segments(text)
    if "nodes" not in segs or "members" not in segs:
        raise ModelError("I need 'nodes:' with coordinates and 'members:' connecting them (and 'supports:' and 'loads:')")
    mm = re.search(r"\b(?:in|units?:?)\s*mm\b|coordinates in mm|\(mm\)", text, re.I) is not None
    scale = 1e-3 if mm else 1.0
    nodes = {}
    for m in re.finditer(r"([A-Za-z]\w{0,3})\s*[:=]?\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?", segs["nodes"]):
        nodes[m.group(1)] = (float(m.group(2)) * scale, float(m.group(3)) * scale)
    if len(nodes) < 2:
        raise ModelError("I couldn't read the node coordinates (e.g. 'nodes: A 0 0, B 4 0')")
    members = []
    for m in re.finditer(r"([A-Za-z]\w{0,3})\s*[-–]\s*([A-Za-z]\w{0,3})", segs["members"]):
        a, b = m.group(1), m.group(2)
        for n in (a, b):
            if n not in nodes:
                raise ModelError(f"member {a}-{b} uses node {n}, which has no coordinates")
        if a == b:
            raise ModelError(f"member {a}-{b} connects a node to itself")
        members.append((a, b))
    if not members:
        raise ModelError("I couldn't read the members (e.g. 'members: A-B, B-C')")
    lengths = [math.dist(nodes[a], nodes[b]) for a, b in members]
    if min(lengths) == 0:
        raise ModelError("two nodes of a member share the same position")
    supports = {}
    for m in re.finditer(r"([A-Za-z]\w{0,3})\s*[:=]?\s*\(?\s*(fixed|fix|clamped|encastre|pinned|pin|hinged?|rollers?)\s*(?:\(?\s*(x|y|horizontal|vertical)\s*\)?)?",
                         segs.get("supports", ""), re.I):
        name, kind, axis = m.group(1), m.group(2).lower(), (m.group(3) or "").lower()
        if name not in nodes:
            raise ModelError(f"support at {name}, which isn't a node")
        if kind.startswith(("fix", "clamp", "encas")):
            supports[name] = (1, 1, 1)
        elif kind.startswith(("pin", "hinge")):
            supports[name] = (1, 1, 0)
        else:
            supports[name] = (1, 0, 0) if axis in ("x", "horizontal") else (0, 1, 0)
    if not supports:
        raise ModelError("no supports given (e.g. 'supports: A pin, B roller')")
    loads: dict = {}
    udl = []
    seg = segs.get("loads", "")
    udl_rx = re.compile(r"(?:udl|distributed|w)\s*[:=]?\s*([A-Za-z]\w{0,3})\s*[-–]\s*([A-Za-z]\w{0,3})\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*(MN|kN|N|lbf)\s*/\s*(mm|m|ft|in)\b", re.I)
    for m in udl_rx.finditer(seg):
        per = {"m": 1, "mm": 1e-3, "ft": 0.3048, "in": 0.0254}[m.group(5).lower()]
        udl.append((m.group(1), m.group(2), _force(float(m.group(3)), m.group(4)) / per))
    seg_no_udl = udl_rx.sub(" ", seg)
    if re.search(r"\b(?:udl|distributed)\b|\bw\s*[:=]?\s*\w+\s*[-–]\s*[A-Za-z]", seg_no_udl, re.I):
        raise ModelError("invalid distributed load or unit")
    for m in re.finditer(r"(?:moment|m)\s*(?:at\s*)?([A-Za-z]\w{0,3})\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*(MN|kN|N|lbf)?\s*[·.\-*]?\s*(m|ft)\b", seg_no_udl, re.I):
        loads.setdefault(m.group(1), [0.0, 0.0, 0.0])[2] += _force(float(m.group(2)), m.group(3)) * (0.3048 if m[4].lower() == "ft" else 1.0)
    seg2 = re.sub(r"(?:moment|m)\s*(?:at\s*)?[A-Za-z]\w{0,3}\s*[:=]?\s*-?\d+(?:\.\d+)?\s*(?:MN|kN|N|lbf)?\s*[·.\-*]?\s*(?:m|ft)\b", " ", seg_no_udl, flags=re.I)
    for m in re.finditer(r"([A-Za-z]\w{0,3})\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*(MN|kN|N|lbf|kips?)\s*(down(?:ward)?s?|up(?:ward)?s?|left|right|[-+]?[xy])\b", seg2, re.I):
        v = _force(float(m.group(2)), m.group(3))
        d = m.group(4).lower()
        vec = {"down": (0, -1), "up": (0, 1), "left": (-1, 0), "right": (1, 0), "x": (1, 0), "+x": (1, 0), "-x": (-1, 0),
               "y": (0, 1), "+y": (0, 1), "-y": (0, -1)}[re.sub(r"(?:ward)?s?$", "", d) if d.startswith(("down", "up")) else d]
        L = loads.setdefault(m.group(1), [0.0, 0.0, 0.0])
        L[0] += v * vec[0]
        L[1] += v * vec[1]
    seg3 = re.sub(r"([A-Za-z]\w{0,3})\s*[:=]?\s*(-?\d+(?:\.\d+)?)\s*(MN|kN|N|lbf|kips?)\s*(down(?:ward)?s?|up(?:ward)?s?|left|right|[-+]?[xy])\b", " ", seg2, flags=re.I)
    for m in re.finditer(r"([A-Za-z]\w{0,3})\s*[:=]?\s*\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?(?:[ \t]*(MN|kN|N|lbf|kips?)\b(?!/)|(?=\s*(?:$|[,;]|(?:area|steel|section|E|aluminium|aluminum|material)\b)))", seg3, re.I):
        if m.group(1) not in nodes:
            raise ModelError(f"unknown load node {m[1]}")
        L = loads.setdefault(m.group(1), [0.0, 0.0, 0.0])
        L[0] += _force(float(m.group(2)), m.group(4))
        L[1] += _force(float(m.group(3)), m.group(4))
    for n in loads:
        if n not in nodes:
            raise ModelError(f"load at {n}, which isn't a node")
    if not loads and not udl:
        raise ModelError("no loads given (e.g. 'loads: C 0 -10 kN' or 'C 10 kN down')")
    for a, b, _ in udl:
        if (a, b) not in members and (b, a) not in members:
            raise ModelError(f"distributed load on {a}-{b}, which isn't a member")
    # properties
    props = segs.get("props", "") + " " + text
    material = mats.find(props)
    E = A = I = c = None
    for q in find_quantities(props):
        before = props[max(0, q.start - 25):q.start].lower()
        if q.dim == "P" and re.search(r"\be\b|young|modulus", before):
            E = q.value
        elif q.dim == "A":
            A = q.value
        elif q.dim == "L4":
            I = q.value
        elif q.dim == "L" and re.search(r"depth|height|deep|\bc\b|fibre|fiber", before):
            c = q.value / (1 if re.search(r"\bc\b|fibre|fiber", before) else 2)
    dims = find_dims(props)
    notes = []
    if dims and (A is None or I is None):
        vals = dims[0][0]
        if len(vals) == 2:
            b, h = vals
            A = A or b * h
            I = I or b * h ** 3 / 12
            c = c or h / 2
            notes.append(f"section {sig(b*1e3)}×{sig(h*1e3)} mm (b×h)")
    if E is None and material:
        E = material.E
    if E is None:
        E = 200e9
        notes.append("E = 200 GPa assumed (steel)")
    if A is None:
        raise ModelError("the member area (e.g. 'area 500 mm2' or a section like '50x100 mm')")
    kind = "truss" if re.search(r"\btruss\b|pin[- ]jointed", text, re.I) or (I is None and not re.search(r"\bframe\b|\bbeam\b", text, re.I)) else "frame"
    if kind == "frame" and I is None:
        raise ModelError("a frame needs the second moment of area (e.g. 'I 8e6 mm4' or a section like '50x100 mm')")
    if kind == "truss" and udl:
        raise ModelError("a truss carries loads only at its joints; use 'frame' for distributed loads")
    return Model(kind, nodes, members, supports, loads, udl, E, A, I, c, material, notes)


def solve(model: Model) -> dict:
    """Solve a truss or frame: displacements, reactions and forces in the members.

    Args:
        model (Model): Name of the model to use.

    Returns:
        dict: A dictionary with ``kind``, ``displacements``, ``reactions`` and ``members``.

    Raises:
        ModelError: If ``np.linalg.matrix_rank(Kff, tol=1e-09 * np.abs(Kff).max()) < len(free)``.
    """
    names = list(model.nodes)
    idx = {n: i for i, n in enumerate(names)}
    dof = 2 if model.kind == "truss" else 3
    N = len(names) * dof
    K = np.zeros((N, N))
    F = np.zeros(N)
    E, A, I = model.E, model.A, model.I or 0.0
    elems = []
    for a, b in model.members:
        (x1, y1), (x2, y2) = model.nodes[a], model.nodes[b]
        L = math.hypot(x2 - x1, y2 - y1)
        c, s = (x2 - x1) / L, (y2 - y1) / L
        if dof == 2:
            k = E * A / L * np.array([[c * c, c * s, -c * c, -c * s], [c * s, s * s, -c * s, -s * s],
                                      [-c * c, -c * s, c * c, c * s], [-c * s, -s * s, c * s, s * s]])
            T = None
            kl = None
        else:
            EA, EI = E * A / L, E * I
            kl = np.array([[EA, 0, 0, -EA, 0, 0],
                           [0, 12 * EI / L ** 3, 6 * EI / L ** 2, 0, -12 * EI / L ** 3, 6 * EI / L ** 2],
                           [0, 6 * EI / L ** 2, 4 * EI / L, 0, -6 * EI / L ** 2, 2 * EI / L],
                           [-EA, 0, 0, EA, 0, 0],
                           [0, -12 * EI / L ** 3, -6 * EI / L ** 2, 0, 12 * EI / L ** 3, -6 * EI / L ** 2],
                           [0, 6 * EI / L ** 2, 2 * EI / L, 0, -6 * EI / L ** 2, 4 * EI / L]])
            r = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            T = np.zeros((6, 6))
            T[:3, :3] = r
            T[3:, 3:] = r
            k = T.T @ kl @ T
        ids = [idx[a] * dof + i for i in range(dof)] + [idx[b] * dof + i for i in range(dof)]
        K[np.ix_(ids, ids)] += k
        fef = np.zeros(6)
        qx = qy = 0.0
        for ua, ub, w in model.udl:
            if {ua, ub} == {a, b}:
                qx += w * s           # global (0, w) projected on local x (c, s) and y (-s, c)
                qy += w * c
        if dof == 3 and (qx or qy):
            fef = np.array([-qx * L / 2, -qy * L / 2, -qy * L ** 2 / 12, -qx * L / 2, -qy * L / 2, qy * L ** 2 / 12])
            F[ids] += T.T @ (-fef)
        elems.append((a, b, L, c, s, ids, kl, T, fef, qy))
    for n, (fx, fy, mz) in model.loads.items():
        F[idx[n] * dof] += fx
        F[idx[n] * dof + 1] += fy
        if dof == 3:
            F[idx[n] * dof + 2] += mz
        elif mz:
            model.notes.append(f"moment at {n} ignored (a truss can't carry moments)")
    fixed = []
    for n, r in model.supports.items():
        for i in range(dof):
            if r[i]:
                fixed.append(idx[n] * dof + i)
    constrained = set(fixed)
    free = [i for i in range(N) if i not in constrained]
    u = np.zeros(N)
    if free:
        Kff = K[np.ix_(free, free)]
        if np.linalg.matrix_rank(Kff, tol=1e-9 * np.abs(Kff).max()) < len(free):
            raise ModelError("the structure is a mechanism (it can move without resistance): add supports or members"
                             + (" - a truss needs triangles" if dof == 2 else ""))
        u[free] = np.linalg.solve(Kff, F[free])
    R = K @ u - F
    # add back fixed-end reactions so support reactions include distributed loads
    out_members = []
    for a, b, L, c, s, ids, kl, T, fef, qy in elems:
        ue = u[ids]
        if dof == 2:
            Nax = E * A / L * ((ue[2] - ue[0]) * c + (ue[3] - ue[1]) * s)
            out_members.append(dict(member=f"{a}-{b}", length=L, axial=Nax, stress=Nax / A))
        else:
            f = kl @ (T @ ue) + fef
            n1, v1, m1 = f[0], f[1], f[2]
            from numpy.polynomial import Polynomial as Poly
            t = Poly([0., 1.])
            ul = T @ ue
            axial = (1-t)*ul[0] + t*ul[3]
            bend = ((1-3*t**2+2*t**3)*ul[1] + L*(t-2*t**2+t**3)*ul[2]
                    + (3*t**2-2*t**3)*ul[4] + L*(-t**2+t**3)*ul[5]
                    + qy*L**4*t**2*(1-t)**2/(24*E*I))
            roots = (axial**2 + bend**2).deriv().roots()
            points = [L*r.real for r in roots if abs(r.imag)<1e-8 and 0<r.real<1]
            if qy and 0 < -v1/qy < L:
                points.append(-v1/qy)
            xs = np.unique(np.r_[np.linspace(0, L, 21), points])
            M = -m1 + v1 * xs + qy * xs ** 2 / 2
            Mmax = float(M[np.argmax(np.abs(M))])
            Nax = -n1
            sigma = abs(Nax) / A + (abs(Mmax) * model.c / I if model.c else 0.0)
            xi = xs / L
            vloc = ((1 - 3 * xi ** 2 + 2 * xi ** 3) * ul[1] + L * (xi - 2 * xi ** 2 + xi ** 3) * ul[2]
                    + (3 * xi ** 2 - 2 * xi ** 3) * ul[4] + L * (-xi ** 2 + xi ** 3) * ul[5]
                    + qy * xs ** 2 * (L - xs) ** 2 / (24 * E * I))
            uloc = (1 - xi) * ul[0] + xi * ul[3]
            gx, gy = uloc * c - vloc * s, uloc * s + vloc * c
            mag = np.hypot(gx, gy)
            k_ = int(np.argmax(mag))
            out_members.append(dict(member=f"{a}-{b}", length=L, axial=Nax, shear=v1, moment_i=-m1, moment_j=f[5],
                                    max_moment=Mmax, stress=sigma if model.c else None,
                                    max_disp=float(mag[k_]), max_disp_at=float(xs[k_]), max_disp_xy=(float(gx[k_]), float(gy[k_]))))
    disp = {n: (u[idx[n] * dof], u[idx[n] * dof + 1], u[idx[n] * dof + 2] if dof == 3 else 0.0) for n in names}
    reactions = {n: tuple(R[idx[n] * dof + i] if model.supports[n][i] else 0.0 for i in range(dof)) for n in model.supports}
    return dict(kind=model.kind, displacements=disp, reactions=reactions, members=out_members)


def run(text: str) -> tuple[str, dict]:
    """Read, solve and explain a truss or frame.

    Args:
        text (str): The text to work on.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    model = parse(text)
    res = solve(model)
    disp = res["displacements"]
    worst = max(disp, key=lambda n: math.hypot(disp[n][0], disp[n][1]))
    dmax = math.hypot(*disp[worst][:2])
    where, dxy = f"node {worst}", disp[worst][:2]
    for m in res["members"]:
        if m.get("max_disp", 0) > dmax * 1.0001:
            dmax, dxy = m["max_disp"], m["max_disp_xy"]
            where = f"member {m['member']}, {m['max_disp_at'] * 1e3:.0f} mm from {m['member'].split('-')[0]}"
    parts = [f"{model.kind.capitalize()}: {len(model.nodes)} nodes, {len(model.members)} members"
             + (f", {'; '.join(model.notes)}" if model.notes else "") + "."]
    parts.append(f"Largest displacement {dmax * 1e3:.3f} mm at {where} (x {dxy[0]*1e3:+.3f}, y {dxy[1]*1e3:+.3f} mm).")
    res["max_displacement_m"] = dmax
    rx = []
    for n, r in res["reactions"].items():
        comps = [f"{lab} {r[i] / 1e3:+.3g} kN" for i, lab in enumerate(("Rx", "Ry")) if model.supports[n][i]]
        if model.kind == "frame" and model.supports[n][2]:
            comps.append(f"M {r[2] / 1e3:+.3g} kN·m")
        rx.append(f"{n}: " + ", ".join(comps))
    parts.append("Reactions " + "; ".join(rx) + ".")
    mem = sorted(res["members"], key=lambda m: -abs(m["axial"]) if model.kind == "truss" else -abs(m["max_moment"]))
    if model.kind == "truss":
        parts.append("Member forces: " + ", ".join(
            f"{m['member']} {abs(m['axial']) / 1e3:.3g} kN {'tension' if m['axial'] > 1e-9 else 'compression' if m['axial'] < -1e-9 else '(zero)'}"
            for m in mem[:8]) + ("..." if len(mem) > 8 else "") + ".")
        smax = max(abs(m["stress"]) for m in mem)
    else:
        parts.append("Members: " + ", ".join(
            f"{m['member']} N {m['axial'] / 1e3:+.3g} kN, Mmax {m['max_moment'] / 1e3:+.3g} kN·m" for m in mem[:6]) + ".")
        smax = max((m["stress"] or 0) for m in mem)
    if smax:
        parts.append(f"Peak stress {smax / 1e6:.4g} MPa.")
        if model.material and model.material.yield_:
            n = model.material.yield_ / smax
            parts.append(f"Safety factor on {model.material.name} yield: {n:.2f}.")
    comp = [m for m in res["members"] if m["axial"] < 0]
    if comp and model.kind == "truss" and model.I is None:
        parts.append("Compression members also need a buckling check.")
    data = dict(res)
    data["displacements"] = {k: [float(x) for x in v] for k, v in disp.items()}
    data["max_displacement_m"] = dmax
    data["reactions"] = {k: [float(x) for x in v] for k, v in res["reactions"].items()}
    return " ".join(parts), data
