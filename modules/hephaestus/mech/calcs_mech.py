"""
Strength of materials and machine elements. Standard closed-form results (Roark, Shigley, Budynas):
beams, axial members, shafts, columns, pressure vessels, combined stress, fatigue, bolts, press fits, thermal stress,
springs, spur gears, rolling bearings, fillet welds.
"""
from __future__ import annotations

import math
import re

from . import materials as mats
from .core import Calc, Ctx, MissingInput, Param, need_material_or, register
from .units import sig

PI = math.pi

# --- shared parameters -------------------------------------------------------------------------------------------------
L_ = lambda req=False: Param("L", ("L",), r"length|long|span|over|beam of|column of|shaft of|bar of|rod of|l\s*=", req, label="length")
E_ = lambda: Param("E", ("P",), r"young'?s|modulus|\be\s*=|\be\b")
SY = lambda: Param("Sy", ("P",), r"yield|\bsy\b|σy")
I_ = lambda: Param("I", ("L4",), r"second moment|moment of inertia|\bi\s*=|\bi\b|ixx|izz")
D_ = lambda: Param("d", ("L",), r"diameter|dia\b|ø|⌀|\bod\b|outer|round|rod|bar|shaft|\bd\s*=")
DI = lambda: Param("di", ("L",), r"inner|inside|\bid\b|bore|hollow")
B_ = lambda: Param("b", ("L",), r"width|wide|breadth|\bb\s*=")
H_ = lambda: Param("h", ("L",), r"height|depth|deep|tall|\bh\s*=")
T_WALL = lambda: Param("t", ("L",), r"wall|thickness|thick|\bt\s*=")
SF = lambda d=2.0: Param("n", ("1",), r"safety factor|factor of safety|\bfos\b|\bsf\b|\bn\s*=", default=d)


def section(ctx: Ctx, need_c: bool = True) -> dict:
    """Second moment I, extreme fibre c, area A, shear factor, polar J (round only) and a label.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).
        need_c (bool): Whether the distance to the outer fibre is needed. Defaults to ``True``.

    Returns:
        dict: Second moment I, extreme fibre c, area A, shear factor, polar J (round only) and a
            label.

    Raises:
        MissingInput: With the message "the cross-section (e.g. '50x100 mm', 'Ø40 mm round',
            '60x60x4 mm box' or 'I = 8e6 mm4')".
        ValueError: If ``2 * tw >= min(b, h)``.
    """
    p, t = ctx.p, ctx.text.lower()
    hollow = re.search(r"tube|pipe|hollow|\brhs\b|\bshs\b|\bchs\b|box section", t) is not None
    if ctx.dims:
        vals = ctx.dims[0][0]
        if len(vals) == 3 and (hollow or True):
            b, h, tw = vals
            if 2 * tw >= min(b, h):
                raise ValueError("the wall is too thick for that box section")
            I = (b * h ** 3 - (b - 2 * tw) * (h - 2 * tw) ** 3) / 12
            A = b * h - (b - 2 * tw) * (h - 2 * tw)
            weak = (h * b ** 3 - (h - 2 * tw) * (b - 2 * tw) ** 3) / 12
            return dict(I=I, Imin=min(I, weak), c=h / 2, A=A, shear=A / (2 * tw * h), label=f"{sig(b*1e3)}×{sig(h*1e3)}×{sig(tw*1e3)} mm box section")
        if len(vals) == 2 and hollow and re.search(r"pipe|tube|chs|round", t) and not re.search(r"rect|square|box|rhs|shs", t):
            D, tw = vals
            di = D - 2 * tw
            return _round(D, di, f"Ø{sig(D*1e3)}×{sig(tw*1e3)} mm tube")
        if len(vals) == 2:
            b, h = vals
            return dict(I=b * h ** 3 / 12, Imin=b * h * min(b, h) ** 2 / 12, c=h / 2, A=b * h, shear=1.5, label=f"{sig(b*1e3)}×{sig(h*1e3)} mm rectangle (b×h)")
    if p.get("d"):
        di = p.get("di") or 0.0
        if p.get("t") and not p.get("di") and hollow:
            di = p["d"] - 2 * p["t"]
        return _round(p["d"], di, f"Ø{sig(p['d']*1e3)} mm " + (f"tube (ID {sig(di*1e3)} mm)" if di else "round"))
    if p.get("b") and p.get("h"):
        b, h = p["b"], p["h"]
        return dict(I=b * h ** 3 / 12, Imin=b * h * min(b, h) ** 2 / 12, c=h / 2, A=b * h, shear=1.5, label=f"{sig(b*1e3)}×{sig(h*1e3)} mm rectangle")
    if p.get("I"):
        c = (p.get("h") or 0) / 2 or (p.get("d") or 0) / 2 or None
        if c is None and need_c:
            c = None
        return dict(I=p["I"], c=c, A=None, shear=None, label=f"I = {sig(p['I']*1e12)} mm⁴")
    raise MissingInput("the cross-section (e.g. '50x100 mm', 'Ø40 mm round', '60x60x4 mm box' or 'I = 8e6 mm4')")


def _round(D, di, label):
    """The section values of a round bar or tube.

    Args:
        D: The inner width in metres.
        di: The inner width in millimetres.
        label: Label text.

    Returns:
        A dictionary with ``I``, ``c``, ``A``, ``shear``, ``J``, ``label``, ``D`` and ``di``.
    """
    I = PI * (D ** 4 - di ** 4) / 64
    A = PI * (D ** 2 - di ** 2) / 4
    shear = 4 / 3 if di == 0 else 2.0
    return dict(I=I, c=D / 2, A=A, shear=shear, J=2 * I, label=label, D=D, di=di)


def _E(ctx):
    """Take the stiffness from the request or the material; ask when neither is there.

    Args:
        ctx: Conversation context (recent turns, user details and similar).

    Returns:
        Response dict with the reply text under ``response``.
    """
    return need_material_or(ctx, "E", "E", "Young's modulus")


def _fos(ctx, stress, note="yield"):
    """Say how far a stress is from the yield strength.

    Args:
        ctx: Conversation context (recent turns, user details and similar).
        stress: The load on the material in MPa.
        note (str): Note text. Defaults to ``'yield'``.

    Returns:
        The sentence.
    """
    sy = ctx.p.get("Sy") or (ctx.material.yield_ if ctx.material and ctx.material.yield_ else None)
    if sy is None and ctx.material is not None:
        sy, note = ctx.material.uts, "ultimate strength (brittle material)"
    if sy is None or not stress:
        return "", None
    n = sy / abs(stress)
    verdict = "OK" if n >= 2 else "marginal" if n >= 1.2 else "FAILS" if n < 1 else "low"
    return f" Safety factor on {note}: {n:.2f} ({verdict}).", n


# --- beams ------------------------------------------------------------------------------------------------------------

def _beam(ctx: Ctx) -> dict:
    """Work out stress and deflection of a beam.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``P is None and w is None``.
    """
    p, t = ctx.p, ctx.text.lower()
    L = p["L"]
    P, w = p.get("P"), p.get("w")
    if P is None and w is None:
        raise MissingInput("the load (a point load like '5 kN' or a distributed load like '2 kN/m')")
    E = _E(ctx)
    s = section(ctx)
    I = s["I"]
    if re.search(r"cantilever|fixed[- ]free|one end fixed|from a wall|overhang", t):
        kind = "cantilever"
    elif re.search(r"fixed[- ]fixed|both ends fixed|fixed at both|built[- ]in|encastr|clamped at both", t):
        kind = "fixed both ends"
    else:
        kind = "simply supported"
    a = p.get("a")
    res = {}
    if kind == "cantilever":
        if P is not None:
            a_ = a if a and 0 < a < L else L
            res["P"] = dict(M=P * a_, V=P, d=P * a_ ** 2 * (3 * L - a_) / (6 * E * I), R=P)
            where = "at the free end" if a_ == L else f"{sig(a_*1e3)} mm from the support"
        if w is not None:
            res["w"] = dict(M=w * L ** 2 / 2, V=w * L, d=w * L ** 4 / (8 * E * I), R=w * L)
    elif kind == "simply supported":
        if P is not None:
            a_ = a if a and 0 < a < L else L / 2
            b_ = L - a_
            bs = min(a_, b_)
            res["P"] = dict(M=P * a_ * b_ / L, V=P * max(a_, b_) / L,
                            d=P * bs * (L ** 2 - bs ** 2) ** 1.5 / (9 * math.sqrt(3) * E * I * L), R=P * max(a_, b_) / L)
            where = "at midspan" if abs(a_ - L / 2) < 1e-9 else f"{sig(a_*1e3)} mm from the left support"
        if w is not None:
            res["w"] = dict(M=w * L ** 2 / 8, V=w * L / 2, d=5 * w * L ** 4 / (384 * E * I), R=w * L / 2)
    else:
        if P is not None:
            res["P"] = dict(M=P * L / 8, V=P / 2, d=P * L ** 3 / (192 * E * I), R=P / 2)
            where = "at midspan"
        if w is not None:
            res["w"] = dict(M=w * L ** 2 / 12, V=w * L / 2, d=w * L ** 4 / (384 * E * I), R=w * L / 2)
    # superpose (maximums of both cases add conservatively; exact for the standard positions)
    M = sum(r["M"] for r in res.values())
    V = sum(r["V"] for r in res.values())
    d = sum(r["d"] for r in res.values())
    loads = []
    if P is not None:
        loads.append(f"{ctx.f(P, 'F')} {where}")
    if w is not None:
        loads.append(f"{ctx.f(w, 'Fl')} distributed")
    text = (f"{kind.capitalize()} beam, {ctx.f(L, 'L')} span, {s['label']}, " + " + ".join(loads) +
            f": max deflection {ctx.f(d, 'L')} (span/{L / d:.0f}), max bending moment {ctx.f(M, 'E')}, "
            f"max shear {ctx.f(V, 'F')}")
    data = dict(kind=kind, deflection_m=d, moment_Nm=M, shear_N=V, I_m4=I)
    if s.get("c"):
        sigma = M * s["c"] / I
        text += f", max bending stress {ctx.f(sigma, 'P')}"
        data["stress_Pa"] = sigma
        if s.get("A") and s.get("shear"):
            tau = s["shear"] * V / s["A"]
            text += f", max shear stress {ctx.f(tau, 'P')}"
            data["shear_stress_Pa"] = tau
        text += "."
        extra, n = _fos(ctx, sigma)
        text += extra
        data["safety_factor"] = n
    else:
        text += ". (Give the section depth to get the bending stress.)"
    if L / d < 360 and kind != "cantilever":
        text += " Deflection is above span/360, the usual limit for floors and machine frames."
    if not ctx.material and not p.get("E"):
        pass
    elif ctx.material:
        text += f" Material: {ctx.material.name}."
    return {"text": text, "data": data}


register(Calc("beam", "a beam", "mech",
              [r"\bbeam\b", r"cantilever", r"simply supported", r"deflect", r"\bjoist\b|\bgirder\b|\blintel\b",
               r"bending (?:stress|moment)", r"\bspan\b"],
              [L_(True), Param("P", ("F",), r"load|force|weight|point|tip|end|carr(?:y|ies|ying)|push|pull|hang|apply|applied|\bp\s*="),
               Param("w", ("Fl",), r"udl|distributed|uniform|load|\bw\s*=|per"),
               Param("a", ("L",), r"from the (?:left|support|wall|fixed end)|at a distance of|located|positioned|\ba\s*="),
               E_(), I_(), D_(), DI(), B_(), H_(), T_WALL(), SY()],
              _beam, "cantilever 2 m long, 5 kN at the tip, 50x100 mm steel", 1.2))


# --- axial ------------------------------------------------------------------------------------------------------------

def _axial(ctx: Ctx) -> dict:
    """Work out stress and elongation of a pulled or pressed bar.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not A``.
    """
    p = ctx.p
    F = p["F"]
    s = section(ctx, need_c=False)
    A = s.get("A") or p.get("A")
    if not A:
        raise MissingInput("the cross-section area or size")
    sigma = F / A
    kind = "compression" if re.search(r"compress|crush|bearing", ctx.text, re.I) else "tension"
    text = f"Axial {kind}: {ctx.f(F, 'F')} on {s['label']} (A = {ctx.f(A, 'A')}) gives {ctx.f(sigma, 'P')}"
    data = dict(stress_Pa=sigma, area_m2=A)
    if p.get("L"):
        try:
            E = _E(ctx)
            dl = F * p["L"] / (A * E)
            text += f", elongation over {ctx.f(p['L'], 'L')}: {ctx.f(dl, 'L')}"
            data["elongation_m"] = dl
        except MissingInput:
            pass
    text += "." + _fos(ctx, sigma)[0]
    if kind == "compression" and p.get("L"):
        text += " For a slender member check buckling too (\"column buckling ...\")."
    return {"text": text, "data": data}


register(Calc("axial", "an axial stress check", "mech",
              [r"axial", r"tensile (?:stress|load)|in tension|tension (?:load|member)", r"elongat|stretch",
               r"compressive stress|in compression", r"\btie rod\b|\bstrut\b"],
              [Param("F", ("F",), r"load|force|pull|tension|compression|carr", True, label="the axial force"),
               Param("A", ("A",), r"area|\ba\s*="), L_(), E_(), D_(), DI(), B_(), H_(), T_WALL(), SY()],
              _axial, "axial load 20 kN on a 16 mm steel rod 1.5 m long"))


# --- shafts -----------------------------------------------------------------------------------------------------------

def _shaft(ctx: Ctx) -> dict:
    """Work out the stress and twist of a shaft, or the diameter it needs.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: Unless ``p.get('Pw') and p.get('n')``.
    """
    p = ctx.p
    T = p.get("T")
    if T is None:
        if p.get("Pw") and p.get("n"):
            T = p["Pw"] / p["n"]
        else:
            raise MissingInput("the torque, or the power and speed (e.g. '5 kW at 1450 rpm')")
    M = p.get("M") or 0.0
    nf = p.get("n_sf") or 2.0
    text = ""
    data = {"torque_Nm": T}
    if p.get("Pw") and p.get("n"):
        text += f"{ctx.f(p['Pw'], 'W')} at {sig(p['n'] * 60 / (2 * PI))} rpm is {ctx.f(T, 'E')} of torque. "
    if p.get("d"):
        D, di = p["d"], p.get("di") or 0.0
        J = PI * (D ** 4 - di ** 4) / 32
        I = J / 2
        tau = T * (D / 2) / J
        sigma = M * (D / 2) / I
        vm = math.sqrt(sigma ** 2 + 3 * tau ** 2)
        text += f"Ø{sig(D*1e3)} mm {'hollow ' if di else ''}shaft: torsional shear {ctx.f(tau, 'P')}"
        if M:
            text += f", bending {ctx.f(sigma, 'P')}, von Mises {ctx.f(vm, 'P')}"
        data.update(shear_Pa=tau, bending_Pa=sigma, von_mises_Pa=vm, J_m4=J)
        if p.get("L"):
            G = (ctx.material.G if ctx.material else None) or (p.get("E") / 2.6 if p.get("E") else None)
            if G:
                theta = T * p["L"] / (G * J)
                text += f", twist {math.degrees(theta):.3f}° over {ctx.f(p['L'], 'L')}"
                if math.degrees(theta) / max(p["L"], 1e-9) > 1.0:
                    text += " (above the usual 1°/m stiffness guideline)"
                data["twist_deg"] = math.degrees(theta)
        text += "."
        extra, n = _fos(ctx, vm)
        text += extra
        data["safety_factor"] = n
    else:
        sy = p.get("Sy") or (ctx.material.yield_ if ctx.material and ctx.material.yield_ else None)
        if sy is None:
            sy, label = 300e6, "an assumed 300 MPa yield (name the material for a real value)"
        else:
            label = f"{ctx.material.name if ctx.material and not p.get('Sy') else 'the given yield'}"
        d = (32 * nf / (PI * sy) * math.sqrt(M ** 2 + 0.75 * T ** 2)) ** (1 / 3)
        text += (f"Minimum solid shaft diameter for safety factor {nf:g} on {label}: {ctx.f(d, 'L')} "
                 f"(static von Mises; for a rotating shaft with bending, check fatigue - roughly double the factor "
                 f"is a common first pass).")
        data["min_diameter_m"] = d
    return {"text": text.strip(), "data": data}


register(Calc("shaft", "a shaft", "mech",
              [r"\bshaft\b", r"torsion|torsional|twist", r"\btorque\b", r"\baxle\b", r"power.*\brpm\b|\brpm\b.*power"],
              [Param("T", ("E",), r"torque|twisting|torsion|\bt\s*="), Param("M", ("E",), r"bending|moment"),
               Param("Pw", ("W",), r"power|motor|transmit|\bp\s*="), Param("n", ("rpm",), r"speed|at|running|rpm|\bn\s*="),
               D_(), DI(), L_(), E_(), SY(), Param("n_sf", ("1",), r"safety factor|factor of safety|\bfos\b|\bsf\b")],
              _shaft, "shaft transmitting 5 kW at 1450 rpm, 40 mm diameter, 1045 steel"))


# --- columns ----------------------------------------------------------------------------------------------------------

def _column(ctx: Ctx) -> dict:
    """Work out the load at which a column buckles.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p, t = ctx.p, ctx.text.lower()
    E = _E(ctx)
    s = section(ctx, need_c=False)
    # A column buckles about its weaker axis, whichever way round the sides were given.
    I, A = s.get("Imin", s["I"]), s.get("A") or p.get("A")
    L = p["L"]
    if re.search(r"fixed[- ]free|cantilever|free at the top|flagpole|one end fixed,? (?:the )?other free", t):
        K, end = 2.0, "fixed-free"
    elif re.search(r"fixed[- ]pinned|pinned[- ]fixed|fixed and pinned", t):
        K, end = 0.699, "fixed-pinned"
    elif re.search(r"fixed[- ]fixed|both ends fixed|fixed at both", t):
        K, end = 0.5, "fixed-fixed"
    else:
        K, end = 1.0, "pinned-pinned (assumed)" if not re.search(r"pinned|hinged", t) else "pinned-pinned"
    Le = K * L
    Pcr = PI ** 2 * E * I / Le ** 2
    weaker = ", about its weaker axis" if I < s["I"] * 0.999 else ""
    text = f"Column {ctx.f(L, 'L')}, {s['label']}, {end} (K = {K:g}){weaker}: Euler critical load {ctx.f(Pcr, 'F')}"
    data = dict(K=K, euler_N=Pcr)
    if A:
        r = math.sqrt(I / A)
        slender = Le / r
        data["slenderness"] = slender
        sy = p.get("Sy") or (ctx.material.yield_ if ctx.material else None)
        if sy:
            cc = math.sqrt(2 * PI ** 2 * E / sy)
            if slender < cc:
                Pj = A * (sy - (sy * slender) ** 2 / (4 * PI ** 2 * E))
                text += (f"; slenderness {slender:.0f} is below the transition ({cc:.0f}), so the Johnson parabola "
                         f"governs: {ctx.f(Pj, 'F')}")
                Pcr = Pj
                data["johnson_N"] = Pj
            else:
                text += f"; slenderness {slender:.0f} (Euler range, transition {cc:.0f})"
    text += "."
    if p.get("P"):
        n = Pcr / p["P"]
        text += f" Under {ctx.f(p['P'], 'F')} the buckling safety factor is {n:.2f}" + \
                (" - too low; 3 or more is usual for columns." if n < 3 else ".")
        data["safety_factor"] = n
    return {"text": text, "data": data}


register(Calc("column", "column buckling", "mech",
              [r"buckl", r"\bcolumn\b", r"\bstrut\b", r"euler", r"slenderness", r"critical load"],
              [L_(True), Param("P", ("F",), r"load|force|carr|axial|compress|\bp\s*="), E_(), I_(), D_(), DI(), B_(), H_(),
               T_WALL(), SY(), Param("A", ("A",), r"area")],
              _column, "steel column 3 m long, pinned both ends, Ø60x3 mm tube, 50 kN load", 1.3))


# --- pressure vessels -------------------------------------------------------------------------------------------------

def _vessel(ctx: Ctx) -> dict:
    """Work out the stresses of a pressure vessel, or the wall it needs.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``D is None``.
    """
    p, t = ctx.p, ctx.text.lower()
    pr = p["p"]
    D = p.get("D") or p.get("d")
    if D is None:
        raise MissingInput("the inside diameter")
    sphere = re.search(r"sphere|spherical|ball", t) is not None
    r = D / 2
    data = {}
    if p.get("t"):
        th = p["t"]
        if th / r <= 0.1:
            hoop = pr * r / th / (2 if sphere else 1)
            axial = pr * r / (2 * th)
            text = (f"Thin-walled {'sphere' if sphere else 'cylinder'}, {ctx.f(pr, 'P')} inside, ID {ctx.f(D, 'L')}, "
                    f"wall {ctx.f(th, 'L')}: hoop stress {ctx.f(hoop, 'P')}" +
                    ("" if sphere else f", axial {ctx.f(axial, 'P')}") + ".")
            gov = hoop
        else:
            ro = r + th
            hoop = pr * (ro ** 2 + r ** 2) / (ro ** 2 - r ** 2)
            axial = pr * r ** 2 / (ro ** 2 - r ** 2)
            vm = math.sqrt(((hoop - axial) ** 2 + (axial + pr) ** 2 + (-pr - hoop) ** 2) / 2)
            text = (f"Thick-walled cylinder (t/r = {th / r:.2f}, Lamé), {ctx.f(pr, 'P')} inside: hoop stress at the bore "
                    f"{ctx.f(hoop, 'P')}, axial {ctx.f(axial, 'P')}, radial {ctx.f(-pr, 'P')}, von Mises {ctx.f(vm, 'P')}.")
            gov = vm
        data.update(hoop_Pa=hoop, axial_Pa=axial)
        text += _fos(ctx, gov)[0]
    else:
        sy = need_material_or(ctx, "Sy", "yield_", "the wall thickness, or the material to size it")
        n = p.get("n") or 3.0
        allow = sy / n
        th = pr * r / (allow * (2 if sphere else 1))
        text = (f"Required wall for {ctx.f(pr, 'P')} in a {ctx.f(D, 'L')} ID {'sphere' if sphere else 'cylinder'} at "
                f"{ctx.f(allow, 'P')} allowable (yield / {n:g}): {ctx.f(th, 'L')} plus corrosion allowance. "
                f"For a real vessel use the design code (ASME VIII / EN 13445) with weld efficiency.")
        data["required_t_m"] = th
    return {"text": text, "data": data}


register(Calc("vessel", "a pressure vessel", "mech",
              [r"pressure vessel", r"hoop stress", r"\btank\b|\bcylinder\b|\bpipe\b.*pressure|\breceiver\b",
               r"\bboiler\b", r"wall thickness.*pressure|pressure.*wall thickness", r"\blam[eé]\b"],
              [Param("p", ("P",), r"pressure|\bp\s*=|internal|at|rated", True, label="the internal pressure"),
               Param("D", ("L",), r"diameter|dia\b|\bid\b|bore|inside|\bd\s*="), T_WALL(), SY(), SF(3.0)],
              _vessel, "cylinder 200 mm ID, 3 mm wall, 20 bar, 304 stainless"))


# --- combined stress --------------------------------------------------------------------------------------------------

def _vonmises(ctx: Ctx) -> dict:
    """Combine stresses in several directions into one that can be compared.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not any((sx, sy_, sz, txy, tyz, tzx))``.
    """
    p = ctx.p
    sx, sy_, sz = p.get("sx") or 0.0, p.get("sy") or 0.0, p.get("sz") or 0.0
    txy, tyz, tzx = p.get("txy") or 0.0, p.get("tyz") or 0.0, p.get("tzx") or 0.0
    if not any((sx, sy_, sz, txy, tyz, tzx)):
        raise MissingInput("the stress components (e.g. 'σx 120 MPa, σy 40 MPa, τxy 30 MPa')")
    import numpy as np
    S = np.array([[sx, txy, tzx], [txy, sy_, tyz], [tzx, tyz, sz]])
    pr = sorted(np.linalg.eigvalsh(S), reverse=True)
    vm = math.sqrt(((pr[0] - pr[1]) ** 2 + (pr[1] - pr[2]) ** 2 + (pr[2] - pr[0]) ** 2) / 2)
    tresca = pr[0] - pr[2]
    text = (f"Principal stresses {', '.join(ctx.f(x, 'P') for x in pr)}; von Mises {ctx.f(vm, 'P')}, "
            f"max shear {ctx.f(tresca / 2, 'P')} (Tresca equivalent {ctx.f(tresca, 'P')}).")
    if sz == 0 and tyz == 0 and tzx == 0 and txy:
        ang = 0.5 * math.degrees(math.atan2(2 * txy, sx - sy_))
        text += f" Principal direction {ang:.1f}° from x."
    text += _fos(ctx, vm)[0]
    return {"text": text, "data": dict(principal_Pa=[float(x) for x in pr], von_mises_Pa=vm, tresca_Pa=tresca)}


register(Calc("vonmises", "combined stress", "mech",
              [r"von ?mises", r"principal stress", r"tresca", r"combined stress", r"mohr", r"equivalent stress"],
              [Param("sx", ("P",), r"σx|sigma ?x|\bsx\b|s_x|x[- ]?(?:direction|stress|normal)|normal stress|axial|bending"),
               Param("sy", ("P",), r"σy|sigma ?y|\bsy\b|s_y|y[- ]?(?:direction|stress)|hoop"),
               Param("sz", ("P",), r"σz|sigma ?z|\bsz\b|s_z|z[- ]?(?:direction|stress)"),
               Param("txy", ("P",), r"τxy|tau ?xy|\btxy\b|shear|τ|tau"),
               Param("tyz", ("P",), r"τyz|tau ?yz|\btyz\b"), Param("tzx", ("P",), r"τzx|τxz|tau ?(?:zx|xz)|\btzx\b|\btxz\b"),
               Param("Sy", ("P",), r"yield")],
              _vonmises, "von Mises for σx 120 MPa, σy 40 MPa, τxy 30 MPa", 1.3))


# --- fatigue ----------------------------------------------------------------------------------------------------------

_FINISH = {"ground": (1.58, -0.085), "machined": (4.51, -0.265), "cold drawn": (4.51, -0.265),
           "hot rolled": (57.7, -0.718), "forged": (272.0, -0.995)}


def _fatigue(ctx: Ctx) -> dict:
    """Work out the safety against fatigue.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``ctx.material and ctx.material.category != 'metal'``.
    """
    p, t = ctx.p, ctx.text.lower()
    sa, sm = p.get("sa"), p.get("sm")
    if sa is None and p.get("smax") is not None:
        smin = p.get("smin") or 0.0
        sa, sm = (p["smax"] - smin) / 2, (p["smax"] + smin) / 2
    if sa is None:
        raise MissingInput("the alternating stress (or max and min stress)")
    sm = sm or 0.0
    kf = p.get("kf") or 1.0
    sa, sm = sa * kf, sm * kf
    sut = need_material_or(ctx, "Sut", "uts", "the ultimate strength")
    sy = p.get("Sy") or (ctx.material.yield_ if ctx.material and ctx.material.yield_ else sut * 0.8)
    notes = []
    if p.get("Se"):
        se = p["Se"]
        notes.append("endurance limit as given")
    else:
        se_p = 0.5 * sut if sut <= 1400e6 else 700e6
        if ctx.material and ctx.material.category != "metal":
            raise MissingInput("the endurance limit (no reliable estimate for non-metals)")
        fin = next((k for k in _FINISH if k in t), "machined")
        a, b = _FINISH[fin]
        ka = a * (sut / 1e6) ** b
        d = p.get("d")
        kb = 1.24 * (d * 1e3) ** -0.107 if d and 2.79e-3 <= d <= 51e-3 else (1.51 * (d * 1e3) ** -0.157 if d and d > 51e-3 else 1.0)
        kc = 0.85 if re.search(r"\baxial\b", t) else 0.59 if re.search(r"torsion", t) else 1.0
        se = se_p * ka * kb * kc
        notes.append(f"Se estimated: 0.5·Sut × surface ({fin}) {ka:.2f} × size {kb:.2f}" + (f" × load {kc:.2f}" if kc != 1 else ""))
    n_good = 1 / (sa / se + sm / sut) if sm >= 0 else se / sa
    n_sod = 1 / (sa / se + sm / sy) if sm >= 0 else se / sa
    n_ger = (0.5 * (sut / sm) ** 2 * (sa / se) * (-1 + math.sqrt(1 + (2 * sm * se / (sut * sa)) ** 2))) if sm > 0 else se / sa
    n_y = sy / (sa + abs(sm))
    text = (f"Fatigue, σa {ctx.f(sa, 'P')}, σm {ctx.f(sm, 'P')}" + (f" (×Kf {kf:g})" if kf != 1 else "") +
            f", Se {ctx.f(se, 'P')}, Sut {ctx.f(sut, 'P')}: safety factor Goodman {n_good:.2f}, Gerber {n_ger:.2f}, "
            f"Soderberg {n_sod:.2f}; first-cycle yield {n_y:.2f}. " + "; ".join(notes) + ".")
    verdict = min(n_good, n_y)
    text += " Infinite life expected." if verdict >= 1.0 else " Finite life: below 1 on Goodman."
    return {"text": text, "data": dict(goodman=n_good, gerber=n_ger, soderberg=n_sod, yield_n=n_y, Se_Pa=se)}


register(Calc("fatigue", "a fatigue check", "mech",
              [r"fatigue", r"goodman|soderberg|gerber", r"endurance", r"alternating stress|cyclic|fully reversed", r"s-n curve"],
              [Param("sa", ("P",), r"alternating|amplitude|σa|sigma ?a|\bsa\b"), Param("sm", ("P",), r"mean|σm|sigma ?m|\bsm\b|average|static"),
               Param("smax", ("P",), r"max(?:imum)?|σmax|peak"), Param("smin", ("P",), r"min(?:imum)?|σmin"),
               Param("Sut", ("P",), r"ultimate|\buts\b|\bsut\b|tensile strength"), Param("Sy", ("P",), r"yield|\bsy\b"),
               Param("Se", ("P",), r"endurance|fatigue limit|\bse\b"), Param("kf", ("1",), r"\bkf\b|\bkt\b|stress concentration"),
               D_()],
              _fatigue, "fatigue: alternating 150 MPa, mean 80 MPa, 4140 steel, machined, 25 mm diameter", 1.3))


# --- bolts ------------------------------------------------------------------------------------------------------------

METRIC_COARSE = {1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2.0,
                 16: 2.0, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 33: 3.5, 36: 4.0, 42: 4.5, 48: 5.0}
PROOF = {"4.6": 225e6, "4.8": 310e6, "5.6": 280e6, "5.8": 380e6, "8.8": 600e6, "9.8": 650e6, "10.9": 830e6,
         "12.9": 970e6, "a2-70": 450e6, "a4-70": 450e6, "a4-80": 600e6}
PROOF_LABEL = {"a2-70": "A2-70 stainless", "a4-70": "A4-70 stainless", "a4-80": "A4-80 stainless"}


def parse_metric(text: str):
    """Read a metric thread such as ``M8x1.25``.

    Args:
        text (str): The text to work on.

    Returns:
        The parsed metric.
    """
    m = re.search(r"\bM(\d+(?:\.\d+)?)(?:\s?[x×]\s?(\d+(?:\.\d+)?))?", text)
    if not m:
        return None
    d = float(m.group(1))
    pitch = float(m.group(2)) if m.group(2) else METRIC_COARSE.get(d if d not in (int(d),) else int(d), METRIC_COARSE.get(d))
    if pitch is None:
        return None
    return d, pitch, m.group(2) is not None


def _bolt(ctx: Ctx) -> dict:
    """Work out preload, torque and safety of a bolt.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not parsed``.
    """
    p, t = ctx.p, ctx.text
    parsed = parse_metric(t)
    if not parsed:
        raise MissingInput("the bolt size (e.g. 'M10' or 'M12x1.25')")
    d, P, fine = parsed
    At = PI / 4 * (d - 0.9382 * P) ** 2 * 1e-6
    g = re.search(r"\b(4\.6|4\.8|5\.6|5\.8|8\.8|9\.8|10\.9|12\.9)\b", t)
    gs = re.search(r"\b(a[24]-[78]0)\b", t, re.I)
    grade = (gs.group(1).lower() if gs else g.group(1) if g else ("a2-70" if re.search(r"stainless", t, re.I) else "8.8"))
    proof = PROOF[grade]
    K = p.get("K") or 0.2
    Fi_target = 0.75 * proof * At
    T_rec = K * Fi_target * d * 1e-3
    glabel = PROOF_LABEL.get(grade, f"class {grade}")
    text = (f"M{d:g}×{P:g} {glabel}: tensile stress area {At * 1e6:.1f} mm², proof load {ctx.f(proof * At, 'F')}. "
            f"For 75% of proof ({ctx.f(Fi_target, 'F')} preload) tighten to about {ctx.f(T_rec, 'E')} "
            f"with K = {K:g} ({'dry steel' if K >= 0.18 else 'lubricated'}).")
    data = dict(stress_area_mm2=At * 1e6, proof_N=proof * At, preload_target_N=Fi_target, torque_Nm=T_rec, grade=grade)
    if p.get("T"):
        Fi = p["T"] / (K * d * 1e-3)
        pct = Fi / (proof * At) * 100
        text += f" At {ctx.f(p['T'], 'E')} the preload is about {ctx.f(Fi, 'F')} ({pct:.0f}% of proof)" + \
                (" - over proof, the bolt will yield." if pct > 100 else ".")
        data.update(preload_N=Fi, percent_proof=pct)
    if p.get("F"):
        n_sep = Fi_target / p["F"]
        text += f" Against a {ctx.f(p['F'], 'F')} external load the joint-separation margin is {n_sep:.2f} (ignoring joint stiffness)."
    if not g and not gs:
        text += " (Assumed class 8.8; say the grade if different.)"
    return {"text": text, "data": data}


register(Calc("bolt", "a bolt", "mech",
              [r"\bbolts?\b|\bscrews?\b|\bfasteners?\b", r"preload|clamp(?:ing)? (?:force|load)", r"tighten|torque spec|tightening",
               r"\bM\d+(?:\.\d+)?\b", r"8\.8|10\.9|12\.9"],
              [Param("T", ("E",), r"torque|tightened to|tighten(?:ed)?|at"), Param("K", ("1",), r"nut factor|\bk\b|k factor|torque coefficient"),
               Param("F", ("F",), r"external|load|separat|service")],
              _bolt, "M10 class 10.9 bolt torque", 1.0))


# --- press / interference fit -----------------------------------------------------------------------------------------

def _mat_near(text: str, word: str):
    """Find the material that is named before a word such as "shaft".

    Args:
        text (str): The text to work on.
        word (str): The word to work on.

    Returns:
        The material that is named before a word such as "shaft".
    """
    m = re.search(r"([\w\- ]{0,30})\s+" + word, text, re.I)
    return mats.find(m.group(1)) if m else None


def _pressfit(ctx: Ctx) -> dict:
    """Work out pressure, stresses and holding torque of a press fit.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``ms is None or mh is None``.
    """
    p, t = ctx.p, ctx.text
    d, delta, do = p["d"], p["delta"], p.get("do")
    if do is None:
        raise MissingInput("the hub outside diameter")
    di = p.get("di") or 0.0
    ms = _mat_near(t, "shaft") or ctx.material
    mh = _mat_near(t, "hub|housing|gear|wheel|bore") or ctx.material
    if ms is None or mh is None:
        raise MissingInput("the materials (e.g. 'steel shaft in an aluminium hub')")
    term_o = d / mh.E * ((do ** 2 + d ** 2) / (do ** 2 - d ** 2) + mh.nu)
    term_i = d / ms.E * ((d ** 2 + di ** 2) / (d ** 2 - di ** 2) - ms.nu)
    pc = delta / (term_o + term_i)
    hoop_hub = pc * (do ** 2 + d ** 2) / (do ** 2 - d ** 2)
    mu = p.get("mu") or 0.15
    text = (f"Press fit Ø{sig(d*1e3)} mm, {sig(delta*1e6)} µm diametral interference, {ms.name} shaft in "
            f"{mh.name} hub (OD {sig(do*1e3)} mm): contact pressure {ctx.f(pc, 'P')}, hub hoop stress at the bore "
            f"{ctx.f(hoop_hub, 'P')}")
    data = dict(pressure_Pa=pc, hub_hoop_Pa=hoop_hub)
    if p.get("L"):
        T = PI * mu * pc * d ** 2 * p["L"] / 2
        Fax = PI * mu * pc * d * p["L"]
        text += f"; with μ {mu:g} over {ctx.f(p['L'], 'L')} it holds {ctx.f(T, 'E')} of torque and {ctx.f(Fax, 'F')} axially"
        data.update(torque_Nm=T, axial_N=Fax)
    text += "."
    if mh.yield_:
        n = mh.yield_ / hoop_hub
        text += f" Hub safety factor on yield {n:.2f}" + (" - the hub will yield." if n < 1 else ".")
    dT = delta / (mh.alpha * d) if mh.alpha else None
    if dT:
        text += f" Heating the hub about {dT + 30:.0f} °C above the shaft gives assembly clearance (incl. ~30 °C margin)."
    return {"text": text, "data": data}


register(Calc("pressfit", "a press fit", "mech",
              [r"press[- ]?fit|interference fit|shrink[- ]?fit|force fit", r"interference", r"\blam[eé]\b.*fit"],
              [Param("d", ("L",), r"nominal|diameter|shaft|bore|\bd\s*=", True, label="the nominal diameter"),
               Param("delta", ("L",), r"interference|oversize|δ", True, label="the diametral interference"),
               Param("do", ("L",), r"hub od|outer|outside|hub diameter|od\b|hub"), Param("di", ("L",), r"shaft id|hollow|inner|bore of the shaft"),
               L_(), Param("mu", ("1",), r"friction|μ|\bmu\b|coefficient")],
              _pressfit, "press fit 30 mm steel shaft in a steel hub 60 mm OD, 25 µm interference, 40 mm long", 1.3))


# --- thermal ----------------------------------------------------------------------------------------------------------

def _thermal(ctx: Ctx) -> dict:
    """Work out expansion and stress from heat.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``alpha is None``.
    """
    p = ctx.p
    dT = p.get("dT")
    temps = [q for q in ctx.found.values() if q.dim == "temp"]
    from .units import find_quantities
    allt = [q for q in find_quantities(ctx.text) if q.dim == "temp"]
    if len(allt) >= 2:
        dT = allt[-1].value - allt[0].value
    if dT is None:
        raise MissingInput("the temperature change (e.g. 'from 20 °C to 120 °C' or 'a 100 °C rise')")
    alpha = p.get("alpha") or (ctx.material.alpha if ctx.material else None)
    if alpha is None:
        raise MissingInput("the material")
    E = p.get("E") or (ctx.material.E if ctx.material else None)
    text = f"ΔT {sig(dT)} K, α {sig(alpha * 1e6)} µm/m·K"
    data = dict(dT=dT, strain=alpha * dT)
    if p.get("L"):
        dl = alpha * p["L"] * dT
        text += f": a free {ctx.f(p['L'], 'L')} part grows {ctx.f(dl, 'L')}"
        data["expansion_m"] = dl
    if E:
        s = E * alpha * dT
        text += f"; fully restrained it sees {ctx.f(-s, 'P')} (compression when heated)"
        data["restrained_stress_Pa"] = -s
        text += "." + _fos(ctx, s)[0]
    else:
        text += "."
    return {"text": text, "data": data}


register(Calc("thermal", "thermal expansion", "mech",
              [r"thermal expansion|expand|expansion", r"thermal stress", r"heated|cooled|temperature (?:rise|change|difference)",
               r"\bgrow(?:s|th)?\b.*(?:°|deg|temperature)"],
              [L_(), Param("dT", ("dT",), r"rise|increase|change|difference|δt|delta ?t|heated by|cooled by|by"),
               Param("alpha", ("1",), r"alpha|α|coefficient"), E_(), SY()],
              _thermal, "6061 aluminium bar 500 mm long heated from 20 °C to 120 °C"))


# --- springs ----------------------------------------------------------------------------------------------------------

def _spring(ctx: Ctx) -> dict:
    """Work out rate, stress and travel of a coil spring.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not N``.
    """
    p, t = ctx.p, ctx.text.lower()
    d = p["d"]
    D = p.get("D")
    if D is None:
        raise MissingInput("the coil diameter (mean, or outside 'OD')")
    if re.search(r"\bod\b|outer|outside", t) and not re.search(r"mean", t):
        D = D - d
    N = p.get("N")
    if not N:
        raise MissingInput("the number of active coils")
    G = p.get("G") or (69e9 if re.search(r"stainless|302|304|17-7", t) else 79.3e9)
    C = D / d
    k = G * d ** 4 / (8 * D ** 3 * N)
    Kw = (4 * C - 1) / (4 * C - 4) + 0.615 / C
    sut = 2211e6 / (d * 1e3) ** 0.145   # music wire (ASTM A228) Shigley A/d^m
    allow = 0.45 * sut
    text = f"Compression spring wire Ø{sig(d*1e3)} mm, mean Ø{sig(D*1e3)} mm (C = {C:.1f}), {N:g} active coils: rate {ctx.f(k, 'stiff')}"
    data = dict(rate_N_per_m=k, index=C, wahl=Kw)
    F = p.get("F")
    if F is None and p.get("x"):
        F = k * p["x"]
        text += f"; {ctx.f(p['x'], 'L')} of deflection needs {ctx.f(F, 'F')}"
    elif F is not None:
        text += f"; {ctx.f(F, 'F')} compresses it {ctx.f(F / k, 'L')}"
    if F is not None:
        tau = Kw * 8 * F * D / (PI * d ** 3)
        text += f", shear stress {ctx.f(tau, 'P')} (Wahl {Kw:.3f}) vs ~{ctx.f(allow, 'P')} allowable for music wire"
        data["shear_Pa"] = tau
        if tau > allow:
            text += " - overstressed, it will take a set"
        F_max = allow * PI * d ** 3 / (Kw * 8 * D)
        text += f"; max safe load ~{ctx.f(F_max, 'F')}"
    text += "."
    if C < 4 or C > 12:
        text += " Spring index outside 4-12 is hard to coil or prone to tangling."
    return {"text": text, "data": data}


register(Calc("spring", "a coil spring", "mech",
              [r"\bsprings?\b", r"spring rate|spring constant|stiffness of the spring", r"\bcoils?\b", r"wahl"],
              [Param("d", ("L",), r"wire|\bd\s*=", True, label="the wire diameter"),
               Param("D", ("L",), r"mean|coil|\bod\b|outer|outside|\bD\s*="), Param("N", ("1",), r"coils?|turns|active|\bn\s*="),
               Param("F", ("F",), r"load|force"), Param("x", ("L",), r"deflect|compress|travel|stroke"),
               Param("G", ("P",), r"shear modulus|\bg\s*=")],
              _spring, "spring wire 2 mm, OD 20 mm, 8 active coils, 50 N load", 1.2))


# --- spur gears -------------------------------------------------------------------------------------------------------

LEWIS_Y = [(12, .245), (13, .261), (14, .277), (15, .290), (16, .296), (17, .303), (18, .309), (19, .314), (20, .322),
           (21, .328), (22, .331), (24, .337), (26, .346), (28, .353), (30, .359), (34, .371), (38, .384), (43, .397),
           (50, .409), (60, .422), (75, .435), (100, .447), (150, .460), (300, .472), (400, .480)]


def lewis_y(z: float) -> float:
    """The shape factor of a gear tooth.

    Args:
        z (float): How many teeth.

    Returns:
        float: The shape factor of a gear tooth.
    """
    if z <= LEWIS_Y[0][0]:
        return LEWIS_Y[0][1]
    for (z1, y1), (z2, y2) in zip(LEWIS_Y, LEWIS_Y[1:]):
        if z1 <= z <= z2:
            return y1 + (y2 - y1) * (z - z1) / (z2 - z1)
    return 0.485


def _gear(ctx: Ctx) -> dict:
    """Work out the bending stress of a gear tooth.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not zs``.
    """
    p, t = ctx.p, ctx.text
    m = p.get("m")
    if m is None and p.get("Pd"):
        m = 25.4 / p["Pd"]
    if m is None:
        raise MissingInput("the module (e.g. 'module 2') or diametral pitch")
    if m > 0.05:                # a unitless module is in mm
        m = m * 1e-3
    zs = [int(x) for x in re.findall(r"(\d+)\s*(?:teeth|tooth|t\b)", t, re.I)]
    pair = re.search(r"(\d+)\s*(?:and|&|/|:|to|x)\s*(\d+)\s*(?:teeth|tooth|t\b)", t, re.I)
    if pair:
        zs = [int(pair.group(1)), int(pair.group(2))]
    if not zs:
        raise MissingInput("the tooth counts (e.g. '20 and 60 teeth')")
    pa_in = p.get("pa") or 20.0
    pa = math.radians(pa_in) if pa_in > 2 * math.pi or pa_in in (14.5, 20.0, 25.0) else pa_in   # "20" or "20°"
    z1 = zs[0]
    out = [f"Module {sig(m*1e3)} mm, {math.degrees(pa):g}° pressure angle"]
    data = {"module_mm": m * 1e3}
    for i, z in enumerate(zs[:2]):
        pd_ = m * z
        out.append(f"{'pinion' if i == 0 else 'gear'} {z} teeth: pitch Ø{sig(pd_*1e3)} mm, tip Ø{sig(m*(z+2)*1e3)} mm, "
                   f"root Ø{sig(m*(z-2.5)*1e3)} mm, base Ø{sig(pd_*math.cos(pa)*1e3)} mm")
    if len(zs) >= 2:
        z2 = zs[1]
        a = m * (z1 + z2) / 2
        out.append(f"ratio {z2 / z1:.3f}:1, centre distance {sig(a*1e3)} mm")
        data.update(ratio=z2 / z1, centre_distance_mm=a * 1e3)
        ra1, ra2 = m * (z1 + 2) / 2, m * (z2 + 2) / 2
        rb1, rb2 = m * z1 * math.cos(pa) / 2, m * z2 * math.cos(pa) / 2
        cr = (math.sqrt(ra1 ** 2 - rb1 ** 2) + math.sqrt(ra2 ** 2 - rb2 ** 2) - a * math.sin(pa)) / (PI * m * math.cos(pa))
        out.append(f"contact ratio {cr:.2f}")
        data["contact_ratio"] = cr
    zmin = 2 / math.sin(pa) ** 2
    if z1 < zmin:
        out.append(f"warning: {z1} teeth undercut at {math.degrees(pa):g}° (minimum ~{math.ceil(zmin)} without profile shift)")
    text = "; ".join(out) + "."
    if p.get("T") and p.get("F"):
        Wt = 2 * p["T"] / (m * z1)
        Y = lewis_y(z1)
        sigma = Wt / (p["F"] * m * Y)
        text += f" Torque {ctx.f(p['T'], 'E')} on the pinion: tangential load {ctx.f(Wt, 'F')}, Lewis bending stress {ctx.f(sigma, 'P')} (Y = {Y:.3f}, no dynamic factor)."
        if p.get("n"):
            v = p["n"] * m * z1 / 2
            kv = (3.05 + v) / 3.05
            text += f" At {v:.1f} m/s pitch-line speed the Barth factor raises it to {ctx.f(sigma * kv, 'P')}."
            sigma *= kv
        text += _fos(ctx, sigma)[0]
        data["lewis_Pa"] = sigma
    return {"text": text, "data": data}


register(Calc("gear", "spur gears", "mech",
              [r"\bgears?\b|\bpinion\b|\bspur\b", r"\bmodule\b", r"\bteeth\b|\btooth\b", r"diametral pitch", r"centre distance|center distance"],
              [Param("m", ("1", "L"), r"module|\bmod\b|\bm\s*="), Param("Pd", ("1",), r"diametral pitch|\bdp\b"),
               Param("pa", ("1", "ang"), r"pressure angle"), Param("T", ("E",), r"torque"),
               Param("F", ("L",), r"face width|face|width"), Param("n", ("rpm",), r"speed|rpm|at")],
              _gear, "spur gears module 2, 20 and 60 teeth, 30 N·m on the pinion, 20 mm face width, 1045 steel", 1.2))


# --- bearings ---------------------------------------------------------------------------------------------------------

def _bearing(ctx: Ctx) -> dict:
    """Work out the life of a bearing, or the rating it needs.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not (Lh and n)``.
    """
    p, t = ctx.p, ctx.text.lower()
    P = p["P"]
    exp = 10 / 3 if re.search(r"roller|taper|needle|cylindrical|spherical roller", t) else 3.0
    kind = "roller" if exp != 3 else "ball"
    n = p.get("n")
    if p.get("C"):
        L10 = (p["C"] / P) ** exp
        text = f"{kind.capitalize()} bearing, C {ctx.f(p['C'], 'F')}, P {ctx.f(P, 'F')}: L10 life {sig(L10)} million revolutions"
        data = dict(L10_mrev=L10)
        if n:
            h = L10 * 1e6 / (n * 60 / (2 * PI)) / 60
            text += f" = {sig(h)} hours at {sig(n * 60 / (2 * PI))} rpm"
            data["L10_hours"] = h
        text += " (90% reliability)."
    else:
        Lh = p.get("Lh")
        if not (Lh and n):
            raise MissingInput("the bearing's dynamic rating C, or the target life in hours and the speed")
        revs = Lh / 3600 * 60 * (n * 60 / (2 * PI))
        C = P * (revs / 1e6) ** (1 / exp)
        text = (f"For {sig(Lh / 3600)} hours at {sig(n * 60 / (2 * PI))} rpm under {ctx.f(P, 'F')} a {kind} bearing needs "
                f"C ≥ {ctx.f(C, 'F')} (L10).")
        data = dict(required_C_N=C)
    return {"text": text, "data": data}


register(Calc("bearing", "bearing life", "mech",
              [r"\bbearings?\b", r"\bl10\b|bearing life|rating life", r"dynamic (?:load )?rating"],
              [Param("C", ("F",), r"dynamic|rating|capacity|\bc\s*=|\bc\b"), Param("P", ("F",), r"equivalent|load|radial|\bp\s*=", True, label="the equivalent load"),
               Param("n", ("rpm",), r"speed|at|rpm"), Param("Lh", ("T",), r"life|hours|target|for")],
              _bearing, "ball bearing C 14 kN, load 2 kN at 1500 rpm"))


# --- welds ------------------------------------------------------------------------------------------------------------

def _weld(ctx: Ctx) -> dict:
    """Work out the stress of a fillet weld.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p = ctx.p
    h, Lw, F = p["h"], p["Lw"], p["F"]
    n_lines = 2 if re.search(r"both sides|two welds|double|each side", ctx.text, re.I) else 1
    throat = 0.707 * h
    tau = F / (throat * Lw * n_lines)
    allow = p.get("allow") or 0.3 * 482e6
    n = allow / tau
    text = (f"Fillet weld {sig(h*1e3)} mm leg (throat {sig(throat*1e3)} mm), {n_lines}×{ctx.f(Lw, 'L')} long, "
            f"{ctx.f(F, 'F')}: throat shear {ctx.f(tau, 'P')} vs {ctx.f(allow, 'P')} allowable "
            f"({'given' if p.get('allow') else 'AWS E70XX, 0.3×482 MPa'}): safety factor {n:.2f}.")
    Lreq = F / (throat * allow * n_lines)
    text += f" Minimum length at that leg: {ctx.f(Lreq, 'L')} per weld."
    return {"text": text, "data": dict(shear_Pa=tau, safety_factor=n, min_length_m=Lreq)}


register(Calc("weld", "a fillet weld", "mech",
              [r"\bweld", r"fillet", r"\bthroat\b"],
              [Param("h", ("L",), r"leg|size|fillet|\bh\s*=", True, label="the leg size"),
               Param("Lw", ("L",), r"length|long", True, label="the weld length"),
               Param("F", ("F",), r"load|force|carr", True, label="the load"), Param("allow", ("P",), r"allowable|allow")],
              _weld, "6 mm fillet weld 100 mm long carrying 40 kN"))
