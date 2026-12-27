"""
Fluids, heat transfer and CFD set-up: Reynolds number, pipe pressure drop (Darcy-Weisbach / Colebrook), first-cell
height for a target y+, turbulence inlet values (k, epsilon, omega, nut), CFL time step, drag, convection
coefficients, Mach number.
"""
from __future__ import annotations

import math
import re

from .core import Calc, Ctx, MissingInput, Param, register
from .units import sig

# name: (rho kg/m3, mu Pa s, k W/mK, Pr, cp J/kgK) at ~20 °C, 1 atm
FLUIDS = {
    "water": (998.2, 1.002e-3, 0.598, 7.0, 4182), "air": (1.204, 1.825e-5, 0.0257, 0.71, 1005),
    "sea water": (1025, 1.08e-3, 0.596, 7.2, 3993), "seawater": (1025, 1.08e-3, 0.596, 7.2, 3993),
    "oil": (875, 0.29, 0.145, 3400, 1900), "hydraulic oil": (870, 0.040, 0.13, 500, 1880),
    "glycol": (1060, 3.4e-3, 0.42, 30, 3500), "water glycol": (1060, 3.4e-3, 0.42, 30, 3500),
    "diesel": (832, 2.8e-3, 0.13, 40, 2000), "petrol": (740, 5.0e-4, 0.12, 6, 2220), "gasoline": (740, 5.0e-4, 0.12, 6, 2220),
    "nitrogen": (1.165, 1.76e-5, 0.0255, 0.71, 1040), "steam": (0.598, 1.23e-5, 0.025, 1.0, 2080),
    "hydrogen": (0.0838, 8.8e-6, 0.18, 0.69, 14300), "helium": (0.166, 1.96e-5, 0.15, 0.67, 5193),
    "co2": (1.84, 1.47e-5, 0.0166, 0.77, 844),
}
ROUGHNESS = {"steel": 0.045e-3, "commercial steel": 0.045e-3, "galvanised": 0.15e-3, "galvanized": 0.15e-3,
             "cast iron": 0.26e-3, "pvc": 0.0015e-3, "plastic": 0.0015e-3, "copper": 0.0015e-3, "drawn": 0.0015e-3,
             "stainless": 0.015e-3, "concrete": 1.0e-3, "smooth": 0.0, "hdpe": 0.007e-3, "rubber": 0.01e-3}


def fluid(ctx: Ctx):
    """Find the fluid that the request names, with its properties.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        The fluid that the request names.
    """
    t = ctx.text.lower()
    name = next((k for k in sorted(FLUIDS, key=len, reverse=True) if re.search(r"\b" + re.escape(k) + r"\b", t)), None)
    rho, mu, k, pr, cp = FLUIDS[name or "water"] if name or not re.search(r"\bgas\b", t) else FLUIDS["air"]
    if name is None and ctx.p.get("rho") is None and ctx.p.get("mu") is None and ctx.p.get("nu") is None:
        name = "water (assumed)"
    rho = ctx.p.get("rho") or rho
    if ctx.p.get("nu"):
        mu = ctx.p["nu"] * rho
    mu = ctx.p.get("mu") or mu
    return name or "the given fluid", rho, mu, k, pr, cp


def colebrook(Re: float, rel: float) -> float:
    """Work out the friction factor of a pipe; laminar flow has a simple formula.

    Args:
        Re (float): How turbulent the flow is (the Reynolds number).
        rel (float): How rough the pipe is against its width.

    Returns:
        float: The friction factor of a pipe.
    """
    if Re < 2300:
        return 64 / Re
    f = 0.25 / (math.log10(rel / 3.7 + 5.74 / Re ** 0.9)) ** 2     # Swamee-Jain start
    for _ in range(50):
        nf = (1 / (-2 * math.log10(rel / 3.7 + 2.51 / (Re * math.sqrt(f))))) ** 2
        if abs(nf - f) < 1e-12:
            break
        f = nf
    return f


def regime(Re: float, external: bool = False) -> str:
    """Name the flow laminar, transitional or turbulent.

    Args:
        Re (float): How turbulent the flow is (the Reynolds number).
        external (bool): Whether the flow goes around a body, not through a pipe. Defaults to
            ``False``.

    Returns:
        str: The flow laminar.
    """
    if external:
        return "laminar boundary layer" if Re < 5e5 else "turbulent boundary layer"
    return "laminar" if Re < 2300 else "transitional" if Re < 4000 else "turbulent"


def _velocity(ctx: Ctx, D):
    """Take the velocity from the request, or from flow rate and diameter.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).
        D: The inner width in metres.

    Returns:
        The velocity from the request. None if ``p.get('mdot') and D``.

    Raises:
        MissingInput: With the message "the velocity or the flow rate".
    """
    p = ctx.p
    if p.get("V"):
        return p["V"]
    if p.get("Q") and D:
        return p["Q"] / (math.pi * D ** 2 / 4)
    if p.get("mdot") and D:
        return None
    raise MissingInput("the velocity or the flow rate")


def _reynolds(ctx: Ctx) -> dict:
    """Work out the Reynolds number.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``D is None``.
    """
    p = ctx.p
    D = p.get("D") or p.get("Lref")
    if D is None:
        raise MissingInput("the diameter or characteristic length")
    name, rho, mu, *_ = fluid(ctx)
    V = _velocity(ctx, D)
    Re = rho * V * D / mu
    ext = re.search(r"plate|external|over a|around|airfoil|wing|car|flat", ctx.text, re.I) is not None
    text = (f"Re = ρVD/μ = {sig(Re)} for {name} at {ctx.f(V, 'Vel')} over {ctx.f(D, 'L')}: {regime(Re, ext)}"
            + (" (pipe flow: laminar below 2300, turbulent above ~4000)." if not ext else " (transition ~5×10⁵ on a flat plate)."))
    a = 343.0 if "air" in name else None
    if a:
        text += f" Mach {V / a:.3f}" + (" - compressibility matters above 0.3." if V / a > 0.3 else " (incompressible).")
    return {"text": text, "data": dict(Re=Re, velocity=V, rho=rho, mu=mu, regime=regime(Re, ext))}


_COMMON = [Param("V", ("Vel",), r"velocity|speed|at|flow speed|\bv\s*=|\bu\s*="), Param("Q", ("Q",), r"flow|rate|discharge|\bq\s*="),
           Param("D", ("L",), r"diameter|dia\b|bore|pipe|\bid\b|hydraulic|duct|\bd\s*="),
           Param("rho", ("D",), r"density|ρ|rho"), Param("mu", ("mu",), r"viscosity|μ|\bmu\b"), Param("nu", ("nu",), r"kinematic|ν|\bnu\b")]

register(Calc("reynolds", "the Reynolds number", "fluids", [r"reynolds", r"\bre\b ?number|\bre\s*=", r"laminar|turbulent|flow regime"],
              _COMMON + [Param("Lref", ("L",), r"length|chord|characteristic|plate|over")],
              _reynolds, "Reynolds number for water at 2 m/s in a 50 mm pipe", 1.2))


def _pipe(ctx: Ctx) -> dict:
    """Work out the pressure loss and pumping power of a pipe.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p, t = ctx.p, ctx.text.lower()
    D, L = p["D"], p["L"]
    name, rho, mu, *_ = fluid(ctx)
    V = _velocity(ctx, D)
    Q = V * math.pi * D ** 2 / 4
    Re = rho * V * D / mu
    eps = p.get("eps")
    mat = "given roughness"
    if eps is None:
        mat = next((k for k in sorted(ROUGHNESS, key=len, reverse=True) if k in t), "commercial steel")
        eps = ROUGHNESS[mat]
    f = colebrook(Re, eps / D)
    K = p.get("K") or 0.0
    q = 0.5 * rho * V ** 2
    dp = f * L / D * q + K * q
    h = dp / (rho * 9.80665)
    power = dp * Q
    text = (f"{name.capitalize()}, {ctx.f(Q, 'Q')} through {ctx.f(L, 'L')} of Ø{sig(D*1e3)} mm {mat} pipe: "
            f"V {ctx.f(V, 'Vel')}, Re {sig(Re)} ({regime(Re)}), friction factor {f:.4f}, pressure drop {ctx.f(dp, 'P')} "
            f"({dp / 1e5:.3g} bar, {h:.3g} m head)" + (f" including ΣK = {K:g}" if K else "") +
            f", hydraulic power {ctx.f(power, 'W')}.")
    if V > 3 and rho > 500:
        text += " Velocity above ~3 m/s in liquid lines is noisy and erosive; consider a larger pipe."
    return {"text": text, "data": dict(dp_Pa=dp, head_m=h, f=f, Re=Re, velocity=V, power_W=power)}


register(Calc("pipe", "pipe pressure drop", "fluids",
              [r"pressure drop|pressure loss|head loss|friction loss", r"darcy|colebrook|moody|friction factor", r"\bpipe\b|\bpiping\b|\bhose\b|\bduct\b"],
              _COMMON[:1] + [Param("Q", ("Q",), r"flow|rate|discharge|\bq\s*="), Param("D", ("L",), r"diameter|dia\b|bore|\bid\b|pipe|\bd\s*=", True, label="the pipe inside diameter"),
                             Param("L", ("L",), r"length|long|run of|\bl\s*=", True, label="the pipe length"),
                             Param("eps", ("L",), r"roughness|ε|epsilon"), Param("K", ("1",), r"minor loss|\bk\b|σk|fittings"),
                             _COMMON[3], _COMMON[4], _COMMON[5]],
              _pipe, "pressure drop for 20 L/min of water through 10 m of 15 mm copper pipe", 1.1))


def _yplus(ctx: Ctx) -> dict:
    """Work out how thick the first cell of a mesh at a wall must be.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``L is None``.
    """
    p = ctx.p
    U = p.get("V")
    if U is None:
        raise MissingInput("the free-stream velocity")
    L = p.get("Lref")
    if L is None:
        raise MissingInput("the reference length (plate length, chord, body length)")
    yp = p.get("yplus") or 1.0
    name, rho, mu, *_ = fluid(ctx)
    Re = rho * U * L / mu
    Cf = (2 * math.log10(Re) - 0.65) ** -2.3 if Re > 5e5 else 0.664 / math.sqrt(Re) * 2
    tau = 0.5 * Cf * rho * U ** 2
    ustar = math.sqrt(tau / rho)
    y = yp * mu / (rho * ustar)
    delta = 0.37 * L / Re ** 0.2 if Re > 5e5 else 5.0 * L / math.sqrt(Re)
    g = p.get("growth") or 1.2
    first = 2 * y
    nl = math.ceil(math.log(1 + delta * (g - 1) / first) / math.log(g)) if first < delta else 1
    text = (f"For y+ = {sig(yp)} with {name} at {ctx.f(U, 'Vel')} over {ctx.f(L, 'L')} (Re {sig(Re)}, Cf {Cf:.4g}): "
            f"first cell centre at {ctx.f(y, 'L')} from the wall, so a first cell height of about {ctx.f(first, 'L')} "
            f"(cell-centred solvers such as Fluent, OpenFOAM, STAR-CCM+). Boundary layer ~{ctx.f(delta, 'L')} thick: "
            f"about {nl} prism layers at growth {g:g} to cover it. u* = {sig(ustar)} m/s.")
    if yp <= 1.5:
        text += " y+ ≈ 1 resolves the viscous sublayer (k-ω SST, low-Re models)."
    elif yp >= 30:
        text += " y+ 30-300 is for wall functions (standard/realizable k-ε)."
    else:
        text += " y+ between 5 and 30 is the buffer layer; most models handle it poorly - aim for ~1 or >30."
    return {"text": text, "data": dict(first_cell_centre_m=y, first_cell_height_m=first, Re=Re, Cf=Cf, u_tau=ustar,
                                       bl_thickness_m=delta, prism_layers=nl)}


register(Calc("yplus", "a y+ first-cell height", "fluids",
              [r"y\+|y plus|yplus|y-plus", r"first (?:cell|layer)(?: height)?|wall spacing|inflation layer|prism layer", r"boundary layer mesh"],
              [Param("V", ("Vel",), r"velocity|speed|at|free ?stream|inlet|\bu\s*=|\bv\s*="),
               Param("Lref", ("L",), r"length|chord|long|plate|body|reference|characteristic|over"),
               Param("yplus", ("1",), r"y\+|y plus|yplus|target"), Param("growth", ("1",), r"growth|ratio"),
               _COMMON[3], _COMMON[4], _COMMON[5]],
              _yplus, "first cell height for y+ 1, air at 30 m/s over a 1 m plate", 1.5))


def _turb(ctx: Ctx) -> dict:
    """Work out the turbulence values for the inlet of a simulation.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``ell is None``.
    """
    p = ctx.p
    U = p.get("V")
    if U is None:
        raise MissingInput("the inlet velocity")
    Cmu = 0.09
    I = p.get("I")
    name, rho, mu, *_ = fluid(ctx)
    Dh = p.get("D")
    note = []
    if I is None:
        if Dh:
            Re = rho * U * Dh / mu
            I = 0.16 * Re ** (-1 / 8)
            note.append(f"intensity from fully developed pipe flow 0.16·Re^-1/8 (Re {sig(Re)})")
        else:
            I = 0.05
            note.append("intensity assumed 5% (medium)")
    ell = p.get("ell") or (0.07 * Dh if Dh else None)
    if ell is None:
        raise MissingInput("the hydraulic diameter or a turbulence length scale")
    if not p.get("ell"):
        note.append("length scale 0.07·Dh")
    k = 1.5 * (U * I) ** 2
    eps = Cmu ** 0.75 * k ** 1.5 / ell
    omega = math.sqrt(k) / (Cmu ** 0.25 * ell)
    nut = Cmu * k ** 2 / eps
    text = (f"Inlet turbulence for {ctx.f(U, 'Vel')}, I {I * 100:.2f}%, ℓ {ctx.f(ell, 'L')}: k = {sig(k)} m²/s², "
            f"ε = {sig(eps)} m²/s³, ω = {sig(omega)} 1/s, νt = {sig(nut)} m²/s (νt/ν = {sig(nut / (mu / rho), 3)}). "
            + "; ".join(note) + ".")
    return {"text": text, "data": dict(k=k, epsilon=eps, omega=omega, nut=nut, intensity=I, length_scale=ell)}


register(Calc("turbulence", "inlet turbulence values", "fluids",
              [r"turbulen(?:ce|t) (?:intensity|inlet|boundary)|inlet turbulence", r"\bk[- ]?(?:epsilon|ε|omega|ω)\b|\bsst\b",
               r"turbulent kinetic energy|dissipation rate|specific dissipation", r"\bnut\b|turbulent viscosity",
               r"\bk\b.{0,8}\b(?:omega|epsilon|ω|ε)\b", r"\bintensity\b"],
              [Param("V", ("Vel",), r"velocity|speed|at|inlet|\bu\s*="), Param("I", ("1",), r"intensity|\bi\s*=|turbulence", percent=True),
               Param("D", ("L",), r"hydraulic|diameter|\bdh\b|duct|pipe|inlet"), Param("ell", ("L",), r"length scale|ℓ|mixing length"),
               _COMMON[3], _COMMON[4], _COMMON[5]],
              _turb, "k and omega at the inlet for 10 m/s, 5% intensity, 0.1 m duct", 1.4))


def _cfl(ctx: Ctx) -> dict:
    """Work out the time step or the Courant number of a simulation.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p = ctx.p
    U, dx = p["V"], p["dx"]
    Co = p.get("Co") or 1.0
    dt = Co * dx / U
    text = (f"For Courant {Co:g} with {ctx.f(U, 'Vel')} through {ctx.f(dx, 'L')} cells: Δt = {sig(dt)} s. "
            "Explicit solvers need Co < 1; implicit (PISO/PIMPLE) usually stays stable to ~1-5 but accuracy drops; "
            "LES wants Co < 0.5.")
    if p.get("t_end"):
        text += f" Reaching {ctx.f(p['t_end'], 'T')} takes {math.ceil(p['t_end'] / dt):,} steps."
    return {"text": text, "data": dict(dt_s=dt, courant=Co)}


register(Calc("cfl", "a CFL time step", "fluids",
              [r"\bcfl\b|courant", r"time ?step|delta ?t|δt"],
              [Param("V", ("Vel",), r"velocity|speed|at|\bu\s*=", True, label="the velocity"),
               Param("dx", ("L",), r"cell|mesh|element|grid|spacing|δx|\bdx\b", True, label="the cell size"),
               Param("Co", ("1",), r"courant|cfl|\bco\b"), Param("t_end", ("T",), r"simulate|end time|duration|for")],
              _cfl, "time step for Courant 0.8, 20 m/s, 2 mm cells", 1.3))


CD = {"sphere": 0.47, "ball": 0.47, "cylinder": 1.17, "flat plate": 1.28, "plate": 1.28, "cube": 1.05, "car": 0.30,
      "truck": 0.8, "cyclist": 0.9, "person": 1.0, "airfoil": 0.045, "streamlined": 0.04, "cone": 0.5, "drone": 1.0,
      "hemisphere": 0.42, "disc": 1.17, "disk": 1.17}


def _drag(ctx: Ctx) -> dict:
    """Work out the drag and the power against it.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``A is None``.
    """
    p, t = ctx.p, ctx.text.lower()
    V = p["V"]
    shape = next((k for k in sorted(CD, key=len, reverse=True) if re.search(r"\b" + k + r"\b", t)), None)
    Cd = p.get("Cd") or (CD[shape] if shape else None)
    if Cd is None:
        raise MissingInput("the drag coefficient or the shape (sphere, cylinder, plate, car...)")
    A = p.get("A")
    if A is None and p.get("D"):
        A = math.pi * p["D"] ** 2 / 4 if shape in ("sphere", "ball", "disc", "disk", "cone", "hemisphere", None) else None
    if A is None and ctx.dims:
        vals = ctx.dims[0][0]
        A = vals[0] * vals[1]
    if A is None:
        raise MissingInput("the frontal area (or a diameter)")
    name, rho, *_ = fluid(ctx)
    F = 0.5 * rho * V ** 2 * Cd * A
    text = (f"Drag on a {shape or 'body'} (Cd {Cd:g}, frontal area {ctx.f(A, 'A')}) in {name} at {ctx.f(V, 'Vel')}: "
            f"{ctx.f(F, 'F')}, needing {ctx.f(F * V, 'W')} to overcome.")
    return {"text": text, "data": dict(drag_N=F, power_W=F * V, Cd=Cd, area_m2=A)}


register(Calc("drag", "a drag force", "fluids", [r"\bdrag\b", r"\bcd\b|drag coefficient", r"air resistance|wind (?:load|force)"],
              [Param("V", ("Vel",), r"velocity|speed|at|wind", True, label="the speed"), Param("Cd", ("1",), r"\bcd\b|coefficient"),
               Param("A", ("A",), r"area|frontal"), Param("D", ("L",), r"diameter|dia\b"), _COMMON[3]],
              _drag, "drag on a 0.2 m sphere at 30 m/s in air", 1.2))


def _htc(ctx: Ctx) -> dict:
    """Work out the heat transfer in a pipe.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p, t = ctx.p, ctx.text.lower()
    D = p["D"]
    name, rho, mu, k, pr, cp = fluid(ctx)
    V = _velocity(ctx, D)
    Re = rho * V * D / mu
    cooling = re.search(r"cool(?:ing|ed)? the fluid|fluid is cooled|condens", t) is not None
    if Re < 2300:
        Nu, corr = 3.66, "laminar, constant wall temperature, fully developed"
    else:
        n = 0.3 if cooling else 0.4
        Nu = 0.023 * Re ** 0.8 * pr ** n
        corr = f"Dittus-Boelter (n = {n})"
        if Re < 1e4:
            f = (0.79 * math.log(Re) - 1.64) ** -2
            Nu = (f / 8) * (Re - 1000) * pr / (1 + 12.7 * math.sqrt(f / 8) * (pr ** (2 / 3) - 1))
            corr = "Gnielinski (transitional)"
    h = Nu * k / D
    text = (f"Internal flow of {name} at {ctx.f(V, 'Vel')} in Ø{sig(D*1e3)} mm: Re {sig(Re)}, Pr {pr:g}, Nu {sig(Nu)} "
            f"({corr}), h ≈ {sig(h)} W/m²·K.")
    if p.get("dT"):
        q = h * p["dT"]
        text += f" With a {sig(p['dT'])} K wall-to-fluid difference: {sig(q / 1e3)} kW/m²"
        if p.get("L"):
            text += f", {ctx.f(q * math.pi * D * p['L'], 'W')} over {ctx.f(p['L'], 'L')}"
        text += "."
    return {"text": text, "data": dict(h=h, Nu=Nu, Re=Re, Pr=pr)}


register(Calc("htc", "a convection coefficient", "fluids",
              [r"heat transfer coefficient|\bhtc\b|convection coefficient|film coefficient", r"nusselt|dittus|gnielinski",
               r"heat (?:exchanger|transfer)", r"cooling (?:channel|pipe|jacket)"],
              _COMMON[:1] + [Param("Q", ("Q",), r"flow|rate"), Param("D", ("L",), r"diameter|dia\b|bore|channel|pipe|\bd\s*=", True, label="the channel diameter"),
                             Param("dT", ("dT",), r"difference|δt|delta|between|wall"), Param("L", ("L",), r"length|long")] + _COMMON[3:],
              _htc, "heat transfer coefficient for water at 1.5 m/s in a 10 mm pipe", 1.2))


def _conduction(ctx: Ctx) -> dict:
    """Work out the heat flow through a wall.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``k is None``.
    """
    p = ctx.p
    k = p.get("k") or (ctx.material.k if ctx.material else None)
    if k is None:
        raise MissingInput("the conductivity or the material")
    th, A, dT = p["t"], p.get("A"), p["dT"]
    if A is None and ctx.dims:
        vals = ctx.dims[0][0]
        A = vals[0] * vals[1]
    R = th / k
    q = dT / R
    text = f"Conduction through {ctx.f(th, 'L')} of {ctx.material.name if ctx.material else 'material'} (k {k:g} W/m·K), ΔT {sig(dT)} K: {sig(q)} W/m²"
    if A:
        text += f", {ctx.f(q * A, 'W')} through {ctx.f(A, 'A')}"
    text += f". Thermal resistance {sig(R)} m²·K/W."
    return {"text": text, "data": dict(flux_W_m2=q, R=R)}


register(Calc("conduction", "conduction through a wall", "fluids", [r"conduct(?:ion|ed)|fourier", r"heat (?:flow|loss) through", r"insulation"],
              [Param("t", ("L",), r"thick|wall|through", True, label="the thickness"), Param("dT", ("dT",), r"difference|δt|across|between|delta", True, label="the temperature difference"),
               Param("A", ("A",), r"area"), Param("k", ("kth",), r"conductivity|\bk\s*=")],
              _conduction, "heat loss through 50 mm of steel plate, 1 m2, 40 °C difference"))


def _mach(ctx: Ctx) -> dict:
    """Work out the Mach number and the temperature at the stagnation point.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p = ctx.p
    V = p["V"]
    T = p.get("T") or 288.15
    gamma, R = 1.4, 287.05
    a = math.sqrt(gamma * R * T)
    M = V / a
    regime_ = "incompressible" if M < 0.3 else "subsonic compressible" if M < 0.8 else "transonic" if M < 1.2 else "supersonic" if M < 5 else "hypersonic"
    T0 = T * (1 + (gamma - 1) / 2 * M ** 2)
    p_ratio = (1 + (gamma - 1) / 2 * M ** 2) ** (gamma / (gamma - 1))
    text = (f"Air at {sig(T - 273.15)} °C, {ctx.f(V, 'Vel')}: speed of sound {sig(a)} m/s, Mach {M:.3f} ({regime_}); "
            f"stagnation temperature {sig(T0 - 273.15)} °C, p0/p {p_ratio:.4f}.")
    return {"text": text, "data": dict(mach=M, a=a, T0=T0)}


register(Calc("mach", "a Mach number", "fluids", [r"\bmach\b", r"speed of sound|sonic|supersonic|compressib"],
              [Param("V", ("Vel",), r"velocity|speed|at", True, label="the speed"), Param("T", ("temp",), r"temperature|at")],
              _mach, "Mach number at 250 m/s, 15 °C", 1.3))
