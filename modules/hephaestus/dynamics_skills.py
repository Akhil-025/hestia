"""
modules/hephaestus/dynamics_skills.py

Things that move: control loops and their tuning, simulation of differential equations, vibration measurements, linkages and
robot arms.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

import numpy as np

from core.local_files import need, new
from core.skills import Skills, listed
from modules.hephaestus import mathlab as lab
from modules.hephaestus.science_skills import _plt, _save, column, table

SKILLS = Skills("hephaestus")
_NUM = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"


def named(text: str, *names: str, default: Optional[float] = None, unit: bool = False) -> Optional[float]:
    """A number that follows or precedes one of some words: "crank 30", "crank=30 mm", "30 mm crank".

    Args:
        text (str): The request.
        *names (str): Regular expressions for the words.
        default (Optional[float]): What to give when it isn't there. Optional.
        unit (bool): Whether the words are units, which stand right behind their number. Defaults to ``False``.

    Returns:
        Optional[float]: The number.
    """
    w = "|".join(names)
    if unit:
        m = re.search(rf"({_NUM})[\s-]*(?:{w})(?![\w/²³])", text, re.I)
        return float(m[1]) if m else default
    m = re.search(rf"\b(?:{w})\b\s*(?:of|is|=|:|at)?\s*({_NUM})", text, re.I) or re.search(rf"({_NUM})\s*(?:[a-zµ°/²%]+ )?(?:{w})\b", text, re.I)
    return float(m[1]) if m else default


# -- control -----------------------------------------------------------------------------------------------------------------------------
def transfer(text: str) -> tuple[np.ndarray, np.ndarray]:
    """A transfer function in s as two polynomials, highest power first.

    Args:
        text (str): Such as ``10/(s^2+2s+10)``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Numerator and denominator.

    Raises:
        ValueError: When it is something else.
    """
    import sympy as sp
    s = sp.Symbol("s")
    ex = lab.read(re.sub(r"(?<![A-Za-z])s\s*\(", "s*(", re.sub(r"(?<=[\d)])\s*s\b", "*s", text)), variables=frozenset("s"))
    if ex.free_symbols - {s}:
        raise ValueError(f"What is {listed(sorted(map(str, ex.free_symbols - {s})))}? A transfer function has only s and numbers")
    n, d = sp.fraction(sp.together(ex))
    if not (n.is_polynomial(s) and d.is_polynomial(s)):
        raise ValueError("A transfer function is a ratio of two polynomials in s, for example 10/(s^2+2s+10)")
    a, b = (np.array([float(c) for c in sp.Poly(x, s).all_coeffs()]) for x in (n, d))
    if len(a) > len(b):
        raise ValueError("That can't be built: its numerator has a higher power than its denominator")
    return a / b[0], b / b[0]


def _delay(t: float) -> tuple[np.ndarray, np.ndarray]:
    """A dead time as a ratio of polynomials (Padé, third order).

    Args:
        t (float): Seconds.

    Returns:
        tuple[np.ndarray, np.ndarray]: Numerator and denominator.
    """
    if t <= 0:
        return np.array([1.0]), np.array([1.0])
    c = [t ** 3, 12 * t ** 2, 60 * t, 120]
    return np.array([-c[0], c[1], -c[2], c[3]]), np.array(c)


def _span(den: np.ndarray) -> float:
    """How long to look at a system.

    Args:
        den (np.ndarray): Its denominator.

    Returns:
        float: Seconds.
    """
    r = np.roots(den)
    slow = [-p.real for p in r if p.real < -1e-9]
    return float(np.clip(8 / min(slow), 1e-6, 1e6)) if slow else 20.0


def step(num: np.ndarray, den: np.ndarray, until: float, n: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Its answer to a step.

    Args:
        num (np.ndarray): Numerator.
        den (np.ndarray): Denominator.
        until (float): Seconds.
        n (int): Points. Defaults to 1200.

    Returns:
        tuple[np.ndarray, np.ndarray]: Time and output.
    """
    from scipy import signal
    t = np.linspace(0, until, n)
    return t, np.asarray(signal.step((num, den), T=t)[1])


def shape(t: np.ndarray, y: np.ndarray, final: float) -> dict[str, float]:
    """Rise, overshoot and settling of a step answer.

    Args:
        t (np.ndarray): Time.
        y (np.ndarray): Output.
        final (float): Where it ends.

    Returns:
        dict[str, float]: ``rise``, ``overshoot`` in percent and ``settle``.
    """
    z = y / final
    at = lambda level: float(t[np.argmax(z >= level)]) if (z >= level).any() else math.inf
    out = np.nonzero(np.abs(z - 1) > 0.02)[0]
    return {"rise": at(0.9) - at(0.1), "overshoot": max(0.0, float(z.max() - 1) * 100), "settle": float(t[min(len(t) - 1, out[-1] + 1)]) if len(out) else 0.0}


def margins(num: np.ndarray, den: np.ndarray) -> dict[str, float]:
    """How far an open loop is from oscillating.

    Args:
        num (np.ndarray): Numerator.
        den (np.ndarray): Denominator.

    Returns:
        dict[str, float]: ``gain`` in dB, ``phase`` in degrees, ``at`` in rad/s and ``peak``, the largest sensitivity.
    """
    pts = [abs(r) for r in np.concatenate([np.roots(num) if len(num) > 1 else [], np.roots(den)]) if abs(r) > 1e-9] or [1.0]
    w = np.logspace(math.log10(min(pts)) - 3, math.log10(max(pts)) + 3, 20000)
    g = np.polyval(num, 1j * w) / np.polyval(den, 1j * w)
    mag, ph = np.abs(g), np.degrees(np.unwrap(np.angle(g)))
    cut = np.nonzero((mag[:-1] >= 1) & (mag[1:] < 1))[0]
    turn = np.nonzero(np.diff(np.floor((ph + 180) / 360)) != 0)[0]
    return {"phase": float(min(((ph[i] + 180 + 180) % 360) - 180 for i in cut)) if len(cut) else math.inf, "at": float(w[cut[-1]]) if len(cut) else math.nan,
            "gain": float(min((-20 * math.log10(mag[i]) for i in turn if mag[i] < 1), default=math.inf)), "peak": float(np.max(1 / np.abs(1 + g)))}


def tune(num: np.ndarray, den: np.ndarray, kind: str = "pid") -> dict[str, Any]:
    """Controller gains with the smallest time-weighted error that still keep a safe distance from oscillation.

    Args:
        num (np.ndarray): Numerator of the plant, dead time included.
        den (np.ndarray): Denominator.
        kind (str): ``pi`` or ``pid``. Defaults to ``'pid'``.

    Returns:
        dict[str, Any]: ``kp``, ``ki``, ``kd``, ``tf``, and ``open`` and ``closed`` loops.

    Raises:
        ValueError: When no gains hold it.
    """
    from scipy.optimize import minimize
    span = _span(den)
    dc = abs(num[-1] / den[-1]) if abs(den[-1]) > 1e-12 else abs(np.polyval(num, 1j / span * 8) / np.polyval(den, 1j / span * 8))
    sign = 1.0

    def loop(x: np.ndarray) -> tuple:
        """Gains and loops for some logarithms.

        Args:
            x (np.ndarray): Logarithms of kp, ti and td.

        Returns:
            tuple: Gains, open loop, closed loop.
        """
        kp, ti = sign * math.exp(x[0]), math.exp(x[1])
        td = math.exp(x[2]) if kind == "pid" else 0.0
        tf = td / 10 if td else 0.0
        # kp (1 + 1/(ti s) + td s/(tf s + 1))
        cn = kp * np.array([ti * (td + tf), ti + tf, 1.0]) if td else kp * np.array([ti, 1.0])
        cd = np.array([ti * tf, ti, 0.0]) if td else np.array([ti, 0.0])
        on, od = np.polymul(cn, num), np.polymul(cd, den)
        return (kp, kp / ti, kp * td, tf), (on, od), (on, np.polyadd(od, on))

    def cost(x: np.ndarray) -> float:
        """How bad some gains are.

        Args:
            x (np.ndarray): Their logarithms.

        Returns:
            float: Time-weighted error with a penalty for a nervous loop and for a first kick that no actuator could give.
        """
        if np.any(np.abs(x) > 25):
            return 1e9
        (kp, _, kd, tf), (on, od), (cn, cd) = loop(x)
        worst = max(np.roots(cd).real)
        if worst >= -1e-9:
            return 1e6 * (1 + worst * span)
        t, y = step(cn, cd, span, 400)
        peak = float(np.max(1 / np.abs(1 + np.polyval(on, 1j * w) / np.polyval(od, 1j * w))))
        return float(np.trapezoid(t * np.abs(1 - y), t)) / span ** 2 + 0.6 * max(0.0, peak - 1.6) ** 2 + 0.2 * max(0.0, float(y.max()) - 1.1) + 0.5 * max(0.0, math.log((abs(kp) + (abs(kd) / tf if tf else 0)) * dc / 60)) ** 2 + (max(0.0, x[2] - x[1] + 0.9) ** 2 if kind == "pid" else 0.0)
    w = np.logspace(-3, 4, 500) / span
    best, right = None, 1.0
    for sign, k in ((1.0, 0.3), (1.0, 3.0), (-1.0, 0.3), (-1.0, 3.0)):
        if sign < 0 and best is not None and best.fun < 1e5:
            break
        for f in (0.02, 0.1, 0.4):
            x0 = np.log([k / max(dc, 1e-12), span * f, span * f / 6])[: 3 if kind == "pid" else 2]
            r = minimize(cost, x0, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-6})
            if best is None or r.fun < best.fun:
                best, right = r, sign
    if best is None or best.fun > 1e5:
        raise ValueError(f"I found no {kind.upper()} gains that hold this system steady")
    sign = right
    (kp, ki, kd, tf), o, c = loop(best.x)
    return {"kp": kp, "ki": ki, "kd": kd, "tf": tf, "open": o, "closed": c}


@SKILLS.add("hephaestus_control", r"(?:(?:what(?:'s| is)|show|plot|draw|make|generate|create|give)(?: me)? )?(?:an? |the )?(?P<a>step response|bode(?: plot)?|stability|poles|margins?|gain margin|phase margin)(?: of| for)? (?P<g>.*\bs\b.*|.*\ds.*|.*s\^.*)", r"(?:tune|design|find)(?: me)?(?: a| the)? (?P<k>pid|pi)(?: controller| gains| loop)? (?:for|of) (?P<g2>.*s.*)")
def control(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Behaviour of a transfer function, or controller gains for it, with a picture.

    Say, for example: "tune a pid for 1/(s^2+3s+2)".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``g`` is the function, ``k`` the controller.

    Returns:
        tuple[str, dict]: The numbers and the picture.

    Raises:
        ValueError: When there is no transfer function.
    """
    raw = m.get("g") or m.get("g2") or ""
    if not raw:
        raise ValueError("Give the transfer function, for example \"tune a pid for 1/(s^2+3s+2)\"")
    dead = re.search(rf",?\s*(?:with|and)?(?: an?)? ?(?:(?:dead ?time|delay)(?: of)?\s*({_NUM})|({_NUM})\s*(?:s|sec|seconds?)?\s*(?:dead ?time|delay))\s*(?:s|seconds?)?", raw, re.I)
    t0 = float(dead[1] or dead[2]) if dead else 0.0
    num, den = transfer(raw.replace(dead[0], "") if dead else raw)
    dn, dd = _delay(t0)
    n1, d1 = np.polymul(num, dn), np.polymul(den, dd)
    plt = _plt()
    if m.get("k"):
        r = tune(n1, d1, m["k"].lower())
        cn, cd = r["closed"]
        t, y = step(cn, cd, min(_span(cd), _span(d1) * 1.5))
        f, g = shape(t, y, 1.0), margins(*r["open"])
        fig, ax = plt.subplots(figsize=(6.6, 4))
        if max(np.roots(d1).real) < -1e-9 and abs(d1[-1]) > 1e-12:
            to, yo = step(n1, d1, t[-1])
            ax.plot(to, yo / (n1[-1] / d1[-1]), "--", color="#8a8a8a", label="without control")
        ax.plot(t, y, label=f"with {m['k'].upper()}")
        ax.axhline(1, color="#8a8a8a", lw=0.8)
        ax.set(xlabel="Time (s)", ylabel="Output / target")
        ax.legend(frameon=False)
        p = _save(fig, f"{m['k'].lower()} loop")
        gains = f"Kp = {r['kp']:.4g}, Ki = {r['ki']:.4g} 1/s" + (f", Kd = {r['kd']:.4g} s (filter {r['tf']:.3g} s)" if m["k"].lower() == "pid" else "")
        return f"{gains}.\nWith them the loop rises in {f['rise']:.3g} s, overshoots by {f['overshoot']:.0f}% and settles in {f['settle']:.3g} s. Phase margin {g['phase']:.0f}°" + (f", gain margin {g['gain']:.0f} dB" if math.isfinite(g["gain"]) else "") + f". Picture: {p}\nThis assumes the model is right and the actuator never saturates. Start on the real thing with half of Kp and add anti-windup.", {**{k: r[k] for k in ("kp", "ki", "kd", "tf")}, **f, "phase_margin": g["phase"], "file": p}
    poles = np.roots(d1 if not t0 else den)
    steady = max(poles.real) < -1e-9
    show = lambda z: f"{z.real:.4g}" if abs(z.imag) < 1e-9 * max(1, abs(z)) else f"{z.real:.4g} ± {abs(z.imag):.4g}j"
    lines = [f"Poles: {', '.join(dict.fromkeys(show(z) for z in poles))}. " + ("It is stable." if steady else "It is on the edge: it keeps swinging or drifts away slowly." if max(poles.real) <= 1e-9 else "It is unstable.")]
    pair = [z for z in poles if z.imag > 1e-9]
    if pair:
        z = max(pair, key=lambda z: z.real)
        lines.append(f"It swings at {abs(z):.4g} rad/s ({abs(z) / 2 / math.pi:.4g} Hz) with a damping ratio of {-z.real / abs(z):.3g}.")
    data: dict[str, Any] = {"poles": [[float(z.real), float(z.imag)] for z in poles], "stable": bool(steady)}
    g = margins(n1, d1)
    if "bode" in m.get("a", "").lower() or "margin" in m.get("a", "").lower():
        c = [abs(z) for z in np.concatenate([np.roots(num) if len(num) > 1 else [], poles]) if abs(z) > 1e-9] or [1.0]
        w = np.logspace(math.floor(math.log10(min(c))) - 1, math.ceil(math.log10(max(c))) + 1, 800)
        h = np.polyval(num, 1j * w) / np.polyval(den, 1j * w) * np.exp(-1j * w * t0)
        fig, (a, b) = plt.subplots(2, 1, figsize=(6.6, 5), sharex=True)
        a.semilogx(w, 20 * np.log10(np.abs(h)))
        b.semilogx(w, np.degrees(np.unwrap(np.angle(h))))
        a.set_ylabel("Gain (dB)")
        b.set(ylabel="Phase (°)", xlabel="Frequency (rad/s)")
        p = _save(fig, "bode plot")
        lines.append(("With feedback of 1, the phase margin is " + f"{g['phase']:.1f}° at {g['at']:.4g} rad/s" if math.isfinite(g["phase"]) else "Its gain never crosses 1 from above, so there is no phase margin to give") + (f" and the gain margin {g['gain']:.1f} dB." if math.isfinite(g["gain"]) else ". No gain makes it swing."))
        data |= {"phase_margin": g["phase"], "gain_margin": g["gain"]}
    else:
        t, y = step(n1, d1, _span(d1))
        fig, ax = plt.subplots(figsize=(6.6, 4))
        ax.plot(t, y)
        ax.set(xlabel="Time (s)", ylabel="Output")
        p = _save(fig, "step response")
        if steady and abs(num[-1]) > 1e-15:
            final = num[-1] / den[-1]
            f = shape(t, y, final)
            lines.append(f"After a step it ends at {final:.4g}, rises in {f['rise']:.3g} s, overshoots by {f['overshoot']:.1f}% and settles (2%) in {f['settle']:.3g} s.")
            data |= {"final": float(final), **f}
    return "\n".join(lines) + f"\nPicture: {p}", {**data, "file": p}


# -- simulation ----------------------------------------------------------------------------------------------------------------------------
@SKILLS.add("hephaestus_simulate", r"simulate (?P<e>.*['′].*=.+)", r"(?:solve|integrate) (?:the )?(?:ode|differential equations?|system):? (?P<e2>.+=.+)", r"simulate (?:a |the )?(?P<msd>(?:mass[- ]spring(?:[- ]damper)?|spring[- ]mass(?:[- ]damper)?|damped oscillator).*)", r"simulate (?:a |the )?(?P<pen>pendulum.*)")
def simulate(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Differential equations in time: your own, a mass on a spring, a pendulum.

    Say, for example: "simulate x'' = -4x - 0.5x' from x=1 for 20 s".

    Args:
        engine (Any): Hephaestus.
        text (str): "simulate x'' = -4x - 0.5x' from x=1 for 20 s".
        m (dict): The equations.

    Returns:
        tuple[str, dict]: Extremes, frequency and the picture.

    Raises:
        ValueError: When something is missing or it runs away.
    """
    from scipy.integrate import solve_ivp
    raw = (m.get("e") or m.get("e2") or "").replace("′", "'").replace("’", "'")
    dur = re.search(rf"\bfor ({_NUM})\s*(?:s|sec|seconds?|min|minutes?)?\b", text, re.I)
    until = float(dur[1]) * (60 if dur and re.search(r"min", dur[0]) else 1) if dur else 0.0
    if m.get("msd"):
        k, c, mass = named(text, "k", "stiffness", "spring(?: constant| rate)?(?! ?-?mass)"), named(text, "c", "damping", "damper", default=0.0), named(text, "m", "mass(?!-)")
        if not k or not mass:
            raise ValueError("Give mass in kg, stiffness in N/m and damping in Ns/m: \"simulate mass-spring-damper m=2 k=200 c=5\"")
        x0 = named(text, "x0?", "from", "start", default=0.01)
        raw, until = f"x'' = -({k}*x + {c}*x')/{mass}", until or 12 * 2 * math.pi * math.sqrt(mass / k)
        start = {"x": x0}
    elif m.get("pen"):
        length, a0 = named(text, "l", "length", "long", default=1.0), named(text, "angle", "from", "degrees?", default=20.0)
        raw, until, start = f"a'' = -9.80665/{length}*sin(a)", until or 10 * math.sqrt(length or 1), {"a": math.radians(a0 or 20)}
    else:
        start = {}
    head, _, tail = re.sub(r"\bfor " + _NUM + r"\s*(?:s|sec|seconds?|min|minutes?)?\b", "", raw).partition(" from ")
    for v, q, x in re.findall(rf"([a-z]\w*)('*)\s*(?:\(0\))?\s*=\s*({_NUM})", tail):
        start[v + q] = float(x)
    rules: dict[str, tuple[int, str]] = {}
    fixed: dict[str, float] = {}
    for part in re.split(r"[;,]|\band\b", head):
        if q := re.match(r"\s*([a-z]\w*)('+)\s*=\s*(.+)", part, re.I):
            rules[q[1]] = (len(q[2]), q[3].strip())
        elif q := re.match(rf"\s*([a-z]\w*)\s*=\s*({_NUM})\s*$", part, re.I):
            fixed[q[1]] = float(q[2])
    if not rules or len(rules) > 6 or max(n for n, _ in rules.values()) > 4:
        raise ValueError("Write it as x'' = -4x - 0.5x' from x=1 for 20 s")
    names = [v + "'" * i for v, (n, _) in rules.items() for i in range(n)]
    code = {n: f"q{i}_" for i, n in enumerate(names)}

    def coded(t: str) -> str:
        """Replace x' and x by plain names.

        Args:
            t (str): A right-hand side.

        Returns:
            str: The same for the parser.
        """
        t = re.sub(r"(\d)\s*([a-z(])", r"\1*\2", t, flags=re.I)
        for n in sorted(names, key=lambda n: -len(n)):
            t = re.sub(rf"(?<![\w]){re.escape(n)}(?![\w'(])", code[n], t)
        if "'" in t:
            raise ValueError("There is a derivative on the right that no equation defines")
        return t
    over = ["t", *code.values(), *fixed]
    fns = {v: lab.function(coded(rhs), over) for v, (_, rhs) in rules.items()}

    def f(t: float, y: np.ndarray) -> list[float]:
        """The derivatives.

        Args:
            t (float): Time.
            y (np.ndarray): The state.

        Returns:
            list[float]: How it changes.
        """
        out, i = [], 0
        for v, (n, _) in rules.items():
            out += list(y[i + 1:i + n]) + [fns[v](t, *y, *fixed.values())]
            i += n
        return out
    until = until or 20.0
    y0 = [start.get(n, 0.0) for n in names]
    if not any(y0) and not any(abs(v) > 0 for v in f(0.0, np.array(y0, float))) and not any("t" in r for _, r in rules.values()):
        raise ValueError(f"From rest nothing happens. Add a start, for example \"from {names[0]}=1\"")
    far = lambda t, y: 1e9 - float(np.max(np.abs(y)))
    far.terminal = True                                                              # type: ignore[attr-defined]
    r = solve_ivp(f, (0, until), y0, method="LSODA", rtol=1e-8, atol=1e-10, max_step=until / 200, dense_output=True, events=far)
    end = float(r.t[-1])
    t = np.linspace(0, end, 2000)
    y = r.sol(t)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.6, 4))
    lines, data = [], {}
    for v, (n, _) in rules.items():
        s = y[names.index(v)]
        scale, unit = (180 / math.pi, "°") if m.get("pen") else (1, "")
        ax.plot(t, s * scale, label=v)
        line = f"{v} runs between {s.min() * scale:.4g}{unit} and {s.max() * scale:.4g}{unit} and is {s[-1] * scale:.4g}{unit} at the end"
        mid = s - (s[-200:].mean() if len(s) > 400 else 0)
        ups = t[1:][(mid[:-1] < 0) & (mid[1:] >= 0)]
        if len(ups) >= 3:
            per = float(np.mean(np.diff(ups)))
            line += f"; it swings with a period of {per:.4g} s ({1 / per:.4g} Hz)"
            data[f"period_{v}"] = per
        lines.append(line + ".")
        data[v] = {"min": float(s.min()), "max": float(s.max()), "end": float(s[-1])}
    ax.set(xlabel="Time (s)", ylabel=", ".join(rules) + (" (°)" if m.get("pen") else ""))
    if len(rules) > 1:
        ax.legend(frameon=False)
    p = _save(fig, "simulation")
    if end < until * 0.999:
        lines.append(f"It grows without limit; I stopped at {end:.4g} s.")
    return "\n".join(lines) + f"\nPicture: {p}", {**data, "file": p, "until": end}


# -- vibration -----------------------------------------------------------------------------------------------------------------------------
#: Balls, ball diameter and pitch diameter in mm. Only bearings whose figures are published in test reports.
BEARINGS = {"6203": (8, 6.746, 28.5), "6205": (9, 7.94, 39.04)}


def bearing_tones(n: int, d: float, pitch: float, angle: float, rpm: float) -> dict[str, float]:
    """The frequencies at which damage of a rolling bearing knocks.

    Args:
        n (int): Balls or rollers.
        d (float): Their diameter.
        pitch (float): The circle through their centres.
        angle (float): Contact angle in degrees.
        rpm (float): Speed of the shaft.

    Returns:
        dict[str, float]: Hertz for ``outer ring``, ``inner ring``, ``ball`` (it hits both rings in each of its turns) and ``cage``.
    """
    f, k = rpm / 60, d / pitch * math.cos(math.radians(angle))
    return {"outer ring": n / 2 * f * (1 - k), "inner ring": n / 2 * f * (1 + k), "ball": pitch / d * f * (1 - k * k), "cage": f / 2 * (1 - k)}


def _tones(text: str, rpm: Optional[float]) -> Optional[dict[str, float]]:
    """The bearing's frequencies if a request says enough.

    Args:
        text (str): The request.
        rpm (Optional[float]): The speed.

    Returns:
        Optional[dict[str, float]]: Hertz, or None.
    """
    if not rpm:
        return None
    known = re.search(r"\b(" + "|".join(BEARINGS) + r")\b", text)
    if known:
        return bearing_tones(*BEARINGS[known[1]], 0, rpm)
    n, d, p = named(text, "balls", "rollers"), named(text, "ball diameter", "ball dia", "roller diameter"), named(text, "pitch diameter", "pitch dia", "pitch")
    return bearing_tones(int(n), d, p, named(text, "contact angle", "angle", default=0.0) or 0.0, rpm) if n and d and p else None


@SKILLS.add("hephaestus_vibration", r"(?:analy[sz]e|check|diagnose|look at) (?:the )?(?:vibrations?|accelerometer|acceleration)(?: data| signal| measurement| recording)? (?:in|of|from) (?P<f>.+\.(?:csv|txt|dat|xlsx|tsv)\b.*)", r"(?:spectrum|fft|frequency spectrum) (?:of|for|from) (?P<f2>.+\.(?:csv|txt|dat|xlsx|tsv)\b.*)", r"(?:what are the |)?(?:bearing |fault |damage |defect )+frequenc(?:y|ies) (?:of|for) (?P<b>.+)")
def vibration(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a vibration measurement says about a machine, or at which frequencies a damaged bearing would knock.

    Say, for example: "analyse the vibration in run.csv at 1500 rpm".

    Args:
        engine (Any): Hephaestus.
        text (str): The request, with the speed in rpm if you know it.
        m (dict): ``f`` is a file, ``b`` a bearing.

    Returns:
        tuple[str, dict]: Peaks, severity and what they point to.

    Raises:
        ValueError: When the file has no usable signal.
    """
    speed = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:rpm|r/min|1/min)", text, re.I)
    rpm = float(speed[1].replace(",", "")) if speed else None
    tones = _tones(text, rpm)
    if m.get("b"):
        if not tones:
            raise ValueError(f"I need the speed and the bearing: \"bearing frequencies for 6205 at 1500 rpm\", or \"9 balls, ball diameter 7.94, pitch diameter 39.04 at 1500 rpm\". By number I know {listed(sorted(BEARINGS))}")
        return "\n".join(f"- Damage on the {k}: {v:.2f} Hz ({v * 60 / (rpm or 1):.3f} × speed)" for k, v in tones.items()) + "\nReal bearings slip a little, so look 1 to 2% around these, and for side bands one turn apart.", {"frequencies": tones, "rpm": rpm}
    df = table(need(text, (".csv", ".txt", ".dat", ".xlsx", ".tsv"), "measurement"))
    nums = list(df.select_dtypes("number").columns)
    tcol = next((c for c in nums if re.match(r"(?:t|time|zeit|sec|seconds?)\b", c.strip(), re.I)), None)
    asked = re.search(r"\bcolumn (\w+)", text)
    ycol = column(df, asked[1]) if asked else next((c for c in nums if c != tcol), None)
    rate = re.search(r"(\d+(?:\.\d+)?)\s*(k?)hz", text, re.I)
    if ycol is None:
        raise ValueError("There is no column with a signal")
    y = df[ycol].to_numpy(float)
    if tcol is not None:
        t = df[tcol].to_numpy(float) * (1e-3 if re.search(r"\bms\b|milli", tcol, re.I) else 1)
        ok = np.isfinite(t) & np.isfinite(y)
        t, y = t[ok], y[ok]
        dt = np.diff(t)
        if len(t) < 64 or np.median(dt) <= 0:
            raise ValueError("The time column doesn't run forward")
        fs = 1 / float(np.median(dt))
        if np.max(np.abs(dt - 1 / fs)) > 0.2 / fs:
            grid = np.arange(t[0], t[-1], 1 / fs)
            y = np.interp(grid, t, y)
    elif rate:
        fs, y = float(rate[1]) * (1000 if rate[2] else 1), y[np.isfinite(y)]
    else:
        raise ValueError("There is no time column. Tell me how fast it was sampled, for example \"at 5 kHz\"")
    if len(y) < 256:
        raise ValueError("That is too short; I need at least 256 samples")
    in_g = bool(re.search(r"\bg\b|\(g\)|\[g\]", ycol, re.I) or re.search(r"\bin g\b", text))
    a = (y - y.mean()) * (9.80665 if in_g else 1)
    win = np.hanning(len(a))
    amp = np.abs(np.fft.rfft(a * win)) * 2 / win.sum()
    f = np.fft.rfftfreq(len(a), 1 / fs)
    df_ = f[1]
    from scipy.signal import find_peaks
    idx, _ = find_peaks(amp, height=amp[f > 2 * df_].max() * 0.03 if (f > 2 * df_).any() else 0, distance=max(1, int(3)))
    idx = sorted((i for i in idx if f[i] > 2 * df_), key=lambda i: -amp[i])[:8]
    band = (f >= 10) & (f <= min(1000, fs / 2))
    power = (amp[band] / np.sqrt(2)) ** 2 / 1.5                                       # a Hann window spreads each line over 1.5 bins
    vel = float(np.sqrt(np.sum(power / (2 * np.pi * f[band]) ** 2)) * 1000) if band.any() else 0.0
    rms, crest = float(a.std()), float(np.max(np.abs(a)) / max(a.std(), 1e-12))
    kurt = float(np.mean((a / a.std()) ** 4)) if a.std() > 0 else 3.0
    zone = "A, like a new machine" if vel < 1.4 else "B, fit for long running" if vel < 2.8 else "C, plan a repair" if vel < 4.5 else "D, damage is likely: stop it soon"
    out = [f"{len(a)} samples at {fs:.5g} Hz ({len(a) / fs:.3g} s).", f"Vibration velocity {vel:.3g} mm/s rms (10 to 1000 Hz): zone {zone}. The limits are those of ISO 20816 for medium machines on a stiff base.", "Strongest tones: " + ", ".join(f"{f[i]:.4g} Hz ({amp[i]:.3g} m/s²)" for i in idx[:6]) + "."]
    found = []
    at = lambda hz: float(amp[np.abs(f - hz) <= max(2 * df_, hz * 0.015)].max(initial=0.0))
    floor = float(np.median(amp)) * 6
    if rpm:
        n1 = rpm / 60
        h = [at(n1 * k) for k in range(1, 7)]
        if h[0] > floor and h[0] > 2.5 * max(h[1:3]):
            found.append(f"one tone at the speed of the shaft ({n1:.4g} Hz) stands out: imbalance")
        if h[1] > floor and h[1] > 0.7 * h[0]:
            found.append("a strong tone at twice the speed: misalignment, or a bent shaft")
        if sum(x > floor for x in h) >= 5:
            found.append("a whole row of multiples of the speed: looseness")
    for k, hz in (tones or {}).items():
        if hz < fs / 2 and k != "cage" and at(hz) > floor and (at(2 * hz) > floor / 2 or kurt > 4):
            found.append(f"a tone at {hz:.4g} Hz, where damage on the {k} of the bearing knocks")
    if kurt > 4.5 and not any("bearing" in x for x in found):
        found.append(f"sharp knocks (kurtosis {kurt:.1f}, 3 is smooth): early bearing or gear damage, or something hitting")
    out.append("It points to " + "; ".join(found) + "." if found else ("Nothing in it points to a known fault." if rpm else "Tell me the speed in rpm and the bearing, and I can say what the tones mean."))
    plt = _plt()
    fig, (p1, p2) = plt.subplots(2, 1, figsize=(6.6, 5))
    n = min(len(a), 4000)
    p1.plot(np.arange(n) / fs, a[:n], lw=0.7)
    p1.set(xlabel="Time (s)", ylabel="m/s²")
    top = min(fs / 2, max([f[i] for i in idx[:6]] + [n1 * 6 if rpm else 0]) * 1.4 or fs / 2)
    p2.plot(f[f <= top], amp[f <= top], lw=0.9)
    p2.set(xlabel="Frequency (Hz)", ylabel="m/s²")
    pic = _save(fig, "vibration")
    return "\n".join(out) + f"\nPicture: {pic}", {"velocity_rms": vel, "acceleration_rms": rms, "crest": crest, "kurtosis": kurt, "tones": [[float(f[i]), float(amp[i])] for i in idx], "found": found, "file": pic}


# -- mechanisms ----------------------------------------------------------------------------------------------------------------------------
@SKILLS.add("hephaestus_linkage", r"(?:analy[sz]e |design |simulate |animate |check )?(?:a |the )?(?:four|4)[- ]bar(?: linkage| mechanism)?:? (?P<w>.*\d.*)", r"(?:analy[sz]e |simulate |animate )?(?:a |the )?(?:slider[- ]crank|crank[- ]slider)(?: mechanism)?:? (?P<s>.*\d.*)")
def linkage(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """How a four-bar linkage or a slider-crank moves, with a moving picture.

    Say, for example: "four bar ground 100 crank 30 coupler 90 rocker 70".

    Args:
        engine (Any): Hephaestus.
        text (str): "four bar ground 100 crank 30 coupler 90 rocker 70".
        m (dict): The lengths.

    Returns:
        tuple[str, dict]: Type, range, transmission angle, picture.

    Raises:
        ValueError: When lengths are missing or don't close.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    plt = _plt()
    th = np.linspace(0, 2 * np.pi, 361)
    if m.get("s"):
        r, l = named(text, "crank", "r"), named(text, "rod", "connecting rod", "coupler", "l")
        e = named(text, "offset", "e", default=0.0) or 0.0
        rpm = named(text, "rpm")
        if not r or not l:
            raise ValueError("Give crank and rod: \"slider crank crank 40 rod 140 at 3000 rpm\"")
        if l <= r + abs(e):
            raise ValueError("The rod must be longer than the crank (and the offset); this can't turn round")
        x = r * np.cos(th) + np.sqrt(l * l - (r * np.sin(th) - e) ** 2)
        stroke = float(x.max() - x.min())
        out = [f"Stroke {stroke:.4g} mm; the rod leans at most {math.degrees(math.asin((r + abs(e)) / l)):.1f}°."]
        if rpm:
            w = rpm * 2 * math.pi / 60
            v, acc = np.gradient(x, th) * w / 1000, np.gradient(np.gradient(x, th), th) * w * w / 1000
            out.append(f"At {rpm:g} rpm the slider reaches {np.abs(v).max():.4g} m/s and {np.abs(acc[2:-2]).max():.4g} m/s² ({np.abs(acc[2:-2]).max() / 9.80665:.0f} g).")
        pins = lambda i: [(0, 0), (r * math.cos(th[i]), r * math.sin(th[i])), (x[i], e)]
        box, data, path = (-r * 1.4, x.max() * 1.1, -r * 1.6, r * 1.6), {"stroke": stroke}, None
    else:
        d, a, b, c = named(text, "ground", "frame", "fixed", "base"), named(text, "crank", "input"), named(text, "coupler", "rod"), named(text, "rocker", "output", "follower")
        plain = [float(x) for x in re.findall(_NUM, m["w"] if m.get("w") else text) if float(x) > 0]
        if not all((d, a, b, c)):
            if len(plain) < 4:
                raise ValueError("Give four lengths: \"four bar ground 100 crank 30 coupler 90 rocker 70\"")
            d, a, b, c = plain[:4]
        s, g = min(a, b, c, d), max(a, b, c, d)
        if g >= a + b + c + d - g:
            raise ValueError(f"These bars never close: the longest ({g:g}) must be shorter than the other three together")
        rest = a + b + c + d - s - g
        full = s + g <= rest + 1e-9
        kind = ("a crank-rocker: the crank turns round and the rocker swings" if s == a else "a double crank: both turn round" if s == d else "a double rocker whose coupler turns round" if s == b else "a rocker-crank: the output turns round, the input only swings") if full else "a triple rocker: nothing turns all the way round"
        k = np.sqrt(np.maximum(0, a * a + d * d - 2 * a * d * np.cos(th)))
        cosmu = (b * b + c * c - k * k) / (2 * b * c)
        good = np.abs(cosmu) <= 1
        mu = np.degrees(np.arccos(np.clip(cosmu, -1, 1)))
        low = np.minimum(mu, 180 - mu)[good]
        ax_, ay = a * np.cos(th), a * np.sin(th)
        phi = np.arctan2(ay, ax_ - d) - np.arccos(np.clip((c * c + k * k - b * b) / (2 * c * np.maximum(k, 1e-12)), -1, 1))
        bx, by = d + c * np.cos(phi), c * np.sin(phi)
        swing = np.degrees(np.ptp(np.unwrap(phi[good])))
        out = [f"This is {kind} (Grashof: {s:g} + {g:g} {'≤' if full else '>'} {rest:g}).", f"The transmission angle goes down to {low.min():.1f}°" + (", which is good." if low.min() >= 40 else "; below 40° it jams or wears easily.")]
        if s == a and full:
            ext, fold = (math.acos(max(-1, min(1, (d * d + q * q - c * c) / (2 * d * q)))) for q in (b + a, b - a))
            tr = (180 + abs(math.degrees(fold - ext))) / (180 - abs(math.degrees(fold - ext)))
            out.append(f"The rocker swings {swing:.1f}°. Going back takes {1 / tr:.2f} of the time of going out." if tr > 1.01 else f"The rocker swings {swing:.1f}°, equally fast both ways.")
        if not good.all():
            out.append(f"The crank can only reach {good.mean() * 360:.0f}° of a turn.")
        ok = np.nonzero(good)[0]
        th, ax_, ay, bx, by = th[ok], ax_[ok], ay[ok], bx[ok], by[ok]
        pins = lambda i: [(0, 0), (ax_[i], ay[i]), (bx[i], by[i]), (d, 0)]
        xs, ys = np.concatenate([ax_, bx, [0, d]]), np.concatenate([ay, by, [0]])
        pad = 0.12 * max(np.ptp(xs), np.ptp(ys))
        box, data, path = (xs.min() - pad, xs.max() + pad, ys.min() - pad, ys.max() + pad), {"grashof": bool(full), "transmission_min": float(low.min()), "swing": float(swing)}, ((ax_ + bx) / 2, (ay + by) / 2)
    fig, axx = plt.subplots(figsize=(5.4, 4.4))
    axx.set(xlim=box[:2], ylim=box[2:], aspect="equal")
    if path:
        axx.plot(*path, ":", color="#c79a3a", lw=1.4)
    bars, = axx.plot([], [], "o-", lw=4, ms=9)
    frames = np.linspace(0, len(th) - 1, 40).astype(int)
    if len(th) < 361:
        frames = np.concatenate([frames, frames[::-1]])
    move = FuncAnimation(fig, lambda i: bars.set_data(*zip(*pins(i))) or (bars,), frames=frames, blit=True)
    p = new("hephaestus", "linkage.gif")
    fig.set_layout_engine("none")
    move.save(str(p), writer=PillowWriter(fps=20), dpi=80, savefig_kwargs={})
    plt.close(fig)
    return "\n".join(out) + f"\nMoving picture: {p}", {**data, "file": str(p)}


@SKILLS.add("hephaestus_robot_arm", r"(?:solve |move |check )?(?:a |the )?(?:robot(?:ic)?|two[- ]link|2[- ]link) arm:? (?P<w>.*\d.*)", r"(?:inverse|forward) kinematics (?:of|for) (?P<w2>.*\d.*)")
def robot_arm(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Joint angles that bring a two-link arm to a point, and the torque its motors need.

    Say, for example: "robot arm 300 and 250 mm to reach 400, 100 with 1 kg".

    Args:
        engine (Any): Hephaestus.
        text (str): "robot arm 300 and 250 mm to reach 400, 100 with 1 kg".
        m (dict): The numbers.

    Returns:
        tuple[str, dict]: Both solutions and the holding torque.

    Raises:
        ValueError: When the point is out of reach or numbers are missing.
    """
    w = m.get("w") or m.get("w2") or text
    links = re.search(rf"({_NUM})\s*(?:mm)?\s*(?:and|,|x|\+)\s*({_NUM})", w)
    goal = re.search(rf"(?:reach(?:ing)?|to|at|point|target)\s*(?:the point\s*)?\(?\s*x?\s*=?\s*({_NUM})\s*(?:mm)?\s*(?:,|and)\s*y?\s*=?\s*({_NUM})", w, re.I)
    if not links or not goal:
        raise ValueError("Give two links and a point: \"robot arm 300 and 250 mm to reach 400, 100 with 1 kg\"")
    a, b, x, y = float(links[1]), float(links[2]), float(goal[1]), float(goal[2])
    r = math.hypot(x, y)
    if not abs(a - b) <= r <= a + b:
        raise ValueError(f"That point is {r:.4g} mm away; this arm reaches from {abs(a - b):g} to {a + b:g} mm")
    q2 = math.acos(max(-1, min(1, (r * r - a * a - b * b) / (2 * a * b))))
    sols = [(math.atan2(y, x) - math.atan2(b * math.sin(q), a + b * math.cos(q)), q) for q in ((q2, -q2) if q2 > 1e-6 else (q2,))]
    out = [f"- {name}: shoulder {math.degrees(s):.2f}°, elbow {math.degrees(e):.2f}°" for name, (s, e) in zip(("Elbow below", "Elbow above"), sols)]
    load = re.search(rf"({_NUM})\s*kg", w)
    data: dict[str, Any] = {"solutions": [[math.degrees(s), math.degrees(e)] for s, e in sols], "reach": r / (a + b)}
    if load:
        kg = float(load[1])
        t1, t2 = kg * 9.80665 * abs(x) / 1000, kg * 9.80665 * abs(x - a * math.cos(sols[0][0])) / 1000
        out.append(f"Holding {kg:g} kg there takes {t1:.3g} Nm at the shoulder and {t2:.3g} Nm at the elbow (arm without its own weight, moving in the vertical plane). Stretched out flat it is {kg * 9.80665 * (a + b) / 1000:.3g} Nm. Choose motors with at least twice that.")
        data |= {"shoulder_nm": t1, "elbow_nm": t2}
    if r > 0.95 * (a + b):
        out.append("The arm is almost straight there, so small moves need fast joints. Keep some reach in reserve.")
    return "\n".join(out), data
