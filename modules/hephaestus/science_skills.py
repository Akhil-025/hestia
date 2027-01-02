"""
modules/hephaestus/science_skills.py

Mathematics, fluids, units, data, plots and checks of simulations, in words. The calculations are in ``mathlab.py``.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.local_files import need, new, pick
from core.skills import Skills, listed, plural
from modules.hephaestus import mathlab as lab

SKILLS = Skills("hephaestus")
_X = r"[\w\s+\-*/^().,²³·×÷√π]+?"
_N = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
_TABLE = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".dat")


# -- mathematics ---------------------------------------------------------------------------------------------------------
@SKILLS.add("hephaestus_math", rf"(?:integrate|find the integral of|what is the integral of|(?:the )?integral of) (?P<int>{_X})(?: (?:with respect to|d)\s*(?P<v>[a-z]))?(?: from (?P<a>\S+) to (?P<b>\S+))?", rf"(?:differentiate|find the derivative of|what is the derivative of|(?:the )?derivative of) (?P<diff>{_X})(?: (?:with respect to|by) (?P<v2>[a-z]))?(?: (?P<n>twice|three times))?",
            r"solve (?P<eq>(?=.*=).*?[a-z].*?)(?: for (?P<for>[a-z]\w*))?", rf"(?:what is the )?limit of (?P<lim>{_X}) (?:as|when) (?P<v3>[a-z]) (?:goes to|approaches|->|→|tends to) (?P<to>\S+)", rf"(?:simplify|factor(?:i[sz]e)?|expand) (?P<simp>(?=.*[a-z(])(?=.*[\d^*+/(-])(?!.*\b(?!sqrt|sinh|cosh|tanh|asin|acos|atan)[a-z]{{4,}}\b){_X})",
            r"(?:find the |what are the )?(?P<mat>eigenvalues|determinant|inverse|rank) of (?P<m>\[?\[.+\]\]?)", rf"(?:taylor|series)(?: expansion)?(?: series)? of (?P<ser>{_X}) (?:around|about|at) (?P<at>\S+)(?: (?:to|up to) order (?P<ord>\d))?", rf"laplace transform of (?P<lap>{_X})")
def math_exact(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Exact mathematics: integrals, derivatives, equations, limits, series, matrices, differential equations.

    Say, for example: "integrate x^2 from 0 to 3".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): The parts of it.

    Returns:
        tuple[str, dict]: Exact mathematics: integrals, derivatives, equations, limits, series,
            matrices, differential equations.
    """
    import sympy as sp

    def var(ex: Any, named: str = "") -> Any:
        """The variable that is meant.

        Args:
            ex (Any): The expression.
            named (str): The one you named. Defaults to ``''``.

        Returns:
            Any: The symbol.

        Raises:
            ValueError: When it isn't clear.
        """
        if named:
            return sp.Symbol(named)
        free = sorted(ex.free_symbols, key=str)
        x = next((s for s in free if str(s) in "xtyz"), None)
        if len(free) > 1 and x is None:
            raise ValueError(f"With respect to which: {listed([str(s) for s in free])}?")
        return x or (free[0] if free else sp.Symbol("x"))
    if m.get("int"):
        ex = lab.read(re.sub(r"\s*d[a-z]$", "", m["int"]))
        v = var(ex, m.get("v", ""))
        if m.get("a"):
            a, b = lab.read(m["a"]), lab.read(m["b"])
            r = _within(lambda: sp.integrate(ex, (v, a, b)))
            if r is not None and (r is sp.nan or r.has(sp.nan, sp.zoo)):
                raise ValueError(f"That integral has no value: {lab.show(ex)} grows without limit between {a} and {b}, so it doesn't converge")
            if r is not None and r.is_infinite:
                return f"∫ {lab.show(ex)} d{v} from {a} to {b} grows without limit ({'+' if r.is_positive else '-'}∞).", {"exact": str(r), "value": None}
            if r is None or r.has(sp.Integral):
                from scipy.integrate import quad
                val, err = quad(lab.function(str(ex), [str(v)]), float(a.evalf()), float(b.evalf()), limit=200)
                return f"∫ {lab.show(ex)} d{v} from {a} to {b} ≈ {val:.8g} (numerically, error below {max(err, 1e-15):.1g}; there is no simple exact form).", {"value": val, "error": err}
            return f"∫ {lab.show(ex)} d{v} from {a} to {b} = {lab.show(r)}", {"exact": str(r), "value": float(r.evalf()) if r.is_real and r.is_finite else None}
        r = _within(lambda: sp.integrate(ex, v))
        if r is None or r.has(sp.Integral):
            raise ValueError("That has no integral in ordinary functions that I can find. Give limits and I'll calculate the value")
        return f"∫ {lab.show(ex)} d{v} = {lab.show(r)} + C", {"exact": str(r)}
    if m.get("diff"):
        ex = lab.read(m["diff"])
        v, n = var(ex, m.get("v2", "")), {"twice": 2, "three times": 3}.get((m.get("n") or "").lower(), 1)
        r = sp.simplify(sp.diff(ex, v, n))
        return f"d{'' if n == 1 else f'^{n}'}/d{v}{'' if n == 1 else f'^{n}'} ({lab.show(ex)}) = {lab.show(r)}", {"exact": str(r)}
    if m.get("lim"):
        ex = lab.read(m["lim"])
        r = sp.limit(ex, sp.Symbol(m["v3"]), lab.read(re.sub(r"infinity|infinite|∞", "oo", m["to"], flags=re.I)))
        return f"The limit is {lab.show(r)}.", {"exact": str(r)}
    if m.get("simp"):
        ex, word = lab.read(m["simp"]), text.strip().split()[0].lower()
        r = sp.factor(ex) if word.startswith("factor") else sp.expand(ex) if word == "expand" else sp.simplify(ex)
        return f"{lab.show(ex)} = {lab.show(r)}", {"exact": str(r)}
    if m.get("ser"):
        ex = lab.read(m["ser"])
        r = sp.series(ex, var(ex), lab.read(m["at"]), int(m.get("ord") or 5) + 1)
        return f"{lab.show(ex)} = {lab.show(r)}", {"exact": str(r)}
    if m.get("lap"):
        ex, s = lab.read(m["lap"]), sp.Symbol("s")
        t = var(ex)
        r = sp.laplace_transform(ex.subs(t, sp.Symbol("t", positive=True)), sp.Symbol("t", positive=True), s, noconds=True)
        return f"L{{{lab.show(ex)}}} = {lab.show(sp.simplify(r))}", {"exact": str(r)}
    if m.get("mat"):
        rows = [[lab.read(c) for c in r.split(",")] for r in re.findall(r"\[([^\[\]]+)\]", m["m"])]
        if len({len(r) for r in rows}) != 1:
            raise ValueError("Every row needs the same number of entries, like [[2, 1], [1, 3]]")
        mat, what = sp.Matrix(rows), m["mat"].lower()
        if what != "rank" and mat.rows != mat.cols:
            raise ValueError("That needs a square matrix")
        if what == "eigenvalues":
            ev = mat.eigenvals()
            return "Eigenvalues: " + "; ".join(lab.show(sp.simplify(k)) + (f" ({v} times)" if v > 1 else "") for k, v in ev.items()), {"eigenvalues": {str(k): v for k, v in ev.items()}}
        if what == "inverse" and mat.det() == 0:
            raise ValueError("That matrix has no inverse, because its determinant is 0")
        r = mat.det() if what == "determinant" else mat.rank() if what == "rank" else mat.inv()
        return f"{what.capitalize()}: {lab.show(sp.simplify(r)) if what != 'rank' else r}" if what != "inverse" else "Inverse: " + str(r.tolist()).replace("**", "^"), {"exact": str(r)}
    return _solve(m["eq"], m.get("for", ""))


def _within(fn: Any, seconds: float = 12.0) -> Any:
    """Run something that may take forever.

    Args:
        fn (Any): The work.
        seconds (float): Longest time. Defaults to ``12.0``.

    Returns:
        Any: The result, or None when it took too long or there is no method for it.

    Raises:
        ValueError: When it failed.
    """
    out: list = []

    def go() -> None:
        """Do it and keep the result or the failure."""
        try:
            out.append((fn(), None))
        except Exception as exc:
            out.append((None, exc))
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(seconds)
    if out and out[0][1] is not None and not isinstance(out[0][1], NotImplementedError):
        raise ValueError(f"The mathematics library gave up ({str(out[0][1])[:80]})")
    return out[0][0] if out else None


def _solve(eq: str, wanted: str) -> tuple[str, dict]:
    """Solve equations or a differential equation.

    Args:
        eq (str): One or more equations.
        wanted (str): The unknown, or empty.

    Returns:
        tuple[str, dict]: The solutions.

    Raises:
        ValueError: When there is none.
    """
    import sympy as sp
    if re.search(r"\b[a-z]''?|\bd\^?2?[a-z]/d[a-z]", eq):
        f = (re.search(r"\b([a-z])'", eq) or re.search(r"\bd(?:\^?2)?([a-z])/d", eq))[1]            # type: ignore[index]
        rest = re.sub(rf"\b{f}'+|\bd\^?2?{f}/d[a-z](?:\^?2)?", "", eq)
        t = sp.Symbol("t" if re.search(r"\bt\b", rest) or re.search(r"/dt", eq) else "x")
        body = re.sub(rf"\bd\^?2{f}/d[a-z]\^?2", "D2", re.sub(rf"\bd{f}/d[a-z]", "D1", eq))
        body = re.sub(rf"\b{f}''", "D2", body)
        body = re.sub(rf"\b{f}'", "D1", body)
        parts = [p.strip() for p in re.split(r",|\bwith\b|\band\b", body) if "=" in p]
        y = sp.Function(f)(t)

        def put(side: str) -> Any:
            """One side with the function and its derivatives in place.

            Args:
                side (str): The text.

            Returns:
                Any: The expression.
            """
            return lab.read(side).subs({sp.Symbol("D2"): y.diff(t, 2), sp.Symbol("D1"): y.diff(t), sp.Symbol(f): y})
        a, b = parts[0].split("=")
        ics = {}
        for c in parts[1:]:
            if k := re.fullmatch(rf"\s*({f}|D1)\s*\(\s*({_N})\s*\)\s*=\s*({_N})\s*", c):
                ics[(y if k[1] == f else y.diff(t)).subs(t, lab.read(k[2]))] = lab.read(k[3])
        try:
            r = _within(lambda: sp.dsolve(sp.Eq(put(a), put(b)), y, ics=ics or None), 20)
        except (NotImplementedError, ValueError) as exc:
            raise ValueError(f"I can't solve that differential equation exactly ({str(exc)[:80]})") from None
        if r is None:
            raise ValueError("That differential equation takes too long to solve exactly")
        r = r if isinstance(r, list) else [r]
        return " or ".join(f"{f}({t}) = {lab.show(x.rhs)}" for x in r), {"exact": [str(x) for x in r]}
    eqs = [e for e in re.split(r"[,;]|\band\b", eq) if "=" in e]
    exs = [lab.read(e.split("=")[0]) - lab.read(e.split("=")[1]) for e in eqs]
    free = sorted(set().union(*(e.free_symbols for e in exs)), key=str)
    if not free:
        raise ValueError("There is no unknown in that")
    pick_ = [sp.Symbol(wanted)] if wanted else [s for s in free if str(s) in "xyz"][:len(eqs)] or free[:len(eqs)]
    if len(pick_) < len(eqs):
        pick_ = free[:len(eqs)]
    got = _within(lambda: sp.solve(exs, pick_, dict=True), 15)
    if got:
        real = [g for g in got if all(getattr(v, "is_real", None) is not False for v in g.values())]
        said = [", ".join(f"{k} = {lab.show(sp.simplify(v))}" for k, v in g.items()) for g in got[:8]]
        return " or ".join(said) + ("" if real else " (no real solution)"), {"solutions": [{str(k): str(v) for k, v in g.items()} for g in got]}
    if len(exs) == 1 and len(free) == 1:
        f = lab.function(str(exs[0]), [str(free[0])])
        from scipy.optimize import brentq
        xs = np.concatenate([-np.logspace(4, -4, 400), [0], np.logspace(-4, 4, 400)])
        ys, roots = np.asarray(f(xs)), []
        for i in range(len(xs) - 1):
            if np.isfinite(ys[i:i + 2]).all() and ys[i] * ys[i + 1] <= 0:
                r = brentq(f, xs[i], xs[i + 1])
                if abs(f(r)) < 1e-6 * (1 + abs(ys[i]) + abs(ys[i + 1])) and not any(abs(r - q) < 1e-7 * (1 + abs(r)) for q in roots):
                    roots.append(r)
        if roots:
            return " or ".join(f"{free[0]} ≈ {r:.8g}" for r in roots[:8]) + " (found numerically between -10000 and 10000; there may be others)", {"roots": roots}
    raise ValueError("I found no solution")


@SKILLS.add("hephaestus_check_units", r"(?:check|are|verify) (?:the )?(?:units|dimensions)(?: (?:of|in|consistent in|right in|correct in))?\s*:?\s*(?P<eq>[^=]+=.+?) (?:with|where|if|when) (?P<given>.+)", r"is (?P<eq2>[^=]+=.+?) dimensionally (?:consistent|correct|right)(?: (?:with|where|if) (?P<given2>.+))?")
def check_units(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether an equation can be right as far as its units go.

    Say, for example: "check the units of F = m*a with F in N, m in kg and a in m/s^2".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``eq`` and ``given``, such as "F in N, m in kg".

    Returns:
        tuple[str, dict]: The verdict.
    """
    eq, given = m.get("eq") or m.get("eq2") or text, m.get("given") or m.get("given2") or ""
    u = {k: v.strip() for k, v in re.findall(r"\b([A-Za-z]\w*)\s+(?:is )?in\s+([^,;]+?)(?=\s*(?:,|;|$|\band\s+[A-Za-z]\w*\s+(?:is )?in\b))", given)}
    r = lab.dimensions(eq, u)
    return (f"The units fit: both sides are {r['left']}. That doesn't prove the equation; a missing factor would not show." if r["ok"] else f"The units don't fit: {r['why']}."), r


@SKILLS.add("hephaestus_fluid_state", rf"(?:what(?:'s| is) )?(?:the )?(?P<what>{'|'.join(sorted(lab.PROPS, key=len, reverse=True))}) of (?P<f>(?:saturated |dry |liquid )?(?:{'|'.join(sorted(map(re.escape, lab.FLUIDS), key=len, reverse=True))})\b.*)", rf"(?P<all>(?:thermodynamic )?(?:properties|state)) of (?P<f2>(?:saturated |dry )?(?:{'|'.join(sorted(map(re.escape, lab.FLUIDS), key=len, reverse=True))})\b.*\d.*)")
def fluid_state(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Properties of water, steam, air, gases and refrigerants.

    Say, for example: "enthalpy of steam at 200 C and 10 bar".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``what`` and ``f``.

    Returns:
        tuple[str, dict]: The values, from CoolProp's reference equations.
    """
    fluid, at = lab.state(m.get("f") or m.get("f2") or text)
    if m.get("all") or not m.get("what"):
        rows = []
        for w in ("density", "enthalpy", "entropy", "internal energy", "cp", "viscosity", "conductivity", "speed of sound"):
            try:
                v, u, ph = lab.fluid_property(w, fluid, at)
                rows.append((w, v, u, ph))
            except ValueError:
                continue
        if not rows:
            raise ValueError("Give two of temperature, pressure and quality")
        return f"{fluid}{f' ({rows[0][3]})' if rows[0][3] else ''}:\n" + "\n".join(f"- {w}: {v:.5g} {u}" for w, v, u, _ in rows), {w: v for w, v, _, _ in rows}
    v, u, ph = lab.fluid_property(m["what"].lower(), fluid, at)
    return f"The {m['what'].lower()} is {v:.5g} {u}{f' ({ph})' if ph else ''}." + (" I assumed 1.013 bar." if "P" not in at and "Q" not in at and len(at) == 1 and "saturation" not in m["what"] and "latent" not in m["what"] else ""), {"value": v, "unit": u, "phase": ph}


# -- optimisation ----------------------------------------------------------------------------------------------------------------
@SKILLS.add("hephaestus_optimise", rf"(?P<way>minimi[sz]e|maximi[sz]e) (?P<f>(?=.*[a-z])(?!the (?:mass|weight)){_X})(?: (?:subject to|such that|with|where|so that) (?P<c>(?=.*(?:<|>|=|≤|≥)).+?))?(?:,)? (?:for|over|with) (?P<b>[a-z]\w* .*\d.*)")
def optimise(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best values within limits.

    Say, for example: "minimise x^2+y^2 subject to x+y>=1 for x 0 to 5, y 0 to 5".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``f``, ``c`` and ``b``.

    Returns:
        tuple[str, dict]: The optimum and which limits hold it back.
    """
    b = lab.ranges(m["b"])
    if not b:
        raise ValueError("Give each variable a range, like \"for x 0 to 5, y 0 to 3\"")
    limits = [c.strip() for c in re.split(r",|\band\b", m.get("c") or "") if re.search(r"[<>=≤≥]", c)]
    r = lab.minimise(m["f"], limits, b, m["way"].lower().startswith("max"))
    return f"{', '.join(f'{k} = {v:.6g}' for k, v in r['x'].items())} gives {r['value']:.6g}." + (f" What holds it back: {listed(r['active'])}." if r["active"] else " No limit holds it back."), r


@SKILLS.add("hephaestus_pareto", r"(?:pareto(?: front)?|trade-?off|best compromises?) (?:of|between|for) (?P<goals>(?:minimi[sz]|maximi[sz])\w+ .+?) (?:for|over) (?P<b>[a-z]\w* .*\d.*?)(?: (?:subject to|such that) (?P<c>.+))?")
def pareto(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best compromises between goals that pull in different directions.

    Say, for example: "pareto of minimise x^2 and minimise (x-2)^2 for x 0 to 5".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``goals``, ``b`` and ``c``.

    Returns:
        tuple[str, dict]: The front, with a picture for two goals.
    """
    goals = [(g[1].strip(" ,"), g[0].lower().startswith("max")) for g in re.findall(r"(minimi[sz]\w+|maximi[sz]\w+)\s+(.+?)(?=\s*(?:,|\band\b)\s*(?:minimi|maximi)|$)", m["goals"], re.I)]
    b = lab.ranges(m["b"])
    if len(goals) < 2 or not b:
        raise ValueError("Give two goals and the ranges, like \"pareto of minimise a*b and minimise 1/(a*b^2) for a 1 to 5, b 1 to 5\"")
    rows = lab.pareto(goals, b, [c.strip() for c in re.split(r",|\band\b", m.get("c") or "") if re.search(r"[<>]", c)])
    if not rows:
        raise ValueError("No design within those ranges meets the limits")
    f = np.array([r["f"] for r in rows])
    s = (f - f.min(0)) / np.where(np.ptp(f, 0) > 0, np.ptp(f, 0), 1)
    s = np.where([up for _, up in goals], 1 - s, s)
    knee = int(np.argmin(np.linalg.norm(s, axis=1)))
    show = [("best for goal 1", int(np.argmin(s[:, 0]))), ("best for goal 2", int(np.argmin(s[:, 1]))), ("balanced", knee)]
    path = ""
    if len(goals) == 2:
        plt = _plt()
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        ax.plot(f[:, 0], f[:, 1], "o", ms=4, color="#2f5f66")
        ax.plot(*f[knee], "o", ms=9, mfc="none", mec="#a63f28", mew=1.8)
        ax.annotate("balanced", f[knee], xytext=(8, 8), textcoords="offset points", color="#a63f28")
        ax.set_xlabel(goals[0][0].replace("**", "^"))
        ax.set_ylabel(goals[1][0].replace("**", "^"))
        path = _save(fig, "pareto")
    return f"{len(rows)} designs that can't be improved in one goal without losing in the other.\n" + "\n".join(f"- {w}: {', '.join(f'{k} = {v:.4g}' for k, v in rows[i]['x'].items())} gives {' and '.join(f'{v:.4g}' for v in rows[i]['f'])}" for w, i in show) + (f"\nPicture: {path}" if path else ""), {"front": rows, "file": path}


@SKILLS.add("hephaestus_sensitivity", rf"(?:sensitivity|which (?:input|variable) matters most) (?:of|in|for) (?P<f>(?=.*[a-z]){_X}) (?:to|at|for|with|around) (?P<at>[A-Za-z]\w*\s*=.+)")
def sensitivity(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """How much each input changes a result: near the values given, and over ±20 % with their interplay (Sobol indices).

    Say, for example: "sensitivity of F*L^3/(3*E*I) at F=100, L=2, E=2e11, I=1e-6".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``f`` and ``at``, such as "a=2, b=3".

    Returns:
        tuple[str, dict]: The inputs, most important first.
    """
    at = {k: float(v) for k, v in re.findall(rf"\b([A-Za-z]\w*)\s*=\s*({_N})", m["at"])}
    f, over = lab.function(m["f"], sorted(at)), sorted(at)
    x0 = np.array([at[v] for v in over])
    y0 = float(f(*x0))
    if not math.isfinite(y0):
        raise ValueError("It has no value there")
    local = {}
    for i, v in enumerate(over):
        h = 1e-5 * (abs(x0[i]) or 1)
        up, dn = x0.copy(), x0.copy()
        up[i] += h
        dn[i] -= h
        local[v] = float((f(*up) - f(*dn)) / (2 * h)) * (x0[i] / y0 if y0 else 1)
    rng, n = np.random.default_rng(5), 4096
    lo, hi = x0 - 0.2 * np.abs(x0), x0 + 0.2 * np.abs(x0)
    a, b = rng.uniform(lo, hi, (n, len(over))), rng.uniform(lo, hi, (n, len(over)))
    ya, yb = np.asarray(f(*a.T)), np.asarray(f(*b.T))
    var, total = float(np.var(np.concatenate([ya, yb]))), {}
    for i, v in enumerate(over):
        ab = a.copy()
        ab[:, i] = b[:, i]
        total[v] = float(np.mean((ya - np.asarray(f(*ab.T))) ** 2) / (2 * var)) if var > 0 else 0.0
    rows = sorted(over, key=lambda v: -total[v])
    return f"At these values the result is {y0:.6g}.\n" + "\n".join(f"- {v}: 1% more changes it by {local[v]:+.2f}%; it accounts for {total[v]:.0%} of the spread when every input varies by ±20%" for v in rows), {"value": y0, "local": local, "total": total}


# -- simulations ---------------------------------------------------------------------------------------------------------------------
def gci(values: list[float], ratio: float = 2.0) -> dict:
    """Mesh convergence by Richardson extrapolation (Celik et al., J. Fluids Eng. 130, 2008).

    Args:
        values (list[float]): One result for each mesh, coarse to fine.
        ratio (float): How much finer each mesh is than the one before. Defaults to ``2.0``.

    Returns:
        dict: ``order``, ``exact``, ``gci`` in percent for the finest mesh, ``kind`` and ``ratio_check`` (near 1 when the meshes are fine enough).

    Raises:
        ValueError: With fewer than three meshes, or no change between them.
    """
    if len(values) < 3 or ratio <= 1:
        raise ValueError("I need the results of at least three meshes, coarse to fine, and a refinement ratio above 1")
    f3, f2, f1 = values[-3:]
    e32, e21 = f3 - f2, f2 - f1
    if e21 == 0:
        return {"order": None, "exact": f1, "gci": 0.0, "kind": "no change", "ratio_check": 1.0}
    if e32 / e21 <= 0:
        return {"order": None, "exact": None, "gci": 100 * 1.25 * max(abs(f1 - f2), abs(f2 - f3)) / abs(f1 or 1), "kind": "oscillating", "ratio_check": None}
    p = math.log(abs(e32 / e21)) / math.log(ratio)
    if p <= 0.05:
        return {"order": p, "exact": None, "gci": None, "kind": "diverging", "ratio_check": None}
    q = min(max(p, 0.5), 4.0)
    fine, coarse = 125 * abs(e21 / (f1 or 1)) / (ratio ** q - 1), 125 * abs(e32 / (f2 or 1)) / (ratio ** q - 1)
    return {"order": p, "exact": f1 + (f1 - f2) / (ratio ** p - 1), "gci": fine, "kind": "converging", "ratio_check": coarse / (ratio ** q * fine) if fine else 1.0}


@SKILLS.add("hephaestus_mesh_convergence", rf"(?:check |test )?(?:mesh|grid) (?:convergence|independence)(?: (?:of|for|with))?\s*:?\s*(?P<v>{_N}(?:[\s,;]+(?:and )?{_N}){{2,}})(?:.*?ratio (?:of )?(?P<r>\d+(?:\.\d+)?))?.*")
def mesh_convergence(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether a simulation is fine enough.

    Say, for example: "mesh convergence: 0.95, 0.971, 0.9765 ratio 2".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``v``: results from coarse to fine; ``r``: refinement ratio.

    Returns:
        tuple[str, dict]: The verdict.
    """
    vals, ratio = [float(x) for x in re.findall(_N, m["v"])], float(m.get("r") or 2)
    r = gci(vals, ratio)
    if r["kind"] == "converging":
        good = r["gci"] < 2 and 0.8 < (r["ratio_check"] or 0) < 1.25
        said = f"It converges with an observed order of {r['order']:.2f}. Without a mesh error the result would be about {r['exact']:.6g}. The finest mesh is uncertain by ±{r['gci']:.2g}% (GCI)." + (" That is fine enough for most uses." if good else " The meshes are not yet in the range where this estimate is reliable; refine once more." if r["gci"] < 2 else " Refine once more.")
    else:
        said = {"no change": "The last two meshes give the same result.", "oscillating": f"The results go up and down, so no order can be given; take ±{r['gci']:.2g}% as the uncertainty and refine further.", "diverging": "The steps get larger with a finer mesh, so it does not converge. Look for a singularity, such as a sharp inner corner or a point load, or a wrong boundary condition."}[r["kind"]]
    return said + ("" if m.get("r") else " I assumed that each mesh is twice as fine as the one before."), r


CASE = {
    "0/U": "FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}\ndimensions [0 1 -1 0 0 0 0];\ninternalField uniform ({U} 0 0);\nboundaryField {{ inlet {{ type fixedValue; value uniform ({U} 0 0); }} outlet {{ type zeroGradient; }} walls {{ type noSlip; }} frontAndBack {{ type empty; }} }}\n",
    "0/p": "FoamFile {{ version 2.0; format ascii; class volScalarField; object p; }}\ndimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField {{ inlet {{ type zeroGradient; }} outlet {{ type fixedValue; value uniform 0; }} walls {{ type zeroGradient; }} frontAndBack {{ type empty; }} }}\n",
    "0/k": "FoamFile {{ version 2.0; format ascii; class volScalarField; object k; }}\ndimensions [0 2 -2 0 0 0 0];\ninternalField uniform {k:.6g};\nboundaryField {{ inlet {{ type fixedValue; value uniform {k:.6g}; }} outlet {{ type zeroGradient; }} walls {{ type kqRWallFunction; value uniform {k:.6g}; }} frontAndBack {{ type empty; }} }}\n",
    "0/omega": "FoamFile {{ version 2.0; format ascii; class volScalarField; object omega; }}\ndimensions [0 0 -1 0 0 0 0];\ninternalField uniform {w:.6g};\nboundaryField {{ inlet {{ type fixedValue; value uniform {w:.6g}; }} outlet {{ type zeroGradient; }} walls {{ type omegaWallFunction; value uniform {w:.6g}; }} frontAndBack {{ type empty; }} }}\n",
    "0/nut": "FoamFile {{ version 2.0; format ascii; class volScalarField; object nut; }}\ndimensions [0 2 -1 0 0 0 0];\ninternalField uniform 0;\nboundaryField {{ inlet {{ type calculated; value uniform 0; }} outlet {{ type calculated; value uniform 0; }} walls {{ type nutkWallFunction; value uniform 0; }} frontAndBack {{ type empty; }} }}\n",
    "constant/transportProperties": "FoamFile {{ version 2.0; format ascii; class dictionary; object transportProperties; }}\ntransportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.6g};\n",
    "constant/turbulenceProperties": "FoamFile {{ version 2.0; format ascii; class dictionary; object turbulenceProperties; }}\nsimulationType {sim};\nRAS {{ RASModel kOmegaSST; turbulence on; printCoeffs on; }}\n",
    "system/blockMeshDict": "FoamFile {{ version 2.0; format ascii; class dictionary; object blockMeshDict; }}\nscale 1;\nvertices ((0 0 0) ({L} 0 0) ({L} {H} 0) (0 {H} 0) (0 0 {D}) ({L} 0 {D}) ({L} {H} {D}) (0 {H} {D}));\nblocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 ((0.5 0.5 {g}) (0.5 0.5 {gi:.6g})) 1));\nedges ();\nboundary ( inlet {{ type patch; faces ((0 4 7 3)); }} outlet {{ type patch; faces ((2 6 5 1)); }} walls {{ type wall; faces ((1 5 4 0) (3 7 6 2)); }} frontAndBack {{ type empty; faces ((0 3 2 1) (4 5 6 7)); }} );\n",
    "system/controlDict": "FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}\napplication simpleFoam;\nstartFrom latestTime;\nstartTime 0;\nstopAt endTime;\nendTime 2000;\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval 200;\npurgeWrite 2;\nrunTimeModifiable true;\nfunctions {{ inletP {{ type surfaceFieldValue; libs (fieldFunctionObjects); fields (p); operation areaAverage; regionType patch; name inlet; writeFields false; writeControl timeStep; writeInterval 10; log true; }} }}\n",
    "system/fvSchemes": "FoamFile {{ version 2.0; format ascii; class dictionary; object fvSchemes; }}\nddtSchemes {{ default steadyState; }}\ngradSchemes {{ default Gauss linear; }}\ndivSchemes {{ default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind; div((nuEff*dev2(T(grad(U))))) Gauss linear; }}\nlaplacianSchemes {{ default Gauss linear corrected; }}\ninterpolationSchemes {{ default linear; }}\nsnGradSchemes {{ default corrected; }}\nwallDist {{ method meshWave; }}\n",
    "system/fvSolution": "FoamFile {{ version 2.0; format ascii; class dictionary; object fvSolution; }}\nsolvers {{ p {{ solver GAMG; tolerance 1e-7; relTol 0.05; smoother GaussSeidel; }} \"(U|k|omega)\" {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }} }}\nSIMPLE {{ consistent yes; nNonOrthogonalCorrectors 0; residualControl {{ p 1e-5; U 1e-6; \"(k|omega)\" 1e-6; }} }}\nrelaxationFactors {{ equations {{ U 0.9; \"(k|omega)\" 0.8; }} }}\n",
}


@SKILLS.add("hephaestus_cfd_case", rf"(?:make|create|set up|prepare|write)(?: me)? an? (?:openfoam|cfd) case (?:for|of) (?:a |the )?(?:flow (?:in|through) (?:a )?)?(?:2d )?(?:channel|duct|gap|pipe) .*")
def cfd_case(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A complete OpenFOAM case for steady flow between two plates, with a mesh and turbulence model that fit.

    Say, for example: "make an openfoam case for a channel 1 m by 50 mm at 2 m/s with water".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with length, height, speed and fluid.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The folder and what to expect.

    Raises:
        ValueError: When a size is missing.
    """
    sizes = [float(v) * {"m": 1, "cm": 1e-2, "mm": 1e-3}[u] for v, u in re.findall(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)\b(?!\s*/\s*s)", text)]
    sp = re.search(r"(\d+(?:\.\d+)?)\s*m/s", text)
    if len(sizes) < 2 or not sp:
        raise ValueError("Give length, height and speed, like \"for a channel 1 m by 50 mm at 2 m/s with water\"")
    if re.search(r"\bpipe\b", text, re.I):
        raise ValueError("This makes a flat channel, which behaves differently from a round pipe. Ask \"pressure drop in a pipe\" for a pipe, or say channel")
    length, h, u = max(sizes), min(sizes), float(sp[1])
    nu, fluid = (1.5e-5, "air") if re.search(r"\bair\b", text, re.I) else (1.0e-6, "water")
    re_h = u * 2 * h / nu
    turbulent = re_h > 3000
    k, ny = 1.5 * (0.05 * u) ** 2, 60 if turbulent else 40
    g = 8.0
    nx = max(40, min(600, int(length / h * ny / 4)))
    vals = {"U": u, "L": length, "H": h, "D": h / 10, "nu": nu, "k": k, "w": math.sqrt(k) / (0.55 * 0.07 * 2 * h), "sim": "RAS" if turbulent else "laminar", "nx": nx, "ny": ny, "g": g, "gi": 1 / g}
    home = new("hephaestus", f"channel_{length:g}x{h:g}_{u:g}mps")
    for name, body in CASE.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(body.format(**vals), encoding="utf-8")
    (home / "Allrun").write_text("#!/bin/sh\ncd \"$(dirname \"$0\")\" || exit 1\nblockMesh > log.blockMesh && checkMesh > log.checkMesh && simpleFoam > log.simpleFoam 2>&1\n", encoding="utf-8")
    entry = (0.05 * re_h if not turbulent else 4.4 * re_h ** (1 / 6)) * 2 * h
    laminar = 12 * nu * u * length / h ** 2
    f = 0.316 / re_h ** 0.25 if re_h < 1e5 else 0.184 / re_h ** 0.2
    dp = f * length / (2 * h) * u * u / 2 if turbulent else laminar
    return (f"The case is in {home}: {nx} × {ny} cells, {'turbulent, k-omega SST' if turbulent else 'laminar'}, Reynolds number {re_h:,.0f} (on twice the height), {fluid}.\n"
            f"Run Allrun in an OpenFOAM terminal, or say \"run the simulation in\" and the folder's name. Expect a pressure difference p/ρ of roughly {dp:.3g} m²/s² for fully developed flow"
            + (f"; but the flow needs about {entry:.2g} m to develop, and the channel is {length:g} m long, so the real value will be higher." if entry > 0.3 * length else ".") + " Repeat it with 1.5 times the cells and ask me for the mesh convergence."), {"folder": str(home), "reynolds": re_h, "expected": dp}


@SKILLS.add("hephaestus_run_simulation", r"(?:run|start|launch) (?:the |my )?(?:simulation|solver|calculix|openfoam|case)(?: (?:in|on|with|for))? (?P<f>.+)", r"(?:how is|status of|stop) (?:the |my )?(?:running )?simulation(?P<s>)")
def run_simulation(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Start CalculiX or OpenFOAM on a case and watch it.

    Say, for example: "run the simulation in bracket.inp".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): ``f``: an .inp file or an OpenFOAM folder.

    Returns:
        tuple[str, dict]: How it goes.

    Raises:
        ValueError: When the solver or case is missing.
    """
    runs = engine.__dict__.setdefault("_simulations", {})
    if not m.get("f"):
        if not runs:
            return "No simulation was started since I did.", {}
        name, r = list(runs.items())[-1]
        code = r["p"].poll()
        if re.match(r"stop", text, re.I) and code is None:
            r["p"].terminate()
            return f"I stopped {name}.", {}
        tail = [ln for ln in Path(r["log"]).read_text(errors="replace", encoding="utf-8").splitlines() if ln.strip()][-1:] if Path(r["log"]).exists() else []
        mins = (time.time() - r["at"]) / 60
        return f"{name}: " + (f"running for {mins:.0f} minutes" if code is None else "finished" if code == 0 else f"stopped with error {code}") + (f". Last line: {tail[0][:160]}" if tail else "."), {"running": code is None, "log": r["log"]}
    f = pick(m["f"], (".inp",))
    if f is not None:
        exe = next((e for e in ("ccx", "ccx_static", "ccx_dynamic", "ccx_2.21", "ccx_2.22") if shutil.which(e)), None)
        if exe is None:
            raise ValueError("CalculiX (ccx) isn't installed or not on the PATH. It is free: calculix.de, or part of FreeCAD")
        cmd, cwd, log = [exe, "-i", f.stem], f.parent, f.with_suffix(".run.log")
    else:
        d = Path(m["f"].strip(" \"'")).expanduser()
        d = d if d.is_dir() else next((p for p in sorted((Path("data/hephaestus/made")).glob("*"), key=lambda p: -p.stat().st_mtime) if p.is_dir() and m["f"].strip().lower() in p.name.lower()), d) if Path("data/hephaestus/made").is_dir() else d
        if not (d / "system/controlDict").exists():
            raise ValueError("Give a CalculiX .inp file or the folder of an OpenFOAM case")
        if not shutil.which("simpleFoam"):
            raise ValueError("OpenFOAM isn't available here. On Windows run Hestia's case inside WSL or the OpenFOAM terminal: sh Allrun")
        app = (re.search(r"application\s+(\w+);", (d / "system/controlDict").read_text(errors="replace", encoding="utf-8")) or [None, "simpleFoam"])[1]
        cmd, cwd, log = (["sh", "Allrun"] if (d / "Allrun").exists() else [app]), d, d / "run.log"
    out = open(log, "w", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    runs[Path(cwd if f is None else f).name] = {"p": p, "log": str(log), "at": time.time()}

    def watch() -> None:
        """Say when it is done."""
        code = p.wait()
        out.close()
        engine.events.publish("alert.raised", {"text": f"The simulation {Path(cwd if f is None else f).name} {'has finished' if code == 0 else f'stopped with error {code}'}.", "urgency": "normal", "kind": "simulation_finished"})
    threading.Thread(target=watch, name="hestia-simulation", daemon=True).start()
    return f"Started {' '.join(cmd)}. I'll tell you when it's done; its output goes to {log}.", {"log": str(log)}


# -- data and plots --------------------------------------------------------------------------------------------------------------------
def _plt() -> Any:
    """Matplotlib without a window, in a plain style.

    Returns:
        Any: ``pyplot``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 11, "savefig.dpi": 300, "figure.constrained_layout.use": True, "axes.prop_cycle": plt.cycler(color=["#2f5f66", "#a63f28", "#c79a3a", "#6b5b95", "#4f7f4a", "#8a5a44"])})
    return plt


def _save(fig: Any, name: str) -> str:
    """Save a figure as a picture and as a vector file.

    Args:
        fig (Any): The figure.
        name (str): Its name.

    Returns:
        str: The picture's path.
    """
    p = new("hephaestus", f"{name}.png")
    fig.savefig(p)
    fig.savefig(p.with_suffix(".svg"))
    _plt().close(fig)
    return str(p)


def table(path: Path) -> Any:
    """Read a table of measurements.

    Args:
        path (Path): A text or Excel file.

    Returns:
        Any: A pandas DataFrame with clean names and numbers where possible.

    Raises:
        ValueError: When there are no numbers in it.
    """
    import pandas as pd
    if path.stat().st_size > 300_000_000:
        raise ValueError("That file is larger than 300 MB")
    df = pd.read_excel(path) if path.suffix.lower().startswith(".xls") else pd.read_csv(path, sep=None, engine="python", comment="#", encoding_errors="replace")
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            v = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
            if v.notna().mean() > 0.8:
                df[c] = v
    if not len(df.select_dtypes("number").columns):
        raise ValueError("I found no columns of numbers in that file")
    return df


def column(df: Any, name: str) -> str:
    """The column that is meant.

    Args:
        df (Any): The table.
        name (str): What you called it.

    Returns:
        str: Its real name.

    Raises:
        ValueError: When there is none.
    """
    w = re.sub(r"[^a-z0-9]", "", name.lower())
    names = {c: re.sub(r"[^a-z0-9]", "", c.lower()) for c in df.columns}
    hit = [c for c, n in names.items() if n == w] or [c for c, n in names.items() if w and n.startswith(w)] or [c for c, n in names.items() if w and w in n]
    if not hit:
        raise ValueError(f"There is no column {name}. I see {listed(list(df.columns)[:15])}")
    return hit[0]


@SKILLS.add("hephaestus_plot", rf"(?:plot|graph|draw) (?P<f>(?!.*\.(?:csv|xlsx|txt|dat|tsv)\b)(?=.*[a-z]){_X}(?: and {_X})*?) (?:from|for|between) (?P<r>.*\d.*)", rf"(?P<c>contour(?: plot)?|surface(?: plot)?|3d plot|parameter sweep)(?: of)? (?P<f2>(?=.*[a-z]){_X}) (?:for|from|over|with) (?P<r2>.*\d.*)", r"(?:plot|graph|draw) (?P<data>.*\.(?:csv|xlsx|xls|txt|dat|tsv)\b.*)")
def plot(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Curves, contours, surfaces, parameter sweeps, or columns of a file.

    Say, for example: "plot sin(x) from 0 to 10".

    Args:
        engine (Any): Hephaestus.
        text (str): The request.
        m (dict): The parts of it.

    Returns:
        tuple[str, dict]: The picture, as PNG at 300 dpi and SVG.
    """
    plt = _plt()
    if m.get("data"):
        f = need(text, _TABLE, "table")
        df = table(f)
        num = list(df.select_dtypes("number").columns)
        rest = text.replace(f.name, " ")
        vs = re.search(r"(?:plot|graph|draw)\s+(.+?)\s+(?:vs|versus|against|over)\s+(.+?)(?:\s+(?:from|in|of)\b|$)", rest, re.I)
        x = column(df, vs[2]) if vs else num[0]
        ys = [column(df, y) for y in re.split(r",|\band\b", vs[1])] if vs else [c for c in num if c != x][:5] or [x]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for y in ys:
            ax.plot(df[x] if y != x else df.index, df[y], ".-" if len(df) < 200 else "-", lw=1.3, ms=4, label=y)
        ax.set_xlabel(x)
        ax.set_ylabel(ys[0] if len(ys) == 1 else "")
        if len(ys) > 1:
            ax.legend(frameon=False)
        p = _save(fig, f.stem)
        return f"{listed(ys)} over {x}: {p}", {"file": p}
    body, rng = m.get("f") or m.get("f2") or "", m.get("r") or m.get("r2") or ""
    kind = (m.get("c") or "").lower()
    fs = [s.strip() for s in re.split(r"\band\b|,", body)] if m.get("f") else [body.strip()]
    fs = [re.sub(r"^\s*[a-z]\s*(?:\([a-z]\))?\s*=\s*", "", s) for s in fs]
    free = sorted({v for s in fs for v in lab.names(lab.tidy(s))})
    b = lab.ranges(rng)
    if len(free) == 1 and free[0] not in b:
        lim = re.findall(_N, rng)
        b = {free[0]: (float(lim[0]), float(lim[1]))} if len(lim) >= 2 else b
    missing = [v for v in free if v not in b]
    fixed = {k: float(v) for k, v in re.findall(rf"\b([A-Za-z]\w*)\s*=\s*({_N})(?!\s*(?:to|\.\.))", rng)}
    lists = {k: [float(x) for x in re.findall(_N, v)] for k, v in re.findall(rf"\b([A-Za-z]\w*)\s*(?:=|in)\s*({_N}(?:\s*,\s*{_N}){{1,8}})(?!\s*(?:to|\.\.))", rng)}
    missing = [v for v in missing if v not in fixed and v not in lists]
    if missing:
        raise ValueError(f"Give a range or a value for {listed(missing)}, like \"for x 0 to 10, a = 1, 2, 3\"")
    axes = [v for v in free if v in b and v not in lists]
    if len(axes) == 2 and len(fs) == 1:
        xs, ys = (np.linspace(*b[v], 200) for v in axes)
        gx, gy = np.meshgrid(xs, ys)
        z = lab.function(fs[0], [*axes, *fixed])(gx, gy, *(np.full_like(gx, v) for v in fixed.values()))
        if kind.startswith(("surface", "3d")):
            fig = plt.figure(figsize=(6.6, 5))
            ax = fig.add_subplot(projection="3d")
            s = ax.plot_surface(gx, gy, z, cmap="viridis", lw=0, rcount=80, ccount=80)
        else:
            fig, ax = plt.subplots(figsize=(6.2, 4.8))
            s = ax.contourf(gx, gy, z, 24, cmap="viridis")
            ax.contour(gx, gy, z, 12, colors="white", linewidths=0.4)
        fig.colorbar(s, ax=ax, label=fs[0], shrink=0.8)
        ax.set_xlabel(axes[0])
        ax.set_ylabel(axes[1])
        p = _save(fig, "surface" if kind.startswith(("surface", "3d")) else "contour")
        return f"Here is {fs[0]}: {p}. It lies between {np.nanmin(z):.4g} and {np.nanmax(z):.4g}.", {"file": p}
    if len(axes) != 1:
        raise ValueError("I can draw curves of one variable and maps of two")
    x, sweep = axes[0], next(iter(lists.items()), None)
    t = np.linspace(*b[x], 800)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for s in fs:
        for v in sweep[1] if sweep else [None]:
            more = {**fixed, **({sweep[0]: v} if sweep else {})}
            y = np.array(lab.function(s, [x, *more])(t, *(np.full_like(t, q) for q in more.values())), dtype=float)
            jump = np.abs(np.diff(y, prepend=y[0])) > 50 * (np.nanpercentile(np.abs(y[np.isfinite(y)]), 90) + 1e-12) if np.isfinite(y).any() else np.zeros_like(y, bool)
            y[jump] = np.nan
            ax.plot(t, y, label=f"{sweep[0]} = {v:g}" if sweep and len(fs) == 1 else f"{s}, {sweep[0]} = {v:g}" if sweep else s)
    ax.set_xlabel(x)
    if len(fs) > 1 or sweep:
        ax.legend(frameon=False)
    else:
        ax.set_ylabel(fs[0])
    p = _save(fig, "plot")
    return f"Here is {listed(fs)} for {x} from {b[x][0]:g} to {b[x][1]:g}: {p}", {"file": p}


@SKILLS.add("hephaestus_analyse_data", r"(?!.*\b(?:vibrations?|customers?|feedback|reviews|complaints|tickets)\b)(?:analy[sz]e|describe|summari[sz]e|look at) (?:the )?(?:data|measurements|experiment(?:al data)?|results|columns?)? ?(?:in |from |of )?.*\.(?:csv|xlsx|xls|dat|tsv)\b.*", r"(?:fit|regress|correlate) .*\.(?:csv|xlsx|xls|dat|tsv|txt)\b.*", r"(?:are|is) .+ (?:significantly )?different (?:from|between) .*\.(?:csv|xlsx|xls|dat|tsv)\b.*", r"(?:find )?outliers in .*\.(?:csv|xlsx|xls|dat|tsv|txt)\b.*")
def analyse_data(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Describe measurements, find outliers, fit a line or curve, or compare two columns.

    Say, for example: "analyse the data in run3.csv".

    Args:
        engine (Any): Hephaestus.
        text (str): The request with the file's name.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The findings with their uncertainty.
    """
    from scipy import stats
    f = need(text, _TABLE, "table")
    df, rest = table(f), text.replace(f.name, " ")
    num = list(df.select_dtypes("number").columns)
    pair = re.search(r"(?:fit|regress|correlate)\s+(?:a (?:line|parabola|power law|exponential)[^,]*?(?:to|through)\s+)?(.+?)\s+(?:vs|versus|against|on|over|with|and|to)\s+(.+?)(?:\s+(?:in|from|of)\b|\s*$)", rest, re.I)
    if re.match(r"\s*(?:fit|regress|correlate)", rest, re.I):
        y, x = (column(df, pair[1]), column(df, pair[2])) if pair else (num[1], num[0])
        d = df[[x, y]].dropna()
        return fit(d[x].to_numpy(float), d[y].to_numpy(float), x, y, "exp" if "exponential" in rest else "pow" if "power law" in rest else "quad" if re.search("parabola|quadratic", rest) else "")
    if "different" in rest:
        w = re.search(r"(?:are|is)\s+(.+?)\s+and\s+(.+?)\s+(?:significantly )?different|(?:are|is)\s+(.+?)\s+(?:significantly )?different from\s+(.+?)(?:\s+in\b|\s*$)", rest, re.I)
        a, b = ((column(df, w[1] or w[3]), column(df, w[2] or w[4])) if w else tuple(num[:2]))
        p, q = df[a].dropna().to_numpy(float), df[b].dropna().to_numpy(float)
        if min(len(p), len(q)) < 3:
            raise ValueError("Each column needs at least three values")
        normal = all(stats.shapiro(v[:4000]).pvalue > 0.05 for v in (p, q)) if min(len(p), len(q)) < 5000 and np.ptp(p) > 0 and np.ptp(q) > 0 else True
        r = stats.ttest_ind(p, q, equal_var=False) if normal else stats.mannwhitneyu(p, q)
        diff = p.mean() - q.mean()
        se = math.sqrt(p.var(ddof=1) / len(p) + q.var(ddof=1) / len(q))
        eff = diff / math.sqrt((p.var(ddof=1) + q.var(ddof=1)) / 2) if p.var() + q.var() else 0
        return (f"{a} is on average {abs(diff):.4g} {'higher' if diff > 0 else 'lower'} than {b} (95% range {diff - 1.96 * se:.4g} to {diff + 1.96 * se:.4g}). "
                f"{'That is unlikely to be chance' if r.pvalue < 0.05 else 'That can well be chance'} (p = {r.pvalue:.2g}, {'Welch t-test' if normal else 'Mann-Whitney test, because the values are not normally distributed'}; effect size {eff:.2f}). It assumes that the measurements are independent."), {"p": float(r.pvalue), "difference": float(diff)}
    lines, marks = [], {}
    for c in num[:12]:
        v = df[c].dropna().to_numpy(float)
        if not len(v):
            continue
        med = np.median(v)
        mad = np.median(np.abs(v - med)) * 1.4826
        z = np.abs(v - med) / mad if mad > 0 else np.zeros(len(v))
        odd = df[c].dropna().index[z > 3.5]
        if len(odd):
            marks[c] = [int(i) + 2 for i in odd[:10]]
        half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else math.nan
        lines.append(f"- {c}: {v.mean():.5g} ± {half:.2g} (mean, 95%), spread {v.std(ddof=1) if len(v) > 1 else 0:.3g}, {v.min():.5g} to {v.max():.5g}" + (f", {int(df[c].isna().sum())} missing" if df[c].isna().any() else ""))
    corr = df[num[:12]].corr(method="spearman").abs()
    strong = [(a, b, df[a].corr(df[b], method="spearman")) for i, a in enumerate(corr) for b in list(corr)[i + 1:] if corr.loc[a, b] > 0.7]
    return f"{f.name}: {plural(len(df), 'row')}, {plural(len(df.columns), 'column')}.\n" + "\n".join(lines) + ("\nPossible outliers (rows in the file): " + "; ".join(f"{c} {listed(r)}" for c, r in marks.items()) + ". Look at how they were measured before you leave any out." if marks else "\nNo outliers.") + ("\nStrong links: " + "; ".join(f"{a} and {b} ({r:+.2f})" for a, b, r in strong[:5]) if strong else ""), {"outliers": marks, "rows": len(df)}


def fit(x: np.ndarray, y: np.ndarray, xn: str, yn: str, want: str = "") -> tuple[str, dict]:
    """Fit a line, parabola, power law or exponential and say how good it is.

    Args:
        x (np.ndarray): The input.
        y (np.ndarray): The output.
        xn (str): The input's name.
        yn (str): The output's name.
        want (str): ``quad``, ``pow`` or ``exp``; the simplest that explains the data when empty. Defaults to ``''``.

    Returns:
        tuple[str, dict]: The equation with 95 % ranges and a picture.

    Raises:
        ValueError: With too few points.
    """
    from scipy import stats
    from scipy.optimize import curve_fit
    if len(x) < 4 or np.ptp(x) == 0:
        raise ValueError("I need at least four points with different inputs")
    forms = {"line": (lambda t, a, b: a * t + b, lambda p: f"{p[0]:.5g}·{xn} {p[1]:+.5g}", np.polyfit(x, y, 1)), "quad": (lambda t, a, b, c: a * t * t + b * t + c, lambda p: f"{p[0]:.5g}·{xn}² {p[1]:+.5g}·{xn} {p[2]:+.5g}", np.polyfit(x, y, 2))}
    if (x > 0).all() and (y > 0).all():
        b, a = np.polyfit(np.log(x), np.log(y), 1)
        forms["pow"] = (lambda t, a, b: a * t ** b, lambda p: f"{p[0]:.5g}·{xn}^{p[1]:.4g}", [math.exp(a), b])
        b, a = np.polyfit(x, np.log(y), 1)
        forms["exp"] = (lambda t, a, b: a * np.exp(b * t), lambda p: f"{p[0]:.5g}·e^({p[1]:.4g}·{xn})", [math.exp(a), b])
    got = {}
    for k, (fn, say, p0) in forms.items():
        try:
            p, cov = curve_fit(fn, x, y, p0=p0, maxfev=20000)
        except (RuntimeError, TypeError):
            continue
        res = y - fn(x, *p)
        n, q = len(x), len(p)
        got[k] = {"p": p, "se": np.sqrt(np.diag(cov)), "say": say(p), "fn": fn, "res": res, "r2": 1 - res.var() / y.var() if y.var() else 1.0, "aic": n * math.log(max(1e-300, float((res ** 2).mean()))) + 2 * q + 2 * q * (q + 1) / max(1, n - q - 1)}
    if want and want not in got:
        raise ValueError("That form doesn't suit these numbers; a power law and an exponential need values above zero")
    low = min(g["aic"] for g in got.values())
    k = want or ("line" if got["line"]["aic"] < low + 4 else min(got, key=lambda q: got[q]["aic"]))
    g, t = got[k], stats.t.ppf(0.975, max(1, len(x) - len(got[k]["p"])))
    slope = stats.theilslopes(y, x)
    off = np.abs(y - (slope[0] * x + slope[1]))
    far = np.where(off > 10 * (np.median(off) * 1.4826 + 1e-12 * np.ptp(y)))[0] if k == "line" or g["r2"] < 0.5 else np.array([], int)
    if 0 < len(far) <= max(1, len(x) // 10) and len(x) - len(far) >= 4:
        said, data = fit(np.delete(x, far), np.delete(y, far), xn, yn, want)
        return f"{plural(len(far), 'point')} {'lies' if len(far) == 1 else 'lie'} far from the rest ({xn} = {listed([f'{v:g}' for v in x[far]])}). Without {'it' if len(far) == 1 else 'them'}: {said} With {'it' if len(far) == 1 else 'them'} R² is only {g['r2']:.3f}. Leave a point out only if you know what went wrong with it.", {**data, "left_out": [int(i) for i in far]}
    o = np.argsort(x)
    signs = np.sign(g["res"][o])
    runs = 1 + int((np.diff(signs) != 0).sum())
    wavy = len(x) >= 10 and runs < 0.5 * len(x) - 1.65 * math.sqrt(len(x) / 4)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ts = np.linspace(x.min(), x.max(), 300)
    ax.plot(x, y, "o", ms=4)
    ax.plot(ts, g["fn"](ts, *g["p"]), "-")
    ax.set_xlabel(xn)
    ax.set_ylabel(yn)
    p = _save(fig, "fit")
    ranges = ", ".join(f"{v:.4g} ± {t * s:.2g}" for v, s in zip(g["p"], g["se"]))
    return f"{yn} = {g['say']} (R² = {g['r2']:.4f}, {len(x)} points; parameters with 95% ranges: {ranges})." + (" The errors form a pattern, so this form misses something." if wavy else "") + f" Valid from {x.min():.4g} to {x.max():.4g}. Picture: {p}", {"form": k, "parameters": [float(v) for v in g["p"]], "r2": float(g["r2"]), "file": p}
