"""
modules/hephaestus/plant_skills.py

Advanced power cycles with real fluids: organic Rankine cycles on a stream of waste heat, supercritical CO2 cycles (recuperated and with
recompression), and a gas turbine whose exhaust drives both. The free pressures, splits and temperatures are chosen for the most work,
and no heat exchanger is allowed to bring its streams closer than the pinch, also not in the middle.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

import numpy as np

from core.skills import Skills, listed
from modules.hephaestus.dynamics_skills import _NUM, named
from modules.hephaestus.power_skills import _bar, _deg, _props, efficiency

SKILLS = Skills("hephaestus")
_FLUIDS = {"R245fa": "R245fa", "R1233zd(E)": "R1233zd(E)", "R1234ze(E)": "R1234ze(E)", "R134a": "R134a", "n-pentane": "n-Pentane", "isopentane": "Isopentane", "isobutane": "IsoButane", "n-butane": "n-Butane", "cyclopentane": "CycloPentane", "toluene": "Toluene"}
_FLAMMABLE = {"n-pentane", "isopentane", "isobutane", "n-butane", "cyclopentane", "toluene"}
_KEEP_WARM = 353.15                                                # exhaust gas isn't cooled below 80 °C: water would condense out of it


def closest(hot: Callable[[float], float], cold: Callable[[float], float], points: int = 15) -> float:
    """The smallest temperature difference along a counter-flow heat exchanger.

    Args:
        hot (Callable[[float], float]): Temperature of the hot stream at a share of the heat, from its cold end (0) to its hot end (1).
        cold (Callable[[float], float]): The same for the cold stream.
        points (int): How many places to look at. Defaults to ``15``.

    Returns:
        float: Kelvin.
    """
    return min(hot(x) - cold(x) for x in np.linspace(0, 1, points))


def _find(f: Callable[[float], float], lo: float, hi: float, n: int = 13, rounds: int = 3) -> tuple[float, float]:
    """The place of a function's highest value, by looking at a row of points and then closer around the best.

    Args:
        f (Callable[[float], float]): The function; it may jump and may be minus infinity.
        lo (float): From here.
        hi (float): To here.
        n (int): Points in a row. Defaults to ``13``.
        rounds (int): How often to look closer. Defaults to ``3``.

    Returns:
        tuple[float, float]: The place and the value.
    """
    best, value = lo, -np.inf
    for _ in range(rounds):
        row = np.linspace(lo, hi, n)
        got = [f(float(x)) for x in row]
        i = int(np.argmax(got))
        if got[i] > value:
            best, value = float(row[i]), got[i]
        gap = (hi - lo) / (n - 1)
        lo, hi = max(lo, best - gap), min(hi, best + gap)
        if gap <= 0:
            break
    return best, value


# -- organic Rankine cycle ---------------------------------------------------------------------------------------------------------------
def orc_at(fluid: str, t_evap: float, t_cond: float, et: float = 0.8, ep: float = 0.7, t_in: Optional[float] = None) -> dict:
    """One organic Rankine cycle, per kilogram of its fluid.

    Args:
        fluid (str): CoolProp's name.
        t_evap (float): Boiling temperature in kelvin.
        t_cond (float): Condensing temperature in kelvin.
        et (float): Efficiency of the turbine. Defaults to ``0.8``.
        ep (float): Efficiency of the pump. Defaults to ``0.7``.
        t_in (Optional[float]): Temperature before the turbine; as little above boiling as keeps the turbine dry when left out. Optional.

    Returns:
        dict: ``efficiency``, ``net``, ``h2`` to ``h4`` (J/kg), ``hf`` (boiling liquid), ``t2``, ``t3``, ``t4``, ``p_hi``, ``p_lo``, ``quality``.

    Raises:
        ValueError: When the fluid can't do that.
    """
    P = _props()
    if not P("Tmin", fluid) < t_cond < t_evap < P("Tcrit", fluid) - 2:
        raise ValueError(f"{fluid} can't boil at {t_evap - 273.15:.0f} °C and condense at {t_cond - 273.15:.0f} °C; its critical point is {P('Tcrit', fluid) - 273.15:.0f} °C")
    hi, lo = P("P", "T", t_evap, "Q", 1, fluid), P("P", "T", t_cond, "Q", 0, fluid)
    h1, s1 = P("H", "T", t_cond, "Q", 0, fluid), P("S", "T", t_cond, "Q", 0, fluid)
    h2 = h1 + (P("H", "P", hi, "S", s1, fluid) - h1) / ep

    def after(t3: float) -> tuple[float, float, float]:
        """The turbine from a temperature.

        Args:
            t3 (float): Kelvin at its inlet.

        Returns:
            tuple[float, float, float]: Enthalpy before, after, and the quality after (1 when dry).
        """
        h3, s3 = (P(k, "T", t_evap, "Q", 1, fluid) if t3 <= t_evap + 0.05 else P(k, "P", hi, "T", t3, fluid) for k in "HS")
        h4 = h3 - et * (h3 - P("H", "P", lo, "S", s3, fluid))
        q = P("Q", "P", lo, "H", h4, fluid)
        return h3, h4, q if 0 <= q <= 1 else 1.0
    t3 = max(t_in or t_evap, t_evap)
    h3, h4, q = after(t3)
    while not t_in and q < 0.999 and t3 < t_evap + 60:             # a wet fluid: heat the vapour a little further
        t3 += 2
        h3, h4, q = after(t3)
    net = h3 - h4 - (h2 - h1)
    return {"efficiency": net / (h3 - h2), "net": net, "h2": h2, "h3": h3, "h4": h4, "hf": P("H", "T", t_evap, "Q", 0, fluid), "t2": P("T", "P", hi, "H", h2, fluid), "t3": t3, "t4": P("T", "P", lo, "H", h4, fluid), "p_hi": hi, "p_lo": lo, "quality": q, "pump": h2 - h1}


def orc_on(fluid: str, source: str, t_hot: float, t_cond: float, pinch: float = 8.0, et: float = 0.8, ep: float = 0.7, coldest: float = 0.0) -> Optional[dict]:
    """The boiling temperature that gets the most work out of one kilogram a second of a hot stream.

    Args:
        fluid (str): CoolProp's name of the cycle's fluid.
        source (str): ``Water`` (kept under pressure) or ``Air``.
        t_hot (float): Its temperature in kelvin.
        t_cond (float): Condensing temperature in kelvin.
        pinch (float): The closest the streams may come, in kelvin. Defaults to ``8.0``.
        et (float): Efficiency of the turbine. Defaults to ``0.8``.
        ep (float): Efficiency of the pump. Defaults to ``0.7``.
        coldest (float): The stream may not leave colder than this, in kelvin. Defaults to ``0.0``.

    Returns:
        Optional[dict]: As ``orc_at``, with ``t_evap``, ``flow`` (kg of fluid per kg of the stream), ``work`` and ``heat`` (J per kg of the stream), ``t_out`` and ``use`` (share of the exergy that became work); None when nothing works.
    """
    P = _props()
    p = max(3e5, 1.5 * P("P", "T", t_hot, "Q", 0, "Water")) if source == "Water" and t_hot < 640 else 101325.0
    h = lambda t: P("H", "P", p, "T", t, source)
    s = lambda t: P("S", "P", p, "T", t, source)

    def run(t: float) -> Optional[dict]:
        """The cycle that boils at one temperature, with as much fluid as the stream can heat.

        Args:
            t (float): Kelvin.

        Returns:
            Optional[dict]: The cycle, or None.
        """
        try:
            c = orc_at(fluid, t, t_cond, et, ep)
        except ValueError:
            return None
        if c["t3"] > t_hot - pinch or t + pinch >= t_hot:
            return None
        flow = (h(t_hot) - h(t + pinch)) / (c["h3"] - c["hf"])
        low = max(c["t2"] + pinch, coldest)
        flow = min(flow, (h(t_hot) - h(low)) / (c["h3"] - c["h2"]))
        if flow <= 0:
            return None
        heat = flow * (c["h3"] - c["h2"])
        t_out = P("T", "P", p, "H", h(t_hot) - heat, source)
        most = h(t_hot) - h(t_cond) - t_cond * (s(t_hot) - s(t_cond))
        return {**c, "t_evap": t, "flow": flow, "work": flow * c["net"], "heat": heat, "t_out": t_out, "use": flow * c["net"] / most}
    top = min(P("Tcrit", fluid) - 5, t_hot - pinch - 0.5)
    if top <= t_cond + 8:
        return None
    t, _ = _find(lambda x: (run(x) or {"work": -np.inf})["work"], t_cond + 6, top)
    return run(t)


@SKILLS.add("hephaestus_orc", r"(?:analy[sz]e |calculate |optimi[sz]e |design )?(?:an? |the )?(?:orc|organic rankine)(?: power)?(?: cycle| plant)?\b(?P<w>.*\d.*)",
            r"(?:what(?:'s| is) the |which is the |find the )?best (?:working )?fluid for (?:an? )?(?:orc|organic rankine(?: cycle)?|waste heat)(?P<w2>.*\d.*)")
def orc(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best organic Rankine cycle for a stream of waste heat, with ten fluids compared or one that you name.

    Say, for example: "orc for a 120 C heat source condensing at 35 C".

    Args:
        engine (Any): Hephaestus.
        text (str): "orc for a 120 C heat source condensing at 35 C".
        m (dict): ``w`` holds the numbers.

    Returns:
        tuple[str, dict]: The cycle.

    Raises:
        ValueError: When a value is missing or no fluid fits.
    """
    ts = _deg(text)
    if not ts:
        raise ValueError("Give the temperature of the heat: \"orc for a 120 C heat source condensing at 35 C\"")
    hot, cold = max(ts), min(ts) if len(ts) > 1 else 308.15
    source = "Air" if re.search(r"\b(?:exhaust|flue|gas|air)\b", text, re.I) else "Water"
    if source == "Water" and hot > 600:
        source = "Air"
    pinch = named(text, "pinch", default=8.0) or 8.0
    et, ep = efficiency(text, "turbine|expander", 0.8), efficiency(text, "pump", 0.7)
    low = text.lower().replace(" ", "")
    one = next((k for k in sorted(_FLUIDS, key=len, reverse=True) if k.lower() in low or k.lower().split("(")[0] in low), None)
    if re.search(r"\bpentane\b", text, re.I) and not one:
        one = "n-pentane"
    rows = [(k, r) for k, f in _FLUIDS.items() if (not one or k == one) and (r := orc_on(f, source, hot, cold, pinch, et, ep, _KEEP_WARM if source == "Air" else 0))]
    if not rows:
        raise ValueError(f"Between {hot - 273.15:.0f} and {cold - 273.15:.0f} °C {one or 'none of my fluids'} gives no useful work")
    rows.sort(key=lambda r: -r[1]["work"])
    k, r = rows[0]
    flow = named(text, "kg/s", default=1.0, unit=True) or 1.0
    what = "gas" if source == "Air" else "water"
    c = lambda t: f"{t - 273.15:.0f} °C"
    lines = [f"{'With' if one else 'Best with'} {k}: {r['work'] * flow / 1000:.3g} kW from {flow:g} kg/s of {what} at {c(hot)}, {r['efficiency']:.1%} of the heat taken in.",
             f"It boils at {c(r['t_evap'])} ({r['p_hi'] / 1e5:.3g} bar) and condenses at {c(cold)} ({r['p_lo'] / 1e5:.3g} bar); turbine inlet {c(r['t3'])}. It needs {r['flow'] * flow:.3g} kg/s of {k}, and the {what} leaves at {c(r['t_out'])}.",
             f"{r['use']:.0%} of the work that is possible at all between the stream and the cold side is reached."]
    if r["p_lo"] < 1.01e5:
        lines.append("The condenser runs below air pressure, so air leaks in; it needs a purge.")
    if k in _FLAMMABLE:
        safe = next(((n, x) for n, x in rows if n not in _FLAMMABLE), None)
        lines.append(f"{k} burns." + (f" {safe[0]} doesn't burn easily and gives {safe[1]['work'] * flow / 1000:.3g} kW." if safe else ""))
    if len(rows) > 1:
        lines.append("Others: " + listed([f"{n} {x['work'] * flow / 1000:.3g} kW" for n, x in rows[1:5]]) + ".")
    lines.append(f"Taken as {et:.0%} for the turbine, {ep:.0%} for the pump and {pinch:g} K between the streams; fans, generator and pressure losses come off this.")
    return "\n".join(lines), {"fluid": k, "power_kw": r["work"] * flow / 1000, "efficiency": r["efficiency"], "boiling_c": r["t_evap"] - 273.15, "all": {n: round(x["work"] * flow / 1000, 3) for n, x in rows}}


# -- supercritical CO2 -------------------------------------------------------------------------------------------------------------------
def co2_cycle(t3: float, hi: float, lo: float, t1: float, split: float = 1.0, et: float = 0.9, ec: float = 0.89, pinch: float = 5.0) -> Optional[dict]:
    """A supercritical CO2 cycle, per kilogram through the turbine.

    Args:
        t3 (float): Turbine inlet in kelvin.
        hi (float): High pressure in pascal.
        lo (float): Low pressure in pascal.
        t1 (float): Compressor inlet in kelvin.
        split (float): Share that goes through the cooler; 1 is the plain recuperated cycle, less is recompression. Defaults to ``1.0``.
        et (float): Efficiency of the turbine. Defaults to ``0.9``.
        ec (float): Efficiency of the compressors. Defaults to ``0.89``.
        pinch (float): The closest the streams may come in a recuperator, in kelvin. Defaults to ``5.0``.

    Returns:
        Optional[dict]: ``efficiency``, ``net``, ``heat``, ``cooler`` (J/kg), ``t2``, ``t4`` (after the turbine), ``t5`` (into the heater), ``t8`` (into the cooler), ``back`` (share of the turbine's work that compresses), ``gap`` (smallest difference); None when it can't be built.
    """
    from scipy.optimize import brentq
    P, g = _props(), "CO2"
    T = lambda p, h: P("T", "P", p, "H", h, g)
    try:
        h1, s1 = P("H", "P", lo, "T", t1, g), P("S", "P", lo, "T", t1, g)
        h2 = h1 + (P("H", "P", hi, "S", s1, g) - h1) / ec
        h3, s3 = P("H", "P", hi, "T", t3, g), P("S", "P", hi, "T", t3, g)
        h4 = h3 - et * (h3 - P("H", "P", lo, "S", s3, g))
        t2, t4 = T(hi, h2), T(lo, h4)
        if t4 < t2 + pinch + 1:
            return None
        if split > 0.999:
            def gap(h8: float) -> float:
                """How much room the recuperator has left.

                Args:
                    h8 (float): Enthalpy of the gas that leaves it.

                Returns:
                    float: Kelvin above the pinch.
                """
                q = h4 - h8
                return closest(lambda x: T(lo, h8 + x * q), lambda x: T(hi, h2 + x * q)) - pinch
            first = P("H", "P", lo, "T", t2 + pinch, g)
            h8 = first if gap(first) >= -1e-6 else brentq(gap, first, h4 - 1.0, xtol=20.0)
            h5, work = h2 + h4 - h8, (h3 - h4) - (h2 - h1)
            heat, cooler, least = h3 - h5, h8 - h1, gap(h8) + pinch
            t8 = T(lo, h8)
        else:
            t8 = t2 + pinch
            h8, s8 = P("H", "P", lo, "T", t8, g), P("S", "P", lo, "T", t8, g)
            h9 = h8 + (P("H", "P", hi, "S", s8, g) - h8) / ec     # what the recompressor delivers

            def match(t7: float) -> float:
                """How far the hot recuperator's cold end is from the pinch.

                Args:
                    t7 (float): Gas temperature between the recuperators, in kelvin.

                Returns:
                    float: Kelvin.
                """
                hx = h2 + (P("H", "P", lo, "T", t7, g) - h8) / split
                return t7 - T(hi, split * hx + (1 - split) * h9) - pinch
            a, b = t8 + 0.5, t4 - 0.5
            if match(a) * match(b) > 0:
                return None
            t7 = brentq(match, a, b, xtol=0.05)
            h7 = P("H", "P", lo, "T", t7, g)
            hx = h2 + (h7 - h8) / split
            hm = split * hx + (1 - split) * h9
            h5 = hm + h4 - h7
            least = min(closest(lambda x: T(lo, h8 + x * (h7 - h8)), lambda x: T(hi, h2 + x * (hx - h2))), closest(lambda x: T(lo, h7 + x * (h4 - h7)), lambda x: T(hi, hm + x * (h5 - hm))))
            if least < pinch - 0.6:
                return None
            work = (h3 - h4) - split * (h2 - h1) - (1 - split) * (h9 - h8)
            heat, cooler = h3 - h5, split * (h8 - h1)
    except ValueError:
        return None
    if heat <= 0 or work <= 0:
        return None
    return {"efficiency": work / heat, "net": work, "heat": heat, "cooler": cooler, "t2": t2, "t4": t4, "t5": T(hi, h5), "h5": h5, "t8": t8, "back": 1 - work / (h3 - h4), "gap": least, "split": split, "lo": lo}


def best_co2(t3: float, hi: float, t1: float = 305.15, recompress: bool = True, **more: float) -> Optional[dict]:
    """The low pressure, and with recompression the split, that give the highest efficiency.

    Args:
        t3 (float): Turbine inlet in kelvin.
        hi (float): High pressure in pascal.
        t1 (float): Compressor inlet in kelvin. Defaults to ``305.15``.
        recompress (bool): Whether to split the flow. Defaults to ``True``.
        **more (float): ``et``, ``ec`` and ``pinch``. Optional.

    Returns:
        Optional[dict]: As ``co2_cycle``, or None.
    """
    top = min(hi / 1.5, 130e5)

    def eff(lo: float, x: float) -> float:
        """The efficiency with one choice.

        Args:
            lo (float): Low pressure.
            x (float): The split.

        Returns:
            float: Minus infinity when it can't be built.
        """
        return (co2_cycle(t3, hi, lo, t1, x, **more) or {"efficiency": -np.inf})["efficiency"]
    if top < 74.5e5:
        return None
    if not recompress:
        lo, _ = _find(lambda p: eff(p, 1.0), 74.5e5, top, 11)
        return co2_cycle(t3, hi, lo, t1, 1.0, **more)
    row = [(v, p, x) for p in np.linspace(74.5e5, top, 9) for x in np.linspace(0.55, 0.95, 9) if np.isfinite(v := eff(float(p), float(x)))]
    if not row:
        return None
    _, p, x = max(row)
    for step in (0.5, 0.2):
        dp, dx = (top - 74.5e5) / 8 * step, 0.05 * step
        row = [(v, a, b) for a in np.clip(p + dp * np.arange(-2, 3), 74.5e5, top) for b in np.clip(x + dx * np.arange(-2, 3), 0.5, 0.995) if np.isfinite(v := eff(float(a), float(b)))]
        _, p, x = max(row)
    return co2_cycle(t3, hi, float(p), t1, float(x), **more)


@SKILLS.add("hephaestus_sco2", r"(?:analy[sz]e |calculate |optimi[sz]e |design )?(?:an? |the )?(?!.*\borc\b)(?:simple |recuperated |recompression )?(?:s-?co2|super-?critical (?:co2|carbon dioxide))(?: brayton| recompression| power)*(?: cycle| plant)?\b(?P<w>.*\d.*)")
def sco2(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best supercritical CO2 cycle for a turbine inlet, plain and with recompression.

    Say, for example: "sco2 brayton cycle 200 bar 700 C".

    Args:
        engine (Any): Hephaestus.
        text (str): "sco2 brayton cycle 200 bar 700 C".
        m (dict): ``w`` holds the numbers.

    Returns:
        tuple[str, dict]: Both cycles.

    Raises:
        ValueError: When a value is missing or nothing works.
    """
    ts, ps = _deg(text), _bar(text)
    if not ts:
        raise ValueError("Give the turbine inlet temperature and the high pressure: \"sco2 brayton cycle 200 bar 700 C\"")
    t3, t1 = max(ts), min(ts) if len(ts) > 1 else 305.15
    hi = max(ps) if ps else 250e5
    if t1 < 304.3:
        raise ValueError("Below 31.1 °C CO2 condenses, which is another cycle; give a compressor inlet from 32 °C upwards")
    if t3 > 1273.15 or hi > 400e5:
        raise ValueError("Above 1000 °C or 400 bar no usual alloy lasts; give less")
    how = {"et": efficiency(text, "turbine", 0.9), "ec": efficiency(text, "compressor", 0.89), "pinch": named(text, "pinch", default=5.0) or 5.0}
    plain, more = best_co2(t3, hi, t1, False, **how), best_co2(t3, hi, t1, True, **how)
    if not plain and not more:
        raise ValueError(f"At {t3 - 273.15:.0f} °C and {hi / 1e5:g} bar I find no cycle that gives work")
    c = lambda t: f"{t - 273.15:.0f} °C"
    lines = []
    if more:
        lines.append(f"With recompression: {more['efficiency']:.1%}, {more['net'] / 1000:.4g} kJ per kg. Low pressure {more['lo'] / 1e5:.3g} bar, {more['split']:.0%} of the flow through the cooler and the rest straight to the second compressor. Into the heater at {c(more['t5'])}, out of the turbine at {c(more['t4'])}.")
    if plain:
        lines.append(f"Plain with one recuperator: {plain['efficiency']:.1%}, {plain['net'] / 1000:.4g} kJ per kg, low pressure {plain['lo'] / 1e5:.3g} bar. Into the heater at {c(plain['t5'])}.")
    best = max((x for x in (plain, more) if x), key=lambda x: x["efficiency"])
    lines.append(f"The limit between {c(t3)} and {c(t1)} is {1 - t1 / t3:.1%}; the compressors eat {best['back']:.0%} of the turbine's work.")
    if best["t5"] > 0.75 * t3:
        lines.append(f"The heater only works between {c(best['t5'])} and {c(t3)}, so this suits a nuclear or solar source, not hot exhaust gas.")
    lines.append(f"Taken as {how['et']:.0%} for the turbine, {how['ec']:.0%} for the compressors and {how['pinch']:g} K in the recuperators; pressure losses usually take another 1 to 2 points.")
    return "\n".join(lines), {"recompression": more and more["efficiency"], "recuperated": plain and plain["efficiency"], "low_bar": best["lo"] / 1e5, "split": best["split"]}


# -- one below the other -----------------------------------------------------------------------------------------------------------------
def below(t_gas: float, hi: float, t_cold: float, pinch: float = 15.0, fine: bool = True) -> Optional[dict]:
    """The CO2 cycle that gets the most work out of exhaust gas; what it leaves is for another.

    Args:
        t_gas (float): Kelvin.
        hi (float): High pressure in pascal.
        t_cold (float): Compressor inlet in kelvin.
        pinch (float): Kelvin between gas and CO2. Defaults to ``15.0``.
        fine (bool): Look at many choices, or quickly at a few. Defaults to ``True``.

    Returns:
        Optional[dict]: As ``co2_cycle``, with ``flow``, ``work`` (J per kg of gas), ``t3`` and ``t_out``; None when nothing works.
    """
    P = _props()
    h = lambda t: P("H", "P", 101325.0, "T", t, "Air")

    def run(t3: float, lo: float) -> Optional[dict]:
        """The cycle with one turbine inlet and low pressure.

        Args:
            t3 (float): Kelvin.
            lo (float): Pascal.

        Returns:
            Optional[dict]: The cycle, or None.
        """
        c = co2_cycle(t3, hi, lo, t_cold, 1.0, 0.88, 0.82, 10.0)
        if not c:
            return None
        out = max(c["t5"] + pinch, _KEEP_WARM)
        if out >= t_gas:
            return None
        got = h(t_gas) - h(out)
        flow = got / c["heat"]
        if closest(lambda x: P("T", "P", 101325.0, "H", h(out) + x * got, "Air"), lambda x: P("T", "P", hi, "H", c["h5"] + x * c["heat"], "CO2"), 8) < pinch - 1:
            return None
        return {**c, "flow": flow, "work": flow * c["net"], "t3": t3, "t_out": out}
    rows = [r for t3 in np.linspace(max(t_cold + 120, 0.6 * t_gas), t_gas - pinch, 9 if fine else 5) for lo in np.linspace(75e5, min(hi / 1.6, 120e5), 7 if fine else 3) if (r := run(float(t3), float(lo)))]
    return max(rows, key=lambda r: r["work"]) if rows else None


@SKILLS.add("hephaestus_combined_cycle", r"(?:analy[sz]e |calculate |optimi[sz]e |design )?(?:an? |the )?(?:combined|cascaded?|triple|bottoming) (?:(?:gas turbine|brayton|s-?co2|orc|organic rankine|power|and|with|\+|/|,|-)\s*)*(?:cycle|plant|system)\b(?P<w>.*)",
            r"(?:add |put )?(?:an? )?(?:orc|s-?co2)(?: and (?:an? )?(?:orc|s-?co2))?(?: cycle)? (?:behind|below|after|under) (?:a |the |my )?(?:gas turbine|brayton(?: cycle)?)(?P<w2>.*)")
def combined(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A gas turbine with a CO2 cycle on its exhaust and an organic Rankine cycle on what that leaves, tuned together.

    Say, for example: "optimise a combined brayton sco2 orc cycle at 1200 C".

    Args:
        engine (Any): Hephaestus.
        text (str): "optimise a combined brayton sco2 orc cycle at 1200 C pressure ratio 14".
        m (dict): Nothing more.

    Returns:
        tuple[str, dict]: The plant.

    Raises:
        ValueError: When it can't run.
    """
    P, ts = _props(), _deg(text)
    hot, t1 = max(ts) if ts else 1473.15, min(ts) if len(ts) > 1 else 288.15
    if hot < 900:
        raise ValueError("A gas turbine needs a turbine inlet of 630 °C or more; for less, ask for an sCO2 cycle or an ORC alone")
    asked = named(text, "pressure ratio", "ratio", "pr")
    et, ec = efficiency(text, "turbine", 0.89), efficiency(text, "compressor", 0.86)
    use_co2, use_orc = (bool(re.search(p, text, re.I)) for p in (r"s-?co2|super-?critical", r"\borc\b|organic"))
    if not use_co2 and not use_orc:
        use_co2 = use_orc = True
    cold, p1 = max(305.15, t1 + 12), 101325.0
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def plant(r: float, fine: bool = True) -> Optional[dict]:
        """The plant at one pressure ratio.

        Args:
            r (float): The pressure ratio.
            fine (bool): Look at many choices of the CO2 cycle, or quickly at a few. Defaults to ``True``.

        Returns:
            Optional[dict]: Its work and heat per kilogram of air, or None.
        """
        h1, s1 = P("H", "P", p1, "T", t1, "Air"), P("S", "P", p1, "T", t1, "Air")
        h2 = h1 + (P("H", "P", p1 * r, "S", s1, "Air") - h1) / ec
        h3, s3 = P("H", "P", p1 * r, "T", hot, "Air"), P("S", "P", p1 * r, "T", hot, "Air")
        h4 = h3 - et * (h3 - P("H", "P", p1, "S", s3, "Air"))
        gas, heat = (h3 - h4) - (h2 - h1), h3 - h2
        if gas <= 0 or heat <= 0:
            return None
        t4 = t_left = P("T", "P", p1, "H", h4, "Air")
        co2 = below(t4, 250e5, cold, fine=fine) if use_co2 else None
        if co2:
            t_left = co2["t_out"]
        last = None
        if use_orc and t_left > _KEEP_WARM + 15:
            tries = [(n, x) for n in (("R245fa", "R1233zd(E)", "isopentane", "cyclopentane") if t_left < 470 else ("cyclopentane", "toluene")) if (x := orc_on(_FLUIDS[n], "Air", t_left, max(308.15, t1 + 20), 15.0, 0.82, 0.7, _KEEP_WARM))]
            last = max(tries, key=lambda q: q[1]["work"], default=None)
        total = gas + (co2["work"] if co2 else 0) + (last[1]["work"] if last else 0)
        return {"gas": gas, "heat": heat, "t4": t4, "co2": co2, "orc": last, "total": total, "efficiency": total / heat, "r": r}
    if asked:
        best = plant(float(asked))
    else:
        r, _ = _find(lambda x: (plant(round(x, 1), False) or {"efficiency": -np.inf})["efficiency"], 5, 32, 7, 2)
        best = plant(round(r, 1))
    if not best:
        raise ValueError("The compressor needs more than the turbine gives; raise the temperature or lower the pressure ratio")
    c = lambda t: f"{t - 273.15:.0f} °C"
    parts = [f"- Gas turbine, pressure ratio {best['r']:.3g}{'' if asked else ' (the best for the whole)'}: {best['gas'] / 1000:.4g} kJ per kg of air, {best['gas'] / best['heat']:.1%} alone; exhaust at {c(best['t4'])}."]
    if best["co2"]:
        b = best["co2"]
        parts.append(f"- sCO2 cycle, 250 to {b['lo'] / 1e5:.3g} bar, turbine inlet {c(b['t3'])}: {b['work'] / 1000:.4g} kJ, with {b['flow']:.2g} kg of CO2 per kg of air; the gas leaves it at {c(b['t_out'])}.")
    if best["orc"]:
        n, b = best["orc"]
        parts.append(f"- ORC with {n}, boiling at {c(b['t_evap'])}: {b['work'] / 1000:.3g} kJ; the gas goes to the chimney at {c(b['t_out'])}.")
    elif use_orc:
        parts.append("- There is too little heat left for an ORC.")
    top = best["gas"] / best["heat"]
    return f"Together {best['efficiency']:.1%} at a turbine inlet of {c(hot)}, {100 * (best['efficiency'] - top):.1f} points more than the gas turbine alone.\n" + "\n".join(parts) + "\nThe air is counted without the fuel's mass and the turbine without blade cooling; above about 1100 °C cooling takes several points. Large gas and steam plants reach 60 to 64%.", {"efficiency": best["efficiency"], "pressure_ratio": best["r"], "gas": top, "co2_kj_kg": best["co2"] and best["co2"]["work"] / 1000, "orc_kj_kg": best["orc"] and best["orc"][1]["work"] / 1000}
