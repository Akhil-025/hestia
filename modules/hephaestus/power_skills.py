"""
modules/hephaestus/power_skills.py

Heat and power: engine and refrigeration cycles with real fluids, moist air, heat exchangers, battery packs and the flight time
of drones, on batteries or a fuel cell.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from core.skills import Skills
from modules.hephaestus.dynamics_skills import _NUM, named
from modules.hephaestus.science_skills import _plt, _save

SKILLS = Skills("hephaestus")


def _props() -> Any:
    """CoolProp's property function.

    Returns:
        Any: ``PropsSI``.

    Raises:
        ValueError: When the package is missing.
    """
    try:
        from CoolProp.CoolProp import PropsSI
    except ImportError:
        raise ValueError("This needs one more package: pip install CoolProp") from None
    return PropsSI


def _bar(text: str, *words: str) -> list[float]:
    """Pressures in a request.

    Args:
        text (str): The request.
        *words (str): Words after which one stands. Optional.

    Returns:
        list[float]: In pascal.
    """
    f = {"bar": 1e5, "kpa": 1e3, "mpa": 1e6, "atm": 101325.0, "pa": 1.0, "psi": 6894.757}
    lead = rf"(?:{'|'.join(words)})\D{{0,14}}?" if words else ""
    return [float(a) * f[u.lower()] for a, u in re.findall(rf"{lead}({_NUM})\s*(bar|kPa|MPa|atm|psi|Pa)\b", text, re.I)]


def _deg(text: str) -> list[float]:
    """Temperatures in a request.

    Args:
        text (str): The request.

    Returns:
        list[float]: In kelvin.
    """
    return [float(a) + (0 if u in "Kk" else 273.15) for a, u in re.findall(rf"({_NUM})\s*(?:°\s*|deg(?:rees)?\s*)?(C|K)\b", text)]


def efficiency(text: str, part: str, default: float) -> float:
    """The efficiency of a machine in a request: one named for that part, else one for all, never a temperature or a pressure ratio.

    Args:
        text (str): The request.
        part (str): Regular expression for the part, such as ``turbine``.
        default (float): What to take when none is given.

    Returns:
        float: From just above 0 to 1.

    Raises:
        ValueError: When it is above 100%.
    """
    word = r"(?:isentropic )?(?:efficiency|eta)"
    share = r"(?<![\d.])(0?\.\d+|1(?:\.0+)?|\d+(?:\.\d+)?\s*%)(?![\d.])"
    m = (re.search(rf"\b(?:{part})s?(?:'s)? {word}\s*(?:of|is|=|:|at)?\s*({_NUM})\s*(%?)", text, re.I) or re.search(rf"\b(?:{part})s?\s*(?:of|is|=|:|at)?\s*{share}", text, re.I) or re.search(rf"{share}\s*(?:efficient )?(?:{part})\b", text, re.I)
         or re.search(rf"(?<!turbine )(?<!expander )(?<!pump )(?<!compressor )(?<!isentropic )\b{word}\s*(?:of|is|=|:|at)?\s*({_NUM})\s*(%?)", text, re.I))
    if not m:
        return default
    v = float(m[1].rstrip("% "))
    v = v / 100 if v > 1 or "%" in m[0] else v
    if not 0 < v <= 1:
        raise ValueError("An efficiency is between 0 and 100%")
    return v


@SKILLS.add("hephaestus_cycle", r"(?:analy[sz]e |calculate |what is the efficiency of |efficiency of )?(?:a |an |the )?(?P<k>rankine|steam|brayton|gas turbine|joule|otto|diesel|refrigeration|vapou?r[- ]compression|heat pump)(?: power)? (?:cycle|engine|plant)?\s*(?P<w>.*\d.*)")
def cycle(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Work, heat and efficiency of a power or refrigeration cycle.

    Say, for example: "rankine cycle 80 bar 500 C condenser 0.1 bar".

    Args:
        engine (Any): Hephaestus.
        text (str): "rankine cycle 80 bar 500 C condenser 0.1 bar".
        m (dict): ``k`` is the cycle.

    Returns:
        tuple[str, dict]: Its states and figures.

    Raises:
        ValueError: When a value is missing or impossible.
    """
    k = (m.get("k") or "").lower()
    eff = lambda part: efficiency(text, part, 1.0)
    kj = lambda x: f"{x / 1000:.5g} kJ/kg"
    if k in ("rankine", "steam"):
        P = _props()
        ps, ts, pc = _bar(text), _deg(text), _bar(text, "condenser", "exhaust", "back pressure")
        if len(ps) < 2 or not ts:
            raise ValueError("Give boiler pressure, steam temperature and condenser pressure: \"rankine cycle 80 bar 500 C condenser 0.1 bar\"")
        hi, lo, t3 = max(ps), pc[0] if pc else min(ps), max(ts)
        if t3 < P("T", "P", hi, "Q", 1, "Water") - 0.01 if hi < 22.06e6 else False:
            raise ValueError(f"At {hi / 1e5:g} bar water only boils at {P('T', 'P', hi, 'Q', 1, 'Water') - 273.15:.0f} °C; the steam must be hotter")
        et, ep = eff("turbine"), eff("pump")
        h1, v1 = P("H", "P", lo, "Q", 0, "Water"), 1 / P("D", "P", lo, "Q", 0, "Water")
        s1 = P("S", "P", lo, "Q", 0, "Water")
        wp = (P("H", "P", hi, "S", s1, "Water") - h1) / ep
        h2 = h1 + wp
        h3, s3 = P("H", "P", hi, "T", t3, "Water"), P("S", "P", hi, "T", t3, "Water")
        stages = [(h3, s3, hi)]
        rp = _bar(text, "reheat(?:ed)?(?: at| to)?")
        heat, work = h3 - h2, 0.0
        if rp:
            hx = h3 - et * (h3 - P("H", "P", rp[0], "S", s3, "Water"))
            work += h3 - hx
            h5, s5 = P("H", "P", rp[0], "T", t3, "Water"), P("S", "P", rp[0], "T", t3, "Water")
            heat += h5 - hx
            stages.append((h5, s5, rp[0]))
        hin, sin, _ = stages[-1]
        h4 = hin - et * (hin - P("H", "P", lo, "S", sin, "Water"))
        work += hin - h4
        x = P("Q", "P", lo, "H", h4, "Water")
        net, n = work - wp, (work - wp) / heat
        carnot = 1 - P("T", "P", lo, "Q", 0, "Water") / t3
        return f"Efficiency {n:.1%} (the limit between these temperatures is {carnot:.1%}).\nTurbine {kj(work)}, pump {kj(wp)} (about v·Δp = {kj(v1 * (hi - lo))}), heat in {kj(heat)}, net {kj(net)}; {3600 / (net / 1000):.3g} kg of steam per kWh.\nExhaust steam " + (f"is {x:.1%} dry" + ("; below 88% drops wear the blades, so reheat or go hotter." if x < 0.88 else ".") if 0 <= x <= 1 else "is still superheated."), {"efficiency": n, "net_kj_kg": net / 1000, "quality": x, "heat_kj_kg": heat / 1000}
    if k in ("brayton", "gas turbine", "joule"):
        P = _props()
        r, ts = named(text, "pressure ratio", "ratio", "pr"), _deg(text)
        if not r or not ts:
            raise ValueError("Give pressure ratio and turbine inlet temperature: \"brayton cycle pressure ratio 12 at 1200 C\"")
        t3, t1 = max(ts), min(ts) if len(ts) > 1 else 288.15
        ec, et = eff("compressor"), eff("turbine")
        p1 = 101325.0
        h1, s1 = P("H", "P", p1, "T", t1, "Air"), P("S", "P", p1, "T", t1, "Air")
        h2 = h1 + (P("H", "P", p1 * r, "S", s1, "Air") - h1) / ec
        h3, s3 = P("H", "P", p1 * r, "T", t3, "Air"), P("S", "P", p1 * r, "T", t3, "Air")
        h4 = h3 - et * (h3 - P("H", "P", p1, "S", s3, "Air"))
        t2, t4 = P("T", "P", p1 * r, "H", h2, "Air"), P("T", "P", p1, "H", h4, "Air")
        wc, wt, q = h2 - h1, h3 - h4, h3 - h2
        if q <= 0:
            raise ValueError("At that pressure ratio the compressor alone makes the air hotter than your turbine inlet")
        if wt <= wc:
            raise ValueError("The compressor needs more than the turbine gives; this machine can't run")
        n = (wt - wc) / q
        more = ""
        if t4 > t2 + 20:
            e = 0.85
            more = f"\nThe exhaust ({t4 - 273.15:.0f} °C) is hotter than the compressed air ({t2 - 273.15:.0f} °C): a recuperator with 85% effectiveness would lift it to {(wt - wc) / (q - e * (P('H', 'P', p1 * r, 'T', t4, 'Air') - h2)):.1%}."
        return f"Efficiency {n:.1%}, net work {kj(wt - wc)}.\nTurbine {kj(wt)}, of which the compressor eats {wc / wt:.0%}. After the compressor {t2 - 273.15:.0f} °C, exhaust {t4 - 273.15:.0f} °C.{more}", {"efficiency": n, "net_kj_kg": (wt - wc) / 1000, "back_work": wc / wt}
    if k in ("otto", "diesel"):
        r, g = named(text, "compression ratio", "ratio", "r"), 1.4
        if not r or r <= 1:
            raise ValueError("Give the compression ratio: \"otto cycle compression ratio 10\"")
        if k == "otto":
            n = 1 - r ** (1 - g)
            return f"The air-standard Otto cycle at {r:g}:1 reaches {n:.1%}. A real petrol engine gets a little over half of that, {n * 0.55:.0%} or so, after heat loss, friction and slow burning.", {"efficiency": n}
        rc = named(text, "cut-?off(?: ratio)?", "rc", default=2.0) or 2.0
        n = 1 - r ** (1 - g) * (rc ** g - 1) / (g * (rc - 1))
        return f"The air-standard Diesel cycle at {r:g}:1 with a cut-off ratio of {rc:g} reaches {n:.1%}. A real engine gets about {n * 0.65:.0%}.", {"efficiency": n, "cutoff": rc}
    P = _props()
    from CoolProp.CoolProp import FluidsList
    name = re.search(r"\bR-?(\d+[a-zA-Z]*(?:\([A-Z]\))?)\b|\b(ammonia|propane|isobutane|co2)\b", text, re.I)
    gas = {"ammonia": "Ammonia", "propane": "n-Propane", "isobutane": "IsoButane", "co2": "CO2"}.get((name[2] or "").lower()) if name and name[2] else f"R{name[1]}" if name else "R134a"
    gas = {"R290": "n-Propane", "R600a": "IsoButane", "R717": "Ammonia", "R744": "CO2", "R1234yf": "R1234yf", "R1234ze": "R1234ze(E)"}.get(gas, gas)
    if gas not in FluidsList():
        raise ValueError(f"I have no data for {gas}")
    ts = _deg(text)
    if len(ts) < 2:
        raise ValueError("Give evaporating and condensing temperature: \"refrigeration cycle R134a evaporator -10 C condenser 40 C\"")
    te, tc, ec = min(ts), max(ts), eff("compressor")
    if tc >= P("Tcrit", gas):
        raise ValueError(f"{gas} can't condense at {tc - 273.15:.0f} °C; its critical point is {P('Tcrit', gas) - 273.15:.0f} °C")
    pe, pc_ = P("P", "T", te, "Q", 1, gas), P("P", "T", tc, "Q", 0, gas)
    h1, s1 = P("H", "T", te, "Q", 1, gas), P("S", "T", te, "Q", 1, gas)
    h2 = h1 + (P("H", "P", pc_, "S", s1, gas) - h1) / ec
    h3 = P("H", "T", tc, "Q", 0, gas)
    cop = (h1 - h3) / (h2 - h1)
    cold = named(text, "kw", unit=True)
    flow = f" For {cold:g} kW of cold it moves {cold * 1000 / (h1 - h3) * 3600:.3g} kg/h and takes {cold / cop:.3g} kW." if cold else ""
    return f"{gas}: cooling COP {cop:.2f}, as a heat pump {cop + 1:.2f} (the limit is {te / (tc - te):.2f}).\nPressures {pe / 1e5:.3g} and {pc_ / 1e5:.3g} bar (ratio {pc_ / pe:.2f}), cold {kj(h1 - h3)}, compressor {kj(h2 - h1)}, hot gas at {P('T', 'P', pc_, 'H', h2, gas) - 273.15:.0f} °C.{flow}", {"cop": cop, "ratio": pc_ / pe, "fluid": gas}


@SKILLS.add("hephaestus_moist_air", r"(?:properties of |what is )?(?:the )?(?:moist|humid) air (?:at |of )?(?P<w>.*\d.*)", r"(?:dew ?point|wet[- ]bulb(?: temperature)?|humidity ratio|psychrometrics?) (?:of|at|for)(?: air)?(?: at)? (?P<w2>.*\d.*)")
def moist_air(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything a psychrometric chart shows, for one state or from one to another.

    Say, for example: "moist air 30 C 60%".

    Args:
        engine (Any): Hephaestus.
        text (str): "moist air 30 C 60% to 15 C 90%".
        m (dict): The state.

    Returns:
        tuple[str, dict]: The figures.

    Raises:
        ValueError: When temperature or humidity is missing.
    """
    try:
        from CoolProp.HumidAirProp import HAPropsSI as H
    except ImportError:
        raise ValueError("This needs one more package: pip install CoolProp") from None
    ts, rh = _deg(text), [float(x) / 100 for x in re.findall(rf"({_NUM})\s*%", text)]
    p = (_bar(text) or [101325.0])[0]
    if not ts or not rh or any(not 0 <= r <= 1 for r in rh):
        raise ValueError("Give temperature and humidity: \"moist air 30 C 60%\"")

    def state(t: float, r: float) -> dict[str, float]:
        """One state.

        Args:
            t (float): Kelvin.
            r (float): Relative humidity from 0 to 1.

        Returns:
            dict[str, float]: Its figures.
        """
        return {"w": H("W", "T", t, "P", p, "R", r) * 1000, "dew": H("D", "T", t, "P", p, "R", max(r, 1e-4)) - 273.15, "wet": H("B", "T", t, "P", p, "R", r) - 273.15, "h": H("H", "T", t, "P", p, "R", r) / 1000, "v": H("V", "T", t, "P", p, "R", r)}
    a = state(ts[0], rh[0])
    show = lambda t, r, s: f"At {t - 273.15:g} °C and {r:.0%}: {s['w']:.4g} g of water per kg of dry air, dew point {s['dew']:.1f} °C, wet bulb {s['wet']:.1f} °C, enthalpy {s['h']:.4g} kJ/kg, {s['v']:.4g} m³/kg."
    out, data = [show(ts[0], rh[0], a)], {"from": a}
    if len(ts) > 1 and len(rh) > 1:
        b = state(ts[1], rh[1])
        out += [show(ts[1], rh[1], b), f"Going there {'takes away' if b['h'] < a['h'] else 'needs'} {abs(b['h'] - a['h']):.4g} kJ and {'drops' if b['w'] < a['w'] else 'adds'} {abs(b['w'] - a['w']):.3g} g of water for each kg of dry air."]
        data["to"] = b
    flow = named(text, "m3/h", "m³/h", "cmh", unit=True)
    if flow and "to" in data:
        kg = flow / a["v"] / 3600
        out.append(f"For {flow:g} m³/h that is {kg * abs(data['to']['h'] - a['h']):.3g} kW and {kg * abs(data['to']['w'] - a['w']) * 3.6:.3g} litres of water an hour.")
    return "\n".join(out), data


@SKILLS.add("hephaestus_heat_exchanger", r"(?:size |design |calculate )?(?:a |the )?heat exchanger:? (?P<w>.*\d.*)")
def heat_exchanger(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The area a heat exchanger needs, in counterflow and in parallel flow.

    Say, for example: "heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800".

    Args:
        engine (Any): Hephaestus.
        text (str): "heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800".
        m (dict): The numbers.

    Returns:
        tuple[str, dict]: Heat, temperatures and areas.

    Raises:
        ValueError: When a value is missing or the temperatures cross.
    """
    P = _props()
    hot, cold = re.search(r"\bhot\b(.*?)(?=\bcold\b|$)", text, re.I), re.search(r"\bcold\b(.*?)(?=\bhot\b|$)", text, re.I)
    if not hot or not cold:
        raise ValueError("Describe both sides: \"heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800\"")
    fluids = {"water": "Water", "air": "Air", "glycol": "INCOMP::MEG-40%", "oil": "INCOMP::T66"}

    def side(t: str) -> tuple[str, list[float], float]:
        """One side.

        Args:
            t (str): Its words.

        Returns:
            tuple[str, list[float], float]: Fluid, temperatures in kelvin, mass flow in kg/s.
        """
        f = next((v for k, v in fluids.items() if re.search(rf"\b{k}\b", t, re.I)), "Water")
        temps = _deg(re.sub(rf"({_NUM})\s*(?:to|->|→)\s*({_NUM})\s*°?\s*C", r"\1 C to \2 C", t))
        q = re.search(rf"({_NUM})\s*(kg/s|kg/h|l/min|lpm|m3/h|m³/h)", t, re.I)
        if not temps or not q:
            raise ValueError("Each side needs its temperature and its flow (kg/s, kg/h, l/min or m³/h)")
        d = P("D", "T", temps[0], "P", 3e5, f)
        return f, temps, float(q[1]) * {"kg/s": 1, "kg/h": 1 / 3600, "l/min": d / 60000, "lpm": d / 60000}.get(q[2].lower(), d / 3600)
    (fh, th, mh), (fc, tc, mc) = side(hot[1]), side(cold[1])
    ch = mh * P("C", "T", sum(th) / len(th), "P", 3e5, fh)
    cc = mc * P("C", "T", sum(tc) / len(tc), "P", 3e5, fc)
    if len(th) > 1:
        q = ch * (th[0] - th[1])
        tc = [tc[0], tc[0] + q / cc]
    elif len(tc) > 1:
        q = cc * (tc[1] - tc[0])
        th = [th[0], th[0] - q / ch]
    else:
        raise ValueError("Say how far one side should go, for example \"hot water 80 to 50 C\"")
    if q <= 0 or th[1] <= tc[0] or tc[1] >= th[0]:
        raise ValueError(f"That can't work: the cold side would end at {tc[1] - 273.15:.0f} °C and the hot side at {th[1] - 273.15:.0f} °C, and heat only flows downhill. More cold flow helps")
    lm = lambda a, b: a if abs(a - b) < 1e-9 else (a - b) / math.log(a / b)
    counter = lm(th[0] - tc[1], th[1] - tc[0])
    u = named(text, "U", "k-value", "overall(?: coefficient)?") or 0.0
    guess = not u
    u = u or (1000.0 if "Air" not in (fh, fc) else 50.0)
    out = [f"It moves {q / 1000:.4g} kW. The cold side goes from {tc[0] - 273.15:.1f} to {tc[1] - 273.15:.1f} °C, the hot side from {th[0] - 273.15:.1f} to {th[1] - 273.15:.1f} °C.", f"Counterflow needs {q / u / counter:.3g} m² (mean difference {counter:.1f} K)."]
    data = {"kw": q / 1000, "area_counter": q / u / counter, "cold_out": tc[1] - 273.15, "effectiveness": q / (min(ch, cc) * (th[0] - tc[0]))}
    if th[1] > tc[1]:
        par = lm(th[0] - tc[0], th[1] - tc[1])
        out.append(f"Parallel flow needs {q / u / par:.3g} m².")
        data["area_parallel"] = q / u / par
    else:
        out.append("Parallel flow can't do it: the outlets cross.")
    return "\n".join(out) + f"\nEffectiveness {data['effectiveness']:.0%}, with U = {u:g} W/m²K" + (", which is my guess for these fluids; give yours with \"U 800\"" if guess else "") + ". Add 10 to 25% for dirt.", data


@SKILLS.add("hephaestus_battery_pack", r"(?:design |size |build |make )?(?:a |the )?battery(?: pack)?(?: for| of|:)? (?P<w>(?=.*\d\s*v\b)(?=.*\d\s*(?:ah|wh|kwh)\b).*)")
def battery_pack(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Cells in series and parallel for a voltage, a capacity and a current.

    Say, for example: "battery pack for 48 V 20 Ah 40 A".

    Args:
        engine (Any): Hephaestus.
        text (str): "battery pack for 48 V 20 Ah 40 A with 3.6 V 3.5 Ah 10 A 48 g cells".
        m (dict): The numbers.

    Returns:
        tuple[str, dict]: The arrangement and its figures.

    Raises:
        ValueError: When voltage or capacity is missing.
    """
    need_, _, cell = text.partition(" with ")
    v, i = named(need_, "v", "volts?", unit=True), re.search(rf"({_NUM})\s*A\b", need_)
    ah, wh, kwh = (named(need_, u, unit=True) for u in ("ah", "wh", "kwh"))
    if not v or not (ah or wh or kwh):
        raise ValueError("Give voltage and capacity: \"battery pack for 48 V 20 Ah 40 A with 3.6 V 3.5 Ah 10 A cells\"")
    ah = ah or (wh or (kwh or 0) * 1000) / v
    lfp = bool(re.search(r"lfp|lifepo|3\.2 ?v", text, re.I))
    cv, cah = named(cell, "v", unit=True) or (3.2 if lfp else 3.6), named(cell, "ah", unit=True) or (6.0 if lfp else 3.5)
    ci = re.search(rf"({_NUM})\s*A\b", cell)
    amax, grams = float(ci[1]) if ci else cah * 3, named(cell, "g", unit=True) or (145.0 if lfp else 48.0)
    s = max(1, round(v / cv))
    p = max(1, math.ceil(ah / cah - 1e-9), math.ceil(float(i[1]) / amax - 1e-9) if i else 1)
    top, low = (3.65, 2.5) if lfp else (4.2, 3.0)
    energy, mass = s * cv * p * cah, s * p * grams / 1000
    lim = f"\nAt {i[1]} A each cell gives {float(i[1]) / p:.3g} of its {amax:g} A." if i else ""
    return f"{s}S{p}P: {s * p} cells, {s * cv:.4g} V nominal ({s * low:.4g} V empty to {s * top:.4g} V full), {p * cah:.4g} Ah, {energy:.4g} Wh, about {mass:.3g} kg of cells and {mass * 1.25:.3g} kg finished.{lim}\nIt needs a {s}S battery management system for at least {p * amax:.0f} A" + (f", or {float(i[1]) * 1.25:.0f} A for your load" if i else "") + ", a fuse, and cells of the same batch." + ("" if cell else f" I took {'LiFePO4 32700' if lfp else 'lithium-ion 18650'} cells of {cv:g} V and {cah:g} Ah; add \"with 3.6 V 5 Ah 15 A 70 g cells\" for yours."), {"series": s, "parallel": p, "cells": s * p, "wh": energy, "kg": mass * 1.25}


@SKILLS.add("hephaestus_drone", r"(?:size|design|calculate|how long (?:can|will|does))(?: me)? (?:a |an |the |my )?(?:drone|uav|quadcopter|quad|hexacopter|octocopter|multirotor)(?: fly| hover)?(?: with| of|:)? (?P<w>.*\d.*)", r"(?:flight time|endurance|hover power) (?:of|for) (?:a |an |the |my )?(?:drone|uav|quadcopter|hexacopter|octocopter|multirotor)(?: with| of|:)? (?P<w2>.*\d.*)")
def drone(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Hover power and flight time of a multirotor, and the battery that flies longest; also with a fuel cell.

    Say, for example: "size a drone 5 kg with 4 props 15 inch and a 444 Wh battery".

    Args:
        engine (Any): Hephaestus.
        text (str): "drone 5 kg with 4 props 15 inch and a 444 Wh battery".
        m (dict): The numbers.

    Returns:
        tuple[str, dict]: Power, time and the picture.

    Raises:
        ValueError: When mass or propellers are missing.
    """
    kg = re.search(rf"({_NUM})\s*kg\b(?!\s*(?:payload|battery|tank|stack))", text, re.I)
    load, prop = named(text, "kg payload", default=0.0, unit=True) or 0.0, re.search(rf"({_NUM})\s*(?:-|\s)?(?:inch|in\b|\"|”)", text)
    n = named(text, "props?", "propellers?", "rotors?", "motors?", unit=True)
    n = n if n and re.search(rf"\b{n:g}\s*(?:x\s*)?(?:props?|propellers?|rotors?|motors?)", text, re.I) else 6 if re.search("hexa", text, re.I) else 8 if re.search("octo", text, re.I) else 4
    if not kg or not prop:
        raise ValueError("Give take-off mass, propellers and battery: \"drone 5 kg with 4 props 15 inch and a 444 Wh battery\"")
    mass, d = float(kg[1]) + load, float(prop[1]) * 0.0254
    alt = named(text, "altitude", "m above sea", default=0.0) or 0.0
    rho = 1.225 * (1 - 2.25577e-5 * alt) ** 4.2559
    area, fm, el = n * math.pi * d * d / 4, 0.65 if d > 0.3 else 0.55, 0.80
    power = lambda kg_: (kg_ * 9.80665) ** 1.5 / math.sqrt(2 * rho * area) / fm / el
    hover = power(mass)
    s6 = re.search(r"(\d+)\s*S\b", text)
    ah = named(text, "ah", unit=True) or (named(text, "mah", default=0.0, unit=True) or 0) / 1000
    wh = named(text, "wh", unit=True) or (ah * 3.7 * int(s6[1]) if ah and s6 else ah * (named(text, "v", unit=True) or 22.2) if ah else 0.0)
    dens = named(text, "wh/kg", unit=True, default=200.0 if not re.search(r"lipo|li-po", text, re.I) else 170.0) or 200.0
    out = [f"Hovering takes {hover:.4g} W: {hover / n:.3g} W for each motor, {mass * 1000 / hover:.3g} g/W, disk loading {mass * 9.80665 / area:.3g} N/m².", f"Each motor must lift {mass * 9.80665 / n:.3g} N ({mass / n * 1000:.0f} g) to hover and should be able to do {2 * mass / n * 1000:.0f} g."]
    data: dict[str, Any] = {"hover_w": hover, "mass": mass}
    h2 = re.search(rf"({_NUM})\s*(g|kg)\s*(?:of\s*)?(?:hydrogen|h2)\b", text, re.I)
    if h2:
        g = float(h2[1]) * (1000 if h2[2].lower() == "kg" else 1)
        eta = named(text, "efficiency", default=50.0) or 50.0
        eta = eta / 100 if eta > 1 else eta
        e = g * 33.33 * eta
        out.append(f"{g:g} g of hydrogen at {eta:.0%} stack efficiency gives {e:.4g} Wh, so it hovers {e / (hover * 1.08) * 60:.0f} minutes (8% goes to fan, pump and valves). The stack must give {hover * 1.08 / 1000:.3g} kW steadily; let a small battery cover climbs, {hover * 2 - hover:.4g} W more.")
        data["minutes_h2"] = e / (hover * 1.08) * 60
    if wh:
        t = wh * 0.8 / hover * 60
        out.append(f"{wh:.4g} Wh, used to 80%, hovers {t:.0f} minutes; flying gently forward at the best speed adds 10 to 20%, wind takes it away again.")
        bat = wh / dens
        rest = mass - bat
        data |= {"minutes": t, "wh": wh}
        if 0.05 < rest:
            x = np.linspace(0.1, 4, 200) * rest
            mins = np.array([b * dens * 0.8 / power(rest + b) * 60 for b in x])
            plt = _plt()
            fig, ax = plt.subplots(figsize=(6.6, 3.8))
            ax.plot(x, mins)
            ax.plot([bat], [t], "o")
            ax.annotate("yours", (bat, t), textcoords="offset points", xytext=(8, -14))
            ax.set(xlabel="Battery (kg)", ylabel="Hover time (min)")
            p = _save(fig, "drone endurance")
            half = float(x[np.argmax(mins >= mins.max() * 0.9)])
            out.append(f"Without its battery (about {bat:.3g} kg at {dens:g} Wh/kg) it weighs {rest:.3g} kg. A heavier battery helps up to {2 * rest:.3g} kg ({mins.max():.0f} minutes), but {half:.3g} kg already gives 90% of that. Picture: {p}")
            data |= {"best_battery_kg": 2 * rest, "best_minutes": float(mins.max()), "file": p}
    elif not h2:
        out.append("Tell me the battery (Wh, or for example 6S 10 Ah) or the hydrogen (g) and I'll give the flight time.")
    return "\n".join(out) + f"\nThis uses momentum theory with a figure of merit of {fm} and {el:.0%} for motor and controller.", data
