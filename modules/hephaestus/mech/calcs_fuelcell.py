"""
modules/hephaestus/mech/calcs_fuelcell.py

PEM fuel cell calculators: the cell voltage at a current density, and the hydrogen, air, water and heat of a stack.

The flows follow from Faraday's law and are exact for the current given. The voltage comes from the usual lumped model
(reversible voltage minus activation, ohmic and concentration loss) with typical parameters, which are printed with the
answer; fit them to your own polarization curve before you rely on it.
"""
from __future__ import annotations

import math
import re
from typing import Optional

from .core import Calc, Ctx, MissingInput, register
from .units import sig

F, R = 96485.33, 8.314462
_LHV = 1.253                # volt per cell if all of hydrogen's lower heating value became electricity
_N = r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)"


def _find(text: str, *patterns: str) -> Optional[float]:
    """The first number one of the patterns catches.

    Args:
        text (str): The request.
        *patterns (str): Each with ``#`` where the number stands.

    Returns:
        Optional[float]: The number.
    """
    for p in patterns:
        m = re.search(p.replace("#", _N), text, re.I)
        if m:
            return float(m[1])
    return None


def _density(text: str) -> Optional[float]:
    """The current density in A/cm2.

    Args:
        text (str): The request.

    Returns:
        Optional[float]: The current density in A/cm2. None if ``not m``.
    """
    m = re.search(_N + r"\s*(m?a)\s*(?:/|per )\s*(cm|m)\s*(?:\^?2|\u00b2)", text, re.I)
    if not m:
        return None
    return float(m[1]) * (1e-3 if m[2].lower() == "ma" else 1) * (1 if m[3].lower() == "cm" else 1e-4)


def _cell_voltage(i: float, t: float, p_h2: float, p_air: float, alpha: float, i0: float, r: float, lim: float) -> dict[str, float]:
    """The lumped polarization model.

    Args:
        i (float): Current density in A/cm2.
        t (float): Temperature in K.
        p_h2 (float): Hydrogen pressure in atm.
        p_air (float): Air pressure in atm.
        alpha (float): Charge transfer coefficient.
        i0 (float): Exchange current density in A/cm2.
        r (float): Area resistance in ohm cm2.
        lim (float): Limiting current density in A/cm2.

    Returns:
        dict[str, float]: The reversible voltage, the three losses and the cell voltage.
    """
    rev = 1.229 - 0.85e-3 * (t - 298.15) + 4.3085e-5 * t * (math.log(p_h2) + 0.5 * math.log(0.21 * p_air))
    act = R * t / (alpha * F) * math.log(max(i, i0) / i0)
    conc = -R * t / (2 * F) * math.log(1 - i / lim)
    return {"reversible": rev, "activation": act, "ohmic": i * r, "concentration": conc, "cell": rev - act - i * r - conc}


def _voltage(ctx: Ctx) -> dict:
    """Cell voltage, efficiency and power density at a current density.

    Args:
        ctx (Ctx): The request.

    Returns:
        dict: ``text`` and ``data``.

    Raises:
        MissingInput: Without a current density.
        ValueError: At or above the limiting current.
    """
    s = ctx.text
    i = _density(s)
    if i is None:
        raise MissingInput("the current density (such as 0.6 A/cm2)")
    celsius = _find(s, r"#\s*(?:\u00b0\s*c|deg(?:rees)?\s*c|celsius|c)\b")
    kelvin = _find(s, r"#\s*k\b")
    t = kelvin if kelvin and kelvin > 200 else (celsius if celsius is not None else 80.0) + 273.15
    p = _find(s, r"#\s*(?:bar|atm)\b") or 1.0
    alpha = _find(s, r"\balpha\s*(?:=|is|of)?\s*#") or 1.0
    i0 = _find(s, r"\bi0\s*(?:=|is|of)?\s*#", r"exchange current density\s*(?:=|is|of)?\s*#") or 1e-6
    r = _find(s, r"#\s*(?:ohm|\u03a9|\u2126)\s*[-\u00b7 ]?\s*cm", r"\b(?:asr|resistance)\s*(?:=|is|of)?\s*#") or 0.12
    lim = _find(s, r"limiting(?: current(?: density)?)?\s*(?:=|is|of)?\s*#", r"\bil\s*=\s*#") or 1.6
    if i >= lim:
        raise ValueError(f"{sig(i)} A/cm2 is at or above the limiting current density of {sig(lim)} A/cm2. Give yours, such as \"limiting 2.2\"")
    v = _cell_voltage(i, t, p, p, alpha, i0, r, lim)
    text = (f"About {v['cell']:.3f} V per cell at {sig(i)} A/cm\u00b2 and {t - 273.15:.0f} \u00b0C: {v['cell'] * i:.3f} W/cm\u00b2, {v['cell'] / _LHV:.0%} efficient (LHV), "
            f"{(_LHV - v['cell']) * i:.3f} W/cm\u00b2 of heat.\n"
            f"Reversible voltage {v['reversible']:.3f} V, less activation {v['activation']:.3f}, ohmic {v['ohmic']:.3f} and concentration {v['concentration']:.3f} V.\n"
            f"Typical values, not yours: hydrogen and air at {sig(p)} atm, transfer coefficient {sig(alpha)}, exchange current density {i0:.1e} A/cm\u00b2, area resistance {sig(r)} \u03a9\u00b7cm\u00b2, "
            f"limiting current {sig(lim)} A/cm\u00b2. Name your own in the request, for example \"alpha 0.8, i0 5e-7, resistance 0.09, limiting 2.0\".")
    return {"text": text, "data": {**{k: round(x, 5) for k, x in v.items()}, "current_density": i, "temperature_k": t, "power_density": v["cell"] * i}}


def _flows(ctx: Ctx) -> dict:
    """What a stack takes in and gives off at a power and cell voltage.

    Args:
        ctx (Ctx): The request.

    Returns:
        dict: ``text`` and ``data``.

    Raises:
        MissingInput: Without the power or the voltage.
        ValueError: When the voltage isn't one of a single cell.
    """
    s = ctx.text
    m = re.search(_N + r"\s*(k|m)?w\b", s, re.I)
    if not m:
        raise MissingInput("the stack's electrical power (such as 5 kW)")
    p = float(m[1]) * {"k": 1e3, "m": 1e6}.get((m[2] or "").lower(), 1)
    v = _find(s, r"#\s*v(?:olts?)?\b")
    if v is None:
        raise MissingInput("the voltage per cell (such as 0.65 V)")
    if not 0.2 < v < 1.23:
        raise ValueError("give the voltage of one cell, between 0.2 and 1.23 V")
    st = _find(s, r"(?:air |cathode )?stoich(?:iometry|iometric ratio)?\s*(?:=|is|of)?\s*#", r"#\s*(?:air )?stoich") or 2.0
    amps = p / v                                                # current times number of cells
    h2 = amps / (2 * F)                                         # mol/s
    air = st * amps / (4 * F) / 0.2095
    water, heat = h2 * 18.015, (_LHV - v) * amps
    slpm = h2 * 22.414 * 60
    text = (f"Hydrogen: {h2 * 2.016:.4g} g/s = {h2 * 2.016 * 3.6:.3g} kg/h = {slpm:.3g} standard litres a minute (0 \u00b0C, 1 atm), if all of it is used.\n"
            f"Air at stoichiometry {sig(st)}: {air * 28.96:.3g} g/s = {air * 22.414 * 60:.4g} standard litres a minute. Water made: {water:.3g} g/s = {water * 3.6:.3g} kg/h. "
            f"Heat to remove: about {heat / 1e3:.3g} kW (LHV, water leaving as vapour).\n"
            f"From Faraday's law with {sig(p / 1e3)} kW at {sig(v)} V per cell, which is {v / _LHV:.0%} efficient (LHV); it doesn't depend on how many cells the stack has. "
            "Add what pumps, compressor and purging take.")
    return {"text": text, "data": {"h2_g_s": h2 * 2.016, "h2_kg_h": h2 * 2.016 * 3.6, "h2_slpm": slpm, "air_g_s": air * 28.96, "water_g_s": water, "heat_w": heat, "cell_amps": amps}}


register(Calc("fuel_cell_voltage", "a PEM fuel cell's voltage", "mech", [r"(?:fuel cell|pemfc|pem cell|cell).{0,60}\bvoltage|\bvoltage.{0,60}(?:fuel cell|pemfc|pem\b)|polari[sz]ation (?:curve|voltage)", r"\bm?a\s*(?:/|per )\s*c?m\s*(?:\^?2|\u00b2)"],
              [], _voltage, "voltage of a PEM fuel cell at 0.6 A/cm2 and 80 C"))
register(Calc("fuel_cell_flows", "a fuel cell stack's hydrogen and air flow", "mech", [r"(?:hydrogen|h2|air|oxygen|water|heat).{0,50}(?:fuel cell|pemfc|stack)|(?:fuel cell|pemfc|stack).{0,60}(?:hydrogen|h2|consum)", r"\d\s*v(?:olts?)?\b"],
              [], _flows, "hydrogen flow for a 5 kW fuel cell stack at 0.65 V per cell"))
