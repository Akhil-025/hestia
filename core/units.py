"""
Units: parse engineering quantities out of plain text, convert, and print them sensibly.

Everything inside the calculators is SI (m, kg, s, N, Pa, J, W, K). ``find_quantities`` pulls "5 kN", "2.5 m",
"50x100 mm", "200 GPa", "1/4 in", "20%" out of a sentence with their positions, so the router can work out which
number is which. ``fmt`` prints a value in the unit an engineer would expect (MPa for stress, mm for small lengths,
kN for big forces), with imperial alongside when the user wrote imperial.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Optional

# dim codes: L length, A area, V volume, L4 second moment, M mass, T time, F force, Fl force/length, P pressure,
# E energy or moment (N m), W power, Vel, Acc, D density, Q volume flow, mu dynamic viscosity, nu kinematic viscosity,
# f frequency, rpm rotational speed (SI rad/s), ang angle (rad), temp, kth conductivity, stiff N/m, 1 dimensionless.
_U: dict[str, tuple[float, str]] = {}


def _add(names, factor, dim):
    """Add several spellings of one unit.

    Args:
        names: The ways to write the unit.
        factor: How many base units one of these is.
        dim: What the unit measures, such as ``length``.
    """
    for n in names.split("|"):
        _U[n] = (factor, dim)


_add("m|meter|meters|metre|metres", 1, "L")
_add("mm|millimeter|millimeters|millimetre|millimetres", 1e-3, "L")
_add("cm|centimeter|centimeters|centimetre|centimetres", 1e-2, "L")
_add("km", 1e3, "L")
_add("um|µm|μm|micron|microns|micrometre|micrometer", 1e-6, "L")
_add("in|inch|inches|\"", 0.0254, "L")
_add("ft|feet|foot|'", 0.3048, "L")
_add("yd", 0.9144, "L")
_add("mi|mile|miles", 1609.344, "L")
_add("thou|mil|mils", 25.4e-6, "L")
for sq, f in (("m", 1), ("mm", 1e-3), ("cm", 1e-2), ("in", 0.0254), ("ft", 0.3048)):
    _add(f"{sq}2|{sq}^2|{sq}²|sq{sq}|sq {sq}", f ** 2, "A")
    _add(f"{sq}3|{sq}^3|{sq}³|cu{sq}|cu {sq}", f ** 3, "V")
    _add(f"{sq}4|{sq}^4|{sq}⁴", f ** 4, "L4")
_add("cc|ml|mL", 1e-6, "V")
_add("l|L|liter|liters|litre|litres", 1e-3, "V")
_add("gal|gallon|gallons", 3.785411784e-3, "V")
_add("kg|kilogram|kilograms|kgs", 1, "M")
_add("g|gram|grams|gm", 1e-3, "M")
_add("mg", 1e-6, "M")
_add("t|tonne|tonnes|ton|tons", 1e3, "M")
_add("lb|lbs|lbm|pound|pounds", 0.45359237, "M")
_add("oz", 0.028349523125, "M")
_add("s|sec|secs|second|seconds", 1, "T")
_add("ms", 1e-3, "T")
_add("min|mins|minute|minutes", 60, "T")
_add("h|hr|hrs|hour|hours", 3600, "T")
_add("N|newton|newtons", 1, "F")
_add("kN", 1e3, "F")
_add("MN", 1e6, "F")
_add("lbf", 4.4482216152605, "F")
_add("kip|kips", 4448.2216152605, "F")
_add("kgf", 9.80665, "F")
for fn, ff in (("N", 1), ("kN", 1e3), ("lbf", 4.4482216152605), ("lb", 4.4482216152605)):
    for ln, lf in (("m", 1), ("mm", 1e-3), ("in", 0.0254), ("ft", 0.3048)):
        _add(f"{fn}/{ln}", ff / lf, "Fl")
_add("Pa|pa", 1, "P")
_add("kPa|kpa", 1e3, "P")
_add("MPa|mpa|N/mm2|N/mm^2|N/mm²", 1e6, "P")
_add("GPa|gpa|kN/mm2|kN/mm^2", 1e9, "P")
_add("bar", 1e5, "P")
_add("mbar", 100, "P")
_add("psi", 6894.757293168, "P")
_add("mmHg", 133.322387415, "P")
_add("mmhg", 133.322387415, "P")
_add("Torr", 133.322368421, "P")
_add("torr", 133.322368421, "P")
_add("inHg", 3386.389, "P")
_add("ksi", 6894757.293168, "P")
_add("Msi|msi", 6894757293.168, "P")
_add("atm", 101325, "P")
_add("J|joule|joules", 1, "E")
_add("kJ", 1e3, "E")
_add("MJ", 1e6, "E")
_add("Wh", 3600, "E")
_add("kWh", 3.6e6, "E")
_add("BTU|btu|Btu", 1055.05585, "E")
_add("cal", 4.184, "E")
_add("kcal", 4184, "E")
for sep in ("·", ".", "-", "*", ""):
    _add(f"N{sep}m", 1, "E")
    _add(f"kN{sep}m", 1e3, "E")
    _add(f"N{sep}mm", 1e-3, "E")
    _add(f"lbf{sep}ft|lb{sep}ft|ft{sep}lb|ft{sep}lbf", 1.3558179483314, "E")
    _add(f"lbf{sep}in|lb{sep}in|in{sep}lb|in{sep}lbf", 0.1129848290276, "E")
_add("W|watt|watts", 1, "W")
_add("kW|kw", 1e3, "W")
_add("MW", 1e6, "W")
_add("hp|HP|bhp", 745.69987158227, "W")
_add("m/s|mps", 1, "Vel")
_add("mm/s", 1e-3, "Vel")
_add("km/h|kmh|kph|km/hr", 1 / 3.6, "Vel")
_add("mph", 0.44704, "Vel")
_add("ft/s|fps", 0.3048, "Vel")
_add("m/min", 1 / 60, "Vel")
_add("mm/min", 1e-3 / 60, "Vel")
_add("ft/min|fpm|sfm|sfpm", 0.3048 / 60, "Vel")
_add("in/min|ipm", 0.0254 / 60, "Vel")
_add("in/s|ips", 0.0254, "Vel")
_add("m/s2|m/s^2|m/s²", 1, "Acc")
_add("kg/m3|kg/m^3|kg/m³", 1, "D")
_add("g/cm3|g/cm^3|g/cm³|g/cc|g/ml", 1000, "D")
_add("lb/in3|lb/in^3", 27679.9047, "D")
_add("lb/ft3|lb/ft^3", 16.01846337, "D")
_add("m3/s|m^3/s", 1, "Q")
_add("m3/h|m^3/h|m3/hr|cmh", 1 / 3600, "Q")
_add("L/s|l/s|lps", 1e-3, "Q")
_add("L/min|l/min|lpm|LPM", 1e-3 / 60, "Q")
_add("gpm|GPM", 3.785411784e-3 / 60, "Q")
_add("cfm|CFM", 0.028316846592 / 60, "Q")
_add("Pa·s|Pa.s|Pas|Pa s|Pa-s", 1, "mu")
_add("cP|cp|mPa·s|mPa.s|mPas", 1e-3, "mu")
_add("P|poise", 0.1, "mu")
_add("m2/s|m^2/s", 1, "nu")
_add("cSt|cst|mm2/s|mm^2/s", 1e-6, "nu")
_add("St|stokes", 1e-4, "nu")
_add("Hz|hz", 1, "f")
_add("kHz", 1e3, "f")
_add("rpm|RPM|rev/min", 2 * math.pi / 60, "rpm")
_add("rad/s", 1, "rpm")
_add("deg|degree|degrees|°", math.pi / 180, "ang")
_add("rad|radian|radians", 1, "ang")
_add("W/mK|W/m·K|W/m-K|W/(m·K)|W/(mK)", 1, "kth")
_add("W/m2K|W/m^2K|W/m²K|W/m2·K", 1, "h")
_add("N/m", 1, "Fl")
_add("kg/s", 1, "mflow")
_add("kg/h|kg/hr", 1 / 3600, "mflow")
_add("%|percent|pct", 0.01, "1")

_TEMP = {"°C": "C", "degC": "C", "C": "C", "℃": "C", "°F": "F", "degF": "F", "F": "F", "K": "K", "kelvin": "K",
         "celsius": "C", "fahrenheit": "F", "degrees C": "C", "degrees F": "F", "degree C": "C", "degree F": "F",
         "deg C": "C", "deg F": "F", "degrees Celsius": "C", "degrees Fahrenheit": "F", "degrees celsius": "C",
         "degrees fahrenheit": "F", "°c": "C", "°f": "F"}

_IMPERIAL = {"in", "inch", "inches", "\"", "ft", "feet", "foot", "'", "yd", "mi", "mile", "miles", "thou", "mil", "mils",
             "lb", "lbs", "lbm", "pound", "pounds", "oz", "lbf", "kip", "kips", "psi", "ksi", "Msi", "msi", "BTU", "btu",
             "Btu", "hp", "HP", "bhp", "mph", "ft/s", "fps", "ft/min", "fpm", "sfm", "sfpm", "in/min", "ipm", "in/s",
             "ips", "gal", "gallon", "gallons", "gpm", "GPM", "cfm", "CFM", "°F", "degF", "F", "fahrenheit"}

_UNIT_KEYS = sorted(list(_U) + list(_TEMP), key=len, reverse=True)
_UNIT_RX = "|".join(re.escape(k) for k in _UNIT_KEYS)
_NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+−]?\.\d+"
_FRAC = r"(?:(\d+)\s+)?(\d+)/(\d+)"
QTY_RX = re.compile(rf"(?<![A-Za-z0-9_.])(?:(?P<frac>{_FRAC})|(?P<num>{_NUM}))\s?(?P<unit>{_UNIT_RX})?(?![A-Za-z0-9²³⁴])")
# 50x100 mm, 50 x 100 x 5 mm, Ø20 mm
DIMS_RX = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)(?:\s*[x×*]\s*(\d+(?:\.\d+)?))?\s*"
                     r"(mm|cm|m|in|inch|inches|\")?(?![A-Za-z])")


@dataclass
class Quantity:
    """Quantity record."""
    value: float          # SI (temperature: kelvin)
    dim: str
    start: int
    end: int
    raw: str
    unit: str = ""
    imperial: bool = False
    delta: Optional[float] = None   # temperature difference in K (for "a 50 °C rise")
    number: float = 0.0             # the number as written


def _to_float(s: str) -> float:
    """Read a number, also one with commas or a typographic minus sign.

    Args:
        s (str): The text.

    Returns:
        float: The number.
    """
    return float(s.replace("−", "-").replace(",", ""))


def unit_info(unit: str) -> Optional[tuple[float, str]]:
    """Find a unit by its spelling: its factor and what it measures.

    Args:
        unit (str): The unit.

    Returns:
        Optional[tuple[float, str]]: A unit by its spelling. None when there is nothing to give.
    """
    if unit in _U:
        return _U[unit]
    if unit in _TEMP:
        return (1.0, "temp")
    low = unit.lower()
    for k, v in _U.items():
        if k.lower() == low:
            return v
    return None


def temp_to_kelvin(x: float, scale: str) -> float:
    """Convert a temperature to kelvin.

    Args:
        x (float): The temperature.
        scale (str): The temperature scale: ``c``, ``f`` or ``k``.

    Returns:
        float: The converted value.
    """
    return x + 273.15 if scale == "C" else (x - 32) * 5 / 9 + 273.15 if scale == "F" else x


def kelvin_to(x: float, scale: str) -> float:
    """Convert kelvin to another scale.

    Args:
        x (float): The temperature in kelvin.
        scale (str): The temperature scale: ``c``, ``f`` or ``k``.

    Returns:
        float: The converted value.
    """
    return x - 273.15 if scale == "C" else (x - 273.15) * 9 / 5 + 32 if scale == "F" else x


def find_quantities(text: str) -> list[Quantity]:
    """Find every number with a unit in a sentence.

    Args:
        text (str): The text to work on.

    Returns:
        list[Quantity]: Every number with a unit in a sentence.
    """
    out: list[Quantity] = []
    text = text or ""
    for m in QTY_RX.finditer(text):
        if m.group("frac"):
            whole = m.group(2)
            if m.group("unit") is None and not whole:
                # a bare "3/4" with no unit is probably not a quantity (dates, ratios)
                pass
            num = (int(whole) if whole else 0) + int(m.group(3)) / int(m.group(4))
        else:
            num = _to_float(m.group("num"))
        unit = m.group("unit") or ""
        # "in" after a number is only inches when it isn't a preposition
        if unit == "in" and re.match(r"\s+(?:the|a|an|total|each|order|my|this|that|it|steel|aluminium|aluminum)\b",
                                    text[m.end():], re.I):
            unit = ""
        if unit in ("'", "\"") and m.end() < len(text) and text[m.end():m.end() + 1].isalpha():
            unit = ""
        end = m.end() if unit else m.start() + len(m.group("frac") or m.group("num"))
        if unit in _TEMP:
            scale = _TEMP[unit]
            out.append(Quantity(temp_to_kelvin(num, scale), "temp", m.start(), end, text[m.start():end], scale,
                                scale == "F", num * (5 / 9 if scale == "F" else 1), num))
            continue
        if unit:
            info = unit_info(unit)
            if info is None:
                continue
            f, dim = info
            out.append(Quantity(num * f, dim, m.start(), end, text[m.start():end], unit, unit in _IMPERIAL, None, num))
        else:
            out.append(Quantity(num, "1", m.start(), end, text[m.start():end], "", False, None, num))
    return out


def find_dims(text: str) -> list[tuple[list[float], int, int, bool]]:
    """'50x100 mm' -> ([0.05, 0.1], start, end, imperial). Unitless defaults to mm.

    Args:
        text (str): The text to work on.

    Returns:
        list[tuple[list[float], int, int, bool]]: The entries, each a ``tuple``.
    """
    out = []
    for m in DIMS_RX.finditer(text or ""):
        unit = m.group(4) or "mm"
        f, _ = _U.get(unit, (1e-3, "L"))
        vals = [float(g) * f for g in m.groups()[:3] if g is not None]
        out.append((vals, m.start(), m.end(), unit in _IMPERIAL))
    return out


def parse_quantity(s, default_unit: str = "") -> Optional[Quantity]:
    """One value: '5 kN' -> Quantity; numbers pass through (with default_unit applied).

    Args:
        s: The text.
        default_unit (str): The unit of numbers without one. Defaults to ``''``.

    Returns:
        Optional[Quantity]: The parsed quantity.
    """
    if s is None:
        return None
    if isinstance(s, (int, float)):
        s = f"{s} {default_unit}".strip()
    qs = find_quantities(str(s))
    if not qs:
        return None
    q = qs[0]
    if q.dim == "1" and default_unit:
        info = unit_info(default_unit)
        if info:
            q = Quantity(q.number * info[0], info[1], q.start, q.end, q.raw, default_unit, default_unit in _IMPERIAL,
                         None, q.number)
    return q


# ---- display ---------------------------------------------------------------------------------------------------------

_SI_DISPLAY = {
    "P": [(1e9, "GPa", 1e9), (1e6, "MPa", 1e5), (1e3, "kPa", 1e2), (1, "Pa", 0)],
    "F": [(1e6, "MN", 1e6), (1e3, "kN", 1e3), (1, "N", 0)],
    "L": [(1, "m", 10), (1e-3, "mm", 1e-6), (1e-6, "µm", 0)],
    "E": [(1e3, "kN·m", 1e4), (1, "N·m", 0)],
    "W": [(1e6, "MW", 1e6), (1e3, "kW", 1e3), (1, "W", 0)],
    "A": [(1, "m²", 1), (1e-6, "mm²", 0)],
    "V": [(1, "m³", 1), (1e-6, "cm³", 1e-6), (1e-9, "mm³", 0)],
    "L4": [(1e-12, "mm⁴", 0)],
    "M": [(1e3, "t", 1e4), (1, "kg", 1), (1e-3, "g", 0)],
    "T": [(3600, "h", 3 * 3600), (60, "min", 180), (1, "s", 1e-3), (1e-3, "ms", 0)],
    "Fl": [(1e3, "kN/m", 1e3), (1, "N/m", 0)],
    "Vel": [(1, "m/s", 0)], "D": [(1, "kg/m³", 0)], "Q": [(1e-3 / 60, "L/min", 0)],
    "mu": [(1, "Pa·s", 0)], "nu": [(1, "m²/s", 0)], "rpm": [(2 * math.pi / 60, "rpm", 0)],
    "ang": [(math.pi / 180, "°", 0)], "f": [(1, "Hz", 0)], "1": [(1, "", 0)], "Acc": [(1, "m/s²", 0)],
    "stiff": [(1e3, "N/mm", 0)], "kth": [(1, "W/m·K", 0)], "h": [(1, "W/m²·K", 0)], "mflow": [(1, "kg/s", 0)],
}
_IMP_DISPLAY = {"P": (6894.757293168, "psi", 6894757.293168, "ksi"), "F": (4.4482216152605, "lbf", None, None),
                "L": (0.0254, "in", None, None), "E": (1.3558179483314, "lbf·ft", None, None),
                "W": (745.69987158227, "hp", None, None), "M": (0.45359237, "lb", None, None),
                "A": (0.0254 ** 2, "in²", None, None), "V": (0.0254 ** 3, "in³", None, None),
                "L4": (0.0254 ** 4, "in⁴", None, None), "Vel": (0.3048, "ft/s", None, None),
                "Fl": (4.4482216152605 / 0.0254, "lbf/in", None, None)}


def sig(x: float, n: int = 4) -> str:
    """Write a number with a sensible count of digits.

    Args:
        x (float): The value.
        n (int): How many digits count. Defaults to ``4``.

    Returns:
        str: A number with a sensible count of digits.
    """
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    mag = math.floor(math.log10(abs(x)))
    if -3 <= mag < 7:
        decimals = max(0, n - 1 - mag)
        s = f"{x:,.{decimals}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{x:.{n - 1}e}"


def fmt(value: float, dim: str, imperial: bool = False, n: int = 4) -> str:
    """Write a quantity with a fitting unit, and in a second system beside it.

    Args:
        value (float): The value to work on.
        dim (str): What the unit measures, such as ``length``.
        imperial (bool): Whether to use feet, pounds and the like. Defaults to ``False``.
        n (int): How many items to return. Defaults to ``4``.

    Returns:
        str: The formatted text.
    """
    if value is None:
        return "n/a"
    if dim == "temp":
        return f"{sig(value - 273.15, n)} °C"
    choices = _SI_DISPLAY.get(dim, [(1, "", 0)])
    f, unit = choices[-1][0], choices[-1][1]
    for factor, u, threshold in choices:
        if abs(value) >= threshold:
            f, unit = factor, u
            break
    text = f"{sig(value / f, n)} {unit}".strip()
    if imperial and dim in _IMP_DISPLAY:
        fi, ui, fbig, ubig = _IMP_DISPLAY[dim]
        if fbig and abs(value) >= fbig:
            fi, ui = fbig, ubig
        text += f" ({sig(value / fi, n)} {ui})"
    return text


def _together(qs: list, text: str) -> Any:
    """Quantities said as one: "5 feet 11 inches", "2 kg 300 g", "1 hour 20 minutes".

    Args:
        qs (list): The quantities, in order.
        text (str): What they stand in.

    Returns:
        Any: Their sum as one quantity; None when they don't belong together.
    """
    import dataclasses
    if len({q.dim for q in qs}) != 1 or qs[0].dim == "temp" or any(b.value >= a.value for a, b in zip(qs, qs[1:])):
        return None
    gap = text
    for q in qs:
        gap = gap.replace(q.raw, " ", 1)
    if re.sub(r"\band\b|[\s,]", "", gap):
        return None
    return dataclasses.replace(qs[0], value=sum(q.value for q in qs), raw=" ".join(q.raw for q in qs))


def convert(text: str) -> Optional[str]:
    """'50 psi to MPa', 'convert 3/8 in to mm', '100 F in C', '2 kN·m to lbf-ft'. None if not a conversion.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: The text. None if ``not m`` or ``not qs``.

    Raises:
        ValueError: If ``dim != q.dim``.
    """
    if len(text or "") > 400:                    # a conversion is short; a long text would be searched from every letter
        return None
    m = re.search(r"(.+)\s+(?:to|in|into|as|->|=)\s+((?:deg(?:rees)?\s+)?[^\s?]+)\s*\??$", (text or "").strip(), re.I)
    if not m:
        return None
    left, target = m.group(1), re.sub(r"^deg(?:rees)?\s+", "°", m.group(2).strip().rstrip("."), flags=re.I)
    target = {"°c": "°C", "°f": "°F", "°k": "K", "celsius": "°C", "fahrenheit": "°F"}.get(target.lower(), target)
    left = re.sub(r"^\s*(?:convert|what(?:'s| is)|how (?:many|much) is)\s+", "", left, flags=re.I)
    qs = [q for q in find_quantities(left) if q.unit]
    if not qs:
        return None
    q = qs[-1]
    if len(qs) > 1:
        q = _together(qs, left) or q
    target_key = next((k for k in _UNIT_KEYS if target == k), None) or \
        next((k for k in _UNIT_KEYS if target.lower() == k.lower()), None)
    if target_key is None:
        target_key = next((k for k in _UNIT_KEYS if target.split()[0] == k), None)
    if target_key is None:
        raise ValueError(f"I don't know the unit '{target}'")
    if q.dim == "temp" or target_key in _TEMP:
        if target_key not in _TEMP or q.dim != "temp":
            raise ValueError("a temperature only converts to another temperature scale")
        out = kelvin_to(q.value, _TEMP[target_key])
        sym = {"C": "°C", "F": "°F", "K": "K"}[_TEMP[target_key]]
        return f"{q.raw} = {sig(out, 5)} {sym} (a change of {q.raw} is {sig(q.delta / (5 / 9 if _TEMP[target_key] == 'F' else 1), 5)} {sym})."
    f, dim = unit_info(target_key)
    if dim != q.dim:
        if {dim, q.dim} == {"F", "M"}:   # kg <-> N under standard gravity, a common ask
            si = q.value * 9.80665 if q.dim == "M" else q.value / 9.80665
            return f"{q.raw} = {sig(si / f, 5)} {target_key} (weight under standard gravity)."
        raise ValueError(f"{q.unit} and {target_key} measure different things")
    return f"{q.raw} = {sig(q.value / f, 5)} {target_key}."
