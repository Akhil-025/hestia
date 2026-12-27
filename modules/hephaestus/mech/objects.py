"""Hephaestus: calculate everything about an object Iris has identified in a photo.

From what Iris saw (part type, material guess, outline size, holes, gear teeth, markings) this builds a part
description, fills what it can from standards (ISO metric threads, deep-groove ball bearing sizes, standard gear
modules), and runs every calculation that applies:

* geometry: volume, surface area, mass and weight in the material, a CAD model (STL + OpenSCAD) of the simplified part
* strength: what it can carry (bolt preload and tightening torque; shaft torque and power; rod tension and buckling;
  plate/bracket bending as a cantilever; tube pressure; gear geometry and tooth strength)
* making it: 3D-print time, filament and cost; CNC stock, material removal, rough machining time and material cost;
  the usual process for that kind of part
* what was assumed, and how to correct it ("it's 6 mm thick", "it's 6061", "20 teeth") so the numbers are redone.

Every number says where its inputs came from (photo, you, markings, a standard, an assumption), because a photo can't
show thickness or alloy and sizes from a photo are approximate.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from . import calcs_mech, calcs_mfg  # noqa: F401  (registers the calculators)
from . import core, geometry as geo, materials as mats, printing as pr

logger = logging.getLogger(__name__)

# ISO 262 coarse pitches (mm)
ISO_COARSE = {1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25, 10: 1.5, 12: 1.75, 14: 2.0,
              16: 2.0, 18: 2.5, 20: 2.5, 22: 2.5, 24: 3.0, 27: 3.0, 30: 3.5, 36: 4.0}
# Deep-groove ball bearings: bore x outer diameter x width (mm), ISO 15 dimension series 160/60/62/63.
BEARINGS = {
    "6000": (10, 26, 8), "6001": (12, 28, 8), "6002": (15, 32, 9), "6003": (17, 35, 10), "6004": (20, 42, 12),
    "6005": (25, 47, 12), "6006": (30, 55, 13), "6007": (35, 62, 14), "6008": (40, 68, 15), "6009": (45, 75, 16),
    "6010": (50, 80, 16),
    "6200": (10, 30, 9), "6201": (12, 32, 10), "6202": (15, 35, 11), "6203": (17, 40, 12), "6204": (20, 47, 14),
    "6205": (25, 52, 15), "6206": (30, 62, 16), "6207": (35, 72, 17), "6208": (40, 80, 18), "6209": (45, 85, 19),
    "6210": (50, 90, 20),
    "6300": (10, 35, 11), "6301": (12, 37, 12), "6302": (15, 42, 13), "6303": (17, 47, 14), "6304": (20, 52, 15),
    "6305": (25, 62, 17), "6306": (30, 72, 19), "6307": (35, 80, 21), "6308": (40, 90, 23), "6309": (45, 100, 25),
    "6310": (50, 110, 27),
    "608": (8, 22, 7), "625": (5, 16, 5), "626": (6, 19, 6), "623": (3, 10, 4), "688": (8, 16, 5),
}
GEAR_MODULES = [0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]

ROUND = {"gear", "washer", "spacer", "pulley", "sprocket", "flange", "bearing", "knob", "coupling"}
LONG_ROUND = {"shaft", "rod", "pin", "bolt", "screw"}
TUBES = {"tube", "pipe"}
FLAT = {"plate", "bracket", "bar", "beam", "pcb", "housing", "3d print", "other", "tool", "none"}

# Rough Indian prices (₹/kg, 2026) and material removal rates of a general-purpose CNC mill (cm³/min). Change them in
# hephaestus.engineering.object_costs if yours differ.
PRICE_PER_KG = {"steel": 90, "stainless": 300, "aluminium": 330, "titanium": 3500, "brass": 650, "copper": 850,
                "bronze": 750, "iron": 80, "magnesium": 900, "nickel": 4500, "polymer": 400, "composite": 2500,
                "ceramic": 600}
MRR = {"steel": 6.0, "stainless": 3.0, "aluminium": 20.0, "titanium": 2.0, "brass": 15.0, "copper": 10.0,
       "bronze": 10.0, "iron": 8.0, "magnesium": 25.0, "nickel": 1.5, "polymer": 30.0, "composite": 5.0, "ceramic": 0.5}

_GENERIC_MATERIAL = [
    (r"stainless|ss ?3\d\d|inox", "304"), (r"alumin(?:i)?um|alloy|anodi[sz]ed|\balu\b", "6061-t6"),
    (r"brass", "brass"), (r"bronze", "bronze"), (r"copper", "copper"), (r"titanium", "ti64"),
    (r"cast iron|iron", "gray-iron"), (r"galvani[sz]ed|zinc[- ]plated|steel|metal|chrome", "s235"),
    (r"\bpla\b|3d print", "pla"), (r"petg", "petg"), (r"\babs\b", "abs"), (r"nylon|polyamide", "pa66"),
    (r"acetal|delrin|pom", "pom"), (r"acrylic|perspex|pmma", "pmma"), (r"plastic|polymer|resin", "abs"),
    (r"carbon fib(?:re|er)|cfrp", "cfrp"), (r"fr-?4|fibreglass|fiberglass|pcb", "gfrp"),
]


def material_from(text: str) -> Optional[mats.Material]:
    """Specific grade if named ('7075'), else the usual grade for a generic word ('aluminium' -> 6061-T6).

    Args:
        text (str): The text to work on.

    Returns:
        Optional[mats.Material]: Specific grade if named ('7075'), else the usual grade for a
            generic word ('aluminium' -> 6061-T6).
    """
    t = text or ""
    m = mats.find(t)
    if m is not None and not re.fullmatch(r"\s*(?:steel|metal|aluminium|aluminum|plastic)\s*", t, re.I):
        return m
    for rx, key in _GENERIC_MATERIAL:
        if re.search(rx, t, re.I):
            return mats.get(key)
    return m


def _family(m: Optional[mats.Material]) -> str:
    """Sort a material into a family such as steel or plastic.

    Args:
        m (Optional[mats.Material]): The material.

    Returns:
        str: The group it belongs to.
    """
    if m is None:
        return "steel"
    n = m.name.lower()
    for fam in ("stainless", "aluminium", "titanium", "brass", "copper", "bronze", "iron", "magnesium"):
        if fam in n:
            return fam
    if "inconel" in n:
        return "nickel"
    if m.category in ("polymer", "composite", "ceramic"):
        return m.category
    return "steel"


@dataclass
class ObjectSpec:
    """Object spec record."""
    name: str = "part"
    part_type: str = "other"
    material: Optional[mats.Material] = None
    material_src: str = "assumed"
    dims: dict = field(default_factory=dict)        # mm: length width thickness diameter bore wall
    src: dict = field(default_factory=dict)         # where each dimension came from
    teeth: Optional[int] = None
    holes: int = 0
    hole_d: Optional[float] = None
    thread: Optional[float] = None                  # nominal metric diameter
    bolt_class: str = "8.8"
    bearing: Optional[str] = None
    markings: str = ""
    photo: str = ""
    scale_known: bool = False
    notes: list = field(default_factory=list)

    def set(self, key: str, value: float, source: str) -> None:
        """Set a size of the part, and note where it came from.

        Args:
            key (str): Lookup key.
            value (float): The value to work on.
            source (str): Where the data came from.
        """
        if value and value > 0:
            self.dims[key] = round(float(value), 3)
            self.src[key] = source

    def d(self, key: str) -> Optional[float]:
        """One dimension of the object.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[float]: One dimension of the object.
        """
        return self.dims.get(key)


# ------------------------------------------------------------------ building the spec
def spec_from_identification(ident: dict) -> ObjectSpec:
    """*ident* is Iris's Identification.to_dict().

    Args:
        ident (dict): *ident* is Iris's Identification.to_dict().

    Returns:
        ObjectSpec: The ``ObjectSpec``.
    """
    meas = ident.get("measurement") or {}
    part = ident.get("part_type") or "other"
    if part == "screw":
        part = "bolt"
    spec = ObjectSpec(name=ident.get("object") or "part", part_type=part, photo=ident.get("path") or "",
                      markings=" ".join(x for x in (ident.get("markings"), ident.get("text")) if x).strip(),
                      teeth=ident.get("teeth"), holes=int(ident.get("holes") or 0))
    mat_text = ident.get("material") or ""
    spec.material = material_from(mat_text) if mat_text and mat_text != "unknown" else None
    spec.material_src = "photo (a guess)" if spec.material else "assumed"
    scale = meas.get("mm_per_px")
    spec.scale_known = bool(scale)
    if scale:
        src = f"photo, scale from {meas.get('scale_from')}"
        L, W, D = meas.get("length_mm"), meas.get("width_mm"), meas.get("diameter_mm")
        if part in ROUND or (meas.get("circularity") or 0) > 0.8 and part not in LONG_ROUND | TUBES:
            spec.set("diameter", D, src)
            holes = meas.get("hole_mm") or []
            if holes:
                spec.set("bore", holes[0], src)
        elif part in LONG_ROUND or part in TUBES:
            spec.set("length", L, src)
            spec.set("diameter", W, src)
        else:
            spec.set("length", L, src)
            spec.set("width", W, src)
            holes = meas.get("hole_mm") or []
            if holes:
                spec.hole_d = holes[0]
    _from_markings(spec)
    return spec


def _from_markings(spec: ObjectSpec) -> None:
    """Build an instance from markings.

    Args:
        spec (ObjectSpec): What the part should look like.
    """
    t = spec.markings or ""
    m = re.search(r"\bM(\d{1,2}(?:\.\d)?)\b", t, re.I)
    if m and float(m.group(1)) in ISO_COARSE:
        spec.thread = float(m.group(1))
        spec.src["thread"] = "markings"
    m = re.search(r"\b(8\.8|10\.9|12\.9|5\.6|4\.6|A2-70|A4-70|A4-80)\b", t, re.I)
    if m:
        spec.bolt_class = m.group(1).upper()
        spec.src["class"] = "markings (head stamp)"
    m = re.search(r"\b(6[0-3]\d{2}|60\d{2}|608|62[356]|688)(?:[- ]?(?:2RS|ZZ|RS|Z|2Z|2RSH|C3))*\b", t, re.I)
    if m and m.group(1) in BEARINGS:
        spec.bearing = m.group(1)
        spec.part_type = "bearing" if spec.part_type in ("other", "none", "spacer", "pulley") else spec.part_type
        b, D, B = BEARINGS[spec.bearing]
        spec.set("bore", b, f"{spec.bearing} standard size")
        spec.set("diameter", D, f"{spec.bearing} standard size")
        spec.set("thickness", B, f"{spec.bearing} standard size")


_NUM = r"(\d+(?:\.\d+)?)\s*(mm|cm|m|in|inch|\")"
_UNIT = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, '"': 25.4}


def apply_text(spec: ObjectSpec, text: str) -> list[str]:
    """Corrections in plain words: '6 mm thick', 'it's 7075', '40 mm across', '20 teeth', 'M10', 'class 10.9'.

    Args:
        spec (ObjectSpec): What the part should look like.
        text (str): The text to work on.

    Returns:
        list[str]: Corrections in plain words: '6 mm thick', 'it's 7075', '40 mm across', '20
            teeth', 'M10', 'class 10.9'.
    """
    t = text or ""
    changed = []
    pats = [
        ("thickness", rf"{_NUM}\s*(?:thick|thickness|deep|tall|high|wide face|face width)|(?:thickness|thick|face width|height)\s*(?:is|of|=|:)?\s*{_NUM}"),
        ("diameter", rf"{_NUM}\s*(?:across|in diameter|diameter|dia|od|outer diameter)|(?:diameter|dia|od|outer diameter)\s*(?:is|of|=|:)?\s*{_NUM}"),
        ("bore", rf"{_NUM}\s*(?:bore|hole|inner diameter|id)\b|(?:bore|hole|inner diameter|\bid)\s*(?:is|of|=|:)?\s*{_NUM}"),
        ("length", rf"{_NUM}\s*(?:long|length)|(?:length|long side)\s*(?:is|of|=|:)?\s*{_NUM}"),
        ("width", rf"{_NUM}\s*(?:wide|width)\b|(?:width|short side)\s*(?:is|of|=|:)?\s*{_NUM}"),
        ("wall", rf"{_NUM}\s*(?:wall)|wall(?: thickness)?\s*(?:is|of|=|:)?\s*{_NUM}"),
    ]
    for key, rx in pats:
        m = re.search(rx, t, re.I)
        if m:
            g = [x for x in m.groups() if x is not None]
            val = float(g[0]) * _UNIT[g[1].lower()]
            old = spec.d(key)
            if key == "diameter" and spec.scale_known is False and spec.part_type not in LONG_ROUND:
                pass
            spec.set(key, val, "you")
            changed.append(f"{key} {val:g} mm" + (f" (was {old:g})" if old else ""))
    m = re.search(r"(\d{1,3})\s*teeth|teeth\s*(?:is|=|:)?\s*(\d{1,3})", t, re.I)
    if m:
        spec.teeth = int(m.group(1) or m.group(2))
        spec.src["teeth"] = "you"
        changed.append(f"{spec.teeth} teeth")
    mat = material_from(t) if re.search(r"made of|it'?s|material|in\s+\w|grade|alloy|\b(?:steel|alumin|brass|bronze|copper|titanium|pla|petg|abs|nylon|delrin|acrylic|stainless|iron|\d{4})\b", t, re.I) else None
    if mat is not None and (spec.material is None or mat.key != spec.material.key):
        spec.material, spec.material_src = mat, "you"
        changed.append(f"material {mat.name}")
    before = (spec.thread, spec.bolt_class, spec.bearing)
    spec.markings = (spec.markings + " " + t).strip()
    _from_markings(spec)
    if (spec.thread, spec.bolt_class, spec.bearing) != before:
        changed.append(" ".join(x for x in (f"M{spec.thread:g}" if spec.thread else "", spec.bolt_class if spec.thread else "",
                                            spec.bearing or "") if x))
    m = re.search(r"\b(?:it'?s|this is|treat it as)\s+an?\s+(gear|bolt|screw|nut|washer|bearing|shaft|rod|pin|pulley|sprocket|"
                  r"spring|bracket|plate|beam|bar|tube|pipe|flange|spacer)\b", t, re.I)
    if m:
        spec.part_type = "bolt" if m.group(1).lower() == "screw" else m.group(1).lower()
        changed.append(f"type {spec.part_type}")
    return changed


# ------------------------------------------------------------------ the analysis
def _nearest(value: float, options) -> float:
    """The option that is closest to a value.

    Args:
        value (float): The value to work on.
        options: Settings.

    Returns:
        float: The option that is closest to a value.
    """
    return min(options, key=lambda o: abs(o - value))


def _scad(spec: ObjectSpec) -> Optional[str]:
    """Write a simple part as an OpenSCAD script.

    Args:
        spec (ObjectSpec): What the part should look like.

    Returns:
        Optional[str]: A simple part as an OpenSCAD script. None when there is nothing to give.
    """
    D, b, t, L, W = (spec.d(k) for k in ("diameter", "bore", "thickness", "length", "width"))
    p = spec.part_type
    if p == "gear" and spec.teeth and D and t:
        from .workshop import _scad_gear
        return _scad_gear(_module(spec), spec.teeth, t, b or 0.0, 20.0)
    if p in ROUND and D and t:
        return (f"$fn=96;\ndifference() {{\n  cylinder(d={D:g}, h={t:g});\n"
                + (f"  translate([0,0,-1]) cylinder(d={b:g}, h={t + 2:g});\n" if b else "") + "}\n")
    if p in LONG_ROUND and D and L:
        return f"$fn=64;\ncylinder(d={D:g}, h={L:g});\n"
    if p in TUBES and D and L:
        w = spec.d("wall") or 0
        return (f"$fn=96;\ndifference() {{\n  cylinder(d={D:g}, h={L:g});\n  translate([0,0,-1]) cylinder(d={D - 2 * w:g}, h={L + 2:g});\n}}\n"
                if w else f"$fn=96;\ncylinder(d={D:g}, h={L:g});\n")
    if L and W and t:
        holes = ""
        if spec.holes and spec.hole_d:
            xs = np.linspace(L / (spec.holes + 1), L - L / (spec.holes + 1), spec.holes)
            holes = "".join(f"  translate([{x:.2f},{W / 2:g},-1]) cylinder(d={spec.hole_d:g}, h={t + 2:g});\n" for x in xs)
        return f"$fn=48;\ndifference() {{\n  cube([{L:g}, {W:g}, {t:g}]);\n{holes}}}\n" if holes else f"cube([{L:g}, {W:g}, {t:g}]);\n"
    return None


def _module(spec: ObjectSpec) -> float:
    """The standard module nearest to a measured gear.

    Args:
        spec (ObjectSpec): What the part should look like.

    Returns:
        float: The standard module nearest to a measured gear.
    """
    D = spec.d("diameter")
    return _nearest(D / (spec.teeth + 2), GEAR_MODULES) if D and spec.teeth else 0.0


def solid(spec: ObjectSpec) -> tuple[Optional[np.ndarray], Optional[float], str]:
    """(triangles for printing estimates, volume mm³, how it was modelled).

    Args:
        spec (ObjectSpec): What the part should look like.

    Returns:
        tuple[Optional[np.ndarray], Optional[float], str]: (triangles for printing estimates, volume
            mm³, how it was modelled).
    """
    D, b, t, L, W = (spec.d(k) for k in ("diameter", "bore", "thickness", "length", "width"))
    p = spec.part_type
    try:
        if p == "gear" and spec.teeth and D and t:
            m = _module(spec)
            tris = geo.spur_gear(m, spec.teeth, t, b or 0.0)
            return tris, geo.mass_properties(tris)["volume"], f"spur gear, module {m:g}, {spec.teeth} teeth"
        if p in ROUND and D and t:
            tris = geo.tube(D, b, t) if b else geo.cylinder(D, t)
            note = "ring" if b else "disc"
            if p == "bearing":
                note = "solid ring the size of the bearing (real bearings are ~70% of that)"
            return tris, geo.mass_properties(tris)["volume"] * (0.7 if p == "bearing" else 1.0), note
        if p in LONG_ROUND and D and L:
            tris = geo.cylinder(D, L)
            return tris, geo.mass_properties(tris)["volume"] * (0.92 if p == "bolt" else 1.0), \
                "cylinder" + (" (threads take ~8% off)" if p == "bolt" else "")
        if p in TUBES and D and L:
            w = spec.d("wall")
            tris = geo.tube(D, D - 2 * w, L) if w and w < D / 2 else geo.cylinder(D, L)
            return tris, geo.mass_properties(tris)["volume"], "tube" if w else "solid bar (wall thickness unknown)"
        if L and W and t:
            tris = geo.box(L, W, t)
            vol = L * W * t - spec.holes * math.pi * (spec.hole_d or 0) ** 2 / 4 * t
            return tris, vol, f"plate {L:g}×{W:g}×{t:g} mm" + (f" with {spec.holes} hole(s)" if spec.holes and spec.hole_d else "")
    except Exception:
        logger.debug("solid model failed", exc_info=True)
    return None, None, ""


def _fmt(x: float, unit: str = "", n: int = 3) -> str:
    """Write a value with its unit.

    Args:
        x (float): The value.
        unit (str): The unit. Defaults to ``''``.
        n (int): How many items to return. Defaults to ``3``.

    Returns:
        str: The formatted text.
    """
    if x is None:
        return "?"
    if x == 0:
        return f"0 {unit}".strip()
    mag = math.floor(math.log10(abs(x)))
    digits = max(0, n - 1 - mag)
    return f"{x:,.{digits}f} {unit}".strip()


def missing(spec: ObjectSpec) -> list[str]:
    """Name what must still be known about an object before it can be calculated.

    Args:
        spec (ObjectSpec): What the part should look like.

    Returns:
        list[str]: What must still be known about an object before it can be calculated.
    """
    p, d = spec.part_type, spec.dims
    if not spec.scale_known and not d:
        return ["one real dimension (\"it's 40 mm across\" / \"120 mm long\")"]
    need = []
    if p in ROUND and "thickness" not in d:
        need.append("its thickness" + (" (face width)" if p == "gear" else ""))
    if p in ROUND and "diameter" not in d:
        need.append("its outside diameter")
    if p in LONG_ROUND and "diameter" not in d and not spec.thread:
        need.append("its diameter")
    if p in TUBES and "wall" not in d:
        need.append("the wall thickness")
    if p in FLAT and "thickness" not in d:
        need.append("its thickness")
    if p == "gear" and not spec.teeth:
        need.append("the number of teeth")
    return need


def analyse(spec: ObjectSpec, out_dir: Optional[Path] = None, print_base: Optional[pr.PrintSettings] = None,
            costs: Optional[dict] = None) -> dict:
    """Everything Hephaestus can work out about *spec*. Returns {'text', 'data', 'files', 'missing'}.

    Args:
        spec (ObjectSpec): What the part should look like.
        out_dir (Optional[Path]): Path of the out folder. Optional.
        print_base (Optional[pr.PrintSettings]): The print settings to start from. Optional.
        costs (Optional[dict]): What material and machine time cost. Optional.

    Returns:
        dict: A dictionary with ``text``, ``data``, ``files`` and ``missing``.
    """
    prices = {**PRICE_PER_KG, **((costs or {}).get("price_per_kg") or {})}
    rates = {**MRR, **((costs or {}).get("removal_cm3_per_min") or {})}
    mat = spec.material or mats.get("s235")
    assumed_mat = spec.material is None
    fam = _family(mat)
    sy = (mat.yield_ or mat.uts * 0.6) / 1e6          # MPa = N/mm²
    out: list[str] = []
    data: dict = {"part_type": spec.part_type, "material": mat.name, "dims_mm": dict(spec.dims), "sources": dict(spec.src)}
    files: list[str] = []
    p = spec.part_type
    SF = 2.0

    # --- what it is, as Hephaestus understands it
    dims_txt = ", ".join(f"{k} {v:g} mm ({spec.src.get(k, '?')})" for k, v in spec.dims.items())
    out.append(f"**{spec.name}** treated as a {p}, {mat.name}" + (" (assumed: tell me the material)" if assumed_mat
                                                                  else f" ({spec.material_src})")
               + (f"; {dims_txt}" if dims_txt else "") + ".")

    # --- standard parts identified by their markings or size
    if p == "bearing" and spec.bearing:
        b, D, B = BEARINGS[spec.bearing]
        out.append(f"Bearing {spec.bearing}: deep-groove ball bearing, bore {b} mm, outside {D} mm, width {B} mm. "
                   "For its life in hours I need the dynamic load rating C from the maker's catalogue (it's printed in "
                   "their tables) and your load and speed: \"bearing life C 13.5 kN, 1 kN at 1450 rpm\".")
        data["bearing"] = {"designation": spec.bearing, "bore": b, "od": D, "width": B}
    elif p == "bearing" and spec.d("bore") and spec.d("diameter"):
        bore, od = spec.d("bore"), spec.d("diameter")
        best = min(BEARINGS.items(), key=lambda kv: abs(kv[1][0] - bore) / bore + abs(kv[1][1] - od) / od)
        out.append(f"From its size it's probably a {best[0]} ({best[1][0]}×{best[1][1]}×{best[1][2]} mm); "
                   "check the number on the shield.")
        data["bearing_guess"] = best[0]

    if p in ("bolt", "nut"):
        d = spec.thread
        if d is None and spec.d("diameter"):
            d = _nearest(spec.d("diameter"), ISO_COARSE)
            spec.thread, spec.src["thread"] = d, f"nearest ISO size to the measured {spec.d('diameter'):g} mm"
        if d:
            o = core.solve(f"M{d:g} bolt class {spec.bolt_class}")
            if o and not o.clarify:
                out.append(f"Thread M{d:g}×{ISO_COARSE[d]:g} ({spec.src.get('thread', '')}): " + o.text)
                data["bolt"] = o.data
            o = core.solve(f"tap drill for M{d:g}")
            if o and not o.clarify:
                out.append(o.text)

    if p == "gear" and spec.teeth and spec.d("diameter"):
        m_exact = spec.d("diameter") / (spec.teeth + 2)
        m = _nearest(m_exact, GEAR_MODULES)
        face = spec.d("thickness")
        txt = f"spur gear module {m:g}, {spec.teeth} teeth" + (f", face width {face:g} mm" if face else "") + f", {mat.name}"
        o = core.solve(txt)
        out.append(f"Gear: tip Ø{spec.d('diameter'):g} mm with {spec.teeth} teeth gives module {m_exact:.2f}, so standard "
                   f"module {m:g}. " + (o.text if o and not o.clarify else ""))
        if face:
            # Lewis bending: allowable tangential force at the pitch line, Y ~ 0.154 - 0.912/z (20° full depth)
            Y = max(0.2, 0.484 - 2.87 / spec.teeth) if spec.teeth > 12 else 0.245
            Ft = (sy / SF) * face * m * Y          # N (MPa·mm·mm)
            T = Ft * (m * spec.teeth / 2) / 1000    # N·m
            out.append(f"Tooth strength (Lewis, safety factor {SF:g}, slow speed): about {_fmt(Ft, 'N')} at the pitch line, "
                       f"so {_fmt(T, 'N·m')} of torque; {_fmt(T * 1450 * 2 * math.pi / 60 / 1000, 'kW')} at 1450 rpm.")
            data["gear"] = {"module": m, "teeth": spec.teeth, "pitch_d": m * spec.teeth, "Ft_allow_N": Ft, "T_allow_Nm": T}

    if p in ("shaft", "rod", "pin") and spec.d("diameter"):
        d = spec.d("diameter")
        A = math.pi * d * d / 4
        J = math.pi * d ** 4 / 32
        I = math.pi * d ** 4 / 64
        T = (sy / 2 / SF) * J / (d / 2) / 1000                       # N·m (Tresca shear yield)
        F = sy * A / SF                                               # N
        out.append(f"Ø{d:g} mm in {mat.name}, safety factor {SF:g}: carries {_fmt(T, 'N·m')} of torque "
                   f"({_fmt(T * 1450 * 2 * math.pi / 60 / 1000, 'kW')} at 1450 rpm, {_fmt(T * 3000 * 2 * math.pi / 60 / 1000, 'kW')} "
                   f"at 3000 rpm) and {_fmt(F / 1000, 'kN')} in tension.")
        L = spec.d("length")
        if L:
            Pcr = math.pi ** 2 * mat.E * 1e-6 * I / L ** 2           # N (E in MPa)
            out.append(f"As a {L:g} mm strut with pinned ends it buckles at {_fmt(Pcr / 1000, 'kN')} "
                       f"(compression limit {_fmt(min(Pcr, sy * A) / SF / 1000, 'kN')} with SF {SF:g}).")
            data["rod"] = {"torque_Nm": T, "tension_N": F, "buckling_N": Pcr}
        else:
            data["rod"] = {"torque_Nm": T, "tension_N": F}

    if p in TUBES and spec.d("diameter") and spec.d("wall"):
        D, w = spec.d("diameter"), spec.d("wall")
        P = 2 * sy * w / D                                           # MPa, Barlow at yield
        out.append(f"Tube Ø{D:g}×{w:g} mm wall: yields at about {_fmt(P * 10, 'bar')} internal pressure (Barlow), "
                   f"so {_fmt(P * 10 / 3, 'bar')} working with a factor of 3.")
        data["tube"] = {"yield_pressure_bar": P * 10}

    if p in ("plate", "bracket", "bar", "beam", "pcb") and spec.d("length") and spec.d("width") and spec.d("thickness"):
        L, W, t = spec.d("length"), spec.d("width"), spec.d("thickness")
        Z = W * t * t / 6
        F_tip = (sy / SF) * Z / L
        net = (W - (spec.hole_d or 0)) * t
        out.append(f"Bending (flat, as a {L:g} mm cantilever, SF {SF:g}): about {_fmt(F_tip, 'N')} at the free end; "
                   f"standing on edge it's {_fmt(F_tip * W / t, 'N')}. Pulled in line: {_fmt(sy * net / SF / 1000, 'kN')}"
                   + (" through the net section at a hole" if spec.hole_d else "") + ".")
        o = core.solve(f"cantilever {L:g} mm long, 100 N at the tip, {W:g}x{t:g} mm {mat.name}")
        if o and not o.clarify:
            out.append("Per 100 N at the tip: " + o.text)
        data["plate"] = {"tip_load_flat_N": F_tip, "tension_N": sy * net / SF}

    if p in ("washer", "spacer") and spec.d("diameter"):
        D, b = spec.d("diameter"), spec.d("bore") or 0
        A = math.pi * (D * D - b * b) / 4
        out.append(f"Clamp load it takes before yielding: {_fmt(sy * A / SF / 1000, 'kN')} (SF {SF:g}).")

    # --- geometry, mass
    tris, vol, how = solid(spec)
    if vol:
        mass = vol * 1e-9 * mat.density
        area = geo.mass_properties(tris)["area"] if tris is not None else None
        out.append(f"Volume {_fmt(vol / 1000, 'cm³')}" + (f", surface {_fmt(area / 100, 'cm²')}" if area else "")
                   + f"; mass {_fmt(mass * 1000, 'g')} in {mat.name} ({_fmt(mass * 9.81, 'N')} weight). Modelled as {how}.")
        data.update(volume_mm3=vol, mass_kg=mass, area_mm2=area)
        # other materials, for comparison
        alts = [m for m in (mats.get("6061-t6"), mats.get("s235"), mats.get("304"), mats.get("petg")) if m and m.key != mat.key]
        out.append("Same part in " + ", ".join(f"{m.name.split(',')[0]}: {_fmt(vol * 1e-9 * m.density * 1000, 'g')}" for m in alts[:3]) + ".")
    # --- making it
    standard = p in ("bearing", "bolt", "nut", "washer") or (p == "bolt" and spec.thread)
    if standard and vol:
        what = (f"{spec.bearing} bearing" if spec.bearing else
                f"M{spec.thread:g} {'bolt' if p == 'bolt' else p} class {spec.bolt_class}" if spec.thread and p in ("bolt", "nut")
                else p)
        out.append(f"It's a standard part: buy it ({what}) rather than make it; a printed or machined copy won't match "
                   "the original's heat treatment or precision.")
    if tris is not None and vol and not standard:
        base = print_base or pr.PrintSettings()
        fil = pr.filament("petg") if spec.part_type not in ("knob", "3d print") else pr.filament("pla")
        try:
            est = pr.estimate(tris, base, fil)
            out.append(f"3D print in {est['filament']} ({int(base.infill * 100)}% infill, {base.layer:g} mm layers): "
                       f"{pr.fmt_time(est['time_s'])}, {_fmt(est['mass_g'], 'g')} of filament, about "
                       f"{'₹' if est['currency'] == 'INR' else est['currency'] + ' '}{est['cost']:.0f}."
                       + (" " + "; ".join(est["warnings"][:2]) + "." if est["warnings"] else ""))
            data["print"] = {k: est[k] for k in ("time_s", "mass_g", "cost", "filament_m")}
        except Exception:
            logger.debug("print estimate failed", exc_info=True)
        mp = geo.mass_properties(tris)
        sx, sy_, sz = mp["size"]
        if p in ROUND | LONG_ROUND | TUBES:
            stock_d = math.ceil((max(sx, sy_) + 3) / 5) * 5
            stock_l = (sz if p in ROUND else max(sx, sy_, sz)) + 5
            stock_v = math.pi * stock_d ** 2 / 4 * stock_l
            stock = f"Ø{stock_d:g} mm round bar, {stock_l:.0f} mm long"
            process = "a lathe (turning, then drill/bore" + (", hob or print the teeth" if p == "gear" else "") + ")"
        else:
            dims = sorted([sx, sy_, sz])
            stock_v = (dims[0] + 2) * (dims[1] + 6) * (dims[2] + 6)
            stock = f"{dims[0] + 2:.0f} mm plate, {dims[2] + 6:.0f}×{dims[1] + 6:.0f} mm"
            process = "laser, waterjet or plasma cutting then drilling" if dims[0] <= 12 else "milling"
        removal = max(0.0, stock_v - vol)
        mins = removal / 1000 / rates.get(fam, 6.0)
        stock_mass = stock_v * 1e-9 * mat.density
        cost = stock_mass * prices.get(fam, 100)
        out.append(f"To make it in metal: usually {process}. Stock {stock} ({_fmt(stock_mass, 'kg')}, about ₹{cost:.0f} of "
                   f"material); {_fmt(removal / 1000, 'cm³')} to remove, roughly {mins:.0f} min of cutting on a CNC "
                   f"(rough figures).")
        data["machining"] = {"stock": stock, "stock_kg": stock_mass, "material_cost": cost, "removal_cm3": removal / 1000,
                             "minutes": mins}
    # --- CAD files
    scad = _scad(spec)
    if out_dir is not None and (scad or tris is not None):
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^\w\-]+", "_", spec.name.lower()).strip("_")[:40] or "part"
        from .toolchain import unique_path
        if tris is not None:
            stl = unique_path(out_dir / f"{slug}.stl")
            geo.save_stl(tris, stl, slug)
            files.append(str(stl))
        if scad:
            sp = unique_path(out_dir / f"{slug}.scad")
            sp.write_text(f"// {spec.name}: simplified model from a photo, by Hestia\n" + scad, encoding="utf-8")
            files.append(str(sp))
        out.append("CAD: " + ", ".join(files) + " (simplified: check it against the real part).")
    need = missing(spec)
    if need:
        out.append("To finish the numbers I need " + " and ".join(need) + ". Say it like \"it's 6 mm thick\".")
    assumed = [k for k, v in spec.src.items() if str(v).startswith("photo")]
    if assumed or assumed_mat:
        out.append("Assumed: " + ", ".join(([f"{k} measured from the photo (±5-10%)" for k in assumed])
                                           + (["structural steel"] if assumed_mat else [])) + ". Correct me and I'll redo everything.")
    return {"text": "\n".join(out), "data": data, "files": files, "missing": need}


# ------------------------------------------------------------------ the last object, shared by Iris and Hephaestus
_STATE: dict = {"spec": None, "out_dir": None, "print_base": None, "costs": None}


def configure(out_dir: Optional[Path] = None, print_base: Optional[pr.PrintSettings] = None, costs: Optional[dict] = None) -> None:
    """Set where results are saved and what printing costs.

    Args:
        out_dir (Optional[Path]): Path of the out folder. Optional.
        print_base (Optional[pr.PrintSettings]): The print settings to start from. Optional.
        costs (Optional[dict]): What material and machine time cost. Optional.
    """
    if out_dir is not None:
        _STATE["out_dir"] = Path(out_dir)
    if print_base is not None:
        _STATE["print_base"] = print_base
    if costs is not None:
        _STATE["costs"] = costs


def remember(spec: ObjectSpec) -> None:
    """Remember the object that is being talked about.

    Args:
        spec (ObjectSpec): What the part should look like.
    """
    _STATE["spec"] = spec


def last() -> Optional[ObjectSpec]:
    """The object that was talked about last.

    Returns:
        Optional[ObjectSpec]: The object that was talked about last.
    """
    return _STATE["spec"]


def _configure_from_file(path: str = "config/laptop_config.yaml") -> None:
    """When Iris asks before Hephaestus has, use Hephaestus's engineering settings (printer, prices, output folder).

    Args:
        path (str): Filesystem path to work on. Defaults to ``'config/laptop_config.yaml'``.
    """
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            eng = (((yaml.safe_load(f) or {}).get("hephaestus") or {}).get("engineering")) or {}
    except Exception:
        eng = {}
    from .workshop import Workshop
    w = Workshop(eng)
    configure(w.output_dir / "objects", w.print_base, eng.get("object_costs"))


def run(spec: ObjectSpec) -> dict:
    """Work out everything that can be known about an object.

    Args:
        spec (ObjectSpec): What the part should look like.

    Returns:
        dict: A dictionary with the details.
    """
    if _STATE["out_dir"] is None:
        _configure_from_file()
    out_dir = _STATE["out_dir"] or Path("data/engineering/objects")
    return analyse(spec, out_dir, _STATE["print_base"], _STATE["costs"])
