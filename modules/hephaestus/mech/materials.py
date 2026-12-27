"""
Engineering materials: typical room-temperature properties, lookup by name, and selection by requirement.

Values are typical handbook figures (MatWeb / ASM / supplier datasheets). They are good for first-pass design;
use your supplier's certified values for anything that matters. ``yield_`` is None for brittle materials.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Material:
    """Material record."""
    key: str
    name: str
    category: str            # metal | polymer | composite | ceramic
    density: float           # kg/m3
    E: float                 # Pa
    nu: float
    yield_: Optional[float]  # Pa
    uts: float               # Pa
    alpha: float             # 1/K
    k: float                 # W/m K
    cp: float                # J/kg K
    max_temp_c: float        # rough continuous service limit
    aliases: tuple = ()
    note: str = ""

    @property
    def G(self) -> float:
        """The shear modulus.

        Returns:
            float: The shear modulus.
        """
        return self.E / (2 * (1 + self.nu))


def _m(key, name, cat, rho, E_gpa, nu, sy, su, alpha_u, k, cp, tmax, aliases="", note=""):
    """Write a material of the table in basic units.

    Args:
        key: Lookup key.
        name: Name to use.
        cat: The group of the material, such as steel.
        rho: The density in kilograms per cubic metre.
        E_gpa: Young's modulus in GPa.
        nu: How much it gets thinner when stretched (Poisson's ratio).
        sy: The load at which it bends for good, in MPa.
        su: The load at which it breaks, in MPa.
        alpha_u: Thermal expansion in micrometres per metre and kelvin.
        k: How many items to return.
        cp: The heat it stores, in joules per kilogram and kelvin.
        tmax: The highest temperature at which it can be used, in degrees Celsius.
        aliases (str): Other names of the material. Defaults to ``''``.
        note (str): Note text. Defaults to ``''``.

    Returns:
        A material of the table in basic units.
    """
    return Material(key, name, cat, rho, E_gpa * 1e9, nu, sy * 1e6 if sy else None, su * 1e6, alpha_u * 1e-6, k, cp,
                    tmax, tuple(a for a in aliases.split("|") if a), note)


MATERIALS: list[Material] = [
    _m("s235", "Structural steel S235", "metal", 7850, 210, 0.30, 235, 360, 12, 50, 470, 350, "s235jr|mild steel|steel|a36|astm a36|structural steel|fe410"),
    _m("s355", "Structural steel S355", "metal", 7850, 210, 0.30, 355, 510, 12, 50, 470, 350, "s355jr|e350|high strength structural steel"),
    _m("1018", "AISI 1018 steel, cold drawn", "metal", 7870, 205, 0.29, 370, 440, 11.5, 51.9, 486, 350, "aisi 1018|c15|en32|1018 steel"),
    _m("1045", "AISI 1045 steel, cold drawn", "metal", 7870, 206, 0.29, 530, 625, 11.2, 49.8, 486, 350, "aisi 1045|c45|en8|ck45|1045 steel|medium carbon steel"),
    _m("4140", "AISI 4140 steel, quenched & tempered", "metal", 7850, 205, 0.29, 655, 1020, 12.3, 42.6, 473, 400, "aisi 4140|42crmo4|en19|chromoly|cr-mo steel|alloy steel"),
    _m("304", "Stainless steel 304", "metal", 8000, 193, 0.29, 215, 505, 17.3, 16.2, 500, 870, "ss304|ss 304|aisi 304|stainless|stainless steel|1.4301|18-8"),
    _m("316", "Stainless steel 316", "metal", 8000, 193, 0.30, 205, 515, 16.0, 16.3, 500, 870, "ss316|ss 316|aisi 316|marine stainless|1.4401|316l"),
    _m("17-4ph", "Stainless 17-4 PH (H1025)", "metal", 7800, 197, 0.27, 1000, 1070, 10.8, 18.3, 460, 315, "17-4|17-4 ph|630"),
    _m("6061-t6", "Aluminium 6061-T6", "metal", 2700, 68.9, 0.33, 276, 310, 23.6, 167, 896, 150, "6061|al 6061|aluminium|aluminum|al|alu|6061 t6|aluminium 6061|aluminum 6061"),
    _m("7075-t6", "Aluminium 7075-T6", "metal", 2810, 71.7, 0.33, 503, 572, 23.6, 130, 960, 120, "7075|al 7075|aircraft aluminium|aluminum 7075|aluminium 7075"),
    _m("5052-h32", "Aluminium 5052-H32", "metal", 2680, 70.3, 0.33, 193, 228, 23.8, 138, 880, 150, "5052|al 5052|sheet aluminium|aluminum 5052"),
    _m("6082-t6", "Aluminium 6082-T6", "metal", 2700, 70, 0.33, 260, 310, 24, 170, 900, 150, "6082|al 6082|he30|aluminium 6082"),
    _m("ti64", "Titanium Ti-6Al-4V", "metal", 4430, 113.8, 0.342, 880, 950, 8.6, 6.7, 526, 400, "ti-6al-4v|ti6al4v|titanium|grade 5 titanium|ti grade 5"),
    _m("brass", "Brass C360 (free-cutting)", "metal", 8500, 97, 0.31, 310, 385, 20.5, 115, 380, 200, "c360|brass c360|free cutting brass"),
    _m("copper", "Copper C110", "metal", 8890, 115, 0.33, 69, 220, 17, 388, 385, 200, "c110|etp copper"),
    _m("bronze", "Bronze C932 (bearing bronze)", "metal", 8930, 100, 0.34, 125, 240, 18, 58, 380, 200, "c932|sae 660|bearing bronze|phosphor bronze"),
    _m("gray-iron", "Grey cast iron (class 30)", "metal", 7200, 100, 0.26, None, 214, 11, 52, 490, 350, "cast iron|grey iron|gray iron|fg260", "brittle: no yield point; design on UTS with a high safety factor"),
    _m("ductile-iron", "Ductile iron 65-45-12", "metal", 7100, 169, 0.29, 310, 448, 11, 36, 506, 350, "ductile iron|sg iron|nodular iron|en-gjs-450"),
    _m("az31b", "Magnesium AZ31B", "metal", 1770, 45, 0.35, 200, 260, 26, 96, 1000, 120, "magnesium|mg az31"),
    _m("inconel718", "Inconel 718", "metal", 8190, 200, 0.29, 1035, 1240, 13, 11.4, 435, 650, "inconel|in718|nickel superalloy"),
    _m("tool-steel-d2", "Tool steel D2 (hardened 60 HRC)", "metal", 7700, 210, 0.29, 1650, 1900, 10.4, 20, 460, 425, "d2|tool steel|1.2379"),
    _m("pla", "PLA", "polymer", 1240, 3.5, 0.36, 55, 60, 68, 0.13, 1800, 50, "polylactic acid|pla+", "softens around 55-60 °C"),
    _m("abs", "ABS", "polymer", 1040, 2.2, 0.35, 40, 44, 90, 0.17, 1400, 85, "acrylonitrile butadiene styrene"),
    _m("petg", "PETG", "polymer", 1270, 2.0, 0.38, 50, 53, 68, 0.2, 1200, 70, "pet-g|polyethylene terephthalate glycol"),
    _m("asa", "ASA", "polymer", 1070, 2.0, 0.35, 45, 48, 95, 0.17, 1300, 90, "acrylonitrile styrene acrylate"),
    _m("pa66", "Nylon PA66 (dry)", "polymer", 1140, 3.0, 0.39, 82, 85, 80, 0.25, 1700, 100, "nylon|pa66|nylon 66|pa6|nylon 6|polyamide", "absorbs moisture: strength and stiffness drop ~30% when wet"),
    _m("pc", "Polycarbonate", "polymer", 1200, 2.4, 0.37, 62, 66, 68, 0.2, 1200, 120, "polycarbonate|lexan|makrolon"),
    _m("pom", "Acetal POM (Delrin)", "polymer", 1410, 3.1, 0.35, 69, 70, 110, 0.31, 1500, 100, "delrin|acetal|polyoxymethylene"),
    _m("peek", "PEEK", "polymer", 1300, 3.6, 0.40, 100, 100, 47, 0.25, 1340, 250, "polyether ether ketone"),
    _m("hdpe", "HDPE", "polymer", 950, 1.0, 0.46, 26, 30, 120, 0.48, 1900, 80, "polyethylene|high density polyethylene"),
    _m("pp", "Polypropylene", "polymer", 905, 1.5, 0.42, 33, 35, 100, 0.22, 1920, 100, "polypropylene"),
    _m("ptfe", "PTFE (Teflon)", "polymer", 2200, 0.5, 0.46, 10, 25, 120, 0.25, 1000, 260, "teflon"),
    _m("pmma", "Acrylic PMMA", "polymer", 1180, 3.0, 0.37, 65, 70, 75, 0.19, 1470, 80, "acrylic|perspex|plexiglass|pmma"),
    _m("tpu", "TPU 95A", "polymer", 1210, 0.026, 0.48, 8, 35, 150, 0.2, 1800, 80, "flexible|ninjaflex"),
    _m("cfrp", "CFRP, quasi-isotropic laminate", "composite", 1600, 70, 0.30, None, 600, 2, 5, 1100, 120, "carbon fibre|carbon fiber|cfrp", "laminate values depend strongly on layup; brittle"),
    _m("gfrp", "GFRP (FR4-like glass/epoxy)", "composite", 1850, 22, 0.15, None, 300, 14, 0.3, 1100, 130, "fiberglass|fibreglass|glass fibre|fr4|g10", "brittle"),
    _m("alumina", "Alumina 96%", "ceramic", 3720, 300, 0.21, None, 260, 8.2, 24, 880, 1500, "al2o3|ceramic", "brittle; strength quoted is flexural"),
]

_BY_NAME: dict[str, Material] = {}
for _mat in MATERIALS:
    for _n in (_mat.key, _mat.name.lower(), *_mat.aliases):
        _BY_NAME.setdefault(_n.lower(), _mat)


_GENERIC = {"steel", "aluminium", "aluminum", "al", "alu", "stainless", "stainless steel", "cast iron", "titanium",
            "brass", "copper", "nylon", "ceramic", "fiberglass", "fibreglass", "carbon fibre", "carbon fiber", "mild steel",
            "alloy steel", "tool steel", "structural steel", "polyethylene", "magnesium", "bronze", "acrylic", "flexible"}


def find(text: str) -> Optional[Material]:
    """The material named in *text*. A specific grade ('4140', '7075', 'ss316') beats a generic word ('steel'),
    then the longer name wins.

    Args:
        text (str): The material named in *text*.

    Returns:
        Optional[Material]: The material named in *text*.
    """
    t = " " + re.sub(r"[_,;()]", " ", (text or "").lower()) + " "
    best, best_score = None, -1.0
    for name, mat in _BY_NAME.items():
        score = len(name) + (0 if name in _GENERIC else 100)
        if score <= best_score:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", t):
            best, best_score = mat, score
    return best


def get(key: str) -> Optional[Material]:
    """Find a material by one of its names.

    Args:
        key (str): Lookup key.

    Returns:
        Optional[Material]: A material by one of its names.
    """
    return _BY_NAME.get((key or "").lower())


def describe(m: Material) -> str:
    """Say the main values of a material.

    Args:
        m (Material): The material.

    Returns:
        str: The text.
    """
    from .units import fmt
    parts = [f"{m.name}: density {m.density:,.0f} kg/m³", f"E {m.E / 1e9:g} GPa", f"ν {m.nu}"]
    parts.append(f"yield {m.yield_ / 1e6:g} MPa" if m.yield_ else "no yield point")
    parts += [f"UTS {m.uts / 1e6:g} MPa", f"thermal expansion {m.alpha * 1e6:g} µm/m·K",
              f"conductivity {m.k:g} W/m·K", f"max service ~{m.max_temp_c:g} °C"]
    text = ", ".join(parts) + "."
    if m.yield_:
        text += f" Specific strength {m.yield_ / m.density / 1e3:.0f} kN·m/kg, specific stiffness {m.E / m.density / 1e6:.1f} MN·m/kg."
    if m.note:
        text += f" Note: {m.note}."
    return text


_PROPS = {"yield": ("yield_", 1e6), "strength": ("yield_", 1e6), "uts": ("uts", 1e6), "tensile": ("uts", 1e6),
          "density": ("density", 1), "weight": ("density", 1), "stiffness": ("E", 1e9), "modulus": ("E", 1e9),
          "e": ("E", 1e9), "temperature": ("max_temp_c", 1), "temp": ("max_temp_c", 1), "conductivity": ("k", 1),
          "expansion": ("alpha", 1e-6)}


def select(text: str, top: int = 5) -> tuple[list[Material], str]:
    """'lightest metal with yield over 300 MPa', 'stiffest polymer', 'best strength to weight above 150 °C'.

    Args:
        text (str): The text to work on.
        top (int): How many to name. Defaults to ``5``.

    Returns:
        tuple[list[Material], str]: The values, in a fixed order: ``list[Material]``, ``str``.
    """
    t = (text or "").lower()
    cands = list(MATERIALS)
    for cat, words in (("metal", r"\bmetals?\b"), ("polymer", r"\b(?:polymers?|plastics?|filaments?)\b"),
                       ("composite", r"\bcomposites?\b"), ("ceramic", r"\bceramics?\b")):
        if re.search(words, t):
            cands = [m for m in cands if m.category == cat]
    criteria = []
    for m in re.finditer(r"(yield|strength|uts|tensile|density|stiffness|modulus|temperature|temp|conductivity|"
                         r"expansion)[^0-9<>]{0,20}?(>=|<=|>|<|over|above|at least|more than|under|below|less than|"
                         r"at most|up to)\s*([\d.]+)", t):
        attr, scale = _PROPS[m.group(1)]
        op = m.group(2)
        val = float(m.group(3)) * scale
        ge = op in (">", ">=", "over", "above", "at least", "more than")
        criteria.append((attr, ge, val, m.group(0)))
    m2 = re.search(r"(?:above|over|at|up to|withstand)\s*([\d.]+)\s*(?:°?c|deg)", t)
    if m2 and not any(c[0] == "max_temp_c" for c in criteria):
        criteria.append(("max_temp_c", True, float(m2.group(1)), m2.group(0)))
    for attr, ge, val, _ in criteria:
        cands = [m for m in cands if getattr(m, attr) is not None and (getattr(m, attr) >= val if ge else getattr(m, attr) <= val)]
    if re.search(r"strength[- ]to[- ]weight|specific strength", t):
        key, label = (lambda m: (m.yield_ or m.uts) / m.density), "strength-to-weight"
    elif re.search(r"stiffness[- ]to[- ]weight|specific stiffness|stiff and light", t):
        key, label = (lambda m: m.E / m.density), "stiffness-to-weight"
    elif re.search(r"lightest|lowest density|light", t):
        key, label = (lambda m: -m.density), "lowest density"
    elif re.search(r"stiffest|highest modulus|stiff", t):
        key, label = (lambda m: m.E), "stiffness"
    elif re.search(r"strongest|highest (?:yield|strength)|strong", t):
        key, label = (lambda m: m.yield_ or m.uts), "strength"
    elif re.search(r"heat|hot|temperature", t):
        key, label = (lambda m: m.max_temp_c), "temperature resistance"
    elif re.search(r"conduct", t):
        key, label = (lambda m: m.k), "thermal conductivity"
    else:
        key, label = (lambda m: (m.yield_ or m.uts) / m.density), "strength-to-weight"
    cands.sort(key=key, reverse=True)
    return cands[:top], label
