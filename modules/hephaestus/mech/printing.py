"""
3D printing: filament guide and choice by requirement, print estimate straight from an STL (layer-by-layer slice:
filament, weight, cost, time, supports, bed fit, adhesion risk), G-code analysis (time, filament, layers, temperatures,
bounds, problems), and slicing through PrusaSlicer / SuperSlicer when one is installed.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import geometry as geo


@dataclass(frozen=True)
class Filament:
    """Filament record."""
    name: str
    nozzle: tuple
    bed: tuple
    density: float          # g/cm3
    enclosure: str
    fan: str
    notes: str
    max_use_c: int


FILAMENTS = {
    "pla": Filament("PLA", (195, 220), (50, 60), 1.24, "no", "100%", "easiest to print, stiff, crisp detail; creeps and softens above ~55 °C, so not for cars or hot rooms", 50),
    "petg": Filament("PETG", (230, 250), (70, 85), 1.27, "no", "30-50%", "tough, a little flexible, chemical- and moisture-resistant; strings; bonds too well to bare PEI (use glue stick as a release)", 70),
    "abs": Filament("ABS", (230, 260), (95, 110), 1.04, "yes", "off", "heat-resistant and machinable/acetone-smoothable; warps and cracks without an enclosure; ventilate the fumes", 85),
    "asa": Filament("ASA", (240, 260), (90, 110), 1.07, "yes", "0-30%", "ABS-like but UV-stable: the choice for outdoor parts", 90),
    "tpu": Filament("TPU 95A", (210, 235), (40, 60), 1.21, "no", "50-100%", "flexible and abrasion-resistant; print slowly (15-30 mm/s), direct drive strongly preferred, little or no retraction", 80),
    "nylon": Filament("Nylon (PA)", (250, 275), (70, 90), 1.14, "yes", "off", "very tough, low friction, good for gears and hinges; dry it before printing (70 °C, 6 h+); prints best on garolite", 100),
    "pc": Filament("Polycarbonate", (260, 310), (100, 120), 1.20, "yes", "off", "strong and heat-resistant to ~110 °C; needs a hot enclosure and an all-metal hotend", 115),
    "pa-cf": Filament("Carbon-fibre nylon (PA-CF)", (260, 290), (80, 100), 1.20, "yes", "off", "stiff, dimensionally stable, matte; abrasive: needs a hardened steel nozzle; dry before use", 130),
    "petg-cf": Filament("PETG-CF", (240, 260), (70, 85), 1.30, "no", "30%", "stiffer PETG with a matte finish; hardened nozzle", 75),
    "pla-cf": Filament("PLA-CF", (210, 230), (55, 65), 1.29, "no", "100%", "stiff, matte PLA; hardened nozzle; brittle", 55),
    "peek": Filament("PEEK", (370, 410), (120, 150), 1.30, "heated chamber", "off", "industrial: chemical- and heat-proof (250 °C), needs a high-temperature printer", 250),
    "hips": Filament("HIPS", (230, 245), (95, 110), 1.04, "yes", "off", "dissolvable support for ABS (limonene)", 85),
    "pva": Filament("PVA", (190, 210), (50, 60), 1.23, "no", "100%", "water-soluble support for PLA; keep it bone dry", 45),
}
_FIL_ALIASES = [(r"\bpa[- ]?cf|carbon[- ]?fib(?:re|er) nylon|nylon[- ]?cf", "pa-cf"), (r"petg[- ]?cf", "petg-cf"), (r"pla[- ]?cf", "pla-cf"),
                (r"\bpla\b|pla\+", "pla"), (r"\bpetg\b|\bpet[- ]g\b", "petg"), (r"\babs\b", "abs"), (r"\basa\b", "asa"),
                (r"\btpu\b|flexible|ninjaflex|\btpe\b", "tpu"), (r"nylon|\bpa6|\bpa12|\bpa\b", "nylon"),
                (r"polycarbonate|\bpc\b", "pc"), (r"\bpeek\b", "peek"), (r"\bhips\b", "hips"), (r"\bpva\b", "pva")]


def filament(text: str) -> Optional[Filament]:
    """Find the filament that a text names.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[Filament]: The filament that a text names. None when there is nothing to give.
    """
    for rx, key in _FIL_ALIASES:
        if re.search(rx, text or "", re.I):
            return FILAMENTS[key]
    return None


def describe_filament(f: Filament) -> str:
    """Say how a filament is printed and what it is good for.

    Args:
        f (Filament): Open file handle.

    Returns:
        str: The text.
    """
    return (f"{f.name}: nozzle {f.nozzle[0]}-{f.nozzle[1]} °C, bed {f.bed[0]}-{f.bed[1]} °C, enclosure {f.enclosure}, "
            f"part fan {f.fan}, density {f.density} g/cm³, usable to ~{f.max_use_c} °C. {f.notes[0].upper() + f.notes[1:]}.")


def recommend(text: str) -> str:
    """Suggest filaments for what a part must stand.

    Args:
        text (str): The text to work on.

    Returns:
        str: The text.
    """
    t = (text or "").lower()
    picks = []
    if re.search(r"outdoor|outside|uv|sun", t):
        picks.append(("asa", "UV-stable for outdoor use"))
    if re.search(r"\bheat|hot|car\b|engine|dashboard|temperature|\d{2,3}\s*°?\s*c", t):
        picks.append(("pc", "highest heat resistance among common filaments"))
        picks.append(("asa", "good heat resistance and easy to source"))
    if re.search(r"flexib|rubber|soft|gasket|bumper|grip|shoe", t):
        picks.append(("tpu", "the flexible one"))
    if re.search(r"gear|hinge|wear|bushing|snap|living hinge|clip", t):
        picks.append(("nylon", "tough with low friction for moving parts"))
    if re.search(r"stiff|rigid|bracket|jig|fixture|drone|frame", t):
        picks.append(("pa-cf", "stiff and dimensionally stable for brackets and fixtures"))
        picks.append(("petg", "a tough, easy middle ground"))
    if re.search(r"strong|impact|tough|durable|functional|mechanical", t):
        picks.append(("petg", "tough, easy to print"))
        picks.append(("nylon", "toughest common option if you can dry it"))
    if re.search(r"chemical|oil|fuel|solvent", t):
        picks.append(("petg", "resists oils and many chemicals"))
    if re.search(r"water|moisture|humid|wet", t):
        picks.append(("petg", "barely absorbs water"))
    if re.search(r"food|drink|cup|kitchen", t):
        return ("No FDM print is reliably food-safe: bacteria live in the layer lines and the nozzle can carry lead. For "
                "brief dry contact use a certified food-grade PETG with a food-safe epoxy coat, or make it another way.")
    if re.search(r"easy|beginner|prototype|draft|cheap|decor|model|figure|cosplay", t) or not picks:
        picks.append(("pla", "easy, accurate and cheap for prototypes and display parts"))
    seen, lines = set(), []
    for key, why in picks:
        if key in seen:
            continue
        seen.add(key)
        f = FILAMENTS[key]
        lines.append(f"{f.name} ({why}): {f.nozzle[0]}-{f.nozzle[1]} °C nozzle, {f.bed[0]}-{f.bed[1]} °C bed, enclosure {f.enclosure}")
    return "Best fits: " + "; ".join(lines[:3]) + "."


@dataclass
class PrintSettings:
    """Print settings record."""
    layer: float = 0.2
    infill: float = 0.20
    walls: int = 2
    top: int = 4
    bottom: int = 4
    line: float = 0.45
    filament_d: float = 1.75
    speed_wall: float = 40.0
    speed_infill: float = 80.0
    speed_solid: float = 50.0
    bed: tuple = (220.0, 220.0, 250.0)
    price_per_kg: float = 1000.0
    currency: str = "INR"
    overhang: float = 45.0


def settings_from_text(text: str, base: Optional[PrintSettings] = None) -> PrintSettings:
    """Read print settings such as layer height and infill from words.

    Args:
        text (str): The text to work on.
        base (Optional[PrintSettings]): The settings to start from. Optional.

    Returns:
        PrintSettings: The ``PrintSettings``.
    """
    s = PrintSettings(**(base.__dict__ if base else {}))
    t = text or ""
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*layer|layer(?: height)?\s*(?:of\s*)?(\d+(?:\.\d+)?)", t, re.I)
    if m:
        s.layer = float(m.group(1) or m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*infill|infill\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*%?", t, re.I)
    if m:
        s.infill = min(1.0, float(m.group(1) or m.group(2)) / 100)
    m = re.search(r"(\d+)\s*(?:walls|perimeters|shells)|(?:walls|perimeters)\s*(\d+)", t, re.I)
    if m:
        s.walls = int(m.group(1) or m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm\s*nozzle", t, re.I)
    if m:
        s.line = float(m.group(1)) * 1.12
    if re.search(r"2\.85|3\s*mm filament", t):
        s.filament_d = 2.85
    return s


def estimate(tris: np.ndarray, s: PrintSettings, fil: Optional[Filament] = None) -> dict:
    """Estimate time, material and cost of a print.

    Args:
        tris (np.ndarray): The triangles of the shape.
        s (PrintSettings): The print settings.
        fil (Optional[Filament]): The filament to use; a usual one when left out.

    Returns:
        dict: The computed value.
    """
    fil = fil or FILAMENTS["pla"]
    tris = tris - np.array([0, 0, tris[:, :, 2].min()])
    sl = geo.slice_layers(tris, s.layer)
    A, P = sl["area"], sl["perimeter"]
    n = sl["count"]
    shell = np.minimum(A, P * s.walls * s.line)
    interior = A - shell
    solid = np.zeros(n)
    for i in range(n):
        up = A[i + 1:i + 1 + s.top]
        down = A[max(0, i - s.bottom):i]
        exposed_up = A[i] - (up.min() if len(up) == s.top else 0.0)
        exposed_dn = A[i] - (down.min() if len(down) == s.bottom else 0.0)
        solid[i] = min(interior[i], max(0.0, exposed_up, exposed_dn))
    sparse = (interior - solid) * s.infill
    h = s.layer
    vol_shell, vol_solid, vol_sparse = shell.sum() * h, solid.sum() * h, sparse.sum() * h
    oh = geo.overhangs(tris, s.overhang)
    vol_support = oh["support_volume"] * 0.15
    vol = vol_shell + vol_solid + vol_sparse + vol_support
    fil_len = vol / (math.pi * (s.filament_d / 2) ** 2)
    mass = vol / 1000 * fil.density
    t_wall = (shell.sum() / s.line) / s.speed_wall
    t_solid = (solid.sum() / s.line) / s.speed_solid
    t_sparse = (sparse.sum() / s.line) / s.speed_infill
    t_sup = (vol_support / (s.line * h)) / s.speed_infill
    seconds = (t_wall + t_solid + t_sparse + t_sup) * 1.15 + n * 1.5
    mp = geo.mass_properties(tris)
    size = mp["size"]
    warnings = []
    if any(sz > b for sz, b in zip(sorted(size[:2], reverse=True), sorted(s.bed[:2], reverse=True))) or size[2] > s.bed[2]:
        warnings.append(f"{size[0]:.0f}×{size[1]:.0f}×{size[2]:.0f} mm doesn't fit a {s.bed[0]:.0f}×{s.bed[1]:.0f}×{s.bed[2]:.0f} mm printer as modelled")
    foot = A[0] if n else 0
    if foot and size[2] / math.sqrt(foot) > 6:
        warnings.append("tall and narrow on a small footprint: add a brim and consider printing it lying down")
    if oh["fraction"] > 0.01:
        warnings.append(f"{oh['overhang_area']:.0f} mm² of overhang steeper than {s.overhang:g}° needs support")
    if fil.enclosure != "no":
        warnings.append(f"{fil.name} wants an enclosure")
    return dict(layers=n, volume_mm3=vol, filament_m=fil_len / 1000, mass_g=mass, cost=mass / 1000 * s.price_per_kg,
                currency=s.currency, time_s=seconds, support_mm3=vol_support, size=size, warnings=warnings,
                solid_volume_mm3=mp["volume"], filament=fil.name, settings=dict(layer=s.layer, infill=s.infill, walls=s.walls))


def fmt_time(seconds: float) -> str:
    """Write how long a print takes.

    Args:
        seconds (float): Duration in seconds.

    Returns:
        str: The formatted time.
    """
    m = int(round(seconds / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


# --- G-code -----------------------------------------------------------------------------------------------------------

def analyse_gcode(path, bed: Optional[tuple] = None) -> dict:
    """Read a G-code file: time, filament, size and mistakes.

    Args:
        path: Filesystem path to work on.
        bed (Optional[tuple]): The size of the print bed in millimetres. Optional.

    Returns:
        dict: A dictionary; the first of its keys are ``lines``, ``extruded_mm``, ``filament_m``,
            ``print_mm``, ``travel_mm``, ``time_s``, ``time_from``, ``layers``, ``hotend`` and
            ``bed``.

    Raises:
        ValueError: If ``lines == 0 or extruded <= 0``.
    """
    absolute, abs_e = True, True
    x = y = z = e = 0.0
    f = 1800.0
    dist_print = dist_travel = extruded = 0.0
    seconds = 0.0
    layers_z = set()
    temps_hotend, temps_bed, fans = [], [], []
    retracts = 0
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    meta = {}
    first_layer_z = None
    lines = 0
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for raw in fh:
            lines += 1
            line = raw.strip()
            if not line:
                continue
            if line.startswith(";"):
                c = line[1:].strip()
                lc = c.lower()
                for key, rx in (("slicer", r"^generated by\s+(.+)|^flavor:|^(prusaslicer|superslicer|orcaslicer|bambustudio|cura_steamengine|simplify3d)"),):
                    mm = re.search(rx, lc)
                    if mm and "slicer" not in meta:
                        meta["slicer"] = c.replace("generated by", "").strip()[:60]
                mm = re.match(r"time:\s*(\d+)", lc)
                if mm:
                    meta["time_s"] = int(mm.group(1))
                mm = re.match(r"estimated printing time(?: \(normal mode\))?\s*=\s*(.+)", lc)
                if mm:
                    tt = mm.group(1)
                    secs = sum(int(n) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"(\d+)\s*([dhms])", tt))
                    meta["time_s"] = secs
                mm = re.match(r"filament used(?: \[mm\])?\s*[:=]\s*([\d.]+)\s*(m|mm)?", lc)
                if mm:
                    v = float(mm.group(1))
                    meta["filament_m"] = v / 1000 if (mm.group(2) == "mm" or "[mm]" in lc) else v
                mm = re.match(r"filament used \[g\]\s*=\s*([\d.]+)", lc)
                if mm:
                    meta["filament_g"] = float(mm.group(1))
                mm = re.match(r"filament_type\s*=\s*(\S+)", lc)
                if mm:
                    meta["filament_type"] = mm.group(1).upper()
                mm = re.match(r"layer_count:\s*(\d+)", lc)
                if mm:
                    meta["layers"] = int(mm.group(1))
                continue
            code = line.split(";", 1)[0].strip()
            if not code:
                continue
            word = code.split()[0].upper()
            params = {k.upper(): float(v) for k, v in re.findall(r"([A-Za-z])\s*(-?\d*\.?\d+)", code[len(word):])}
            if word == "G90":
                absolute = True
                abs_e = True
            elif word == "G91":
                absolute = False
            elif word == "M82":
                abs_e = True
            elif word == "M83":
                abs_e = False
            elif word == "G92":
                if "E" in params:
                    e = params["E"]
                x = params.get("X", x)
                y = params.get("Y", y)
                z = params.get("Z", z)
            elif word in ("M104", "M109") and "S" in params:
                temps_hotend.append(params["S"])
            elif word in ("M140", "M190") and "S" in params:
                temps_bed.append(params["S"])
            elif word == "M106":
                fans.append(params.get("S", 255))
            elif word in ("G0", "G1", "G2", "G3"):
                if "F" in params:
                    f = params["F"]
                nx = params.get("X", x if absolute else 0.0) + (0 if absolute else x)
                ny = params.get("Y", y if absolute else 0.0) + (0 if absolute else y)
                nz = params.get("Z", z if absolute else 0.0) + (0 if absolute else z)
                de = 0.0
                if "E" in params:
                    de = params["E"] - e if abs_e else params["E"]
                    e = params["E"] if abs_e else e + params["E"]
                d = math.dist((x, y, z), (nx, ny, nz))
                if word in ("G2", "G3") and ("I" in params or "J" in params):
                    r = math.hypot(params.get("I", 0), params.get("J", 0))
                    cx, cy = x + params.get("I", 0), y + params.get("J", 0)
                    a0 = math.atan2(y - cy, x - cx)
                    a1 = math.atan2(ny - cy, nx - cx)
                    sweep = (a1 - a0) % (2 * math.pi) if word == "G3" else (a0 - a1) % (2 * math.pi)
                    if sweep == 0:
                        sweep = 2 * math.pi
                    d = r * sweep
                if de > 0 and d > 0:
                    dist_print += d
                    extruded += de
                    layers_z.add(round(nz, 3))
                    if first_layer_z is None:
                        first_layer_z = nz
                    for i, v in enumerate((nx, ny, nz)):
                        lo[i], hi[i] = min(lo[i], v), max(hi[i], v)
                elif de < 0:
                    retracts += 1
                else:
                    dist_travel += d
                if d > 0 and f > 0:
                    seconds += d / (f / 60)
                x, y, z = nx, ny, nz
    if lines == 0 or extruded <= 0:
        raise ValueError("that G-code doesn't extrude anything")
    out = dict(lines=lines, extruded_mm=extruded, filament_m=meta.get("filament_m", extruded / 1000),
               print_mm=dist_print, travel_mm=dist_travel, time_s=meta.get("time_s", seconds * 1.15),
               time_from="slicer" if "time_s" in meta else "estimate (+15% for acceleration)",
               layers=meta.get("layers", len(layers_z)), hotend=max(temps_hotend) if temps_hotend else None,
               bed=max(temps_bed) if temps_bed else None, fan_max=max(fans) / 255 if fans else 0.0, retracts=retracts,
               bounds=[lo, hi] if lo[0] != math.inf else None, first_layer=first_layer_z,
               slicer=meta.get("slicer"), filament_type=meta.get("filament_type"), filament_g=meta.get("filament_g"))
    warn = []
    if out["hotend"] is None:
        warn.append("no hotend temperature is set in the file - the printer will use whatever it was at")
    else:
        ft = filament(out["filament_type"] or "")
        if ft and not (ft.nozzle[0] - 10 <= out["hotend"] <= ft.nozzle[1] + 10):
            warn.append(f"{out['hotend']:.0f} °C is outside the usual {ft.nozzle[0]}-{ft.nozzle[1]} °C for {ft.name}")
        if out["hotend"] > 300:
            warn.append(f"{out['hotend']:.0f} °C needs an all-metal hotend")
    if out["bed"] is None:
        warn.append("no bed temperature set")
    if first_layer_z is not None and first_layer_z > 0.4:
        warn.append(f"first layer at {first_layer_z:.2f} mm is unusually high")
    if bed and out["bounds"]:
        (x0, y0, z0), (x1, y1, z1) = out["bounds"]
        if x0 < -1 or y0 < -1 or x1 > bed[0] + 1 or y1 > bed[1] + 1 or z1 > bed[2]:
            warn.append(f"moves reach outside a {bed[0]:.0f}×{bed[1]:.0f}×{bed[2]:.0f} mm build volume")
    if out["retracts"] > 50 * max(out["layers"], 1):
        warn.append("a very high retraction count: expect stringing and grinding; enable 'avoid crossing perimeters'")
    out["warnings"] = warn
    return out


def slicer_command(exe: str, model: Path, out: Path, s: PrintSettings, fil: Optional[Filament], profile: Optional[str]) -> list[str]:
    """Build the command that slices a model.

    Args:
        exe (str): The program to start.
        model (Path): Name of the model to use.
        out (Path): Where to write the output.
        s (PrintSettings): The print settings.
        fil (Optional[Filament]): The filament to use; a usual one when left out.
        profile (Optional[str]): The settings file of the slicing program.

    Returns:
        list[str]: The command that slices a model.
    """
    cmd = [exe, "--export-gcode", "--output", str(out)]
    if profile:
        cmd += ["--load", profile]
    cmd += ["--layer-height", f"{s.layer:g}", "--fill-density", f"{s.infill * 100:.0f}%", "--perimeters", str(s.walls),
            "--filament-diameter", f"{s.filament_d:g}"]
    if fil:
        mid = (fil.nozzle[0] + fil.nozzle[1]) // 2
        cmd += ["--temperature", str(mid), "--first-layer-temperature", str(mid + 5),
                "--bed-temperature", str(fil.bed[1]), "--first-layer-bed-temperature", str(fil.bed[1])]
    if s.overhang and s.overhang < 90:
        cmd += ["--support-material", "--support-material-auto"]
    cmd.append(str(model))
    return cmd
