"""
Manufacturing: cutting speeds and feeds (milling, drilling, turning) with power, threads (tap drills, clearance and
counterbore holes), ISO 286 limits and fits, tolerance stack-ups, sheet-metal bend allowance, surface roughness,
GD&T (symbols, true position and bonus tolerance), injection-moulding clamp force and cooling time.
"""
from __future__ import annotations

import math
import re

from .core import Calc, Ctx, MissingInput, Param, register
from .units import sig

# workpiece: (Vc HSS m/min, Vc carbide m/min, fz at Ø10 carbide mm/tooth, drill feed/rev at Ø10 mm, kc N/mm²)
CUT = {
    "aluminium": (100, 300, 0.08, 0.25, 800), "brass": (60, 200, 0.07, 0.20, 1000), "bronze": (40, 150, 0.06, 0.18, 1400),
    "copper": (60, 200, 0.06, 0.15, 1200), "mild steel": (30, 150, 0.05, 0.18, 2000), "alloy steel": (20, 110, 0.045, 0.15, 2400),
    "stainless": (15, 90, 0.04, 0.12, 2500), "cast iron": (25, 100, 0.06, 0.25, 1100), "titanium": (10, 50, 0.04, 0.10, 2000),
    "tool steel": (10, 60, 0.03, 0.08, 3000), "plastic": (100, 250, 0.10, 0.20, 300), "wood": (300, 600, 0.15, 0.30, 100),
}
_ALIASES = [(r"alumin|\bal\b|6061|7075|6082|5052|\balu\b", "aluminium"), (r"brass|c360", "brass"), (r"bronze", "bronze"),
            (r"copper", "copper"), (r"stainless|ss ?3\d\d|17-4|\b30[34]\b|\b316\b", "stainless"), (r"cast iron|\bci\b", "cast iron"),
            (r"titan|ti-?6", "titanium"), (r"tool steel|\bd2\b|\bh13\b|hardened", "tool steel"),
            (r"4140|4340|alloy steel|en19|en24|chromoly", "alloy steel"), (r"steel|1018|1045|\bms\b|en8|s235|s355|a36", "mild steel"),
            (r"plastic|acetal|delrin|nylon|pom|hdpe|acrylic|abs|peek|uhmw", "plastic"), (r"wood|mdf|ply", "wood")]


def workpiece(text: str):
    """Find the kind of material that is being machined.

    Args:
        text (str): The text to work on.

    Returns:
        The kind of material that is being machined. None when there is nothing to give.
    """
    for rx, name in _ALIASES:
        if re.search(rx, text, re.I):
            return name
    return None


def _feeds(ctx: Ctx) -> dict:
    """Work out spindle speed, feed and power for a cut.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``D is None``.
    """
    p, t = ctx.p, ctx.text.lower()
    wp = workpiece(t)
    if wp is None:
        raise MissingInput("the workpiece material (aluminium, mild steel, stainless...)")
    D = p.get("D")
    hss = re.search(r"\bhss\b|high speed steel|cobalt", t) is not None
    vc_hss, vc_carb, fz10, f10, kc = CUT[wp]
    vc = p.get("Vc") or (vc_hss if hss else vc_carb) / 60
    tool = "HSS" if hss else "carbide"
    if re.search(r"\bdrill", t):
        op = "drilling"
    elif re.search(r"\bturn|lathe|facing|boring bar", t):
        op = "turning"
    else:
        op = "milling"
    data = {"workpiece": wp, "tool": tool, "operation": op}
    if op == "turning":
        Dw = D or p.get("Dw")
        if Dw is None:
            raise MissingInput("the workpiece diameter")
        n = vc / (math.pi * Dw)
        f = p.get("frev") or (0.08e-3 if re.search(r"finish", t) else 0.2e-3)
        ap = p.get("ap") or (0.5e-3 if re.search(r"finish", t) else 2e-3)
        rpm = n * 60
        if p.get("rpm_max") and rpm > p["rpm_max"] * 60 / (2 * math.pi):
            rpm = p["rpm_max"] * 60 / (2 * math.pi)
        mrr = vc * 60 * f * 1e3 * ap * 1e3 * 1e3     # mm³/min
        power = ap * 1e3 * f * 1e3 * vc * 60 * kc / 60e3
        text = (f"Turning {wp} Ø{sig(Dw*1e3)} mm with {tool}: Vc {vc*60:.0f} m/min → {rpm:,.0f} rpm, feed "
                f"{f*1e3:.2f} mm/rev ({f*1e3*rpm:,.0f} mm/min), depth of cut {ap*1e3:g} mm: MRR {mrr/1e3:,.1f} cm³/min, "
                f"cutting power ~{power:.2f} kW (spindle ~{power/0.8:.2f} kW at 80% efficiency).")
        data.update(rpm=rpm, feed_mm_rev=f * 1e3, mrr_cm3_min=mrr / 1e3, power_kW=power)
        return {"text": text, "data": data}
    if D is None:
        raise MissingInput("the tool diameter")
    Dm = D * 1e3
    rpm = vc * 60 / (math.pi * D)
    capped = ""
    if p.get("rpm_max"):
        cap = p["rpm_max"] * 60 / (2 * math.pi)
        if rpm > cap:
            rpm, capped = cap, f" (capped at your {cap:,.0f} rpm spindle; effective Vc {math.pi * D * cap:.0f} m/min)"
    if op == "drilling":
        frev = (p.get("frev") or f10 * Dm / 10 * 1e-3) if Dm > 0 else 0
        feed = frev * 1e3 * rpm
        mrr = math.pi * Dm ** 2 / 4 * feed
        torque = kc * frev * 1e3 * Dm ** 2 / 8000      # N·m (Mc = kc f D² / 8000)
        power = torque * rpm * 2 * math.pi / 60 / 1e3
        thrust = 0.5 * kc * frev * 1e3 * Dm / 2 * 0.63
        text = (f"Drilling Ø{Dm:g} mm in {wp} with {tool}: {rpm:,.0f} rpm{capped}, feed {frev*1e3:.3f} mm/rev = "
                f"{feed:,.0f} mm/min; about {torque:.1f} N·m, {power:.2f} kW, thrust ~{thrust:,.0f} N. "
                f"Peck every ~3×D beyond 3×D deep; use coolant in {wp}.")
        data.update(rpm=rpm, feed_mm_min=feed, feed_mm_rev=frev * 1e3, torque_Nm=torque, power_kW=power)
        return {"text": text, "data": data}
    z = int(p.get("z") or (3 if wp == "aluminium" else 4))
    fz = p.get("fz") or fz10 * max(0.3, min(2.0, Dm / 10)) * 1e-3
    if hss:
        fz *= 0.6
    feed = fz * 1e3 * z * rpm
    ap = p.get("ap") or (1.0 * D if re.search(r"slot", t) else 1.5 * D)
    ae = p.get("ae") or (D if re.search(r"slot", t) else 0.25 * D)
    hm_note = ""
    if ae < D / 2 and not p.get("fz"):
        ratio = math.sqrt(D / ae) if ae > 0 else 1
        hm_note = f" With {ae/D*100:.0f}% radial engagement chip thinning lets you raise feed ~{ratio:.1f}× (keep the same chip thickness)."
    mrr = ae * 1e3 * ap * 1e3 * feed
    power = mrr * kc / 60e6
    text = (f"Milling {wp} with a Ø{Dm:g} mm {z}-flute {tool} end mill: Vc {vc*60:.0f} m/min → {rpm:,.0f} rpm{capped}, "
            f"{fz*1e3:.3f} mm/tooth → feed {feed:,.0f} mm/min. At ap {ap*1e3:.1f} mm × ae {ae*1e3:.1f} mm: "
            f"MRR {mrr/1e3:,.1f} cm³/min, ~{power:.2f} kW at the cutter.{hm_note} Start ~20% lower on a light machine.")
    data.update(rpm=rpm, feed_mm_min=feed, fz_mm=fz * 1e3, flutes=z, mrr_cm3_min=mrr / 1e3, power_kW=power)
    return {"text": text, "data": data}


register(Calc("feeds", "feeds and speeds", "mfg",
              [r"feeds?\s*(?:and|&|n)\s*speeds?|speeds? and feeds?", r"\bend ?mill|\bmilling\b|\bmill\b", r"\bdrill(?:ing)?\b(?!.*\btap\b)",
               r"\blathe\b|\bturning\b", r"\bchip ?load\b|\bsfm\b|cutting speed|surface speed|spindle speed", r"\bcnc\b", r"\bmrr\b|material removal"],
              [Param("D", ("L",), r"diameter|dia\b|ø|tool|cutter|end ?mill|drill|bit|\bd\s*=", positional=True),
               Param("Dw", ("L",), r"workpiece|stock|bar"), Param("z", ("1",), r"flutes?|teeth|\bz\s*=|inserts?", positional=False),
               Param("fz", ("L",), r"chip ?load|per tooth|fz"), Param("frev", ("L",), r"per rev|/rev|feed per|feed of|feed rate of"),
               Param("ap", ("L",), r"depth|\bap\b|doc|axial"), Param("ae", ("L",), r"stepover|step ?over|\bae\b|radial|width of cut|woc"),
               Param("Vc", ("Vel",), r"cutting speed|surface speed|\bvc\b|sfm"), Param("rpm_max", ("rpm",), r"max|spindle|machine|limit")],
              _feeds, "feeds and speeds for a 10 mm 3-flute carbide end mill in 6061 aluminium", 1.2))


# --- threads ----------------------------------------------------------------------------------------------------------

from .calcs_mech import METRIC_COARSE, parse_metric  # noqa: E402

CLEARANCE = {1.6: (1.7, 1.8, 2.0), 2: (2.2, 2.4, 2.6), 2.5: (2.7, 2.9, 3.1), 3: (3.2, 3.4, 3.6), 4: (4.3, 4.5, 4.8),
             5: (5.3, 5.5, 5.8), 6: (6.4, 6.6, 7.0), 8: (8.4, 9.0, 10.0), 10: (10.5, 11.0, 12.0), 12: (13.0, 13.5, 14.5),
             14: (15.0, 15.5, 16.5), 16: (17.0, 17.5, 18.5), 20: (21.0, 22.0, 24.0), 24: (25.0, 26.0, 28.0),
             30: (31.0, 33.0, 35.0), 36: (37.0, 39.0, 42.0)}
# socket head cap screw ISO 4762: (head Ø, head height) -> counterbore Ø, depth
SHCS = {3: (5.5, 3), 4: (7, 4), 5: (8.5, 5), 6: (10, 6), 8: (13, 8), 10: (16, 10), 12: (18, 12), 16: (24, 16), 20: (30, 20)}
UNC = {"#2-56": ("#50", 1.78), "#4-40": ("#43", 2.26), "#6-32": ("#36", 2.71), "#8-32": ("#29", 3.45), "#10-24": ("#25", 3.80),
       "#10-32": ("#21", 4.04), "1/4-20": ("#7", 5.11), "1/4-28": ("#3", 5.41), "5/16-18": ("F", 6.53), "5/16-24": ("I", 6.91),
       "3/8-16": ("5/16\"", 7.94), "3/8-24": ("Q", 8.43), "7/16-14": ("U", 9.35), "1/2-13": ("27/64\"", 10.72),
       "1/2-20": ("29/64\"", 11.51), "5/8-11": ("17/32\"", 13.49), "3/4-10": ("21/32\"", 16.67), "1-8": ("7/8\"", 22.23)}


def _threads(ctx: Ctx) -> dict:
    """Give drill size and details of a thread.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not parsed``.
    """
    t = ctx.text
    u = re.search(r"(#\d+|\d+/\d+|\d+)\s*-\s*(\d+)\s*(?:unc|unf|thread|tap|\b)", t, re.I)
    if u and f"{u.group(1)}-{u.group(2)}" in UNC:
        key = f"{u.group(1)}-{u.group(2)}"
        drill, mm = UNC[key]
        return {"text": f"{key} UN thread: tap drill {drill} ({mm:.2f} mm), ~75% thread engagement.",
                "data": {"thread": key, "tap_drill_mm": mm}}
    parsed = parse_metric(t)
    if not parsed:
        raise MissingInput("the thread (e.g. 'M8', 'M10x1.25', '1/4-20')")
    d, P, fine = parsed
    std = {1.6: 1.25, 2: 1.6, 2.5: 2.05, 3: 2.5, 4: 3.3, 5: 4.2, 6: 5.0, 8: 6.8, 10: 8.5, 12: 10.2, 14: 12.0, 16: 14.0,
           18: 15.5, 20: 17.5, 22: 19.5, 24: 21.0, 27: 24.0, 30: 26.5, 36: 32.0}
    drill = std.get(d) if not fine and d in std else round((d - P) * 20) / 20     # standard drill sizes
    form = re.search(r"form(?:ing)? tap|roll(?:ed)? tap|thread form", t, re.I) is not None
    text = f"M{d:g}×{P:g}{' fine' if fine else ''}: "
    if form:
        fd = d - 0.5 * P
        text += f"forming-tap drill {fd:.2f} mm (no chips; ductile materials only)"
    else:
        text += f"tap drill {drill:g} mm (minor Ø {d - 1.0825 * P:.2f} mm)"
    data = {"thread": f"M{d:g}x{P:g}", "tap_drill_mm": drill, "pitch_mm": P}
    key = int(d) if d == int(d) else d
    if key in CLEARANCE:
        c, n, l = CLEARANCE[key]
        text += f"; clearance holes close {c} / normal {n} / loose {l} mm"
        data["clearance_mm"] = {"close": c, "normal": n, "loose": l}
    if key in SHCS:
        hd, hh = SHCS[key]
        cb = {3: 6.5, 4: 8, 5: 9.5, 6: 11, 8: 14, 10: 17.5, 12: 20, 16: 26, 20: 33}[key]
        text += f"; counterbore for a socket head cap screw Ø{cb} mm × {hh + 0.5:g} mm deep (head Ø{hd})"
        data["counterbore_mm"] = {"diameter": cb, "depth": hh + 0.5}
    text += f"; minimum thread engagement ~{1.0 * d:g} mm in steel, {1.5 * d:g} mm in cast iron, {2 * d:g} mm in aluminium."
    return {"text": text, "data": data}


register(Calc("threads", "thread holes", "mfg",
              [r"tap drill|tapping drill|\btap\b|\btapped\b", r"clearance hole", r"counter ?bore|cbore|counter ?sink",
               r"thread(?:ed)? hole|thread size|pitch of|\bunc\b|\bunf\b", r"\bheli ?coil\b"], [], _threads, "tap drill for M8", 1.3))


# --- ISO 286 ---------------------------------------------------------------------------------------------------------

_RANGES = [3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500]
IT = {
    5: [4, 5, 6, 8, 9, 11, 13, 15, 18, 20, 23, 25, 27], 6: [6, 8, 9, 11, 13, 16, 19, 22, 25, 29, 32, 36, 40],
    7: [10, 12, 15, 18, 21, 25, 30, 35, 40, 46, 52, 57, 63], 8: [14, 18, 22, 27, 33, 39, 46, 54, 63, 72, 81, 89, 97],
    9: [25, 30, 36, 43, 52, 62, 74, 87, 100, 115, 130, 140, 155], 10: [40, 48, 58, 70, 84, 100, 120, 140, 160, 185, 210, 230, 250],
    11: [60, 75, 90, 110, 130, 160, 190, 220, 250, 290, 320, 360, 400],
}
# shaft upper deviation es (a-h) or lower deviation ei (j-z), µm
FD_ES = {"d": [-20, -30, -40, -50, -65, -80, -100, -120, -145, -170, -190, -210, -230],
         "e": [-14, -20, -25, -32, -40, -50, -60, -72, -85, -100, -110, -125, -135],
         "f": [-6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68],
         "g": [-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20], "h": [0] * 13}
FD_EI = {"k": [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5], "m": [2, 4, 6, 7, 8, 9, 11, 13, 15, 17, 20, 21, 23],
         "n": [4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40], "p": [6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68]}
# r and s split ranges above 50 mm: (upper bound, ei)
FD_RS = {"r": [(3, 10), (6, 15), (10, 19), (18, 23), (30, 28), (50, 34), (65, 41), (80, 43), (100, 51), (120, 54), (140, 63), (160, 65), (180, 68)],
         "s": [(3, 14), (6, 19), (10, 23), (18, 28), (30, 35), (50, 43), (65, 53), (80, 59), (100, 71), (120, 79), (140, 92), (160, 100), (180, 108)]}
FIT_USES = {"H7/g6": "sliding or locating fit: precise guiding, moves freely (spigots, sliding gears)",
            "H7/h6": "locational clearance: snug, assembles by hand, parts stay accurately located",
            "H7/k6": "transition: accurate location, light press or mallet (hubs, couplings)",
            "H7/m6": "transition, tighter than k6", "H7/n6": "transition tending to interference: firm location, press",
            "H7/p6": "light press fit: permanent location, no torque transmission by itself",
            "H7/r6": "medium press fit", "H7/s6": "heavy press / shrink fit: transmits torque",
            "H8/f7": "running fit: shafts in plain bearings with lubrication", "H9/d9": "loose running: large clearance, dirty or hot conditions",
            "H8/e8": "easy running", "H11/d11": "very loose, cheap"}


def _idx(size_mm):
    """Find the size range of the ISO tables.

    Args:
        size_mm: The size in millimetres.

    Returns:
        The size range of the ISO tables.

    Raises:
        ValueError: With the message "ISO 286 tables here cover up to 500 mm".
    """
    for i, ub in enumerate(_RANGES):
        if size_mm <= ub:
            return i
    raise ValueError("ISO 286 tables here cover up to 500 mm")


def tol_shaft(letter, grade, size):
    """The upper and lower limit of a shaft.

    Args:
        letter: The letter of the fit, such as the H in H7.
        grade: The tolerance grade, such as 7 in H7.
        size: How large it is.

    Returns:
        The upper and lower limit of a shaft.

    Raises:
        ValueError: If ``letter in FD_RS``.
    """
    i = _idx(size)
    it = IT[grade][i]
    if letter == "js":
        return it / 2, -it / 2
    if letter in FD_ES:
        es = FD_ES[letter][i]
        return es, es - it
    if letter == "k":
        ei = FD_EI["k"][i] if 4 <= grade <= 7 else 0
        return ei + it, ei
    if letter in FD_EI:
        ei = FD_EI[letter][i]
        return ei + it, ei
    if letter in FD_RS:
        for ub, ei in FD_RS[letter]:
            if size <= ub:
                return ei + it, ei
        raise ValueError(f"'{letter}' deviations here go up to 180 mm")
    raise ValueError(f"shaft deviation '{letter}' isn't in my tables (I have d e f g h js k m n p r s)")


def tol_hole(letter, grade, size):
    """The upper and lower limit of a hole.

    Args:
        letter: The letter of the fit, such as the H in H7.
        grade: The tolerance grade, such as 7 in H7.
        size: How large it is.

    Returns:
        The upper and lower limit of a hole.

    Raises:
        ValueError: When nothing above fits.
    """
    i = _idx(size)
    it = IT[grade][i]
    L = letter.lower()
    if L == "h":
        return it, 0
    if L == "js":
        return it / 2, -it / 2
    if L in FD_ES:                      # D E F G: EI = -es of the shaft letter
        EI = -FD_ES[L][i]
        return EI + it, EI
    raise ValueError(f"hole deviation '{letter}' isn't in my tables (I have D E F G H JS)")


def _fits(ctx: Ctx) -> dict:
    """Work out a fit such as ``H7/g6``: limits, play or interference.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``size is None``.
        ValueError: If ``grade not in IT``.
    """
    t = ctx.text
    m = re.search(r"([A-Z]{1,2})(\d{1,2})\s*/\s*([a-z]{1,2})(\d{1,2})", t)
    single = None if m else re.search(r"(?<![A-Za-z])([A-Za-z]{1,2})(\d{1,2})\b", t)
    size = ctx.p.get("size")
    if size is None:
        raise MissingInput("the nominal size (e.g. '25 mm H7/g6')")
    s = size * 1e3
    if m:
        H, hg, sl, sg = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        for g in (hg, sg):
            if g not in IT:
                raise ValueError(f"IT{g} isn't in my table (IT5-IT11)")
        hu, hl = tol_hole(H, hg, s)
        su, sl_ = tol_shaft(sl, sg, s)
        maxc, minc = hu - sl_, hl - su
        kind = "clearance" if minc >= 0 else "interference" if maxc <= 0 else "transition"
        fit = f"{H}{hg}/{sl}{sg}"
        text = (f"Ø{s:g} {fit}: hole {s + hu / 1000:.3f}/{s + hl / 1000:.3f} mm ({hl:+g}/{hu:+g} µm), shaft "
                f"{s + su / 1000:.3f}/{s + sl_ / 1000:.3f} mm ({sl_:+g}/{su:+g} µm). ")
        if kind == "clearance":
            text += f"Clearance fit: {minc:g} to {maxc:g} µm clearance."
        elif kind == "interference":
            text += f"Interference fit: {-maxc:g} to {-minc:g} µm interference."
        else:
            text += f"Transition fit: from {-minc:g} µm interference to {maxc:g} µm clearance."
        if fit in FIT_USES:
            text += f" Typical use: {FIT_USES[fit]}."
        return {"text": text, "data": dict(fit=fit, hole_um=[hl, hu], shaft_um=[sl_, su], min_clearance_um=minc,
                                           max_clearance_um=maxc, kind=kind)}
    if single:
        letter, grade = single.group(1), int(single.group(2))
        if grade not in IT:
            raise ValueError(f"IT{grade} isn't in my table (IT5-IT11)")
        if letter.isupper():
            up, lo = tol_hole(letter, grade, s)
            what = "hole"
        else:
            up, lo = tol_shaft(letter, grade, s)
            what = "shaft"
        return {"text": f"Ø{s:g} {letter}{grade} {what}: {s + up / 1000:.3f} / {s + lo / 1000:.3f} mm ({lo:+g}/{up:+g} µm, IT{grade} = {IT[grade][_idx(s)]} µm).",
                "data": dict(upper_um=up, lower_um=lo)}
    it = re.search(r"\bIT\s?(\d{1,2})\b", t)
    if it and int(it.group(1)) in IT:
        g = int(it.group(1))
        return {"text": f"IT{g} at Ø{s:g} mm is {IT[g][_idx(s)]} µm.", "data": {"it_um": IT[g][_idx(s)]}}
    raise MissingInput("the fit or tolerance class (e.g. 'H7/g6', 'h6', 'IT7')")


register(Calc("fits", "ISO limits and fits", "mfg",
              [r"\b[A-Z]{1,2}\d{1,2}\s*/\s*[a-z]{1,2}\d{1,2}\b", r"\bfit\b|\bfits\b|limits and fits|iso 286",
               r"\btolerance (?:class|grade)\b|\bIT\s?\d{1,2}\b", r"\b\d+(?:\.\d+)?\s*mm\s+[A-Za-z]{1,2}\d{1,2}\b", r"\b[a-hjkmnprs]{1,2}[5-9]\b (?:shaft|tolerance)|(?:shaft|hole) (?:tolerance|limits)"],
              [Param("size", ("L",), r"Ø|diameter|dia\b|size|nominal|bore|shaft|\bd\s*=|for", positional=True)],
              _fits, "25 mm H7/g6", 1.4))


# --- tolerance stack-up -----------------------------------------------------------------------------------------------

def _stack(ctx: Ctx) -> dict:
    """Add up a chain of tolerances, at worst and by probability.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``len(items) < 2``.
    """
    t = ctx.text.replace("−", "-")
    items = []
    for m in re.finditer(r"([-+]?\s*\d+(?:\.\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?)", t):
        items.append((float(m.group(1).replace(" ", "")), float(m.group(2)), -float(m.group(2))))
    for m in re.finditer(r"([-+]?\s*\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*/\s*-\s*(\d+(?:\.\d+)?)", t):
        items.append((float(m.group(1).replace(" ", "")), float(m.group(2)), -float(m.group(3))))
    if len(items) < 2:
        raise MissingInput("at least two dimensions with tolerances (e.g. '10±0.1, 25±0.05, -35±0.02'; minus for "
                           "dimensions that subtract)")
    nom = sum(n for n, _, _ in items)
    upper = sum(u if n >= 0 else -l for n, u, l in items)
    lower = sum(l if n >= 0 else -u for n, u, l in items)
    half = [(u - l) / 2 for _, u, l in items]
    shift = sum(((u + l) / 2) * (1 if n >= 0 else -1) for n, u, l in items)
    rss = math.sqrt(sum(h ** 2 for h in half))
    mid = nom + shift
    nom, upper, lower, rss, shift = (round(x, 9) for x in (nom, upper, lower, rss, shift))
    mid = round(nom + shift, 9)
    text = (f"{len(items)}-part stack, nominal {nom:.4g}: worst case {nom + lower:.4g} to {nom + upper:.4g} "
            f"(±{(upper - lower) / 2:.4g}); statistical RSS {mid - rss:.4g} to {mid + rss:.4g} (±{rss:.4g}); "
            f"modified RSS (×1.5) ±{1.5 * rss:.4g}.")
    worst = max(range(len(items)), key=lambda i: half[i])
    text += f" Biggest contributor: item {worst + 1} ({items[worst][0]:g}), {half[worst] ** 2 / sum(h ** 2 for h in half) * 100:.0f}% of the RSS variance."
    if nom + lower < 0 <= nom + upper:
        text += " Worst case can go negative: an interference is possible."
    return {"text": text, "data": dict(nominal=nom, worst_min=nom + lower, worst_max=nom + upper, rss=rss, items=len(items))}


register(Calc("stackup", "a tolerance stack-up", "mfg",
              [r"stack[- ]?up|tolerance stack|tolerance chain|tolerance analysis", r"worst[- ]case|\brss\b|root sum square",
               r"\d\s*(?:±|\+/-)\s*\d.*\d\s*(?:±|\+/-)\s*\d"], [], _stack, "stack-up 10±0.1, 25±0.05, -34.8±0.05", 1.4))


# --- sheet metal ------------------------------------------------------------------------------------------------------

def _sheet(ctx: Ctx) -> dict:
    """Work out bend allowance and flat length of sheet metal.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    p = ctx.p
    th = p["t"]
    R = p.get("R") if p.get("R") is not None else th
    ang = p.get("angle")
    A = 90.0 if not ang else (ang if ang > 2 * math.pi else math.degrees(ang))    # "120" or "120°"
    K = p.get("K")
    if K is None:
        rt = R / th
        K = 0.33 if rt < 1 else 0.40 if rt < 3 else 0.50
    BA = math.pi / 180 * A * (R + K * th)
    OSSB = math.tan(math.radians(A) / 2) * (R + th)
    BD = 2 * OSSB - BA
    text = (f"Sheet {th*1e3:g} mm, inside radius {R*1e3:g} mm, {A:g}° bend, K-factor {K:g}: bend allowance "
            f"{BA*1e3:.3f} mm, bend deduction {BD*1e3:.3f} mm, outside setback {OSSB*1e3:.3f} mm.")
    data = dict(BA_mm=BA * 1e3, BD_mm=BD * 1e3, K=K)
    flanges = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:flange|leg|side)", ctx.text, re.I)]
    fl = re.search(r"flanges?(?: of)?\s*((?:\d+(?:\.\d+)?\s*(?:mm)?\s*(?:,|and|x|\+)\s*)+\d+(?:\.\d+)?)", ctx.text, re.I)
    if fl:
        flanges = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", fl.group(1))]
    if len(flanges) >= 2:
        flat = sum(flanges) - (len(flanges) - 1) * BD * 1e3
        text += f" Flat length for outside flanges {' + '.join(f'{f:g}' for f in flanges)} mm: {flat:.2f} mm."
        data["flat_mm"] = flat
    text += f" Minimum flange length ~{max(4 * th, 2.5 * th + R) * 1e3:.1f} mm; minimum inside radius ≈ thickness for mild steel, 1.5-2× for 6061-T6."
    return {"text": text, "data": data}


register(Calc("sheet", "sheet-metal bending", "mfg",
              [r"sheet ?metal", r"bend allowance|bend deduction|k[- ]?factor", r"flat (?:pattern|length)|blank (?:size|length)", r"press ?brake"],
              [Param("t", ("L",), r"thick|sheet|gauge|\bt\s*=|plate", True, label="the sheet thickness"),
               Param("R", ("L",), r"radius|\br\s*=|inside|bend radius"), Param("angle", ("ang", "1"), r"angle|bend of|degree"),
               Param("K", ("1",), r"k[- ]?factor|\bk\s*=")],
              _sheet, "bend allowance for 2 mm sheet, 2 mm inside radius, 90°, flanges 50 and 30 mm", 1.3))


# --- surface roughness ------------------------------------------------------------------------------------------------

RA = [(1, 0.025, "lapping, superfinishing"), (2, 0.05, "lapping, polishing"), (3, 0.1, "honing, polishing"),
      (4, 0.2, "fine grinding, honing"), (5, 0.4, "grinding, fine turning (diamond)"), (6, 0.8, "grinding, reaming, fine turning"),
      (7, 1.6, "fine milling, turning, reaming"), (8, 3.2, "milling, turning, good drilling"), (9, 6.3, "rough milling and turning, drilling"),
      (10, 12.5, "rough machining, sawing"), (11, 25, "flame cutting, rough sawing"), (12, 50, "sand casting, forging")]


def _roughness(ctx: Ctx) -> dict:
    """Explain a surface roughness and how it is made.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``not uin``.
        ValueError: If ``not row``.
    """
    t = ctx.text
    n = re.search(r"\bN\s?(\d{1,2})\b", t)
    ra = ctx.p.get("Ra")
    if n:
        g = int(n.group(1))
        row = next((r for r in RA if r[0] == g), None)
        if not row:
            raise ValueError("N grades go from N1 to N12")
        ra_um = row[1]
    elif ra is not None:
        ra_um = ra * 1e6
        row = min(RA, key=lambda r: abs(math.log(r[1] / ra_um)))
    else:
        uin = re.search(r"(\d+(?:\.\d+)?)\s*(?:µin|uin|microinch)", t, re.I)
        if not uin:
            raise MissingInput("an Ra value (µm or µin) or an N grade")
        ra_um = float(uin.group(1)) / 39.37
        row = min(RA, key=lambda r: abs(math.log(r[1] / ra_um)))
    text = (f"Ra {sig(ra_um, 3)} µm = {ra_um * 39.37:.0f} µin, ISO grade N{row[0]} (Ra {row[1]} µm); Rz roughly "
            f"{4 * ra_um:.2g}-{7 * ra_um:.2g} µm; typical processes: {row[2]}.")
    return {"text": text, "data": dict(Ra_um=ra_um, N=row[0])}


register(Calc("roughness", "surface roughness", "mfg", [r"roughness|surface finish|\bra\b|\brz\b", r"\bN\s?\d{1,2}\b (?:finish|grade)|µin|microinch"],
              [Param("Ra", ("L",), r"\bra\b|roughness|finish|of", positional=True)], _roughness, "Ra 1.6 µm", 1.2))


# --- GD&T -------------------------------------------------------------------------------------------------------------

GDT = {
    "flatness": ("⏥", "form", "all points of the surface lie between two parallel planes the tolerance apart; no datum"),
    "straightness": ("—", "form", "a line element (or axis) lies within the tolerance; no datum"),
    "circularity": ("○", "form", "each cross-section lies between two concentric circles; also called roundness"),
    "roundness": ("○", "form", "same as circularity"),
    "cylindricity": ("⌭", "form", "the whole surface lies between two coaxial cylinders"),
    "profile of a line": ("⌒", "profile", "each line element lies within a band around the true profile"),
    "profile of a surface": ("⌓", "profile", "the surface lies within a 3D band around the CAD-true surface; with datums it also controls location"),
    "perpendicularity": ("⟂", "orientation", "feature is within a zone exactly 90° to the datum"),
    "parallelism": ("∥", "orientation", "feature is within a zone parallel to the datum"),
    "angularity": ("∠", "orientation", "feature is within a zone at the basic angle to the datum"),
    "position": ("⌖", "location", "the feature's axis or centre plane lies in a zone around its true (basic) position; usually Ø zone, often at MMC"),
    "true position": ("⌖", "location", "same as position"),
    "concentricity": ("◎", "location", "median points coincide with the datum axis; removed from ASME Y14.5-2018 - use position or runout"),
    "symmetry": ("⌯", "location", "median points about a datum plane; removed in Y14.5-2018 - use position or profile"),
    "circular runout": ("↗", "runout", "each circular element, rotated about the datum axis, varies within the tolerance (FIM)"),
    "total runout": ("⌰", "runout", "the whole surface rotated about the datum axis varies within the tolerance"),
    "runout": ("↗", "runout", "circular runout: each section's wobble when rotated on the datum axis"),
    "mmc": ("Ⓜ", "modifier", "maximum material condition: tolerance applies at the largest pin / smallest hole, with bonus as the feature departs from MMC"),
    "lmc": ("Ⓛ", "modifier", "least material condition: protects minimum wall; bonus as the feature departs from LMC"),
    "rfs": ("", "modifier", "regardless of feature size: no bonus; the default in ASME Y14.5-2009+"),
    "datum": ("", "concept", "a theoretically exact plane/axis/point established from datum features, in the order of the feature control frame (primary 3 points, secondary 2, tertiary 1)"),
    "basic dimension": ("", "concept", "a boxed, theoretically exact dimension; its tolerance comes from a feature control frame"),
}


def _gdt(ctx: Ctx) -> dict:
    """Explain symbols of geometric tolerances, and work out a true position.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.
    """
    t = ctx.text.lower()
    m = re.search(r"(?:dx|x)\s*[=:]?\s*([-\d.]+).*?(?:dy|y)\s*[=:]?\s*([-\d.]+)", t)
    if m and re.search(r"position|deviation|offset", t):
        dx, dy = float(m.group(1)), float(m.group(2))
        tp = 2 * math.hypot(dx, dy)
        text = f"Measured offset x {dx:g}, y {dy:g}: positional deviation Ø{tp:.4g}."
        tol = re.search(r"(?:tolerance|tol|ø|⌀)\s*(?:of\s*)?([\d.]+)", t)
        data = dict(true_position=tp)
        if tol:
            T = float(tol.group(1))
            bonus = 0.0
            mmc = re.search(r"mmc\s*(?:of|=|:)?\s*([\d.]+)", t)
            act = re.search(r"(?:actual|measured)\s*(?:size|hole|diameter|ø)?\s*(?:of|=|:)?\s*([\d.]+)", t)
            if mmc and act:
                bonus = abs(float(act.group(1)) - float(mmc.group(1)))
                text += f" Bonus tolerance from size departure: {bonus:.4g}."
            allowed = T + bonus
            text += f" Allowed Ø{allowed:.4g}: {'PASS' if tp <= allowed else 'FAIL'}."
            data.update(allowed=allowed, ok=tp <= allowed)
        return {"text": text, "data": data}
    hits = [k for k in sorted(GDT, key=len, reverse=True) if re.search(r"\b" + re.escape(k) + r"\b", t)]
    if not hits:
        return {"text": "GD&T controls: form (flatness, straightness, circularity, cylindricity), profile (line, surface), "
                        "orientation (perpendicularity, parallelism, angularity), location (position), runout (circular, "
                        "total), modifiers MMC/LMC/RFS. Ask about any of them, or give me measured x/y offsets and the "
                        "position tolerance to check a hole.", "data": {}}
    parts = []
    for k in hits[:3]:
        sym, cat, desc = GDT[k]
        parts.append(f"{k.capitalize()} {sym} ({cat}): {desc}.")
    return {"text": " ".join(parts), "data": {"topics": hits[:3]}}


register(Calc("gdt", "GD&T", "mfg",
              [r"gd ?& ?t|gd and t|geometric dimensioning", r"true position|positional tolerance|\bposition tolerance\b",
               r"flatness|perpendicularity|parallelism|cylindricity|circularity|concentricity|runout|angularity|profile of",
               r"\bmmc\b|\blmc\b|bonus tolerance|feature control frame|\bdatum\b"], [], _gdt, "true position for x 0.03, y 0.04 with tolerance Ø0.1", 1.3))


# --- injection moulding -----------------------------------------------------------------------------------------------

# plastic: (cavity pressure MPa, melt °C, mould °C, ejection °C, thermal diffusivity mm²/s, shrinkage %)
MOULD = {"abs": (35, 230, 60, 90, 0.11, 0.5), "pp": (25, 220, 40, 95, 0.09, 1.6), "pc": (60, 300, 90, 130, 0.12, 0.6),
         "pa66": (40, 280, 80, 150, 0.12, 1.5), "nylon": (40, 280, 80, 150, 0.12, 1.5), "pom": (50, 210, 90, 130, 0.10, 2.0),
         "hdpe": (25, 220, 40, 95, 0.12, 2.5), "pmma": (50, 240, 70, 95, 0.11, 0.5), "petg": (35, 250, 30, 70, 0.10, 0.4),
         "ps": (30, 210, 40, 80, 0.09, 0.5), "tpu": (30, 200, 30, 60, 0.10, 1.0)}


def _moulding(ctx: Ctx) -> dict:
    """Give wall thickness, draft and cooling time for moulded parts.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).

    Returns:
        dict: A dictionary with ``text`` and ``data``.

    Raises:
        MissingInput: If ``key is None``.
    """
    t = ctx.text.lower()
    key = next((k for k in MOULD if re.search(r"\b" + k + r"\b", t)), None)
    if key is None:
        key = {"polypropylene": "pp", "polycarbonate": "pc", "acetal": "pom", "delrin": "pom", "acrylic": "pmma",
               "polyethylene": "hdpe", "polystyrene": "ps"}.get(next((w for w in ("polypropylene", "polycarbonate", "acetal", "delrin", "acrylic", "polyethylene", "polystyrene") if w in t), ""), None)
    if key is None:
        raise MissingInput("the plastic (ABS, PP, PC, nylon, POM...)")
    pc, Tm, Tw, Te, a, shrink = MOULD[key]
    p = ctx.p
    text = f"{key.upper()} moulding:"
    data = {"plastic": key}
    A = p.get("A")
    if A is None and ctx.dims:
        A = ctx.dims[0][0][0] * ctx.dims[0][0][1]
    if A:
        cav = int(p.get("cav") or 1)
        F = pc * 1e6 * A * cav
        text += f" projected area {ctx.f(A * cav, 'A')} at ~{pc} MPa cavity pressure needs ~{F / 9806.65:.0f} t of clamp force ({ctx.f(F, 'F')}), add 10-20% margin;"
        data["clamp_t"] = F / 9806.65
    if p.get("wall"):
        s = p["wall"]
        tc = s ** 2 / (math.pi ** 2 * a * 1e-6) * math.log(8 / math.pi ** 2 * (Tm - Tw) / (Te - Tw))
        text += f" a {s*1e3:g} mm wall cools in ~{tc:.1f} s (melt {Tm} °C, mould {Tw} °C, eject {Te} °C);"
        data["cooling_s"] = tc
    text += f" shrinkage ~{shrink}% (scale the cavity by {1 + shrink / 100:.4f}); draft ≥1° (2°+ for textured faces); keep walls uniform."
    return {"text": text, "data": data}


register(Calc("moulding", "injection moulding", "mfg", [r"injection mou?ld", r"clamp(?:ing)? (?:force|tonnage)", r"mou?ld(?:ing)?\b.*(?:cool|shrink|tonnage)", r"cooling time"],
              [Param("A", ("A",), r"projected|area"), Param("wall", ("L",), r"wall|thick"), Param("cav", ("1",), r"cavit")],
              _moulding, "injection moulding ABS, 120x80 mm projected area, 2 mm wall, 2 cavities", 1.3))
