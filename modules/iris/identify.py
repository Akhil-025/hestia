"""Iris: what is this, and how big is it?

identify(path) asks the local vision model for a structured description (what the object is, what kind of part,
material, countable features like gear teeth or holes, markings), reads any text on it (part numbers like 6204-2RS,
M8, SKF), and measures it from the photo with OpenCV: outline, bounding size, area, roundness, holes, and for a gear
the number of teeth from the ripple of its outline.

A photo has no scale of its own, so millimetres need one of:
* a size you give ("it's 40 mm across", "the long side is 120 mm"),
* something of known size beside it, which you name ("next to a credit card", "on A4 paper", "with a ₹10 coin"),
* otherwise sizes are reported in pixels and only the shape is used, and Hephaestus asks for one dimension.

Everything runs locally: the vision model through Ollama, measuring with OpenCV, reading text with Tesseract or the
vision model.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

PART_TYPES = ("gear", "bolt", "screw", "nut", "washer", "bearing", "shaft", "rod", "pin", "pulley", "sprocket", "spring",
              "bracket", "plate", "beam", "bar", "tube", "pipe", "flange", "coupling", "spacer", "housing", "knob", "pcb",
              "3d print", "tool", "other", "none")

IDENTIFY_PROMPT = """Look at this photo and identify the main object. Reply with ONLY a JSON object, no other text:
{"object": "short name", "category": "mechanical part|tool|electronics|3d print|vehicle|appliance|furniture|plant|animal|food|building|landmark|document|person|scene|other",
 "description": "one or two sentences: what it is, what it is used for",
 "part_type": "gear|bolt|screw|nut|washer|bearing|shaft|rod|pin|pulley|sprocket|spring|bracket|plate|beam|bar|tube|pipe|flange|coupling|spacer|housing|knob|pcb|3d print|tool|other|none",
 "material": "best guess of material, e.g. steel, stainless steel, aluminium, brass, plastic, PLA, wood, or unknown",
 "finish": "e.g. machined, cast, painted, anodised, printed, rusty",
 "teeth": null, "holes": null, "threaded": null,
 "markings": "any text, numbers or logos printed or stamped on it, or empty",
 "reference": "any object of known size also in the photo: coin, credit card, ruler, A4 paper, pen, hand, or none",
 "confidence": 0.0}
Use numbers for teeth and holes when you can count them, true/false for threaded."""

# Known sizes for scale. Coins: India's 2019 series; others common worldwide.
REFERENCES_MM = {
    "credit card": (85.60, 53.98), "debit card": (85.60, 53.98), "id card": (85.60, 53.98), "aadhaar card": (85.60, 53.98),
    "a4": (297.0, 210.0), "a4 paper": (297.0, 210.0), "a4 sheet": (297.0, 210.0), "letter paper": (279.4, 215.9),
    "₹1 coin": (20.0,), "1 rupee coin": (20.0,), "re 1 coin": (20.0,), "₹2 coin": (23.0,), "2 rupee coin": (23.0,),
    "₹5 coin": (25.0,), "5 rupee coin": (25.0,), "₹10 coin": (27.0,), "10 rupee coin": (27.0,),
    "us quarter": (24.26,), "quarter": (24.26,), "1 euro coin": (23.25,), "euro coin": (23.25,), "2 euro coin": (25.75,),
    "uk pound coin": (23.43,), "pound coin": (23.43,),
}


@dataclass
class Measurement:
    """Measurement record."""
    ok: bool = False
    px_length: float = 0.0          # long side of the outline's minimum-area rectangle
    px_width: float = 0.0
    px_diameter: float = 0.0        # enclosing circle
    px_area: float = 0.0
    circularity: float = 0.0        # 1.0 = perfect circle
    holes: int = 0
    hole_px_diameters: list = field(default_factory=list)
    teeth: Optional[int] = None
    mm_per_px: Optional[float] = None
    scale_from: str = ""            # what gave the scale
    image_px: tuple = (0, 0)
    note: str = ""

    def mm(self, px: float) -> Optional[float]:
        """Convert pixels to millimetres; None without a scale.

        Args:
            px (float): The length in pixels.

        Returns:
            Optional[float]: The converted value.
        """
        return round(px * self.mm_per_px, 2) if self.mm_per_px and px else None

    @property
    def length_mm(self):
        """The length in mm.

        Returns:
            The length in mm.
        """
        return self.mm(self.px_length)

    @property
    def width_mm(self):
        """The width in mm.

        Returns:
            The width in mm.
        """
        return self.mm(self.px_width)

    @property
    def diameter_mm(self):
        """The diameter in mm.

        Returns:
            The diameter in mm.
        """
        return self.mm(self.px_diameter)

    @property
    def area_mm2(self):
        """The area in mm².

        Returns:
            The area in mm².
        """
        return round(self.px_area * self.mm_per_px ** 2, 1) if self.mm_per_px else None

    def to_dict(self) -> dict:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict: The fields by name.
        """
        d = asdict(self)
        d.update(length_mm=self.length_mm, width_mm=self.width_mm, diameter_mm=self.diameter_mm, area_mm2=self.area_mm2,
                 hole_mm=[self.mm(h) for h in self.hole_px_diameters] if self.mm_per_px else [])
        return d


@dataclass
class Identification:
    """Identification record."""
    path: str
    object: str = "unknown object"
    category: str = "other"
    description: str = ""
    part_type: str = "none"
    material: str = "unknown"
    finish: str = ""
    teeth: Optional[int] = None
    holes: Optional[int] = None
    threaded: Optional[bool] = None
    markings: str = ""
    reference: str = "none"
    confidence: float = 0.0
    text: str = ""                  # text read from the photo
    text_engine: str = ""
    measurement: Measurement = field(default_factory=Measurement)
    model_used: bool = False

    @property
    def engineering(self) -> bool:
        """Worth handing to Hephaestus: a physical object made by someone, not a plant, pet, person, place or page.

        Returns:
            bool: True for yes, False for no.
        """
        if self.part_type not in ("none", "other", ""):
            return True
        return self.category in ("mechanical part", "tool", "electronics", "3d print")

    def to_dict(self) -> dict:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict: The fields by name.
        """
        d = asdict(self)
        d["measurement"] = self.measurement.to_dict()
        d["engineering"] = self.engineering
        return d


# ------------------------------------------------------------------ vision answer -> fields
def parse_vision(raw: str) -> dict:
    """Lenient JSON from a small vision model: code fences, trailing commas, single quotes, prose around it.

    Args:
        raw (str): What the language model wrote.

    Returns:
        dict: The parsed vision.
    """
    if not raw:
        return {}
    s = raw.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        body = m.group(0)
        for attempt in (body, re.sub(r",\s*([}\]])", r"\1", body),
                        re.sub(r",\s*([}\]])", r"\1", body).replace("'", '"').replace("None", "null")
                        .replace("True", "true").replace("False", "false")):
            try:
                data = json.loads(attempt)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue
    # last resort: "object: gear" lines
    out = {}
    for key in ("object", "category", "description", "part_type", "material", "markings", "reference"):
        mm = re.search(rf"\b{key}\b\s*[:=]\s*\"?([^\"\n,}}]+)", s, re.I)
        if mm:
            out[key] = mm.group(1).strip()
    if not out and len(s) < 400:
        out["description"] = s
    return out


def _int(v) -> Optional[int]:
    """Read a small number; None when it isn't one.

    Args:
        v: The value.

    Returns:
        Optional[int]: A small number.
    """
    try:
        i = int(float(v))
        return i if 0 < i < 1000 else None
    except (TypeError, ValueError):
        return None


def _norm_part(v: str, obj: str) -> str:
    """Name the kind of part in one of the known words.

    Args:
        v (str): The value.
        obj (str): The value to turn into something simple.

    Returns:
        str: The kind of part in one of the known words.
    """
    low = f"{v or ''} {obj or ''}".lower()
    for p in PART_TYPES:
        if re.search(rf"\b{re.escape(p)}s?\b", low):
            return p
    for word, p in (("cog", "gear"), ("sprocket", "sprocket"), ("ball bearing", "bearing"), ("hex", "bolt"),
                    ("axle", "shaft"), ("angle", "bracket"), ("l-bracket", "bracket"), ("sheet", "plate"),
                    ("cylinder", "rod"), ("disc", "spacer"), ("disk", "spacer"), ("ring", "spacer")):
        if word in low:
            return p
    return "other" if (v or "").strip() and v.strip().lower() != "none" else "none"


# ------------------------------------------------------------------ measuring
def _load_gray(path: str, max_side: int = 1600):
    """Load a photo in grey, made smaller when it is large.

    Args:
        path (str): Filesystem path to work on.
        max_side (int): Maximum side. Defaults to ``1600``.

    Returns:
        A photo in grey.
    """
    import cv2
    import numpy as np
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        try:
            from PIL import Image, ImageOps
            from core.image_formats import enable_heic
            enable_heic()
            pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            return None, 1.0
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), f


def _segment(gray):
    """Binary mask of foreground objects: Otsu on a blurred image, foreground taken as whichever side the border
    pixels are NOT, then closed so a shiny edge doesn't split the outline.

    Args:
        gray: The picture without colours.

    Returns:
        The mask: white where the object is.
    """
    import cv2
    import numpy as np
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([th[0, :], th[-1, :], th[:, 0], th[:, -1]])
    if border.mean() > 127:
        th = 255 - th
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k, iterations=2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=1)
    return th


def _count_teeth(contour) -> Optional[int]:
    """Teeth = the dominant ripple frequency of the outline's radius around its centre (FFT).

    Args:
        contour: The outlines found in the picture.

    Returns:
        Optional[int]: The computed teeth.
    """
    import numpy as np
    pts = contour.reshape(-1, 2).astype(float)
    if len(pts) < 60:
        return None
    c = pts.mean(0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    r = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    order = np.argsort(ang)
    grid = np.linspace(-math.pi, math.pi, 1024, endpoint=False)
    rr = np.interp(grid, ang[order], r[order], period=2 * math.pi)
    rr = rr - rr.mean()
    if rr.std() / (r.mean() or 1) < 0.02:
        return None                                   # smooth outline: no teeth
    spec = np.abs(np.fft.rfft(rr))
    spec[:6] = 0                                      # ovality and off-centre are low frequencies
    k = int(np.argmax(spec[:300]))
    if spec[k] < 4 * np.median(spec[6:300]):
        return None
    return k if 6 <= k <= 250 else None


def _ref_key(text: str) -> Optional[str]:
    """Find the coin, card or other thing of known size that is mentioned.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[str]: The coin.
    """
    low = (text or "").lower().replace("rs.", "₹").replace("rs ", "₹").replace("inr ", "₹")
    low = re.sub(r"₹\s+", "₹", low)
    return next((k for k in sorted(REFERENCES_MM, key=len, reverse=True) if k in low), None)


def _reference_scale(contours, main_idx: int, reference: str, areas) -> tuple[Optional[float], str, int]:
    """(mm per px, label, contour index) of the named reference object, or (None, '', -1).

    Args:
        contours: The outlines found in the picture.
        main_idx (int): The number of the object to measure.
        reference (str): The thing of known size beside it.
        areas: The areas of the outlines, in pixels.

    Returns:
        tuple[Optional[float], str, int]: (mm per px, label, contour index) of the named reference
            object, or (None, '', -1).
    """
    import cv2
    ref_key = _ref_key(reference)
    if not ref_key:
        return None, "", -1
    size = REFERENCES_MM[ref_key]
    best = None
    for i, c in enumerate(contours):
        if i == main_idx or areas[i] < 200:
            continue
        if len(size) == 1:                              # coin: the roundest other blob
            per = cv2.arcLength(c, True) or 1
            circ = 4 * math.pi * areas[i] / per ** 2
            if circ > 0.8:
                (_, _), rad = cv2.minEnclosingCircle(c)
                cand = (circ, size[0] / (2 * rad), f"the {ref_key} ({size[0]:g} mm)", i)
                best = max(best, cand) if best else cand
        else:                                           # card or sheet: a rectangle with the right proportions
            (_, _), (w, h), _ = cv2.minAreaRect(c)
            if min(w, h) <= 0:
                continue
            ratio = max(w, h) / min(w, h)
            want = size[0] / size[1]
            fill = areas[i] / (w * h)
            if abs(ratio - want) < 0.12 * want and fill > 0.85:
                cand = (fill, size[0] / max(w, h), f"the {ref_key} ({size[0]:g}×{size[1]:g} mm)", i)
                best = max(best, cand) if best else cand
    if best:
        return best[1], best[2], best[3]
    return None, "", -1


_KNOWN = re.compile(r"(?P<what>long side|length|long|width|wide|short side|diameter|across|outer diameter|od|dia|"
                    r"thickness|thick|height|tall)?[^\d]{0,20}?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>mm|cm|m|in|inch|inches|\")\b"
                    r"(?:\s*(?P<what2>long|wide|across|in diameter|diameter|dia|thick|tall|high))?", re.I)
_UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4}


def known_size(note: str) -> Optional[tuple[str, float]]:
    """('length'|'width'|'diameter'|'thickness', mm) from "it's 40 mm across", "the long side is 12 cm".

    Args:
        note (str): Note text.

    Returns:
        Optional[tuple[str, float]]: ('length'|'width'|'diameter'|'thickness', mm) from "it's 40 mm
            across", "the long side is 12 cm".
    """
    for m in _KNOWN.finditer(note or ""):
        what = (m.group("what") or m.group("what2") or "").lower()
        mm = float(m.group("num")) * _UNIT_MM[m.group("unit").lower()]
        if what in ("diameter", "across", "outer diameter", "od", "dia", "in diameter"):
            return "diameter", mm
        if what in ("width", "wide", "short side"):
            return "width", mm
        if what in ("thickness", "thick", "height", "tall", "high"):
            return "thickness", mm
        return "length", mm
    return None


def measure(path: str, note: str = "", reference: str = "") -> Measurement:
    """Outline measurements of the main object; millimetres when *note* or *reference* gives a scale.

    Args:
        path (str): Filesystem path to work on.
        note (str): A remark. Defaults to ``''``.
        reference (str): The thing of known size beside it. Defaults to ``''``.

    Returns:
        Measurement: The computed value.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return Measurement(note="OpenCV isn't installed (pip install opencv-python), so I can't measure from the photo.")
    gray, f = _load_gray(path)
    if gray is None:
        return Measurement(note="I couldn't open that image.")
    mask = _segment(gray)
    contours, hier = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return Measurement(note="I couldn't separate the object from the background.", image_px=gray.shape[::-1])
    H, W = gray.shape
    areas = [cv2.contourArea(c) for c in contours]
    hier = hier[0]
    outer = [i for i in range(len(contours)) if hier[i][3] < 0]
    def touches(c):
        """Whether an outline touches the edge of the picture, so that the object isn't whole.

        Args:
            c: The outline.

        Returns:
            The value of ``x <= 1 or y <= 1 or x + w >= W - 1 or (y + h >= H - 1)``.
        """
        x, y, w, h = cv2.boundingRect(c)
        return x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1
    cands = [i for i in outer if areas[i] > 0.002 * W * H]
    pick = [i for i in cands if not touches(contours[i])] or cands
    if not pick:
        return Measurement(note="Nothing big enough to measure.", image_px=(W, H))
    ref_scale, ref_label, ref_idx = (None, "", -1)
    if _ref_key(f"{reference} {note}"):
        # find the reference first, so a card or sheet bigger than the part isn't measured as the part
        outer_contours = [contours[i] if i in pick else np.zeros((1, 1, 2), np.int32) for i in range(len(contours))]
        ref_scale, ref_label, ref_idx = _reference_scale(outer_contours, -1, f"{reference} {note}",
                                                         [areas[i] if i in pick else 0 for i in range(len(contours))])
    rest = [i for i in pick if i != ref_idx] or pick
    main = max(rest, key=lambda i: areas[i])
    if ref_idx >= 0 and _ref_key(f"{reference} {note}") in ("a4", "a4 paper", "a4 sheet", "letter paper"):
        inner = [i for i in range(len(contours)) if hier[i][3] == ref_idx and areas[i] > 0.002 * W * H]
        if inner:                                  # the part lying on the sheet is a hole in the sheet's mask
            main = max(inner, key=lambda i: areas[i])
    c = contours[main]
    (_, _), (rw, rh), _ = cv2.minAreaRect(c)
    (_, _), rad = cv2.minEnclosingCircle(c)
    per = cv2.arcLength(c, True) or 1
    circ = 4 * math.pi * areas[main] / per ** 2
    holes, hole_d = 0, []
    child = hier[main][2]
    while child >= 0:
        if areas[child] > 0.002 * areas[main]:
            holes += 1
            (_, _), hr = cv2.minEnclosingCircle(contours[child])
            hole_d.append(round(2 * hr / f, 1))
        child = hier[child][0]
    hull = cv2.convexHull(c)
    solidity = areas[main] / (cv2.contourArea(hull) or 1)
    hull_round = cv2.contourArea(hull) / (math.pi * rad * rad or 1)        # a gear's hull fills its circle
    teeth = _count_teeth(c) if solidity < 0.97 and hull_round > 0.75 and max(rw, rh) < 1.15 * min(rw, rh) else None
    m = Measurement(ok=True, px_length=round(max(rw, rh) / f, 1), px_width=round(min(rw, rh) / f, 1),
                    px_diameter=round(2 * rad / f, 1), px_area=round(areas[main] / f / f, 1), circularity=round(circ, 3),
                    holes=holes, hole_px_diameters=sorted(hole_d, reverse=True), teeth=teeth,
                    image_px=(int(W / f), int(H / f)))
    known = known_size(note)
    if known and known[0] != "thickness":
        px = {"length": m.px_length, "width": m.px_width, "diameter": m.px_diameter}[known[0]]
        if px:
            m.mm_per_px, m.scale_from = known[1] / px, f"the {known[0]} you gave ({known[1]:g} mm)"
    if m.mm_per_px is None and ref_scale:
        m.mm_per_px, m.scale_from = ref_scale * f, ref_label
    if m.mm_per_px is None:
        m.note = ("No scale in the photo, so sizes are in pixels. Tell me one dimension (\"it's 40 mm across\") or "
                  "photograph it next to a credit card, a coin or on A4 paper.")
    else:
        m.note = "Sizes from a photo are rough (±5-10%, more if the camera was at an angle)."
    return m


# ------------------------------------------------------------------ the whole thing
def identify(path: str, vision: Optional[Callable[[str, str], str]] = None, note: str = "", lang: str = "eng") -> Identification:
    """Say what an object is, and measure it when something of known size lies beside it.

    Args:
        path (str): Filesystem path to work on.
        vision (Optional[Callable[[str, str], str]]): Asks a model that can see. Optional.
        note (str): Note text. Defaults to ``''``.
        lang (str): Language code. Defaults to ``'eng'``.

    Returns:
        Identification: The ``Identification``.
    """
    ident = Identification(path=str(path))
    raw = ""
    if vision is not None:
        try:
            raw = vision(str(path), IDENTIFY_PROMPT) or ""
        except Exception:
            logger.info("vision identification failed", exc_info=True)
    data = parse_vision(raw)
    if data:
        ident.model_used = True
        ident.object = str(data.get("object") or ident.object)[:80]
        ident.category = str(data.get("category") or "other").lower()[:40]
        ident.description = str(data.get("description") or "")[:400]
        ident.material = str(data.get("material") or "unknown")[:60]
        ident.finish = str(data.get("finish") or "")[:60]
        ident.teeth, ident.holes = _int(data.get("teeth")), _int(data.get("holes"))
        th = data.get("threaded")
        ident.threaded = th if isinstance(th, bool) else (str(th).lower() == "true" if th is not None else None)
        ident.markings = str(data.get("markings") or "")[:160]
        ident.reference = str(data.get("reference") or "none")[:60]
        try:
            ident.confidence = max(0.0, min(1.0, float(data.get("confidence") or 0.5)))
        except (TypeError, ValueError):
            ident.confidence = 0.5
    ident.part_type = _norm_part(str(data.get("part_type") or ""), f"{ident.object} {note}")
    try:
        from modules.iris import ocr
        ident.text, ident.text_engine = ocr.read_text(str(path), vision if not ocr.tesseract_available() else None, lang)
    except Exception:
        logger.debug("ocr during identify failed", exc_info=True)
    ident.measurement = measure(str(path), note, ident.reference if ident.reference.lower() != "none" else "")
    if ident.teeth is None and ident.measurement.teeth and ident.part_type in ("gear", "sprocket", "pulley", "other"):
        ident.teeth = ident.measurement.teeth
    if ident.holes is None and ident.measurement.ok:
        ident.holes = ident.measurement.holes
    return ident


def describe(ident: Identification) -> str:
    """Say what was recognised and measured.

    Args:
        ident (Identification): What was recognised.

    Returns:
        str: The text.
    """
    m = ident.measurement
    head = f"This looks like {_a(ident.object)}" + (f" ({ident.description})" if ident.description else "") + "."
    if not ident.model_used:
        head = ("The vision model isn't answering (is Ollama running with llava?), so I can only measure the outline."
                if m.ok else "I couldn't identify or measure this photo: the vision model isn't answering and "
                             + (m.note or "the outline wasn't clear") )
    bits = []
    if ident.material and ident.material != "unknown":
        bits.append(f"material looks like {ident.material}" + (f", {ident.finish}" if ident.finish else ""))
    if ident.teeth:
        bits.append(f"{ident.teeth} teeth")
    if ident.holes:
        bits.append(f"{ident.holes} hole(s)")
    if ident.threaded:
        bits.append("threaded")
    marks = " ".join(x for x in (ident.markings, ident.text) if x).strip()
    if marks:
        bits.append(f"markings: {marks[:120]}")
    if m.ok and m.mm_per_px:
        size = (f"about {m.diameter_mm:g} mm across" if m.circularity > 0.75 or ident.teeth else f"about {m.length_mm:g} × {m.width_mm:g} mm")
        bits.append(f"{size} (scale from {m.scale_from})")
    elif m.ok:
        bits.append(f"outline {m.px_length:.0f} × {m.px_width:.0f} px")
    return head + (" " + "; ".join(bits).capitalize() + "." if bits else "") + (f" {m.note}" if m.note and m.ok else "")


def _a(noun: str) -> str:
    """Put "a" or "an" before a noun.

    Args:
        noun (str): The word to put after it.

    Returns:
        str: The finished text.
    """
    noun = (noun or "object").strip()
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun
