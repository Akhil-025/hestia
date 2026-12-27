"""
modules/iris/skills.py

Iris's deeper abilities: finding the events in your photos from when and where they were taken, and choosing the best
shot of each burst by measuring sharpness, exposure and contrast. Nothing is moved or deleted.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from core.dates import resolve_range
from core.skills import Skills, listed, plural

SKILLS = Skills("iris")


def _taken(row: dict) -> Optional[datetime]:
    """When a photo was taken.

    Args:
        row (dict): Its record.

    Returns:
        Optional[datetime]: The time, without a zone.
    """
    raw = str(row.get("date_taken") or "").strip()
    for text in (raw[:19], raw[:10].replace(":", "-") + raw[10:19]):
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            continue
    return None


def _km(a: dict, b: dict) -> float:
    """Distance between two photos.

    Args:
        a (dict): A record.
        b (dict): Another.

    Returns:
        float: Kilometres; 0 when either has no position.
    """
    if None in (a.get("gps_lat"), a.get("gps_lon"), b.get("gps_lat"), b.get("gps_lon")):
        return 0.0
    p, q = math.radians(a["gps_lat"]), math.radians(b["gps_lat"])
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b["gps_lon"] - a["gps_lon"]) / 2) ** 2
    return 12742 * math.asin(min(1.0, math.sqrt(h)))


def events(rows: list[dict], least: int = 5) -> list[list[dict]]:
    """Split photos into events where the pause between them is long for this collection, or the place jumps.

    Args:
        rows (list[dict]): Photo records.
        least (int): Fewest photos in an event. Defaults to ``5``.

    Returns:
        list[list[dict]]: The events in order; each photo has its time under ``at``.
    """
    pics = sorted(({**r, "at": t} for r in rows if (t := _taken(r))), key=lambda r: r["at"])
    if not pics:
        return []
    gaps = [math.log1p((b["at"] - a["at"]).total_seconds() / 60) for a, b in zip(pics, pics[1:])]
    # A pause ends an event when it stands out from the ten before and after it, is over three hours and not just a night's sleep.
    out, now = [], [pics[0]]
    for i, (a, b) in enumerate(zip(pics, pics[1:])):
        near = sorted(gaps[max(0, i - 10):i + 11])
        usual, hours, far = near[len(near) // 2], (b["at"] - a["at"]).total_seconds() / 3600, _km(a, b)
        away = _km(now[0], b) > 60 and _km(now[0], a) > 60        # still on the same trip far from where it began
        if hours > 3 and gaps[i] > usual + 1.5 and (hours > (30 if away else 16) or far > 25) or far > 150 and hours > 1:
            out.append(now)
            now = []
        now.append(b)
    out.append(now)
    return [e for e in out if len(e) >= least]


@SKILLS.add("iris_photo_events", r"(?:find|show|list)(?: me)? the (?:events|occasions|outings) in my photos(?: (?:from|in|of) (?P<when>.+))?", r"what (?:events|occasions) are in my photos(?: (?:from|in) (?P<when>.+))?", r"tell the story of my (?P<when>.+?) in photos")
def photo_events(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """The events in your photos, newest first.

    Say, for example: "find the events in my photos from March".

    Args:
        ir (Any): Iris.
        text (str): The request.
        m (dict): ``when``, a period.

    Returns:
        tuple[str, dict]: The events in your photos, newest first.
    """
    rows = [r for r in ir.db.get_all_files(limit=100000) if str(r.get("file_type") or "image").startswith("image") or r.get("date_taken")]
    if m.get("when"):
        span = resolve_range(m["when"])
        if span is None:
            raise ValueError(f"I couldn't read \"{m['when']}\" as a period. Try \"from March\" or \"from last week\"")
        rows = [r for r in rows if (t := _taken(r)) and span.start <= t.date() <= span.end]
    found = events(rows)
    if not found:
        raise ValueError("I see no events there. I need at least five photos close together that carry the time they were taken")
    out, lines = [], []
    for e in reversed(found):
        a, b = e[0]["at"], e[-1]["at"]
        places = [p for p in dict.fromkeys(str(r.get("location_name") or "").split(",")[0] for r in e) if p]
        when = f"{a.day} {a:%b %Y}" if a.date() == b.date() else f"{a.day} {a:%b} to {b.day} {b:%b %Y}"
        out.append({"from": a.isoformat(), "to": b.isoformat(), "photos": len(e), "places": places, "ids": [r["id"] for r in e]})
        caption = max((str(r.get("caption") or "") for r in e), key=len, default="")
        lines.append(f"- {when}: {plural(len(e), 'photo')}{' in ' + listed(places[:3]) if places else ''}{', such as photo ' + str(e[len(e) // 2]['id']) + ': ' + caption[:80] if caption else ''}")
    return f"{plural(len(found), 'event')} in {plural(sum(x['photos'] for x in out), 'photo')}:\n" + "\n".join(lines[:15]) + (f"\nand {len(lines) - 15} earlier" if len(lines) > 15 else ""), {"events": out}


def quality(pixels: np.ndarray) -> dict[str, float]:
    """Measure one photo.

    Args:
        pixels (np.ndarray): Grey values 0 to 255, on a small copy.

    Returns:
        dict[str, float]: ``sharp``, ``light`` and ``contrast``, each 0 to 1, and ``score``.
    """
    g = pixels.astype(np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    h, w = lap.shape
    tiles = [float(lap[i * h // 4:(i + 1) * h // 4, j * w // 4:(j + 1) * w // 4].var()) for i in range(4) for j in range(4)]
    # The sharpest quarter of the picture counts, so a portrait with a soft background isn't called blurred.
    sharp = min(1.0, math.log1p(sum(sorted(tiles)[-4:]) / 4) / math.log1p(2500))
    clipped = float(((g < 4) | (g > 251)).mean())
    light = max(0.0, 1 - abs(float(g.mean()) - 122) / 122) * (1 - min(1.0, 2 * clipped))
    contrast = min(1.0, float(np.percentile(g, 95) - np.percentile(g, 5)) / 190)
    return {"sharp": sharp, "light": light, "contrast": contrast, "score": 0.6 * sharp + 0.25 * light + 0.15 * contrast}


def _grey(path: str) -> Optional[np.ndarray]:
    """A small grey copy of a photo.

    Args:
        path (str): The file.

    Returns:
        Optional[np.ndarray]: The pixels, or None if it can't be read.
    """
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im.draft("L", (1024, 1024))
            im = ImageOps.exif_transpose(im).convert("L")
            im.thumbnail((640, 640))
            return np.asarray(im)
    except Exception:
        return None


@SKILLS.add("iris_best_shots", r"(?:find|show|pick|choose)(?: me)? (?:the|my) best (?:shots?|photos?|pictures?)(?: (?:from|of|in) (?P<when>.+))?", r"which of my similar photos (?:should i keep|are best|is best)", r"which photos can i delete")
def best_shots(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """The best of each group of photos taken within a minute.

    Say, for example: "pick the best shots from last week".

    Args:
        ir (Any): Iris.
        text (str): The request.
        m (dict): ``when``, a period.

    Returns:
        tuple[str, dict]: Which to keep and which are weaker.
    """
    pics = sorted(({**r, "at": t} for r in ir.db.get_all_files(limit=100000) if (t := _taken(r)) and Path(str(r["file_path"])).suffix.lower() in (".jpg", ".jpeg", ".png", ".heic", ".webp")), key=lambda r: r["at"])
    if m.get("when"):
        span = resolve_range(m["when"])
        if span is None:
            raise ValueError(f"I couldn't read \"{m['when']}\" as a period. Try \"from March\" or \"from last week\"")
        pics = [r for r in pics if span.start <= r["at"].date() <= span.end]
    bursts: list[list[dict]] = []
    for r in pics:
        if bursts and (r["at"] - bursts[-1][-1]["at"]).total_seconds() <= 60 and _km(bursts[-1][-1], r) < 0.2:
            bursts[-1].append(r)
        else:
            bursts.append([r])
    bursts = [b for b in bursts if len(b) > 1][-60:]
    if not bursts:
        raise ValueError("I see no groups of photos taken within a minute of each other there")
    out, lines = [], []
    for b in reversed(bursts):
        marks = [(quality(g), r) for r in b if (g := _grey(r["file_path"])) is not None and min(g.shape) > 8]
        if len(marks) < 2:
            continue
        marks.sort(key=lambda x: -x[0]["score"])
        (top, keep), rest = marks[0], marks[1:]
        why = max(("sharp", "sharper"), ("light", "better lit"), ("contrast", "clearer"), key=lambda k: top[k[0]] - sum(q[k[0]] for q, _ in rest) / len(rest))[1]
        soft = [r["id"] for q, r in rest if q["score"] < top["score"] - 0.08]
        out.append({"keep": keep["id"], "weaker": soft, "group": [r["id"] for r in b], "score": round(top["score"], 3)})
        lines.append(f"- {keep['at'].day} {keep['at']:%b %Y, %H:%M}: photo {keep['id']} of {len(marks)} ({why})" + (f"; clearly weaker: {listed(soft)}" if soft else "; the others are about as good"))
    if not out:
        raise ValueError("I couldn't open enough of those photos to compare them. Are they still where they were?")
    n = sum(len(o["weaker"]) for o in out)
    return f"Best of {plural(len(out), 'group')} of similar photos:\n" + "\n".join(lines[:15]) + (f"\nand {len(lines) - 15} more groups" if len(lines) > 15 else "") + f"\n{plural(n, 'photo')} clearly weaker. I judge sharpness and light, not faces or moments, and I haven't deleted anything.", {"groups": out}


from modules.iris import media_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(media_skills.SKILLS.items)

from modules.iris import explain_skills  # noqa: E402

SKILLS.items.update(explain_skills.SKILLS.items)
