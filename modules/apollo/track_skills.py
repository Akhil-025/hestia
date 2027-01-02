"""
modules/apollo/track_skills.py

Runs, rides and walks from a watch or a phone: GPX, TCX and FIT files, as Garmin, Strava, Coros, Amazfit and others export them. The file
stays where it is, and the places you went to aren't kept: only time, distance, climb, pulse and your fastest stretches.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from xml.etree import ElementTree

from core.local_files import need
from core.skills import Skills

SKILLS = Skills("apollo")
_LARGEST = 60_000_000
_KINDS = (("run", "running"), ("cycl|bik|ride", "cycling"), ("walk", "walking"), ("hik|trek", "hiking"), ("swim", "swimming"), ("row", "rowing"), ("strength|gym", "strength"))


@dataclass
class Point:
    """One moment of a workout."""

    at: float
    metres: float
    height: Optional[float] = None
    pulse: Optional[float] = None


def _kind(words: str) -> str:
    """The sort of workout.

    Args:
        words (str): What the file or its name says.

    Returns:
        str: Such as ``running``; ``workout`` when nothing says.
    """
    return next((k for p, k in _KINDS if re.search(p, words, re.I)), "workout")


def _apart(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The distance between two places.

    Args:
        a (tuple[float, float]): Latitude and longitude.
        b (tuple[float, float]): The other.

    Returns:
        float: Metres.
    """
    p, q = math.radians(a[0]), math.radians(b[0])
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(h)))


def _time(text: str) -> float:
    """A moment in a file.

    Args:
        text (str): Such as "2026-12-30T01:12:05Z".

    Returns:
        float: Seconds since 1970.
    """
    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


def _xml(path: Path) -> ElementTree.Element:
    """A GPX or TCX file.

    Args:
        path (Path): The file.

    Returns:
        ElementTree.Element: Its root.

    Raises:
        ValueError: When it is broken or not what it says.
    """
    raw = path.read_bytes()
    if re.search(rb"<!(?:DOCTYPE|ENTITY)", raw[:20000], re.I):      # a real workout has none; they can make a small file explode
        raise ValueError("That file isn't an ordinary workout file, so I don't open it")
    try:
        return ElementTree.fromstring(raw)
    except ElementTree.ParseError as exc:
        raise ValueError("That file is broken; export it again") from exc


def read(path: Path) -> tuple[str, list[Point], dict[str, float]]:
    """The points of a workout.

    Args:
        path (Path): A .gpx, .tcx or .fit file.

    Returns:
        tuple[str, list[Point], dict[str, float]]: Its sort, its points in order, and what the watch itself summed up (``metres``, ``climb``, ``kcal``, ``moving``), where the file has it.

    Raises:
        ValueError: When it can't be read or has no times.
    """
    if path.stat().st_size > _LARGEST:
        raise ValueError("That file is too large for a workout")
    end, out, said = path.suffix.lower(), [], {}
    if end == ".fit":
        try:
            from garmin_fit_sdk import Decoder, Stream
        except ImportError:
            raise ValueError("FIT files need one more package: pip install garmin-fit-sdk. Or export the workout as GPX") from None
        stream = Stream.from_file(str(path))
        decoder = Decoder(stream)
        if not decoder.is_fit():
            raise ValueError("That isn't a FIT file, whatever its name says")
        d, _ = decoder.read()
        s = (d.get("session_mesgs") or [{}])[0]
        for r in d.get("record_mesgs") or []:
            if isinstance(r.get("timestamp"), datetime):
                h = r.get("enhanced_altitude", r.get("altitude"))
                out.append(Point(r["timestamp"].timestamp(), float(r.get("distance") or (out[-1].metres if out else 0)), h, r.get("heart_rate")))
        for a, b in (("metres", "total_distance"), ("climb", "total_ascent"), ("kcal", "total_calories"), ("moving", "total_timer_time")):
            if isinstance(s.get(b), (int, float)):
                said[a] = float(s[b])
        kind = _kind(f"{s.get('sport', '')} {path.stem}")
    else:
        root = _xml(path)
        tag = lambda e: e.tag.rsplit("}", 1)[-1]
        sport, far, last = "", 0.0, None
        for e in root.iter():
            if tag(e) == "Activity":
                sport = e.get("Sport", "")
            elif tag(e) == "trk":
                sport = next((x.text or "" for x in e if tag(x) in ("type", "name")), "")
                sport += " " + next((x.text or "" for x in e if tag(x) == "type"), "")
            elif tag(e) in ("trkseg", "Lap", "Track"):
                last = None                                        # a pause: the way between two pieces wasn't run
            elif tag(e) in ("trkpt", "Trackpoint"):
                v = {tag(x): (x.text or "").strip() for x in e.iter()}
                when = v.get("time") or v.get("Time")
                if not when:
                    continue
                place = (float(e.get("lat")), float(e.get("lon"))) if e.get("lat") else (float(v["LatitudeDegrees"]), float(v["LongitudeDegrees"])) if v.get("LatitudeDegrees") else None
                if v.get("DistanceMeters"):
                    far = float(v["DistanceMeters"])
                elif place and last:
                    far += _apart(last, place)
                last = place or last
                h, hr = v.get("ele") or v.get("AltitudeMeters"), v.get("hr") or v.get("Value")
                out.append(Point(_time(when), far, float(h) if h else None, float(hr) if hr else None))
        kind = _kind(f"{sport} {path.stem}")
    out.sort(key=lambda p: p.at)
    if len(out) < 2 or out[-1].at - out[0].at < 30:
        raise ValueError("There is no timed workout in that file; a planned route has no times")
    return kind, out, said


def fastest(points: list[Point], metres: float) -> Optional[float]:
    """The shortest time for some distance anywhere in a workout.

    Args:
        points (list[Point]): In order.
        metres (float): The distance.

    Returns:
        Optional[float]: Seconds; None when it was shorter.
    """
    best, i = math.inf, 0
    for j in range(1, len(points)):
        while i + 1 < j and points[j].metres - points[i + 1].metres >= metres:
            i += 1
        d = points[j].metres - points[i].metres
        if d >= metres:
            best = min(best, (points[j].at - points[i].at) * metres / d)
    return best if math.isfinite(best) else None


def figures(points: list[Point], said: dict[str, float]) -> dict[str, Any]:
    """What a workout comes to.

    Args:
        points (list[Point]): In order.
        said (dict[str, float]): The watch's own sums.

    Returns:
        dict[str, Any]: ``km``, ``minutes``, ``moving`` (minutes), ``climb`` (m), ``pulse``, ``top_pulse``, ``kcal``, ``best`` (seconds for 1, 5 and 10 km) and ``drift`` (how much the pulse rose against the speed, in percent).
    """
    total = points[-1].at - points[0].at
    moving = sum(b.at - a.at for a, b in zip(points, points[1:]) if 0 < b.at - a.at <= 30 and (b.metres - a.metres) / (b.at - a.at) > 0.4)
    climb, low = 0.0, None
    for p in points:                                               # a climb counts from 3 m: less is the noise of the sensor
        if p.height is None:
            continue
        if low is None or p.height < low:
            low = p.height
        elif p.height - low >= 3:
            climb += p.height - low
            low = p.height
    beats = [p.pulse for p in points if p.pulse and 30 < p.pulse < 240]
    out = {"km": said.get("metres", points[-1].metres - points[0].metres) / 1000, "minutes": total / 60, "moving": said.get("moving", moving or total) / 60, "climb": said.get("climb", climb), "pulse": sum(beats) / len(beats) if beats else None, "top_pulse": max(beats) if beats else None, "kcal": said.get("kcal"),
           "best": {k: t for k in (1, 5, 10) if (t := fastest(points, k * 1000))}, "drift": None}
    if len(beats) > 0.8 * len(points) and out["moving"] > 20:
        half = points[0].metres + (points[-1].metres - points[0].metres) / 2
        a, b = [p for p in points if p.metres <= half and p.pulse], [p for p in points if p.metres > half and p.pulse]
        if len(a) > 20 and len(b) > 20:
            per = lambda q: (q[-1].metres - q[0].metres) / max(1.0, q[-1].at - q[0].at) / (sum(p.pulse for p in q) / len(q))
            out["drift"] = 100 * (per(a) / per(b) - 1) if per(b) > 0 else None
    return out


def clock(s: float) -> str:
    """Seconds as people read them.

    Args:
        s (float): Seconds.

    Returns:
        str: Such as 5:42 or 1:02:09.
    """
    s = round(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


@SKILLS.add("apollo_import_workout", r"(?:import|add|load|read|log|analy[sz]e) (?:my |the |this )?(?:latest |last |newest |morning |evening |today's )?(?:run|ride|walk|hike|swim|workout|activity|track)?s?\b ?(?:from |in |file )?(?P<f>.+\.(?:gpx|tcx|fit)\b.*)", r"(?:import|load) my (?P<l>latest|last|newest) (?:run|ride|walk|hike|swim|workout|activity)(?: from (?:my )?(?:watch|garmin|strava|downloads))?")
def import_workout(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """A run, ride or walk from a GPX, TCX or FIT file, with its fastest stretches, put into your training log.

    Say, for example: "import my run from morning.gpx".

    Args:
        ap (Any): Apollo.
        text (str): "import my run from morning.gpx".
        m (dict): ``l`` takes the newest file.

    Returns:
        tuple[str, dict]: What it came to.
    """
    path = need(text if m.get("f") else "latest file", (".gpx", ".tcx", ".fit"), "workout file")
    kind, points, said = read(path)
    said_kind = _kind(text.lower().replace(path.name.lower(), ""))
    kind = said_kind if said_kind != "workout" else kind
    f = figures(points, said)
    began = datetime.fromtimestamp(points[0].at, timezone.utc)
    stamp, here = began.strftime("%Y-%m-%d %H:%M:%S"), began.astimezone()
    days = max(1, (datetime.now(timezone.utc) - began).days + 2)
    known = any(str(w.get("logged_at"))[:16] == stamp[:16] for w in ap.db.get_workouts(days))
    first = f"{kind.capitalize()} on {here:%d %b} at {here:%H:%M}: {f['km']:.2f} km in {clock(f['moving'] * 60)}"
    if f["km"] > 0.2:
        first += f", {f['km'] / (f['moving'] / 60):.1f} km/h" if kind == "cycling" else f", {clock(f['moving'] * 60 / f['km'])} a km"
    lines = [first + (f", {f['climb']:.0f} m up" if f["climb"] >= 10 else "") + "."]
    if f["pulse"]:
        lines.append(f"Pulse {f['pulse']:.0f} on average, {f['top_pulse']:.0f} at most." + (f" In the second half it rose {f['drift']:.0f}% against your speed, a sign of heat, thirst or going out too fast." if f["drift"] and f["drift"] > 5 else ""))
    if f["best"] and kind in ("running", "workout", "walking"):
        lines.append("Fastest " + ", ".join(f"{k} km in {clock(t)}" for k, t in f["best"].items()) + ".")
    if f["minutes"] - f["moving"] > 3:
        lines.append(f"You stood still for {f['minutes'] - f['moving']:.0f} minutes of it.")
    if known:
        lines.append("It was in your training log already, so I didn't add it twice.")
    else:
        note = f"{f['km']:.2f} km" + (f", {f['climb']:.0f} m up" if f["climb"] >= 10 else "") + (f", pulse {f['pulse']:.0f}" if f["pulse"] else "") + " (from a file)"
        ap.db.log_workout(kind, max(1, round(f["moving"])), note, stamp)
        lines.append("It is in your training log. The places aren't kept.")
    return " ".join(lines), {"kind": kind, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in f.items() if k != "best"}, "best": {str(k): round(v, 1) for k, v in f["best"].items()}, "added": not known}
