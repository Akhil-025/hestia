"""
modules/orpheus/solids.py

Things in space and on the drawing board, from a plan of simple bodies: 3D models as STL, OBJ, GLB, 3MF and OpenSCAD, 2D drawings as
DXF, and moving pictures from shapes that follow a path.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from core import meshes
from core.sheet import COLOURS, INK, Sheet

#: The form of a plan for a 3D model.
MODEL_FORM = ('{"title": "...", "unit": "mm", "parts": [{"name": "...", "kind": "box|cylinder|cone|sphere|torus|prism|lathe|extrude", "size": [x, y, z], "at": [x, y, z], "turn": [degrees around x, y, z], "colour": "#rrggbb", "points": [[r, z], ...], "sides": 6}]}\n'
              '"size" is the whole outer width, depth and height of the part. "at" is the middle of its bottom; z is up, the ground is z = 0. A cylinder, cone and prism stand upright before "turn". "lathe" needs "points" (radius, height) from bottom to top and is turned round z: good for vases, bottles, chess pieces, nozzles. "extrude" needs "points" (x, y) of an outline and size [0, 0, height]. '
              'Between 3 and 40 parts that touch or go a little into each other so that nothing floats. Think about real proportions first.')
DRAWING_FORM = ('{"title": "...", "unit": "mm", "things": [{"kind": "line", "p": [x1, y1, x2, y2]}, {"kind": "rect", "p": [x, y, width, height]}, {"kind": "circle", "p": [x, y, radius]}, {"kind": "arc", "p": [x, y, radius, from_degrees, to_degrees]}, {"kind": "poly", "p": [x1, y1, x2, y2, x3, y3]}, {"kind": "text", "p": [x, y, height], "text": "..."}]}\n'
                'x goes right and y goes up. Real sizes; up to 80 things.')
MOTION_FORM = ('{"title": "...", "size": [640, 360], "ground": "#rrggbb", "seconds": 4, "shapes": [{"kind": "oval|box|star|triangle|text", "size": [w, h], "colour": "#rrggbb", "text": "...", "path": [[time, x, y, scale, turn_degrees, opacity_0_to_1], ...]}]}\n'
               'Later shapes lie in front. Each path has 1 to 12 points in time from 0 to the end; "ease" ("soft", "fall", "rise" or "even") may stand beside it. The last point equals the first, so that it runs as a loop. 2 to 25 shapes.')


def _spin(p: np.ndarray, deg: Sequence[float]) -> np.ndarray:
    """Turn points round x, then y, then z.

    Args:
        p (np.ndarray): The points.
        deg (Sequence[float]): The angles.

    Returns:
        np.ndarray: The points.
    """
    for axis, a in enumerate(deg):
        if a:
            c, s, i, j = math.cos(math.radians(a)), math.sin(math.radians(a)), (axis + 1) % 3, (axis + 2) % 3
            m = np.eye(3)
            m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
            p = p @ m.T
    return p


def _ring(rows: list[tuple[float, float]], n: int, ax: float = 1, ay: float = 1) -> list:
    """Triangles of a body that is turned round z.

    Args:
        rows (list[tuple[float, float]]): Radius and height, from below.
        n (int): How many sides.
        ax (float): Stretches it along x. Defaults to ``1``.
        ay (float): Stretches it along y. Defaults to ``1``.

    Returns:
        list: Triangles, closed at both ends.
    """
    rows = ([] if rows[0][0] < 1e-9 else [(0.0, rows[0][1])]) + list(rows) + ([] if rows[-1][0] < 1e-9 else [(0.0, rows[-1][1])])
    out = []
    pts = [[(r * ax * math.cos(2 * math.pi * k / n), r * ay * math.sin(2 * math.pi * k / n), z) for k in range(n)] for r, z in rows]
    for i in range(len(rows) - 1):
        for k in range(n):
            a, b, c, d = pts[i][k], pts[i][(k + 1) % n], pts[i + 1][(k + 1) % n], pts[i + 1][k]
            if rows[i][0] > 1e-9:
                out.append((a, b, c))
            if rows[i + 1][0] > 1e-9:
                out.append((a, c, d))
    return out


def _ears(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """An outline cut into triangles.

    Args:
        pts (list[tuple[float, float]]): The outline, against the clock.

    Returns:
        list[tuple[int, int, int]]: Which corners belong together.
    """
    left, out = list(range(len(pts))), []
    turn = lambda a, b, c: (pts[b][0] - pts[a][0]) * (pts[c][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[c][0] - pts[a][0])          # noqa: E731
    while len(left) > 3:
        for i in range(len(left)):
            a, b, c = left[i - 1], left[i], left[(i + 1) % len(left)]
            if turn(a, b, c) > 1e-12 and not any(turn(a, b, p) >= 0 and turn(b, c, p) >= 0 and turn(c, a, p) >= 0 for p in left if p not in (a, b, c)):
                out.append((a, b, c))
                left.pop(i)
                break
        else:
            left.pop()                                                              # it crosses itself; the rest is good enough
    return [*out, (left[0], left[1], left[2])]


def _kind(p):
    """The checked shape of a part.

    Args:
        p (dict): The part.

    Returns:
        str: Its kind, ``box`` when none is given.

    Raises:
        ValueError: For a shape that can't be made.
    """
    k = str(p.get("kind") or "box").lower()
    if k not in {"box","cylinder","cone","sphere","torus","lathe","extrude","prism"}:
        raise ValueError(f"Unsupported solid {k}")
    return k

def _sides(p):
    """The checked number of sides of a prism.

    Args:
        p (dict): The part.

    Returns:
        int: From 3 to 64.

    Raises:
        ValueError: For any other number.
    """
    value = float(p.get("sides", 6))
    if not value.is_integer() or not 3 <= value <= 64:
        raise ValueError("Prisms require 3 to 64 sides")
    return int(value)

def body(p: dict) -> np.ndarray:
    """The triangles of one part.

    Args:
        p (dict): As in ``MODEL_FORM``.

    Returns:
        np.ndarray: Triangles, 3 corners with 3 numbers each.

    Raises:
        ValueError: When its numbers make no body.
    """
    kind = _kind(p)
    size = [abs(float(v)) for v in (p.get("size") or [10, 10, 10])]
    x, y, z = (size * 3)[:3] if len(size) == 1 else (*size, 0, 0)[:3]
    n = 48
    if kind in ("cylinder", "cone", "sphere") and len(size) == 2:                   # a diameter and a height
        x, y, z = size[0], size[0], size[1]
    if kind == "box":
        c = [(a * x / 2, b * y / 2, h) for h in (0, z) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        t = [(c[i], c[j], c[k]) for i, j, k in ((0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7))]
    elif kind == "sphere":
        t = _ring([(0.5 * math.sin(math.pi * i / 24), z * (0.5 - 0.5 * math.cos(math.pi * i / 24))) for i in range(25)], n, x, y)
    elif kind == "cone":
        t = _ring([(0.5, 0), (0, z)], n, x, y)
    elif kind == "torus":
        r, big = z / 2, max((x - z) / 2, z * 0.51)
        g = [[((big + r * math.cos(v)) * math.cos(u), (big + r * math.cos(v)) * math.sin(u), r + r * math.sin(v)) for v in (2 * math.pi * j / 20 for j in range(20))] for u in (2 * math.pi * i / n for i in range(n))]
        t = [q for i in range(n) for j in range(20) for a, b, c, d in ((g[i][j], g[(i + 1) % n][j], g[(i + 1) % n][(j + 1) % 20], g[i][(j + 1) % 20]),) for q in ((a, b, c), (a, c, d))]
    elif kind == "lathe":
        rows = [(abs(float(a)), float(b)) for a, b in p["points"]]
        t = _ring(rows if rows[-1][1] >= rows[0][1] else rows[::-1], n)
    elif kind == "extrude":
        pts = [(float(a), float(b)) for a, b in p["points"]]
        pts = pts[:-1] if pts[0] == pts[-1] else pts
        if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])) < 0:
            pts = pts[::-1]
        z, ears = z or size[0] or 5, _ears(pts)
        t = [((*pts[c], 0), (*pts[b], 0), (*pts[a], 0)) for a, b, c in ears] + [((*pts[a], z), (*pts[b], z), (*pts[c], z)) for a, b, c in ears]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            t += [((*a, 0), (*b, 0), (*b, z)), ((*a, 0), (*b, z), (*a, z))]
    else:
        t = _ring([(0.5, 0), (0.5, z)], _sides(p) if kind == "prism" else n, x, y)
    m = np.array(t, dtype=float)
    if not np.isfinite(m).all() or np.ptp(m.reshape(-1, 3), axis=0).min() <= 0:
        raise ValueError(f"The part {p.get('name') or kind} has no size")
    turn = [float(v) for v in (p.get("turn") or [0, 0, 0])]
    return _spin(m.reshape(-1, 3), turn).reshape(-1, 3, 3) + np.array([float(v) for v in (p.get("at") or [0, 0, 0])][:3])


def _colour(p: dict, i: int) -> str:
    """The colour of a part.

    Args:
        p (dict): The part.
        i (int): Its place in the plan.

    Returns:
        str: The colour of a part.
    """
    c = str(p.get("colour") or p.get("color") or "")
    return c if re.fullmatch(r"#[0-9a-fA-F]{6}", c) else COLOURS[i % 8]


def model(d: dict) -> list[tuple[str, str, np.ndarray]]:
    """All parts of a model.

    Args:
        d (dict): The plan.

    Returns:
        list[tuple[str, str, np.ndarray]]: Name, colour and triangles of each.

    Raises:
        ValueError: When none can be built.
    """
    out = []
    for i, p in enumerate(d["parts"][:200]):
        if _kind(p) == "prism":
            _sides(p)
        try:
            out.append((str(p.get("name") or f"part {i + 1}"), _colour(p, i), body(p)))
        except (ValueError, KeyError, TypeError, IndexError):
            continue
    if not out:
        raise ValueError("None of the parts could be built")
    return out


def _scad(d: dict) -> str:
    """A model for OpenSCAD, where every size can be changed.

    Args:
        d (dict): The plan.

    Returns:
        str: The source.
    """
    out = [f"// {re.sub(r'[^ -~]', ' ', str(d.get('title') or 'Model'))}, made by Hestia. Sizes in mm.", "$fn = 64;", ""]
    for i, p in enumerate(d["parts"][:200]):
        if _kind(p) == "prism":
            _sides(p)
        try:
            body(p)
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        kind, s = _kind(p), [abs(float(v)) for v in (p.get("size") or [10, 10, 10])]
        x, y, z = (s * 3)[:3] if len(s) == 1 else (s[0], s[0], s[1]) if len(s) == 2 and kind in ("cylinder", "cone", "sphere") else (*s, 0, 0)[:3]
        at, turn = [float(v) for v in (p.get("at") or [0, 0, 0])][:3], [float(v) for v in (p.get("turn") or [0, 0, 0])]
        g = lambda *v: "[" + ", ".join(f"{q:g}" for q in v) + "]"                                                  # noqa: E731
        shape = {"box": f"translate({g(-x / 2, -y / 2, 0)}) cube({g(x, y, z)});", "sphere": f"translate({g(0, 0, z / 2)}) scale({g(x, y, z)}) sphere(d = 1);", "cone": f"scale({g(x, y, z)}) cylinder(d1 = 1, d2 = 0, h = 1);",
                 "torus": f"translate({g(0, 0, z / 2)}) rotate_extrude() translate({g(max((x - z) / 2, z * 0.51), 0)}) circle(d = {z:g});", "prism": f"scale({g(x, y, z)}) cylinder(d = 1, h = 1, $fn = {_sides(p) if kind == 'prism' else 6});"}.get(kind, f"scale({g(x, y, z)}) cylinder(d = 1, h = 1);")
        if kind in ("lathe", "extrude"):
            pts = [(abs(float(a)) if kind == "lathe" else float(a), float(b)) for a, b in p["points"]]
            if kind == "lathe":
                pts = [(0, pts[0][1]), *pts, (0, pts[-1][1])]
            shape = ("rotate_extrude()" if kind == "lathe" else f"linear_extrude({z or s[0] or 5:g})") + f" polygon([{', '.join(g(*q) for q in pts)}]);"
        out.append(f"// {re.sub(r'[^ -~]', ' ', str(p.get('name') or f'part {i + 1}'))}\ncolor(\"{_colour(p, i)}\") translate({g(*at)}) rotate({g(*turn)}) {shape}\n")
    return "\n".join(out)


def view(parts: list[tuple[str, str, np.ndarray]], path: Path, title: str = "") -> Path:
    """A picture of a model, seen from the corner.

    Args:
        parts (list[tuple[str, str, np.ndarray]]): From ``model``.
        path (Path): A PNG.
        title (str): Unused in the picture; names the drawing. Defaults to ``''``.

    Returns:
        Path: The file.
    """
    from PIL import Image, ImageDraw
    a, b = math.radians(-35), math.radians(28)
    right, up = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a) * math.sin(b), math.cos(a) * math.sin(b), math.cos(b)])
    eye = np.cross(right, up)
    t = np.concatenate([p for _, _, p in parts])
    rgb = np.concatenate([np.tile([int(c[k:k + 2], 16) for k in (1, 3, 5)], (len(p), 1)) for _, c, p in parts])
    most = np.ptp(t.reshape(-1, 3), axis=0).max() / 24
    for _ in range(7):                                                  # large faces are cut up, so that near ones cover far ones correctly
        big = np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max(axis=1) > most
        if not big.any() or len(t) > 150_000:
            break
        a0, b0, c0 = t[big].transpose(1, 0, 2)
        ab, bc, ca = (a0 + b0) / 2, (b0 + c0) / 2, (c0 + a0) / 2
        t = np.concatenate([t[~big], *(np.stack(q, axis=1) for q in ((a0, ab, ca), (ab, b0, bc), (ca, bc, c0), (ab, bc, ca)))])
        rgb = np.concatenate([rgb[~big], *[rgb[big]] * 4])
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    front = n @ eye > 0
    t, rgb, n = t[front], rgb[front], n[front]
    shade = (0.5 + 0.5 * np.clip(n @ (np.array([0.35, -0.55, 0.76]) / 1.0), 0, 1))[:, None]
    q = np.stack([t @ right, -(t @ up)], axis=-1)
    lo, hi = q.reshape(-1, 2).min(0), q.reshape(-1, 2).max(0)
    k, big = 1720 / max(hi - lo), 1920
    q = (q - (lo + hi) / 2) * k + big / 2
    im = Image.new("RGB", (big, big), "#f4f6f7")
    im.info["Title"] = title
    d = ImageDraw.Draw(im)
    for i in np.argsort((t.mean(axis=1)) @ eye):
        d.polygon([tuple(p) for p in q[i]], fill=tuple(int(v) for v in rgb[i] * shade[i]))
    im.resize((960, 960), Image.Resampling.LANCZOS).save(path)
    return path


def save_model(d: dict, path: Path) -> Path:
    """Save a 3D model in the format of its ending.

    Args:
        d (dict): The plan.
        path (Path): Where to: ``.stl``, ``.obj``, ``.glb``, ``.3mf``, ``.scad`` or ``.png``.

    Returns:
        Path: The file.
    """
    kind, parts = path.suffix[1:].lower(), model(d)
    if kind == "png":
        return view(parts, path, str(d.get("title") or ""))
    if kind == "scad":
        path.write_text(_scad(d), encoding="utf-8")
    else:
        meshes.save(parts, path)
    return path


def sizes(d: dict) -> tuple[float, float, float]:
    """The outer sizes of a model.

    Args:
        d (dict): The plan.

    Returns:
        tuple[float, float, float]: Width, depth and height.
    """
    t = np.concatenate([p for _, _, p in model(d)]).reshape(-1, 3)
    x, y, z = np.ptp(t, axis=0)
    return float(x), float(y), float(z)


# -- drawings ----------------------------------------------------------------------------------------------------------------

def _things(d: dict) -> list[tuple[str, list[float], str]]:
    """The parts of a drawing that can be used.

    Args:
        d (dict): The plan.

    Returns:
        list[tuple[str, list[float], str]]: Kind, numbers and words.
    """
    need, out = {"line": 4, "rect": 4, "circle": 3, "arc": 5, "poly": 6, "text": 3}, []
    for t in d["things"][:400]:
        k, p = str(t.get("kind")), [float(v) for v in t.get("p") or []]
        if k in need and len(p) >= need[k] and all(map(math.isfinite, p)):
            out.append((k, p, str(t.get("text") or "")))
    return out


def dxf(d: dict) -> str:
    """A drawing as DXF (R12, which every CAD program and laser cutter opens).

    Args:
        d (dict): The plan.

    Returns:
        str: The file.

    Raises:
        ValueError: When nothing can be drawn.
    """
    rows, things = ["0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1009", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"], _things(d)
    if not things:
        raise ValueError("There is nothing in that drawing")

    def add(kind: str, *pairs: Any) -> None:
        """Add an entity.

        Args:
            kind (str): Its name.
            *pairs (Any): Group codes and values in turn.
        """
        rows.extend(["0", kind, "8", "TEXT" if kind == "TEXT" else "0", *(f"{v:.6f}" if isinstance(v, float) else str(v) for v in pairs)])
    for k, p, text in things:
        if k == "rect":
            x, y, w, h = p[:4]
            p, k = [x, y, x + w, y, x + w, y + h, x, y + h, x, y], "poly"
        if k in ("line", "poly"):
            for i in range(0, len(p) - 3, 2):
                add("LINE", 10, p[i], 20, p[i + 1], 11, p[i + 2], 21, p[i + 3])
        elif k == "circle":
            add("CIRCLE", 10, p[0], 20, p[1], 40, abs(p[2]))
        elif k == "arc":
            add("ARC", 10, p[0], 20, p[1], 40, abs(p[2]), 50, p[3], 51, p[4])
        else:
            add("TEXT", 10, p[0], 20, p[1], 40, abs(p[2]) or 3.0, 1, re.sub(r"[\r\n]+", " ", text).encode("ascii", "replace").decode())
    return "\n".join([*rows, "0", "ENDSEC", "0", "EOF", ""])


def drawing(d: dict) -> Sheet:
    """A drawing on a sheet.

    Args:
        d (dict): The plan.

    Returns:
        Sheet: It.

    Raises:
        ValueError: When nothing can be drawn.
    """
    things, pts = _things(d), []
    for k, p, _ in things:
        pts += [(p[0] - abs(p[2]), p[1] - abs(p[2])), (p[0] + abs(p[2]), p[1] + abs(p[2]))] if k in ("circle", "arc") else [(p[0], p[1]), (p[0] + p[2], p[1] + p[3])] if k == "rect" else [(p[0], p[1])] if k == "text" else list(zip(p[::2], p[1::2]))
    if not pts:
        raise ValueError("There is nothing in that drawing")
    x0, x1, y0, y1 = min(x for x, _ in pts), max(x for x, _ in pts), min(y for _, y in pts), max(y for _, y in pts)
    k = min(740 / max(x1 - x0, 1e-9), 440 / max(y1 - y0, 1e-9))
    s = Sheet(842, 595, title=str(d.get("title") or "Drawing"))
    X, Y = (lambda x: 421 + (x - (x0 + x1) / 2) * k), (lambda y: 270 - (y - (y0 + y1) / 2) * k)
    for kind, p, text in things:
        if kind == "circle":
            s.oval(X(p[0]), Y(p[1]), abs(p[2]) * k, abs(p[2]) * k, line=INK)
        elif kind == "rect":
            s.box(X(min(p[0], p[0] + p[2])), Y(max(p[1], p[1] + p[3])), abs(p[2]) * k, abs(p[3]) * k, line=INK)
        elif kind == "arc":
            end = p[4] if p[4] > p[3] else p[4] + 360
            s.line([(X(p[0] + abs(p[2]) * math.cos(math.radians(a))), Y(p[1] + abs(p[2]) * math.sin(math.radians(a)))) for a in np.linspace(p[3], end, 60)], INK)
        elif kind == "text":
            s.words(X(p[0]), Y(p[1]) - max(7, abs(p[2]) * k) * 1.1, 300, max(7, abs(p[2]) * k) * 1.4, text, max(7, min(24, abs(p[2]) * k)), at="start")
        else:
            s.line([(X(a), Y(b)) for a, b in zip(p[::2], p[1::2])], INK)
    s.box(20, 20, 802, 555, line=INK, thick=1.6)
    s.box(562, 530, 260, 45, line=INK)
    s.words(570, 533, 244, 20, s.title, 12, bold=True, at="start")
    s.words(570, 553, 244, 18, f"Unit: {d.get('unit') or 'mm'}. Scaled to fit; measure in the DXF.", 8.5, at="start")
    return s


# -- moving pictures ---------------------------------------------------------------------------------------------------------

_EASE: dict[str, Callable[[float], float]] = {"even": lambda t: t, "soft": lambda t: t * t * (3 - 2 * t), "fall": lambda t: t * t, "rise": lambda t: 1 - (1 - t) ** 2}


def _where(path: list, t: float, ease: str) -> list[float]:
    """Where a shape is at a time.

    Args:
        path (list): Its points: time, x, y, scale, turn, opacity.
        t (float): The time.
        ease (str): Of ``_EASE``; "bounce" falls and rises in turn.

    Returns:
        list[float]: x, y, scale, turn and opacity.
    """
    rows = sorted(([float(v) for v in (*p, *[0, 0, 0, 1, 0, 1][len(p):])][:6] for p in path), key=lambda p: p[0])
    if t <= rows[0][0]:
        return rows[0][1:]
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        if t <= b[0]:
            way = ("fall" if b[2] > a[2] else "rise") if ease == "bounce" else ease
            u = _EASE.get(way, _EASE["soft"])((t - a[0]) / max(1e-9, b[0] - a[0]))
            return [p + (q - p) * u for p, q in zip(a[1:], b[1:])]
    return rows[-1][1:]


def frames(d: dict, fps: int = 20) -> tuple[list[Any], int]:
    """The pictures of an animation.

    Args:
        d (dict): As in ``MOTION_FORM``.
        fps (int): Pictures a second. Defaults to ``20``.

    Returns:
        tuple[list[Any], int]: Pillow images and the pictures a second.

    Raises:
        ValueError: When it has no shapes.
    """
    from PIL import Image, ImageDraw

    from modules.orpheus.film import font
    w, h = (max(64, min(1280, int(v))) for v in (d.get("size") or [640, 360])[:2])
    long = max(0.5, min(12.0, float(d.get("seconds") or 4)))
    ok = lambda c, other: c if re.fullmatch(r"#[0-9a-fA-F]{6}", str(c or "")) else other                          # noqa: E731
    ground, k, art = ok(d.get("ground"), "#ffffff"), 2, []
    for i, s in enumerate(d["shapes"][:60]):
        sw, sh = (max(2, min(2000, float(v))) for v in ([*(s.get("size") or [60, 60]), 60])[:2])
        kind, c = str(s.get("kind") or "oval"), ok(s.get("colour") or s.get("color"), COLOURS[i % 8])
        im = Image.new("RGBA", (int(sw * k), int(sh * k)), (*(int(c[j:j + 2], 16) for j in (1, 3, 5)), 0))
        g, a, b = ImageDraw.Draw(im), im.width - 1, im.height - 1
        if kind == "text":
            t = str(s.get("text") or "")
            px = max(8, int(sh * k * 0.8))
            f = font(px, t, True)
            while f is not None and px > 8 and g.textlength(t, font=f) > im.width:
                px = int(px * 0.92)
                f = font(px, t, True)
            if f is not None:
                g.text((im.width / 2, im.height / 2), t, font=f, fill=c, anchor="mm")
        elif kind == "box":
            g.rounded_rectangle((0, 0, a, b), min(a, b) * 0.08, fill=c)
        elif kind == "triangle":
            g.polygon([(a / 2, 0), (a, b), (0, b)], fill=c)
        elif kind == "star":
            g.polygon([(a / 2 + a / 2 * (1 if j % 2 == 0 else 0.42) * math.sin(math.pi * j / 5), b / 2 - b / 2 * (1 if j % 2 == 0 else 0.42) * math.cos(math.pi * j / 5)) for j in range(10)], fill=c)
        else:
            g.ellipse((0, 0, a, b), fill=c)
        art.append((im, s.get("path") or [[0, w / 2, h / 2]], str(s.get("ease") or "soft")))
    if not art:
        raise ValueError("Nothing moves in that animation")
    out, n = [], max(2, round(long * fps))
    for i in range(n):
        f = Image.new("RGBA", (w, h), ground)
        for im, path, ease in art:
            x, y, scale, turn, clear = _where(path, i / fps if len(path) > 1 else 0, ease)
            z = max(0.01, min(20, abs(scale))) / k
            p = im.resize((max(1, round(im.width * z)), max(1, round(im.height * z))), Image.Resampling.LANCZOS)
            if turn % 360:
                p = p.rotate(-turn, Image.Resampling.BICUBIC, expand=True)
            if clear < 1:
                p.putalpha(p.getchannel("A").point(lambda v, q=max(0.0, clear): int(v * q)))
            f.alpha_composite(p.crop((max(0, -round(x - p.width / 2)), max(0, -round(y - p.height / 2)), p.width, p.height)), (min(w - 1, max(0, round(x - p.width / 2))), min(h - 1, max(0, round(y - p.height / 2))))) if x + p.width / 2 > 0 and y + p.height / 2 > 0 and x - p.width / 2 < w and y - p.height / 2 < h else None
        out.append(f.convert("RGB"))
    return out, fps


def save_motion(d: dict, path: Path) -> Path:
    """Save an animation.

    Args:
        d (dict): The plan.
        path (Path): Where to: ``.gif``, ``.webp`` or ``.mp4``.

    Returns:
        Path: The file.
    """
    pics, fps = frames(d, 30 if path.suffix == ".mp4" else 20)
    if path.suffix == ".mp4":
        import tempfile

        from modules.orpheus.voices import run
        with tempfile.TemporaryDirectory() as at:
            for i, p in enumerate(pics):
                p.crop((0, 0, p.width // 2 * 2, p.height // 2 * 2)).save(Path(at) / f"{i:04d}.jpg", quality=94)
            run(["-framerate", str(fps), "-stream_loop", str(max(0, math.ceil(6 * fps / len(pics)) - 1)), "-i", str(Path(at) / "%04d.jpg"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)])
    else:
        pics[0].save(path, save_all=True, append_images=pics[1:], duration=round(1000 / fps), loop=0)
    return path
