"""
CAD geometry on triangle meshes (numpy only): read/write STL (ASCII and binary) and OBJ, mass properties, mesh
checks (watertight, manifold, orientation, degenerate faces, shells), surface-mesh quality, repair (merge vertices,
drop degenerate/duplicate faces, make normals consistent and outward), slicing into layers (area and perimeter per
layer), overhang analysis and best print orientation, and parametric parts (box, cylinder, tube/washer/spacer, spur
gear) written straight to STL. STEP files are read for their header and entity counts.

STL has no units; Hephaestus assumes millimetres, as nearly every CAD and slicer does.
"""
from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Optional

import numpy as np


class MeshError(ValueError):
    """Raised for mesh errors."""
    pass


# --- I/O --------------------------------------------------------------------------------------------------------------

def load(path) -> np.ndarray:
    """Triangles as an (n, 3, 3) float array in the file's units (mm).

    Args:
        path: Filesystem path to work on.

    Returns:
        np.ndarray: What was read.

    Raises:
        MeshError: When nothing above fits.
    """
    p = Path(path)
    ext = p.suffix.lower()
    data = p.read_bytes()
    if ext == ".stl":
        return _stl(data)
    if ext == ".obj":
        return _obj(data.decode("utf-8", "ignore"))
    raise MeshError(f"I read STL and OBJ meshes; {ext or 'that file'} isn't one (export STL from your CAD, or convert "
                    "STEP with FreeCAD)")


def _stl(data: bytes) -> np.ndarray:
    """Read an STL file, in binary or text form.

    Args:
        data (bytes): Input data.

    Returns:
        np.ndarray: An STL file.

    Raises:
        MeshError: If ``len(v) % 3``.
    """
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            return rec["v"].astype(np.float64)
    text = data.decode("utf-8", "ignore")
    if "vertex" not in text:
        raise MeshError("that STL has no triangles I can read")
    nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    v = np.array(nums, dtype=np.float64)
    if len(v) % 3:
        raise MeshError("the ASCII STL is truncated")
    return v.reshape(-1, 3, 3)


def _obj(text: str) -> np.ndarray:
    """Read an OBJ file.

    Args:
        text (str): The text to work on.

    Returns:
        np.ndarray: An OBJ file.

    Raises:
        MeshError: If ``not faces``.
    """
    verts, faces = [], []
    for line in text.splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            for k in range(1, len(idx) - 1):
                faces.append((idx[0], idx[k], idx[k + 1]))
    if not faces:
        raise MeshError("that OBJ has no faces")
    V = np.array(verts)
    return V[np.array(faces)]


def save_stl(tris: np.ndarray, path, name: str = "hestia") -> Path:
    """Save triangles as a binary STL file.

    Args:
        tris (np.ndarray): The triangles of the shape.
        path: Filesystem path to work on.
        name (str): Name to use. Defaults to ``'hestia'``.

    Returns:
        Path: The ``Path``.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tris = np.asarray(tris, dtype=np.float32)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, ln, out=np.zeros_like(n), where=ln > 0)
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = n, tris
    header = (f"binary STL by Hestia/Hephaestus: {name}").encode()[:80].ljust(80, b" ")
    p.write_bytes(header + struct.pack("<I", len(tris)) + rec.tobytes())
    return p


# --- analysis ---------------------------------------------------------------------------------------------------------

def _index(tris: np.ndarray, tol: Optional[float] = None):
    """Join corners that lie in the same place.

    Args:
        tris (np.ndarray): The triangles of the shape.
        tol (Optional[float]): From which distance two corners count as one. Optional.

    Returns:
        The value of ``(V / counts, inv.reshape(-1, 3))``.
    """
    pts = tris.reshape(-1, 3)
    span = float(np.ptp(pts, axis=0).max()) if len(pts) else 1.0
    tol = tol or max(span * 1e-7, 1e-9)
    keys = np.round(pts / tol).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    V = np.zeros((len(uniq), 3))
    np.add.at(V, inv.ravel(), pts)
    counts = np.bincount(inv.ravel(), minlength=len(uniq))[:, None]
    return V / counts, inv.reshape(-1, 3)


def mass_properties(tris: np.ndarray) -> dict:
    """Work out volume, surface, centre and size of a model.

    Args:
        tris (np.ndarray): The triangles of the shape.

    Returns:
        dict: A dictionary with ``volume``, ``signed_volume``, ``area``, ``centroid``, ``bbox_min``,
            ``bbox_max``, ``size`` and ``triangles``.
    """
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    vol6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    V = vol6.sum() / 6.0
    centroid = ((a + b + c) * vol6[:, None]).sum(0) / (24.0 * V) if abs(V) > 1e-12 else (a + b + c).mean(0) / 3
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    return dict(volume=float(abs(V)), signed_volume=float(V), area=float(area.sum()), centroid=centroid.tolist(),
                bbox_min=lo.tolist(), bbox_max=hi.tolist(), size=(hi - lo).tolist(), triangles=int(len(tris)))


def check(tris: np.ndarray) -> dict:
    """Find holes, loose shells and wrong normals in a model.

    Args:
        tris (np.ndarray): The triangles of the shape.

    Returns:
        dict: A dictionary with ``vertices``, ``faces``, ``boundary_edges``, ``nonmanifold_edges``,
            ``inconsistent_edges``, ``degenerate_faces``, ``duplicate_faces``, ``shells``,
            ``watertight`` and ``inverted``.
    """
    V, F = _index(tris)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    span = float(np.ptp(V, axis=0).max()) if len(V) else 1.0
    degenerate = int((area <= (span * 1e-6) ** 2).sum()) + int(((F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])).sum())
    dup = len(F) - len(np.unique(np.sort(F, axis=1), axis=0))
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(E, axis=1)
    _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    boundary = int((cnt == 1).sum())
    nonmanifold = int((cnt > 2).sum())
    # orientation: each shared edge should appear once in each direction
    _, dcnt = np.unique(E, axis=0, return_counts=True)
    flipped_edges = int((dcnt > 1).sum())
    # shells via union-find over faces sharing edges
    parent = np.arange(len(F))

    def find(x):
        """Find the group that a triangle belongs to.

        Args:
            x: The number of the part.

        Returns:
            The group that a triangle belongs to.
        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    face_of_edge = np.tile(np.arange(len(F)), 3)
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    faces_s = face_of_edge[order]
    for k in range(1, len(order)):
        if inv_s[k] == inv_s[k - 1]:
            ra, rb = find(faces_s[k]), find(faces_s[k - 1])
            if ra != rb:
                parent[ra] = rb
    shells = len({find(i) for i in range(len(F))})
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)
    watertight = boundary == 0 and nonmanifold == 0
    return dict(vertices=int(len(V)), faces=int(len(F)), boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                inconsistent_edges=flipped_edges, degenerate_faces=degenerate, duplicate_faces=int(dup), shells=shells,
                watertight=watertight, inverted=watertight and vol < 0)


def quality(tris: np.ndarray) -> dict:
    """Surface triangle quality: aspect ratio (1 = equilateral) and minimum angles.

    Args:
        tris (np.ndarray): The triangles of the shape.

    Returns:
        dict: A dictionary with ``aspect_mean``, ``aspect_max``, ``slivers``, ``min_angle``,
            ``edge_min``, ``edge_max`` and ``edge_mean``.
    """
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(c - a, axis=1), np.linalg.norm(a - b, axis=1)
    s = (la + lb + lc) / 2
    area = np.sqrt(np.clip(s * (s - la) * (s - lb) * (s - lc), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        inr = area / s
        lmax = np.maximum(np.maximum(la, lb), lc)
        ar = np.where(inr > 0, lmax / (2 * math.sqrt(3) * inr), np.inf)
        cosA = np.clip((lb ** 2 + lc ** 2 - la ** 2) / (2 * lb * lc), -1, 1)
        cosB = np.clip((la ** 2 + lc ** 2 - lb ** 2) / (2 * la * lc), -1, 1)
        angs = np.degrees(np.stack([np.arccos(cosA), np.arccos(cosB)], 1))
        angs = np.concatenate([angs, (180 - angs.sum(1))[:, None]], 1)
    minang = np.nan_to_num(angs.min(1), nan=0.0)
    edges = np.concatenate([la, lb, lc])
    finite = ar[np.isfinite(ar)]
    return dict(aspect_mean=float(finite.mean()) if len(finite) else float("inf"),
                aspect_max=float(finite.max()) if len(finite) else float("inf"),
                slivers=int((minang < 5).sum()), min_angle=float(minang.min()) if len(minang) else 0.0,
                edge_min=float(edges.min()), edge_max=float(edges.max()), edge_mean=float(edges.mean()))


def repair(tris: np.ndarray) -> tuple[np.ndarray, list]:
    """Merge coincident vertices, drop degenerate and duplicate faces, make orientation consistent and outward.

    Args:
        tris (np.ndarray): The triangles of the shape.

    Returns:
        tuple[np.ndarray, list]: The values, in a fixed order: ``np.ndarray``, ``list``.
    """
    notes = []
    V, F = _index(tris)
    bad = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    span = float(np.ptp(V, axis=0).max())
    bad |= 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1) <= (span * 1e-6) ** 2
    if bad.any():
        notes.append(f"removed {int(bad.sum())} degenerate faces")
    F = F[~bad]
    _, keep = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
    if len(keep) < len(F):
        notes.append(f"removed {len(F) - len(keep)} duplicate faces")
    F = F[np.sort(keep)]
    # consistent orientation by BFS over shared edges
    from collections import defaultdict, deque
    edge_faces = defaultdict(list)
    for fi, (i, j, k) in enumerate(F):
        for e in ((i, j), (j, k), (k, i)):
            edge_faces[(min(e), max(e))].append(fi)
    seen = np.zeros(len(F), bool)
    flips = 0
    comps = []
    for start in range(len(F)):
        if seen[start]:
            continue
        comp = [start]
        seen[start] = True
        dq = deque([start])
        while dq:
            f = dq.popleft()
            i, j, k = F[f]
            for e in ((i, j), (j, k), (k, i)):
                for g in edge_faces[(min(e), max(e))]:
                    if g == f or seen[g]:
                        continue
                    gi, gj, gk = F[g]
                    g_edges = {(gi, gj), (gj, gk), (gk, gi)}
                    if e in g_edges:          # same direction: g is flipped relative to f
                        F[g] = (gi, gk, gj)
                        flips += 1
                    seen[g] = True
                    comp.append(g)
                    dq.append(g)
        comps.append(comp)
    outward = 0
    for comp in comps:
        Fc = F[comp]
        a, b, c = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
            F[comp] = F[comp][:, [0, 2, 1]]
            outward += 1
    if flips:
        notes.append(f"flipped {flips} faces to make the normals consistent")
    if outward:
        notes.append(f"turned {outward} inside-out shell{'s' if outward > 1 else ''} the right way out")
    return V[F], notes


# --- slicing, overhangs, orientation ----------------------------------------------------------------------------------

def slice_layers(tris: np.ndarray, layer: float = 0.2) -> dict:
    """Cross-section area and perimeter at the middle of every layer (closed meshes).

    Args:
        tris (np.ndarray): The triangles of the shape.
        layer (float): The thickness of a layer in millimetres. Defaults to ``0.2``.

    Returns:
        dict: A dictionary with ``z``, ``area``, ``perimeter``, ``layer`` and ``count``.
    """
    z0, z1 = tris[:, :, 2].min(), tris[:, :, 2].max()
    n = max(1, int(math.ceil((z1 - z0) / layer)))
    zs = z0 + (np.arange(n) + 0.5) * layer
    n_face = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    tz = tris[:, :, 2]
    tmin, tmax = tz.min(1), tz.max(1)
    areas, perims = np.zeros(n), np.zeros(n)
    order = np.argsort(tmin)
    tmin_s = tmin[order]
    for li, z in enumerate(zs):
        hi = np.searchsorted(tmin_s, z, side="right")
        cand = order[:hi]
        cand = cand[tmax[cand] > z]
        if not len(cand):
            continue
        T = tris[cand]
        d = T[:, :, 2] - z
        pts = []
        for (i, j) in ((0, 1), (1, 2), (2, 0)):
            di, dj = d[:, i], d[:, j]
            cross_ = (di > 0) != (dj > 0)
            t = np.where(cross_, di / np.where(di - dj == 0, 1, di - dj), np.nan)
            P = T[:, i, :2] + (T[:, j, :2] - T[:, i, :2]) * t[:, None]
            pts.append(np.where(cross_[:, None], P, np.nan))
        pts = np.stack(pts, 1)                     # (m, 3, 2) with two valid points per triangle
        valid = ~np.isnan(pts[:, :, 0])
        ok = valid.sum(1) == 2
        if not ok.any():
            continue
        P = pts[ok]
        V_ = valid[ok]
        idx = np.argsort(~V_, axis=1, kind="stable")[:, :2]
        p = np.take_along_axis(P, idx[:, :1, None].repeat(2, 2), 1)[:, 0]
        q = np.take_along_axis(P, idx[:, 1:2, None].repeat(2, 2), 1)[:, 0]
        nrm = n_face[cand][ok][:, :2]
        tang = np.stack([-nrm[:, 1], nrm[:, 0]], 1)
        sgn = np.sign(np.einsum("ij,ij->i", q - p, tang))
        flip = sgn < 0
        p2 = np.where(flip[:, None], q, p)
        q2 = np.where(flip[:, None], p, q)
        areas[li] = 0.5 * np.sum(p2[:, 0] * q2[:, 1] - q2[:, 0] * p2[:, 1])
        perims[li] = np.linalg.norm(q - p, axis=1).sum()
    return dict(z=zs, area=np.abs(areas), perimeter=perims, layer=layer, count=n)


def overhangs(tris: np.ndarray, angle_deg: float = 45.0) -> dict:
    """Downward faces steeper than *angle_deg* from vertical that are above the bed.

    Args:
        tris (np.ndarray): The triangles of the shape.
        angle_deg (float): The steepest angle that prints without support, in degrees. Defaults to
            ``45.0``.

    Returns:
        dict: A dictionary with ``overhang_area``, ``overhang_projected``, ``support_volume``,
            ``bed_contact`` and ``fraction``.
    """
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        nz = n[:, 2] / np.linalg.norm(n, axis=1)
    nz = np.nan_to_num(nz)
    zmin = tris[:, :, 2].min()
    on_bed = tris[:, :, 2].max(1) <= zmin + 0.05
    over = (nz < -math.sin(math.radians(angle_deg))) & ~on_bed
    proj = area * np.abs(nz)
    heights = tris[:, :, 2].mean(1) - zmin
    bed = float((area * (nz < -0.99) * on_bed).sum())
    return dict(overhang_area=float(area[over].sum()), overhang_projected=float(proj[over].sum()),
                support_volume=float((proj[over] * heights[over]).sum()), bed_contact=bed,
                fraction=float(area[over].sum() / max(area.sum(), 1e-12)))


_ORIENT = {"as modelled": np.eye(3), "on its back (Y up)": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
           "on its front (Y down)": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]),
           "upside down": np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]),
           "on its left side (X up)": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
           "on its right side (X down)": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])}


def best_orientation(tris: np.ndarray, angle_deg: float = 45.0) -> list[dict]:
    """Find the position in which a model prints with the least support.

    Args:
        tris (np.ndarray): The triangles of the shape.
        angle_deg (float): The steepest angle that prints without support, in degrees. Defaults to
            ``45.0``.

    Returns:
        list[dict]: The position in which a model prints with the least support.
    """
    out = []
    for name, R in _ORIENT.items():
        t = tris @ R.T
        o = overhangs(t, angle_deg)
        h = float(np.ptp(t[:, :, 2]))
        out.append(dict(name=name, rotation=R.tolist(), height=h, **o))
    # less support first, then more bed contact, then lower height
    out.sort(key=lambda d: (round(d["support_volume"], 3), -d["bed_contact"], d["height"]))
    return out


# --- parametric parts -------------------------------------------------------------------------------------------------

def _prism(outer: np.ndarray, inner: Optional[np.ndarray], h: float) -> np.ndarray:
    """Extrude a ring (outer, inner as matching CCW loops) or a star-shaped polygon (inner None) to height h.

    Args:
        outer (np.ndarray): The outline.
        inner (Optional[np.ndarray]): The outline of the hole.
        h (float): The height in millimetres.

    Returns:
        np.ndarray: The values, as an array.
    """
    tris = []
    n = len(outer)
    for k in range(n):
        a, b = outer[k], outer[(k + 1) % n]
        A0, B0, A1, B1 = (*a, 0), (*b, 0), (*a, h), (*b, h)
        tris += [(A0, B0, B1), (A0, B1, A1)]
        if inner is not None:
            c, d = inner[k], inner[(k + 1) % n]
            C0, D0, C1, D1 = (*c, 0), (*d, 0), (*c, h), (*d, h)
            tris += [(C0, D1, D0), (C0, C1, D1)]
            tris += [(A1, B1, D1), (A1, D1, C1)]          # top
            tris += [(A0, D0, B0), (A0, C0, D0)]          # bottom
        else:
            ctr = outer.mean(0)
            tris += [((*ctr, h), A1, B1), ((*ctr, 0), B0, A0)]
    arr = np.array(tris, dtype=np.float64)
    area = np.linalg.norm(np.cross(arr[:, 1] - arr[:, 0], arr[:, 2] - arr[:, 0]), axis=1)
    return arr[area > 1e-12]


def box(x: float, y: float, z: float) -> np.ndarray:
    """Build a box.

    Args:
        x (float): The number of the part.
        y (float): The width in millimetres.
        z (float): The height in millimetres.

    Returns:
        np.ndarray: A box.
    """
    v = np.array([[0, 0, 0], [x, 0, 0], [x, y, 0], [0, y, 0], [0, 0, z], [x, 0, z], [x, y, z], [0, y, z]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(f)]


def _circle(r: float, n: int) -> np.ndarray:
    """The points of a circle.

    Args:
        r (float): The radius in millimetres.
        n (int): How many points.

    Returns:
        np.ndarray: The points of a circle.
    """
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def cylinder(d: float, h: float, segments: Optional[int] = None) -> np.ndarray:
    """Build a cylinder.

    Args:
        d (float): The width in millimetres.
        h (float): The height in millimetres.
        segments (Optional[int]): How many sides stand for the circle. Optional.

    Returns:
        np.ndarray: A cylinder.
    """
    n = segments or max(32, min(256, int(math.pi * d / 0.5)))
    return _prism(_circle(d / 2, n), None, h)


def tube(od: float, id_: float, h: float, segments: Optional[int] = None) -> np.ndarray:
    """Build a tube.

    Args:
        od (float): The outer width in millimetres.
        id_ (float): The inner width in millimetres.
        h (float): The height in millimetres.
        segments (Optional[int]): How many sides stand for the circle. Optional.

    Returns:
        np.ndarray: A tube.

    Raises:
        MeshError: If ``id_ >= od``.
    """
    if id_ >= od:
        raise MeshError("the inner diameter must be smaller than the outer")
    n = segments or max(32, min(256, int(math.pi * od / 0.5)))
    return _prism(_circle(od / 2, n), _circle(id_ / 2, n), h)


def gear_profile(module: float, teeth: int, pressure_angle: float = 20.0, pts_per_flank: int = 8) -> np.ndarray:
    """Involute spur gear outline, CCW, monotonic in polar angle (no undercut modelling).

    Args:
        module (float): The module to work with.
        teeth (int): How many teeth.
        pressure_angle (float): The angle of the teeth in degrees. Defaults to ``20.0``.
        pts_per_flank (int): How many points each side of a tooth gets. Defaults to ``8``.

    Returns:
        np.ndarray: Involute spur gear outline, CCW, monotonic in polar angle (no undercut
            modelling).

    Raises:
        MeshError: If ``gap <= 0``.
    """
    if teeth < 6:
        raise MeshError("a gear needs at least 6 teeth")
    pa = math.radians(pressure_angle)
    rp = module * teeth / 2
    rb = rp * math.cos(pa)
    ra = rp + module
    rf = max(rp - 1.25 * module, 0.5 * module)
    inv = lambda a: math.tan(a) - a
    half = math.pi / (2 * teeth) + inv(pa)          # half tooth angle at the base circle
    r0 = max(rb, rf)
    rs = np.linspace(r0, ra, pts_per_flank)
    flank = []
    for r in rs:
        a = math.acos(min(1.0, rb / r))
        flank.append((r, half - inv(a)))            # polar angle of the involute from the tooth centre
    pts = []
    pitch = 2 * math.pi / teeth
    th0 = flank[0][1]
    gap = pitch - 2 * th0                           # angular width of the root between two teeth
    if gap <= 0:
        raise MeshError("those teeth overlap at the root (too few teeth for this pressure angle)")
    for k in range(teeth):
        c = k * pitch
        for r, th in flank:
            pts.append((r, c - th))
        for r, th in reversed(flank):
            pts.append((r, c + th))
        for frac in (0.15, 0.5, 0.85):              # root arc: strictly increasing polar angle
            pts.append((rf, c + th0 + frac * gap))
    arr = np.array([(r * math.cos(t), r * math.sin(t)) for r, t in pts])
    # drop consecutive duplicates
    keep = np.ones(len(arr), bool)
    keep[1:] = np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-9
    return arr[keep]


def spur_gear(module: float, teeth: int, width: float, bore: float = 0.0, pressure_angle: float = 20.0) -> np.ndarray:
    """Build a spur gear with real tooth flanks.

    Args:
        module (float): The module to work with.
        teeth (int): How many teeth.
        width (float): The width of the gear in millimetres.
        bore (float): The width of the hole in millimetres. Defaults to ``0.0``.
        pressure_angle (float): The angle of the teeth in degrees. Defaults to ``20.0``.

    Returns:
        np.ndarray: A spur gear with real tooth flanks.

    Raises:
        MeshError: If ``bore / 2 >= rf * 0.9``.
    """
    outer = gear_profile(module, teeth, pressure_angle)
    if bore:
        rf = max(module * teeth / 2 - 1.25 * module, 0.5 * module)
        if bore / 2 >= rf * 0.9:
            raise MeshError("the bore is too big for that gear")
        ang = np.arctan2(outer[:, 1], outer[:, 0])
        inner = np.stack([bore / 2 * np.cos(ang), bore / 2 * np.sin(ang)], 1)
        return _prism(outer, inner, width)
    return _prism(outer, None, width)


# --- STEP -------------------------------------------------------------------------------------------------------------

def step_info(path) -> dict:
    """Read what a STEP file contains.

    Args:
        path: Filesystem path to work on.

    Returns:
        dict: What a STEP file contains.

    Raises:
        MeshError: If ``'ISO-10303-21' not in text[:200]``.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if "ISO-10303-21" not in text[:200]:
        raise MeshError("that isn't a STEP (ISO 10303-21) file")
    info: dict = {}
    m = re.search(r"FILE_NAME\s*\(\s*'([^']*)'\s*,\s*'([^']*)'.*?'([^']*)'\s*,\s*'([^']*)'\s*,\s*'([^']*)'\s*\)", text, re.S)
    if m:
        info.update(name=m.group(1), date=m.group(2), preprocessor=m.group(3), originating_system=m.group(4))
    sch = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", text)
    if sch:
        info["schema"] = sch.group(1)
    count = lambda ent: len(re.findall(r"=\s*" + ent + r"\s*\(", text))
    info.update(solids=count("MANIFOLD_SOLID_BREP") + count("BREP_WITH_VOIDS"), faces=count("ADVANCED_FACE"),
                shells=count("CLOSED_SHELL") + count("OPEN_SHELL"), products=count("PRODUCT"),
                assemblies=count("NEXT_ASSEMBLY_USAGE_OCCURRENCE"))
    names = re.findall(r"=\s*PRODUCT\s*\(\s*'([^']*)'", text)
    info["product_names"] = list(dict.fromkeys(n for n in names if n))[:10]
    if re.search(r"CONVERSION_BASED_UNIT\s*\(\s*'INCH'", text, re.I):
        info["units"] = "inch"
    elif re.search(r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.", text):
        info["units"] = "mm"
    elif re.search(r"SI_UNIT\s*\(\s*\$\s*,\s*\.METRE\.", text):
        info["units"] = "m"
    surf = {}
    for s in ("PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "SPHERICAL_SURFACE", "TOROIDAL_SURFACE", "B_SPLINE_SURFACE_WITH_KNOTS"):
        c = count(s)
        if c:
            surf[s.lower().replace("_surface", "").replace("_with_knots", "")] = c
    info["surfaces"] = surf
    return info
