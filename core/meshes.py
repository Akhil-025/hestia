"""
core/meshes.py

Writes solids made of triangles as STL, OBJ, GLB and 3MF.
"""
from __future__ import annotations

import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np


def _glb(parts: list[tuple[str, str, np.ndarray]]) -> bytes:
    """A model as binary glTF, in metres and with y up, as viewers expect it.

    Args:
        parts (list[tuple[str, str, np.ndarray]]): From ``model``, in millimetres.

    Returns:
        bytes: The file.
    """
    blob, views, acc, meshes, mats, nodes = b"", [], [], [], [], []
    for i, (name, colour, t) in enumerate(parts):
        v = t.reshape(-1, 3)[:, [0, 2, 1]] * [0.001, 0.001, -0.001]
        f = v.reshape(-1, 3, 3)
        n = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
        n = np.repeat(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30), 3, axis=0)
        for a, more in ((v.astype("<f4"), True), (n.astype("<f4"), False)):
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": 34962})
            acc.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(a), "type": "VEC3", **({"min": a.min(0).tolist(), "max": a.max(0).tolist()} if more else {})})
            blob += a.tobytes()
        rgb = [(int(colour[k:k + 2], 16) / 255) ** 2.2 for k in (1, 3, 5)]
        mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*rgb, 1], "metallicFactor": 0, "roughnessFactor": 0.65}})
        meshes.append({"name": name, "primitives": [{"attributes": {"POSITION": 2 * i, "NORMAL": 2 * i + 1}, "material": i}]})
        nodes.append({"mesh": i, "name": name})
    j = json.dumps({"asset": {"version": "2.0", "generator": "Hestia"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    return struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + blob


def save(parts: list[tuple[str, str, np.ndarray]], path: Path) -> Path:
    """Save a solid.

    Args:
        parts (list[tuple[str, str, np.ndarray]]): Name, colour and triangles (in mm) of each part.
        path (Path): Where to: ``.stl``, ``.obj``, ``.glb`` or ``.3mf``.

    Returns:
        Path: The file.
    """
    kind = path.suffix[1:].lower()
    if kind == "glb":
        path.write_bytes(_glb(parts))
    elif kind == "stl":
        t = np.concatenate([p for _, _, p in parts])
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, t
        path.write_bytes(b"Made by Hestia, sizes in mm".ljust(80) + struct.pack("<I", len(t)) + rec.tobytes())
    elif kind == "obj":
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Made by Hestia, sizes in mm\n")
            at = 1
            for name, _, t in parts:
                f.write(f"o {re.sub(r'[^A-Za-z0-9]+', '_', name)}\n" + "".join(f"v {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in t.reshape(-1, 3)) + "".join(f"f {at + 3 * i} {at + 3 * i + 1} {at + 3 * i + 2}\n" for i in range(len(t))))
                at += 3 * len(t)
    else:
        rows = []
        for i, (_, _, t) in enumerate(parts, 1):
            v, ix = np.unique(np.round(t.reshape(-1, 3), 5), axis=0, return_inverse=True)
            ix = [r for r in ix.reshape(-1, 3) if len(set(r.tolist())) == 3]
            rows.append(f'<object id="{i}" type="model"><mesh><vertices>' + "".join(f'<vertex x="{a:g}" y="{b:g}" z="{c:g}"/>' for a, b, c in v) + "</vertices><triangles>" + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in ix) + "</triangles></mesh></object>")
        xml = '<?xml version="1.0" encoding="UTF-8"?><model unit="millimeter" xml:lang="en" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>' + "".join(rows) + f'<object id="{len(rows) + 1}" type="model"><components>' + "".join(f'<component objectid="{i}"/>' for i in range(1, len(rows) + 1)) + f'</components></object></resources><build><item objectid="{len(rows) + 1}"/></build></model>'
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
            z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
            z.writestr("3D/3dmodel.model", xml)
    return path
