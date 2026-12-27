"""
CFD and meshing helpers:

* ``analyse_log``: an OpenFOAM solver log (simpleFoam, pimpleFoam, interFoam, rhoSimpleFoam, buoyant*...) -> last time,
  residuals per field and how far they fell, convergence verdict, continuity errors, Courant numbers, bounding
  warnings, divergence, fatal errors. Also reads Fluent-style residual tables.
* ``analyse_checkmesh``: OpenFOAM checkMesh output -> cells, non-orthogonality, skewness, aspect ratio, failed checks.
* ``mesh_sizing``: element counts and memory for a part volume at a given element size; size for a target count.
* ``gmsh_script``: a .geo that meshes an STL or STEP with a size field (and runs if gmsh is installed).
* ``gci``: Richardson extrapolation and the Grid Convergence Index (Roache) from three meshes.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

_SOLVE = re.compile(r"Solving for (\w+), Initial residual = ([\deE.+-]+), Final residual = ([\deE.+-]+), No Iterations (\d+)")
_TIME = re.compile(r"^Time = ([\deE.+-]+)s?\s*$")
_COURANT = re.compile(r"Courant Number mean: ([\deE.+-]+) max: ([\deE.+-]+)")
_CONT = re.compile(r"time step continuity errors : sum local = ([\deE.+-]+), global = ([\deE.+-]+)")
_BOUND = re.compile(r"bounding (\w+), min: ([\deE.+-]+)")


def analyse_log(path) -> dict:
    """Read the log of a CFD run: does it converge, and what is wrong?

    Args:
        path: Filesystem path to work on.

    Returns:
        dict: A dictionary with ``times``, ``last_time``, ``fields``, ``courant_max``,
            ``continuity``, ``bounding``, ``fatal`` and ``ended``.

    Raises:
        ValueError: If ``'Solving for' not in text and 'iter' not in text.lower()``.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if "Solving for" not in text and "iter" not in text.lower():
        raise ValueError("that doesn't look like a solver log (no 'Solving for' lines)")
    first: dict = {}
    last: dict = {}
    hist = defaultdict(list)
    times = []
    courant_max = 0.0
    courant_hist = []
    cont = None
    bounding = defaultdict(int)
    t_cur = None
    for line in text.splitlines():
        m = _TIME.match(line.strip())
        if m:
            t_cur = float(m.group(1))
            times.append(t_cur)
            continue
        m = _SOLVE.search(line)
        if m:
            field, r0 = m.group(1), float(m.group(2))
            first.setdefault(field, r0)
            if t_cur is not None and (not hist[field] or hist[field][-1][0] != t_cur):
                hist[field].append((t_cur, r0))
                last[field] = r0
            continue
        m = _COURANT.search(line)
        if m:
            courant_max = max(courant_max, float(m.group(2)))
            courant_hist.append(float(m.group(2)))
            continue
        m = _CONT.search(line)
        if m:
            cont = (float(m.group(1)), float(m.group(2)))
            continue
        m = _BOUND.search(line)
        if m:
            bounding[m.group(1)] += 1
    fatal = None
    m = re.search(r"(FOAM FATAL (?:IO )?ERROR.*?)(?:\n\n|$)", text, re.S)
    if m:
        fatal = " ".join(m.group(1).split())[:300]
    fpe = re.search(r"sigFpe|Floating point exception|nan\b", text, re.I) is not None and "sigFpe : Enabling" not in text[-500:]
    ended = re.search(r"^End\s*$", text, re.M) is not None
    out = dict(times=len(times), last_time=times[-1] if times else None, fields={}, courant_max=courant_max or None,
               continuity=cont, bounding=dict(bounding), fatal=fatal, ended=ended)
    worst_drop = math.inf
    rising = []
    for fld, h in hist.items():
        r0, r1 = first[fld], last[fld]
        drop = math.log10(r0 / r1) if r1 > 0 and r0 > 0 else 0.0
        tail = [r for _, r in h[-max(5, len(h) // 5):]]
        trend = "rising" if len(tail) > 3 and tail[-1] > 3 * min(tail) else "flat" if len(tail) > 3 and max(tail) / max(min(tail), 1e-30) < 1.5 else "falling"
        if trend == "rising":
            rising.append(fld)
        out["fields"][fld] = dict(first=r0, last=r1, orders_dropped=drop, trend=trend, steps=len(h))
        if fld not in ("p_rgh",) or True:
            worst_drop = min(worst_drop, drop)
    nonp = {k: v for k, v in out["fields"].items() if not k.startswith(("p", "rho"))}
    p_fields = {k: v for k, v in out["fields"].items() if k.startswith("p")}
    verdict = []
    conv = bool(out["fields"]) and all(v["last"] < 1e-4 or v["orders_dropped"] >= 3 for v in out["fields"].values())
    if fatal:
        verdict.append("the run crashed")
    elif fpe and not ended:
        verdict.append("it diverged (floating point exception)")
    elif rising:
        verdict.append("residuals are rising in " + ", ".join(rising) + " - diverging or oscillating")
    elif conv:
        verdict.append("converged (all residuals below 1e-4 or down 3+ orders)")
    elif out["fields"] and all(v["trend"] == "flat" for v in out["fields"].values()):
        verdict.append("stalled: residuals have flattened without converging")
    else:
        verdict.append("not converged yet")
    out["converged"] = conv and not fatal and not rising
    out["verdict"] = verdict[0]
    tips = []
    if fatal and "keyword" in fatal.lower():
        tips.append("a dictionary entry is missing or misspelled - the error names the file and keyword")
    if fatal and re.search(r"cannot find patch|patch .* not found", fatal, re.I):
        tips.append("a boundary name in 0/ doesn't match constant/polyMesh/boundary")
    if rising or fpe:
        tips.append("lower the relaxation factors (U 0.3-0.5, p 0.2) or the time step, start first-order (upwind) and "
                    "check mesh quality with checkMesh")
    if courant_max and courant_max > 1:
        tips.append(f"max Courant reached {courant_max:.2g}: reduce deltaT or set adjustTimeStep yes with maxCo 0.9")
    if bounding:
        tips.append(f"turbulence fields needed bounding ({', '.join(f'{k} ×{v}' for k, v in bounding.items())}): usually "
                    "bad cells or too-high inlet turbulence")
    if cont and abs(cont[1]) > 1e-3:
        tips.append("global continuity error above 1e-3: mass isn't balancing; tighten p tolerance or check outlets")
    if not conv and not rising and not fatal and nonp and p_fields and all(v["orders_dropped"] < 2 for v in p_fields.values()):
        tips.append("pressure barely moved: check for a reference pressure (pRefCell) in closed domains")
    out["tips"] = tips
    return out


def format_log(r: dict) -> str:
    """Write what a solver's log says, with tips.

    Args:
        r (dict): What was read from the file.

    Returns:
        str: The formatted log.
    """
    text = f"Solver log: {r['times']} time steps"
    if r["last_time"] is not None:
        text += f", last time {r['last_time']:g}"
    text += f"; {r['verdict']}."
    if r["fields"]:
        text += " Residuals: " + ", ".join(f"{k} {v['last']:.1e} (down {v['orders_dropped']:.1f} orders, {v['trend']})"
                                           for k, v in list(r["fields"].items())[:8]) + "."
    if r["courant_max"]:
        text += f" Max Courant {r['courant_max']:.3g}."
    if r["continuity"]:
        text += f" Continuity error (global) {r['continuity'][1]:.1e}."
    if r["fatal"]:
        text += f" Error: {r['fatal']}"
    if r["tips"]:
        text += " Try: " + "; ".join(r["tips"]) + "."
    return text


def analyse_checkmesh(path) -> dict:
    """Read OpenFOAM's report on a mesh and say what is bad about it.

    Args:
        path: Filesystem path to work on.

    Returns:
        dict: A dictionary with ``cells``, ``points``, ``faces``, ``non_ortho_max``,
            ``non_ortho_avg``, ``skew_max``, ``aspect_max``, ``min_volume``, ``failed`` and ``ok``.

    Raises:
        ValueError: If ``'checkMesh' not in text and 'Checking geometry' not in text``.
    """
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if "checkMesh" not in text and "Checking geometry" not in text:
        raise ValueError("that isn't checkMesh output")
    g = lambda rx, cast=float: (cast(m.group(1).rstrip(".")) if (m := re.search(rx, text)) else None)
    out = dict(cells=g(r"cells:\s+(\d+)", int), points=g(r"points:\s+(\d+)", int), faces=g(r"\bfaces:\s+(\d+)", int),
               non_ortho_max=g(r"Mesh non-orthogonality Max: ([\d.eE+-]+)"), non_ortho_avg=g(r"Mesh non-orthogonality Max: [\d.eE+-]+ average: ([\d.eE+-]+)"),
               skew_max=g(r"Max skewness = ([\d.eE+-]+)"), aspect_max=g(r"Max aspect ratio = ([\d.eE+-]+)"),
               min_volume=g(r"Min volume = ([\d.eE+-]+)"), failed=g(r"Failed (\d+) mesh checks", int) or 0,
               ok="Mesh OK." in text)
    m = re.findall(r"\*\*\*(.+)", text)
    out["problems"] = [" ".join(x.split())[:120] for x in m][:6]
    warn = []
    if out["non_ortho_max"] is not None:
        no = out["non_ortho_max"]
        if no > 85:
            warn.append(f"non-orthogonality {no:g}° is severe: the solve will likely fail; fix those cells")
        elif no > 70:
            warn.append(f"non-orthogonality {no:g}° is high: add nNonOrthogonalCorrectors 2-3 and use 'limited corrected 0.33' snGrad")
        elif no > 65:
            warn.append(f"non-orthogonality {no:g}°: use nNonOrthogonalCorrectors 1")
    if out["skew_max"] is not None and out["skew_max"] > 4:
        warn.append(f"max skewness {out['skew_max']:g} is above 4: refine or smooth around those cells")
    if out["aspect_max"] is not None and out["aspect_max"] > 1000:
        warn.append(f"aspect ratio {out['aspect_max']:g}: fine in boundary layers, a problem in the core flow")
    if out["min_volume"] is not None and out["min_volume"] <= 0:
        warn.append("negative or zero cell volumes: the mesh is invalid")
    out["warnings"] = warn
    return out


def format_checkmesh(r: dict) -> str:
    """Write what the check of a mesh found.

    Args:
        r (dict): What was read from the file.

    Returns:
        str: The formatted checkmesh.
    """
    text = f"checkMesh: {r['cells']:,} cells" if r["cells"] else "checkMesh:"
    text += ", Mesh OK." if r["ok"] else f", {r['failed']} check(s) failed."
    if r["non_ortho_max"] is not None:
        text += f" Non-orthogonality max {r['non_ortho_max']:g}° (avg {r['non_ortho_avg']:g}°)."
    if r["skew_max"] is not None:
        text += f" Max skewness {r['skew_max']:g}."
    if r["aspect_max"] is not None:
        text += f" Max aspect ratio {r['aspect_max']:g}."
    if r["problems"]:
        text += " Problems: " + "; ".join(r["problems"][:3]) + "."
    if r["warnings"]:
        text += " " + " ".join(w[0].upper() + w[1:] + "." for w in r["warnings"])
    return text


# --- meshing ----------------------------------------------------------------------------------------------------------

def mesh_sizing(volume_mm3: float, area_mm2: Optional[float] = None, size_mm: Optional[float] = None,
                target_elements: Optional[int] = None, smallest_feature_mm: Optional[float] = None) -> dict:
    """Tetrahedral estimates: a regular tet has volume s³/(6√2); real meshes average ~1.4× that per element.

    Args:
        volume_mm3 (float): The volume in cubic millimetres.
        area_mm2 (Optional[float]): The surface in square millimetres, if it is known. Optional.
        size_mm (Optional[float]): The size in millimetres. Optional.
        target_elements (Optional[int]): How many cells you want. Optional.
        smallest_feature_mm (Optional[float]): The smallest detail in millimetres. Optional.

    Returns:
        dict: A dictionary with ``size_mm``, ``elements``, ``nodes_linear``, ``nodes_quadratic``,
            ``dof_quadratic`` and ``memory_gb``.
    """
    k = 1.4 / (6 * math.sqrt(2))
    if size_mm is None:
        if target_elements:
            size_mm = (volume_mm3 / (target_elements * k)) ** (1 / 3)
        elif smallest_feature_mm:
            size_mm = smallest_feature_mm / 2
        else:
            size_mm = (volume_mm3 / (200_000 * k)) ** (1 / 3)
    n_el = volume_mm3 / (k * size_mm ** 3)
    nodes_lin = n_el / 5.5
    nodes_quad = n_el * 1.45
    dof = nodes_quad * 3
    mem_gb = dof * 1.2e-6 * 1.0     # ~1.2 kB per DOF for a direct solver on quadratic tets (rough)
    out = dict(size_mm=size_mm, elements=n_el, nodes_linear=nodes_lin, nodes_quadratic=nodes_quad, dof_quadratic=dof,
               memory_gb=mem_gb)
    if area_mm2:
        out["surface_triangles"] = area_mm2 / (size_mm ** 2 * math.sqrt(3) / 4)
    return out


def gmsh_script(model: Path, size_mm: float, order: int = 2, min_size_mm: Optional[float] = None) -> str:
    """Write a Gmsh script for a mesh of one size.

    Args:
        model (Path): Name of the model to use.
        size_mm (float): The size in millimetres.
        order (int): How exactly the elements follow curves: 1 or 2. Defaults to ``2``.
        min_size_mm (Optional[float]): Minimum size mm. Optional.

    Returns:
        str: A Gmsh script for a mesh of one size.

    Raises:
        ValueError: Unless ``ext == '.stl'``.
    """
    ext = model.suffix.lower()
    lines = ['// Generated by Hestia / Hephaestus', f'// mesh: gmsh "{model.stem}.geo" -3 -o "{model.stem}.msh"', ""]
    if ext in (".step", ".stp", ".iges", ".igs", ".brep"):
        lines += ['SetFactory("OpenCASCADE");', f'Merge "{model.name}";']
    elif ext == ".stl":
        lines += [f'Merge "{model.name}";', "// rebuild a geometry from the triangulation so it can be volume-meshed",
                  "ClassifySurfaces{40 * Pi / 180, 1, 1, Pi};", "CreateGeometry;", "Surface Loop(1) = Surface{:};",
                  "Volume(1) = {1};"]
    else:
        raise ValueError("gmsh scripts here are for STEP, IGES, BREP or STL files")
    lines += [f"Mesh.CharacteristicLengthMax = {size_mm:g};",
              f"Mesh.CharacteristicLengthMin = {(min_size_mm or size_mm / 10):g};",
              "Mesh.CharacteristicLengthFromCurvature = 1;", "Mesh.MinimumElementsPerTwoPi = 12;",
              "Mesh.Algorithm = 6;     // Frontal-Delaunay 2D", "Mesh.Algorithm3D = 10;  // HXT 3D (parallel)",
              f"Mesh.ElementOrder = {order};", "Mesh.Optimize = 1;", "Mesh.OptimizeNetgen = 1;",
              "Mesh.MshFileVersion = 4.1;", "Mesh 3;"]
    return "\n".join(lines) + "\n"


def gci(values: list[float], sizes: Optional[list[float]] = None, cells: Optional[list[float]] = None, dim: int = 3) -> dict:
    """values from fine to coarse (any order: sorted by size). Roache GCI with Fs = 1.25.

    Args:
        values (list[float]): The values.
        sizes (Optional[list[float]]): The size of the cells in each mesh. Optional.
        cells (Optional[list[float]]): How many cells each mesh has. Optional.
        dim (int): In how many directions the mesh gets finer: 2 or 3. Defaults to ``3``.

    Returns:
        dict: A dictionary with ``order``, ``extrapolated``, ``gci_fine``, ``gci_medium``,
            ``asymptotic_ratio``, ``oscillating``, ``r21``, ``r32`` and ``fine``.

    Raises:
        ValueError: If ``e21 == 0``.
    """
    if len(values) != 3:
        raise ValueError("I need exactly three results from three meshes")
    if sizes is None:
        if not cells:
            raise ValueError("give the mesh sizes or the cell counts for the three results")
        sizes = [c ** (-1 / dim) for c in cells]
    rows = sorted(zip(sizes, values))
    (h1, f1), (h2, f2), (h3, f3) = rows
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0:
        raise ValueError("the two finest results are identical: already converged at this precision")
    s = math.copysign(1, e32 / e21)
    oscillating = e32 / e21 < 0
    p = abs(math.log(abs(e32 / e21))) / math.log(r21)
    for _ in range(100):      # unequal refinement ratios (Celik et al. 2008)
        q = math.log((r21 ** p - s) / (r32 ** p - s))
        pn = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if abs(pn - p) < 1e-10:
            break
        p = pn
    f_ext = (r21 ** p * f1 - f2) / (r21 ** p - 1)
    ea21 = abs((f1 - f2) / f1) if f1 else float("inf")
    gci_fine = 1.25 * ea21 / (r21 ** p - 1)
    ea32 = abs((f2 - f3) / f2) if f2 else float("inf")
    gci_coarse = 1.25 * ea32 / (r32 ** p - 1)
    asym = gci_coarse / (r21 ** p * gci_fine) if gci_fine else float("nan")
    return dict(order=p, extrapolated=f_ext, gci_fine=gci_fine, gci_medium=gci_coarse, asymptotic_ratio=asym,
                oscillating=oscillating, r21=r21, r32=r32, fine=f1)
