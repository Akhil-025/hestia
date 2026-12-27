"""
External engineering tools Hephaestus can drive when they are installed (all optional):

    OpenSCAD        render .scad parts to STL
    gmsh            mesh STL / STEP to .msh
    PrusaSlicer     slice STL to G-code (SuperSlicer takes the same arguments)
    FreeCAD         convert STEP to STL (freecadcmd)
    CalculiX (ccx)  run an .inp FE model
    OpenFOAM        solvers / checkMesh (detected; logs are analysed, solvers are not launched)

Commands run without a shell, in the file's own folder, with a timeout, and never overwrite an existing file.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

TOOLS = {
    "openscad": ["openscad", "openscad-nightly", "OpenSCAD"],
    "gmsh": ["gmsh"],
    "prusaslicer": ["prusa-slicer", "PrusaSlicer", "prusa-slicer-console", "PrusaSlicer-console", "superslicer", "SuperSlicer"],
    "orcaslicer": ["orca-slicer", "OrcaSlicer"],
    "freecad": ["freecadcmd", "FreeCADCmd", "freecad-cmd"],
    "calculix": ["ccx", "ccx_2.21", "ccx_2.20", "ccx_2.19"],
    "openfoam": ["simpleFoam", "foamVersion"],
    "meshlab": ["meshlabserver", "pymeshlab"],
}
PY_MODULES = {"gmsh": "gmsh", "trimesh": "trimesh", "cadquery": "cadquery", "meshio": "meshio", "pyvista": "pyvista",
              "FreeCAD": "FreeCAD", "build123d": "build123d"}
_WIN_DIRS = [r"C:\Program Files\OpenSCAD", r"C:\Program Files\Prusa3D\PrusaSlicer", r"C:\Program Files\FreeCAD 0.21\bin",
             r"C:\Program Files\FreeCAD 1.0\bin", r"C:\Program Files\gmsh", r"C:\Program Files\OrcaSlicer"]


def which(tool: str, extra_paths: Optional[dict] = None) -> Optional[str]:
    """Find an engineering program on this computer.

    Args:
        tool (str): The name of the program.
        extra_paths (Optional[dict]): Where the programs are, if not in the usual places. Optional.

    Returns:
        Optional[str]: An engineering program on this computer. None when there is nothing to give.
    """
    if extra_paths and extra_paths.get(tool):
        p = extra_paths[tool]
        return p if Path(p).exists() else None
    for name in TOOLS.get(tool, [tool]):
        found = shutil.which(name)
        if found:
            return found
        if os.name == "nt":
            for d in _WIN_DIRS:
                for cand in (Path(d) / f"{name}.exe", Path(d) / f"{name}.com"):
                    if cand.exists():
                        return str(cand)
    return None


def detect(extra_paths: Optional[dict] = None) -> dict:
    """List the engineering programs and packages that are there.

    Args:
        extra_paths (Optional[dict]): Where the programs are, if not in the usual places. Optional.

    Returns:
        dict: A dictionary with ``tools`` and ``python``.
    """
    found = {t: which(t, extra_paths) for t in TOOLS}
    mods = {name: importlib.util.find_spec(mod) is not None for name, mod in PY_MODULES.items()}
    return {"tools": found, "python": mods}


def unique_path(path: Path) -> Path:
    """Find a free name by adding a number.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        Path: A free name by adding a number.

    Raises:
        FileExistsError: When nothing above fits.
    """
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not cand.exists():
            return cand
    raise FileExistsError(path)


def run(cmd: list[str], cwd: Path, timeout: float = 600) -> tuple[int, str]:
    """Run a program with a time limit and keep the end of its output.

    Args:
        cmd (list[str]): The program to run, with its options.
        cwd (Path): The folder in which it runs.
        timeout (float): Timeout in seconds. Defaults to ``600``.

    Returns:
        tuple[int, str]: The values, in a fixed order: ``int``, ``str``.
    """
    try:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout:.0f} s"
    except OSError as exc:
        return -1, str(exc)
    return r.returncode, (r.stdout or "")[-4000:] + (r.stderr or "")[-4000:]


def freecad_step_to_stl(exe: str, step: Path, out: Path, deflection: float = 0.05, timeout: float = 300) -> tuple[int, str]:
    """Turn a STEP file into triangles with FreeCAD.

    Args:
        exe (str): The program to start.
        step (Path): The file in STEP format.
        out (Path): Where to write the output.
        deflection (float): How far the triangles may leave the true shape, in millimetres. Defaults
            to ``0.05``.
        timeout (float): Timeout in seconds. Defaults to ``300``.

    Returns:
        tuple[int, str]: The values, in a fixed order: ``int``, ``str``.
    """
    script = out.with_suffix(".fcconvert.py")
    script.write_text(
        "import FreeCAD, Part, Mesh, MeshPart\n"
        f"shape = Part.read(r'{step}')\n"
        f"mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection={deflection}, AngularDeflection=0.3)\n"
        f"mesh.write(r'{out}')\n"
        "print('VOLUME', shape.Volume, 'AREA', shape.Area)\n", encoding="utf-8")
    try:
        return run([exe, str(script)], step.parent, timeout)
    finally:
        script.unlink(missing_ok=True)
