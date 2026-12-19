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
    """Return the which.

    Args:
        tool (str): The tool.
        extra_paths (Optional[dict]): The extra paths. Optional.

    Returns:
        Optional[str]: The which.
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
    """Detect.

    Args:
        extra_paths (Optional[dict]): The extra paths. Optional.

    Returns:
        dict: The result of detect.
    """
    found = {t: which(t, extra_paths) for t in TOOLS}
    mods = {name: importlib.util.find_spec(mod) is not None for name, mod in PY_MODULES.items()}
    return {"tools": found, "python": mods}


def unique_path(path: Path) -> Path:
    """Return the unique path.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        Path: The unique path.

    Raises:
        FileExistsError: When this point is reached.
    """
    if not path.exists():
        return path
    for i in range(2, 1000):
        cand = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not cand.exists():
            return cand
    raise FileExistsError(path)


def run(cmd: list[str], cwd: Path, timeout: float = 600) -> tuple[int, str]:
    """Run.

    Args:
        cmd (list[str]): The cmd.
        cwd (Path): The cwd.
        timeout (float): Timeout in seconds. Defaults to ``600``.

    Returns:
        tuple[int, str]: The result of run.
    """
    try:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout:.0f} s"
    except OSError as exc:
        return -1, str(exc)
    return r.returncode, (r.stdout or "")[-4000:] + (r.stderr or "")[-4000:]


def freecad_step_to_stl(exe: str, step: Path, out: Path, deflection: float = 0.05, timeout: float = 300) -> tuple[int, str]:
    """Return the freecad step to stl.

    Args:
        exe (str): The exe.
        step (Path): The step.
        out (Path): Where to write the output.
        deflection (float): The deflection. Defaults to ``0.05``.
        timeout (float): Timeout in seconds. Defaults to ``300``.

    Returns:
        tuple[int, str]: The freecad step to stl.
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
