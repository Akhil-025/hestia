# modules/hephaestus/mech/toolchain.py

[Source](../../../../../modules/hephaestus/mech/toolchain.py) · [Index](../../../README.md)

External engineering tools Hephaestus can drive when they are installed (all optional):

    OpenSCAD        render .scad parts to STL
    gmsh            mesh STL / STEP to .msh
    PrusaSlicer     slice STL to G-code (SuperSlicer takes the same arguments)
    FreeCAD         convert STEP to STL (freecadcmd)
    CalculiX (ccx)  run an .inp FE model
    OpenFOAM        solvers / checkMesh (detected; logs are analysed, solvers are not launched)

Commands run without a shell, in the file's own folder, with a timeout, and never overwrite an existing file.

## which

```python
which(tool: str, extra_paths: Optional[dict]=None) -> Optional[str]
```

Find an engineering program on this computer.

**Arguments**

- `tool` (`str`): The name of the program.
- `extra_paths` (`Optional[dict]`): Where the programs are, if not in the usual places. Optional.

**Returns**

- `Optional[str]`: An engineering program on this computer. None when there is nothing to give.

## detect

```python
detect(extra_paths: Optional[dict]=None) -> dict
```

List the engineering programs and packages that are there.

**Arguments**

- `extra_paths` (`Optional[dict]`): Where the programs are, if not in the usual places. Optional.

**Returns**

- `dict`: A dictionary with ``tools`` and ``python``.

## unique_path

```python
unique_path(path: Path) -> Path
```

Find a free name by adding a number.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `Path`: A free name by adding a number.

**Raises**

- `FileExistsError`: When nothing above fits.

## run

```python
run(cmd: list[str], cwd: Path, timeout: float=600) -> tuple[int, str]
```

Run a program with a time limit and keep the end of its output.

**Arguments**

- `cmd` (`list[str]`): The program to run, with its options.
- `cwd` (`Path`): The folder in which it runs.
- `timeout` (`float`): Timeout in seconds. Defaults to ``600``.

**Returns**

- `tuple[int, str]`: The values, in a fixed order: ``int``, ``str``.

## freecad_step_to_stl

```python
freecad_step_to_stl(exe: str, step: Path, out: Path, deflection: float=0.05, timeout: float=300) -> tuple[int, str]
```

Turn a STEP file into triangles with FreeCAD.

**Arguments**

- `exe` (`str`): The program to start.
- `step` (`Path`): The file in STEP format.
- `out` (`Path`): Where to write the output.
- `deflection` (`float`): How far the triangles may leave the true shape, in millimetres. Defaults
  to ``0.05``.
- `timeout` (`float`): Timeout in seconds. Defaults to ``300``.

**Returns**

- `tuple[int, str]`: The values, in a fixed order: ``int``, ``str``.
