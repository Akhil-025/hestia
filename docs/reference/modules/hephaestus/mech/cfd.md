# modules/hephaestus/mech/cfd.py

[Source](../../../../../modules/hephaestus/mech/cfd.py) · [Index](../../../README.md)

CFD and meshing helpers:

* ``analyse_log``: an OpenFOAM solver log (simpleFoam, pimpleFoam, interFoam, rhoSimpleFoam, buoyant*...) -> last time,
  residuals per field and how far they fell, convergence verdict, continuity errors, Courant numbers, bounding
  warnings, divergence, fatal errors. Also reads Fluent-style residual tables.
* ``analyse_checkmesh``: OpenFOAM checkMesh output -> cells, non-orthogonality, skewness, aspect ratio, failed checks.
* ``mesh_sizing``: element counts and memory for a part volume at a given element size; size for a target count.
* ``gmsh_script``: a .geo that meshes an STL or STEP with a size field (and runs if gmsh is installed).
* ``gci``: Richardson extrapolation and the Grid Convergence Index (Roache) from three meshes.

## analyse_log

```python
analyse_log(path) -> dict
```

Read the log of a CFD run: does it converge, and what is wrong?

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- `dict`: A dictionary with ``times``, ``last_time``, ``fields``, ``courant_max``,
  ``continuity``, ``bounding``, ``fatal`` and ``ended``.

**Raises**

- `ValueError`: If ``'Solving for' not in text and 'iter' not in text.lower()``.

## format_log

```python
format_log(r: dict) -> str
```

Write what a solver's log says, with tips.

**Arguments**

- `r` (`dict`): What was read from the file.

**Returns**

- `str`: The formatted log.

## analyse_checkmesh

```python
analyse_checkmesh(path) -> dict
```

Read OpenFOAM's report on a mesh and say what is bad about it.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- `dict`: A dictionary with ``cells``, ``points``, ``faces``, ``non_ortho_max``,
  ``non_ortho_avg``, ``skew_max``, ``aspect_max``, ``min_volume``, ``failed`` and ``ok``.

**Raises**

- `ValueError`: If ``'checkMesh' not in text and 'Checking geometry' not in text``.

## format_checkmesh

```python
format_checkmesh(r: dict) -> str
```

Write what the check of a mesh found.

**Arguments**

- `r` (`dict`): What was read from the file.

**Returns**

- `str`: The formatted checkmesh.

## mesh_sizing

```python
mesh_sizing(volume_mm3: float, area_mm2: Optional[float]=None, size_mm: Optional[float]=None, target_elements: Optional[int]=None, smallest_feature_mm: Optional[float]=None) -> dict
```

Tetrahedral estimates: a regular tet has volume s³/(6√2); real meshes average ~1.4× that per element.

**Arguments**

- `volume_mm3` (`float`): The volume in cubic millimetres.
- `area_mm2` (`Optional[float]`): The surface in square millimetres, if it is known. Optional.
- `size_mm` (`Optional[float]`): The size in millimetres. Optional.
- `target_elements` (`Optional[int]`): How many cells you want. Optional.
- `smallest_feature_mm` (`Optional[float]`): The smallest detail in millimetres. Optional.

**Returns**

- `dict`: A dictionary with ``size_mm``, ``elements``, ``nodes_linear``, ``nodes_quadratic``,
  ``dof_quadratic`` and ``memory_gb``.

## gmsh_script

```python
gmsh_script(model: Path, size_mm: float, order: int=2, min_size_mm: Optional[float]=None) -> str
```

Write a Gmsh script for a mesh of one size.

**Arguments**

- `model` (`Path`): Name of the model to use.
- `size_mm` (`float`): The size in millimetres.
- `order` (`int`): How exactly the elements follow curves: 1 or 2. Defaults to ``2``.
- `min_size_mm` (`Optional[float]`): Minimum size mm. Optional.

**Returns**

- `str`: A Gmsh script for a mesh of one size.

**Raises**

- `ValueError`: Unless ``ext == '.stl'``.

## gci

```python
gci(values: list[float], sizes: Optional[list[float]]=None, cells: Optional[list[float]]=None, dim: int=3) -> dict
```

values from fine to coarse (any order: sorted by size). Roache GCI with Fs = 1.25.

**Arguments**

- `values` (`list[float]`): The values.
- `sizes` (`Optional[list[float]]`): The size of the cells in each mesh. Optional.
- `cells` (`Optional[list[float]]`): How many cells each mesh has. Optional.
- `dim` (`int`): In how many directions the mesh gets finer: 2 or 3. Defaults to ``3``.

**Returns**

- `dict`: A dictionary with ``order``, ``extrapolated``, ``gci_fine``, ``gci_medium``,
  ``asymptotic_ratio``, ``oscillating``, ``r21``, ``r32`` and ``fine``.

**Raises**

- `ValueError`: If ``e21 == 0``.
