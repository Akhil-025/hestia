# modules/hephaestus/mech/geometry.py

[Source](../../../../../modules/hephaestus/mech/geometry.py) · [Index](../../../README.md)

CAD geometry on triangle meshes (numpy only): read/write STL (ASCII and binary) and OBJ, mass properties, mesh
checks (watertight, manifold, orientation, degenerate faces, shells), surface-mesh quality, repair (merge vertices,
drop degenerate/duplicate faces, make normals consistent and outward), slicing into layers (area and perimeter per
layer), overhang analysis and best print orientation, and parametric parts (box, cylinder, tube/washer/spacer, spur
gear) written straight to STL. STEP files are read for their header and entity counts.

STL has no units; Hephaestus assumes millimetres, as nearly every CAD and slicer does.

## MeshError

```python
class MeshError(ValueError)
```

Raised for mesh errors.

## load

```python
load(path) -> np.ndarray
```

Triangles as an (n, 3, 3) float array in the file's units (mm).

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- `np.ndarray`: What was read.

**Raises**

- `MeshError`: When nothing above fits.

## _stl

```python
_stl(data: bytes) -> np.ndarray
```

Read an STL file, in binary or text form.

**Arguments**

- `data` (`bytes`): Input data.

**Returns**

- `np.ndarray`: An STL file.

**Raises**

- `MeshError`: If ``len(v) % 3``.

## _obj

```python
_obj(text: str) -> np.ndarray
```

Read an OBJ file.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `np.ndarray`: An OBJ file.

**Raises**

- `MeshError`: If ``not faces``.

## save_stl

```python
save_stl(tris: np.ndarray, path, name: str='hestia') -> Path
```

Save triangles as a binary STL file.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `path`: Filesystem path to work on.
- `name` (`str`): Name to use. Defaults to ``'hestia'``.

**Returns**

- `Path`: The ``Path``.

## _index

```python
_index(tris: np.ndarray, tol: Optional[float]=None)
```

Join corners that lie in the same place.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `tol` (`Optional[float]`): From which distance two corners count as one. Optional.

**Returns**

- The value of ``(V / counts, inv.reshape(-1, 3))``.

## mass_properties

```python
mass_properties(tris: np.ndarray) -> dict
```

Work out volume, surface, centre and size of a model.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.

**Returns**

- `dict`: A dictionary with ``volume``, ``signed_volume``, ``area``, ``centroid``, ``bbox_min``,
  ``bbox_max``, ``size`` and ``triangles``.

## check

```python
check(tris: np.ndarray) -> dict
```

Find holes, loose shells and wrong normals in a model.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.

**Returns**

- `dict`: A dictionary with ``vertices``, ``faces``, ``boundary_edges``, ``nonmanifold_edges``,
  ``inconsistent_edges``, ``degenerate_faces``, ``duplicate_faces``, ``shells``,
  ``watertight`` and ``inverted``.

## quality

```python
quality(tris: np.ndarray) -> dict
```

Surface triangle quality: aspect ratio (1 = equilateral) and minimum angles.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.

**Returns**

- `dict`: A dictionary with ``aspect_mean``, ``aspect_max``, ``slivers``, ``min_angle``,
  ``edge_min``, ``edge_max`` and ``edge_mean``.

## repair

```python
repair(tris: np.ndarray) -> tuple[np.ndarray, list]
```

Merge coincident vertices, drop degenerate and duplicate faces, make orientation consistent and outward.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.

**Returns**

- `tuple[np.ndarray, list]`: The values, in a fixed order: ``np.ndarray``, ``list``.

## slice_layers

```python
slice_layers(tris: np.ndarray, layer: float=0.2) -> dict
```

Cross-section area and perimeter at the middle of every layer (closed meshes).

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `layer` (`float`): The thickness of a layer in millimetres. Defaults to ``0.2``.

**Returns**

- `dict`: A dictionary with ``z``, ``area``, ``perimeter``, ``layer`` and ``count``.

## overhangs

```python
overhangs(tris: np.ndarray, angle_deg: float=45.0) -> dict
```

Downward faces steeper than *angle_deg* from vertical that are above the bed.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `angle_deg` (`float`): The steepest angle that prints without support, in degrees. Defaults to
  ``45.0``.

**Returns**

- `dict`: A dictionary with ``overhang_area``, ``overhang_projected``, ``support_volume``,
  ``bed_contact`` and ``fraction``.

## best_orientation

```python
best_orientation(tris: np.ndarray, angle_deg: float=45.0) -> list[dict]
```

Find the position in which a model prints with the least support.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `angle_deg` (`float`): The steepest angle that prints without support, in degrees. Defaults to
  ``45.0``.

**Returns**

- `list[dict]`: The position in which a model prints with the least support.

## _prism

```python
_prism(outer: np.ndarray, inner: Optional[np.ndarray], h: float) -> np.ndarray
```

Extrude a ring (outer, inner as matching CCW loops) or a star-shaped polygon (inner None) to height h.

**Arguments**

- `outer` (`np.ndarray`): The outline.
- `inner` (`Optional[np.ndarray]`): The outline of the hole.
- `h` (`float`): The height in millimetres.

**Returns**

- `np.ndarray`: The values, as an array.

## box

```python
box(x: float, y: float, z: float) -> np.ndarray
```

Build a box.

**Arguments**

- `x` (`float`): The number of the part.
- `y` (`float`): The width in millimetres.
- `z` (`float`): The height in millimetres.

**Returns**

- `np.ndarray`: A box.

## _circle

```python
_circle(r: float, n: int) -> np.ndarray
```

The points of a circle.

**Arguments**

- `r` (`float`): The radius in millimetres.
- `n` (`int`): How many points.

**Returns**

- `np.ndarray`: The points of a circle.

## cylinder

```python
cylinder(d: float, h: float, segments: Optional[int]=None) -> np.ndarray
```

Build a cylinder.

**Arguments**

- `d` (`float`): The width in millimetres.
- `h` (`float`): The height in millimetres.
- `segments` (`Optional[int]`): How many sides stand for the circle. Optional.

**Returns**

- `np.ndarray`: A cylinder.

## tube

```python
tube(od: float, id_: float, h: float, segments: Optional[int]=None) -> np.ndarray
```

Build a tube.

**Arguments**

- `od` (`float`): The outer width in millimetres.
- `id_` (`float`): The inner width in millimetres.
- `h` (`float`): The height in millimetres.
- `segments` (`Optional[int]`): How many sides stand for the circle. Optional.

**Returns**

- `np.ndarray`: A tube.

**Raises**

- `MeshError`: If ``id_ >= od``.

## gear_profile

```python
gear_profile(module: float, teeth: int, pressure_angle: float=20.0, pts_per_flank: int=8) -> np.ndarray
```

Involute spur gear outline, CCW, monotonic in polar angle (no undercut modelling).

**Arguments**

- `module` (`float`): The module to work with.
- `teeth` (`int`): How many teeth.
- `pressure_angle` (`float`): The angle of the teeth in degrees. Defaults to ``20.0``.
- `pts_per_flank` (`int`): How many points each side of a tooth gets. Defaults to ``8``.

**Returns**

- `np.ndarray`: Involute spur gear outline, CCW, monotonic in polar angle (no undercut
  modelling).

**Raises**

- `MeshError`: If ``gap <= 0``.

## spur_gear

```python
spur_gear(module: float, teeth: int, width: float, bore: float=0.0, pressure_angle: float=20.0) -> np.ndarray
```

Build a spur gear with real tooth flanks.

**Arguments**

- `module` (`float`): The module to work with.
- `teeth` (`int`): How many teeth.
- `width` (`float`): The width of the gear in millimetres.
- `bore` (`float`): The width of the hole in millimetres. Defaults to ``0.0``.
- `pressure_angle` (`float`): The angle of the teeth in degrees. Defaults to ``20.0``.

**Returns**

- `np.ndarray`: A spur gear with real tooth flanks.

**Raises**

- `MeshError`: If ``bore / 2 >= rf * 0.9``.

## step_info

```python
step_info(path) -> dict
```

Read what a STEP file contains.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- `dict`: What a STEP file contains.

**Raises**

- `MeshError`: If ``'ISO-10303-21' not in text[:200]``.
