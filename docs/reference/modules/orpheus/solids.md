# modules/orpheus/solids.py

[Source](../../../../modules/orpheus/solids.py) · [Index](../../README.md)

Things in space and on the drawing board, from a plan of simple bodies: 3D models as STL, OBJ, GLB, 3MF and OpenSCAD, 2D drawings as
DXF, and moving pictures from shapes that follow a path.

## _spin

```python
_spin(p: np.ndarray, deg: Sequence[float]) -> np.ndarray
```

Turn points round x, then y, then z.

**Arguments**

- `p` (`np.ndarray`): The points.
- `deg` (`Sequence[float]`): The angles.

**Returns**

- `np.ndarray`: The points.

## _ring

```python
_ring(rows: list[tuple[float, float]], n: int, ax: float=1, ay: float=1) -> list
```

Triangles of a body that is turned round z.

**Arguments**

- `rows` (`list[tuple[float, float]]`): Radius and height, from below.
- `n` (`int`): How many sides.
- `ax` (`float`): Stretches it along x. Defaults to ``1``.
- `ay` (`float`): Stretches it along y. Defaults to ``1``.

**Returns**

- `list`: Triangles, closed at both ends.

## _ears

```python
_ears(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]
```

An outline cut into triangles.

**Arguments**

- `pts` (`list[tuple[float, float]]`): The outline, against the clock.

**Returns**

- `list[tuple[int, int, int]]`: Which corners belong together.

## _kind

```python
_kind(p)
```

The checked shape of a part.

**Arguments**

- `p` (`dict`): The part.

**Returns**

- `str`: Its kind, ``box`` when none is given.

**Raises**

- `ValueError`: For a shape that can't be made.

## _sides

```python
_sides(p)
```

The checked number of sides of a prism.

**Arguments**

- `p` (`dict`): The part.

**Returns**

- `int`: From 3 to 64.

**Raises**

- `ValueError`: For any other number.

## body

```python
body(p: dict) -> np.ndarray
```

The triangles of one part.

**Arguments**

- `p` (`dict`): As in ``MODEL_FORM``.

**Returns**

- `np.ndarray`: Triangles, 3 corners with 3 numbers each.

**Raises**

- `ValueError`: When its numbers make no body.

## _colour

```python
_colour(p: dict, i: int) -> str
```

The colour of a part.

**Arguments**

- `p` (`dict`): The part.
- `i` (`int`): Its place in the plan.

**Returns**

- `str`: The colour of a part.

## model

```python
model(d: dict) -> list[tuple[str, str, np.ndarray]]
```

All parts of a model.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `list[tuple[str, str, np.ndarray]]`: Name, colour and triangles of each.

**Raises**

- `ValueError`: When none can be built.

## _scad

```python
_scad(d: dict) -> str
```

A model for OpenSCAD, where every size can be changed.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `str`: The source.

## view

```python
view(parts: list[tuple[str, str, np.ndarray]], path: Path, title: str='') -> Path
```

A picture of a model, seen from the corner.

**Arguments**

- `parts` (`list[tuple[str, str, np.ndarray]]`): From ``model``.
- `path` (`Path`): A PNG.
- `title` (`str`): Unused in the picture; names the drawing. Defaults to ``''``.

**Returns**

- `Path`: The file.

## save_model

```python
save_model(d: dict, path: Path) -> Path
```

Save a 3D model in the format of its ending.

**Arguments**

- `d` (`dict`): The plan.
- `path` (`Path`): Where to: ``.stl``, ``.obj``, ``.glb``, ``.3mf``, ``.scad`` or ``.png``.

**Returns**

- `Path`: The file.

## sizes

```python
sizes(d: dict) -> tuple[float, float, float]
```

The outer sizes of a model.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `tuple[float, float, float]`: Width, depth and height.

## _things

```python
_things(d: dict) -> list[tuple[str, list[float], str]]
```

The parts of a drawing that can be used.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `list[tuple[str, list[float], str]]`: Kind, numbers and words.

## dxf

```python
dxf(d: dict) -> str
```

A drawing as DXF (R12, which every CAD program and laser cutter opens).

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `str`: The file.

**Raises**

- `ValueError`: When nothing can be drawn.

## drawing

```python
drawing(d: dict) -> Sheet
```

A drawing on a sheet.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: It.

**Raises**

- `ValueError`: When nothing can be drawn.

## _where

```python
_where(path: list, t: float, ease: str) -> list[float]
```

Where a shape is at a time.

**Arguments**

- `path` (`list`): Its points: time, x, y, scale, turn, opacity.
- `t` (`float`): The time.
- `ease` (`str`): Of ``_EASE``; "bounce" falls and rises in turn.

**Returns**

- `list[float]`: x, y, scale, turn and opacity.

## frames

```python
frames(d: dict, fps: int=20) -> tuple[list[Any], int]
```

The pictures of an animation.

**Arguments**

- `d` (`dict`): As in ``MOTION_FORM``.
- `fps` (`int`): Pictures a second. Defaults to ``20``.

**Returns**

- `tuple[list[Any], int]`: Pillow images and the pictures a second.

**Raises**

- `ValueError`: When it has no shapes.

## save_motion

```python
save_motion(d: dict, path: Path) -> Path
```

Save an animation.

**Arguments**

- `d` (`dict`): The plan.
- `path` (`Path`): Where to: ``.gif``, ``.webp`` or ``.mp4``.

**Returns**

- `Path`: The file.
