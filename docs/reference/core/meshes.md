# core/meshes.py

[Source](../../../core/meshes.py) · [Index](../README.md)

Writes solids made of triangles as STL, OBJ, GLB and 3MF.

## _glb

```python
_glb(parts: list[tuple[str, str, np.ndarray]]) -> bytes
```

A model as binary glTF, in metres and with y up, as viewers expect it.

**Arguments**

- `parts` (`list[tuple[str, str, np.ndarray]]`): From ``model``, in millimetres.

**Returns**

- `bytes`: The file.

## save

```python
save(parts: list[tuple[str, str, np.ndarray]], path: Path) -> Path
```

Save a solid.

**Arguments**

- `parts` (`list[tuple[str, str, np.ndarray]]`): Name, colour and triangles (in mm) of each part.
- `path` (`Path`): Where to: ``.stl``, ``.obj``, ``.glb`` or ``.3mf``.

**Returns**

- `Path`: The file.
