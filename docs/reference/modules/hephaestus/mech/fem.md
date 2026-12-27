# modules/hephaestus/mech/fem.py

[Source](../../../../../modules/hephaestus/mech/fem.py) · [Index](../../../README.md)

2D finite-element solver for trusses (pin-jointed bars) and frames (Euler-Bernoulli beams), from a plain-text model:

    truss
    nodes: A 0 0, B 4 0, C 2 3
    members: A-B, B-C, A-C
    supports: A pin, B roller
    loads: C 0 -10 kN
    steel, area 500 mm2

    frame
    nodes: A 0 0, B 0 3, C 4 3
    members: A-B, B-C
    supports: A fixed
    loads: C 0 -5 kN; udl B-C -2 kN/m; moment B 1 kN·m
    E 200 GPa, A 3000 mm2, I 8e6 mm4, depth 200 mm

Coordinates are metres unless the text says mm. Supports: fixed, pin, roller (vertical reaction; 'roller x' for a
horizontal one). Signs: +x right, +y up. Results: displacements, reactions, member forces (tension +), bending moments,
stresses and the safety factor against the material's yield.

## ModelError

```python
class ModelError(ValueError)
```

Raised for model errors.

## Model

```python
class Model
```

Model record.

## _segments

```python
_segments(text: str) -> dict
```

Cut the description of a truss into nodes, members, supports and loads.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict`: A dictionary with the details.

## _force

```python
_force(value: float, unit: Optional[str]) -> float
```

Convert a force into newtons.

**Arguments**

- `value` (`float`): The value to work on.
- `unit` (`Optional[str]`): The unit.

**Returns**

- `float`: The converted value.

## parse

```python
parse(text: str) -> Model
```

Read a truss or frame from words.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Model`: The parsed value.

**Raises**

- `ModelError`: If ``kind == 'truss' and udl``.

## solve

```python
solve(model: Model) -> dict
```

Solve a truss or frame: displacements, reactions and forces in the members.

**Arguments**

- `model` (`Model`): Name of the model to use.

**Returns**

- `dict`: A dictionary with ``kind``, ``displacements``, ``reactions`` and ``members``.

**Raises**

- `ModelError`: If ``np.linalg.matrix_rank(Kff, tol=1e-09 * np.abs(Kff).max()) < len(free)``.

## run

```python
run(text: str) -> tuple[str, dict]
```

Read, solve and explain a truss or frame.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.
