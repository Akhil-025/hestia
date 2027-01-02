# modules/hephaestus/impeller_skills.py

[Source](../../../../modules/hephaestus/impeller_skills.py) · [Index](../../README.md)

A first design of a radial pump impeller from flow, head and speed, with the correlations of Gülich ("Centrifugal Pumps") and his form of
Wiesner's slip, and a model to print: back plate with hub and bore, and blades whose angle changes evenly from inlet to outlet.

## design

```python
design(flow: float, head: float, rpm: float, blades: int=6, thick: float=0.0) -> dict[str, float]
```

The main sizes of an impeller for its best point.

**Arguments**

- `flow` (`float`): m³/s.
- `head` (`float`): m.
- `rpm` (`float`): Speed.
- `blades` (`int`): How many. Defaults to ``6``.
- `thick` (`float`): Blade thickness in m; chosen by size when 0. Defaults to ``0.0``.

**Returns**

- `dict[str, float]`: Lengths in m, angles in degrees: ``nq``, ``eta``, ``power`` (W), ``d1``, ``d2``, ``b1``, ``b2``, ``beta1``, ``beta2``, ``shaft``, ``hub``, ``u2``, ``npsh``, ``thick``, ``head`` (what the chosen angle gives).

**Raises**

- `ValueError`: When a radial impeller isn't the right machine.

## camber

```python
camber(d: dict[str, float], n: int=60) -> np.ndarray
```

The middle line of one blade.

**Arguments**

- `d` (`dict[str, float]`): From ``design``.
- `n` (`int`): Points. Defaults to ``60``.

**Returns**

- `np.ndarray`: Radius in m, and the angle around the shaft in radians, from inlet to outlet.

## _ring

```python
_ring(profile: list[tuple[float, float]], n: int=144) -> np.ndarray
```

A solid turned around the z axis.

**Arguments**

- `profile` (`list[tuple[float, float]]`): Radius and height of its outline, anticlockwise when seen with the radius to the right.
- `n` (`int`): Sides. Defaults to ``144``.

**Returns**

- `np.ndarray`: Triangles.

## model

```python
model(d: dict[str, float]) -> list[tuple[str, str, np.ndarray]]
```

The impeller as solids, in millimetres.

**Arguments**

- `d` (`dict[str, float]`): From ``design``.

**Returns**

- `list[tuple[str, str, np.ndarray]]`: Name, colour and triangles of the plate and of each blade.

## impeller

```python
impeller(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A first design of a centrifugal pump impeller for a flow, head and speed, with a model to print and a drawing of its blades.

Say, for example: "design a pump impeller for 50 m3/h 20 m 2900 rpm".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "design a pump impeller for 50 m3/h 20 m 2900 rpm with 7 blades".
- `m` (`dict`): Nothing more.

**Returns**

- `tuple[str, dict]`: The sizes and the files.
