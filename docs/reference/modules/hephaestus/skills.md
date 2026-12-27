# modules/hephaestus/skills.py

[Source](../../../../modules/hephaestus/skills.py) · [Index](../../README.md)

Hephaestus's deeper engineering: finding the lightest design that meets your limits, tolerances carried through any
calculator by simulation, fatigue life from a load history, and topology optimisation that writes a printable part.

The first two are built on the calculators in ``mech/``: they change the numbers in your request and run the same
checked formulas again, thousands of times, so they can't drift away from what "calculate" would tell you.

## _solve

```python
_solve(text: str) -> dict
```

Run a calculator.

**Arguments**

- `text` (`str`): The calculation in words.

**Returns**

- `dict`: Its results.

**Raises**

- `ValueError`: If nothing fits or values are missing.

## simulate

```python
simulate(text: str, runs: int=1500, seed: int=7) -> dict
```

Vary every value that carries a tolerance and run the calculation again and again.

**Arguments**

- `text` (`str`): The calculation, with "±" after the values that vary.
- `runs` (`int`): How many times. Defaults to ``1500``.
- `seed` (`int`): Random seed. Defaults to ``7``.

**Returns**

- `dict`: ``nominal``, ``rows`` (result name -> values), ``inputs`` (name and samples) and ``failed``, runs that gave no result.

**Raises**

- `ValueError`: If no value has a tolerance.

## _shares

```python
_shares(inputs: list, y: np.ndarray) -> list[tuple[str, float]]
```

How much of a result's scatter each input causes.

**Arguments**

- `inputs` (`list`): Name and samples.
- `y` (`np.ndarray`): How strong each part is.

**Returns**

- `list[tuple[str, float]]`: Name and share, largest first.

## uncertainty

```python
uncertainty(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Carry tolerances through a calculation.

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the calculation.

**Returns**

- `tuple[str, dict]`: The spread of each result, what causes it, and the chance of failure.

## _sections

```python
_sections(kind: str) -> list[tuple[str, float]]
```

Stock sections to try.

**Arguments**

- `kind` (`str`): ``round``, ``tube``, ``bar`` or ``box``.

**Returns**

- `list[tuple[str, float]]`: The section in the calculators' words, and its area in mm².

## limits

```python
limits(text: str) -> dict[str, float]
```

The limits a design must meet.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `dict[str, float]`: ``deflection_m`` and ``safety_factor``.

## optimize

```python
optimize(he: Any, text: str, m: dict) -> tuple[str, dict]
```

The lightest stock section, and material, that meets the limits.

Say, for example: "find the lightest cantilever beam 1.5 m long with 2 kN at the tip, deflection
under 5 mm".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the part and its load without a section.

**Returns**

- `tuple[str, dict]`: The best design of each shape.

## rainflow

```python
rainflow(series: list[float]) -> list[tuple[float, float, float]]
```

Count the cycles in a load history (ASTM E1049 rainflow).

**Arguments**

- `series` (`list[float]`): The history.

**Returns**

- `list[tuple[float, float, float]]`: Range, mean and count (1 or 0.5).

## damage

```python
damage(cycles: list[tuple[float, float, float]], sut: float, se: float) -> list[tuple[float, float, float, float]]
```

Miner damage of each cycle, with Goodman's mean-stress correction and a line from 0.9 Sut at 1000 to Se at a million cycles.

**Arguments**

- `cycles` (`list[tuple[float, float, float]]`): From ``rainflow``.
- `sut` (`float`): Tensile strength, in the unit of the history.
- `se` (`float`): Endurance limit.

**Returns**

- `list[tuple[float, float, float, float]]`: Damage, amplitude, mean and count, worst first.

**Raises**

- `ValueError`: If a peak exceeds the strength.

## fatigue_life

```python
fatigue_life(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Life under a varying load, from typed stresses or a CSV file.

Say, for example: "fatigue life for stress 0, 180, -60, 220, 0 MPa in steel".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the history and the material.

**Returns**

- `tuple[str, dict]`: Repeats of the history until failure is expected.

## _column

```python
_column(he: Any, name: str) -> list[float]
```

The first numeric column of a file.

**Arguments**

- `he` (`Any`): Hephaestus.
- `name` (`str`): The file.

**Returns**

- `list[float]`: Up to 200,000 values.

**Raises**

- `ValueError`: If it can't be used.

## _shop

```python
_shop(he: Any) -> Any
```

The engineering workshop, for its folders.

**Arguments**

- `he` (`Any`): Hephaestus.

**Returns**

- `Any`: The workshop.

## topology

```python
topology(nx: int, ny: int, keep: float, case: str='cantilever', rounds: int=60) -> tuple[np.ndarray, list[float], float]
```

Find the stiffest layout of a limited amount of material in a rectangle (SIMP with a density filter).

**Arguments**

- `nx` (`int`): Elements along the length.
- `ny` (`int`): Elements along the height.
- `keep` (`float`): Share of material to keep.
- `case` (`str`): ``cantilever`` (held left, loaded at the right middle), ``bridge`` (supported at both lower corners, loaded along the top)
  or ``beam`` (supported at both lower corners, loaded at the top middle). Defaults to ``'cantilever'``.
- `rounds` (`int`): Most iterations. Defaults to ``60``.

**Returns**

- `tuple[np.ndarray, list[float], float]`: Densities (ny by nx, top row first), the compliance of each iteration, and that of the full block.

## voxels

```python
voxels(solid: np.ndarray, cell: float, depth: float) -> np.ndarray
```

A closed surface around the filled cells, pushed out to a thickness.

**Arguments**

- `solid` (`np.ndarray`): Filled cells, top row first.
- `cell` (`float`): Cell size in mm.
- `depth` (`float`): Thickness in mm.

**Returns**

- `np.ndarray`: Triangles, n by 3 by 3.

## topology_part

```python
topology_part(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Shape a bracket, bridge or beam from a limited amount of material, and save it as an STL and a picture.

Say, for example: "topology optimise a cantilever 120x60x10 mm with 40% material".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``: the case, the size and how much material to keep.

**Returns**

- `tuple[str, dict]`: What was made and where it is.

## _joined

```python
_joined(solid: np.ndarray) -> np.ndarray
```

Keep only the largest connected piece, so no loose crumbs are printed.

**Arguments**

- `solid` (`np.ndarray`): Filled cells.

**Returns**

- `np.ndarray`: The main piece.
