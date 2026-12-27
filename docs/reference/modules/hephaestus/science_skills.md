# modules/hephaestus/science_skills.py

[Source](../../../../modules/hephaestus/science_skills.py) · [Index](../../README.md)

Mathematics, fluids, units, data, plots and checks of simulations, in words. The calculations are in ``mathlab.py``.

## math_exact

```python
math_exact(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Exact mathematics: integrals, derivatives, equations, limits, series, matrices, differential equations.

Say, for example: "integrate x^2 from 0 to 3".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): The parts of it.

**Returns**

- `tuple[str, dict]`: Exact mathematics: integrals, derivatives, equations, limits, series,
  matrices, differential equations.

## _within

```python
_within(fn: Any, seconds: float=12.0) -> Any
```

Run something that may take forever.

**Arguments**

- `fn` (`Any`): The work.
- `seconds` (`float`): Longest time. Defaults to ``12.0``.

**Returns**

- `Any`: The result, or None when it took too long or there is no method for it.

**Raises**

- `ValueError`: When it failed.

## _solve

```python
_solve(eq: str, wanted: str) -> tuple[str, dict]
```

Solve equations or a differential equation.

**Arguments**

- `eq` (`str`): One or more equations.
- `wanted` (`str`): The unknown, or empty.

**Returns**

- `tuple[str, dict]`: The solutions.

**Raises**

- `ValueError`: When there is none.

## check_units

```python
check_units(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether an equation can be right as far as its units go.

Say, for example: "check the units of F = m*a with F in N, m in kg and a in m/s^2".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``eq`` and ``given``, such as "F in N, m in kg".

**Returns**

- `tuple[str, dict]`: The verdict.

## fluid_state

```python
fluid_state(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Properties of water, steam, air, gases and refrigerants.

Say, for example: "enthalpy of steam at 200 C and 10 bar".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``what`` and ``f``.

**Returns**

- `tuple[str, dict]`: The values, from CoolProp's reference equations.

## optimise

```python
optimise(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The best values within limits.

Say, for example: "minimise x^2+y^2 subject to x+y>=1 for x 0 to 5, y 0 to 5".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``f``, ``c`` and ``b``.

**Returns**

- `tuple[str, dict]`: The optimum and which limits hold it back.

## pareto

```python
pareto(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The best compromises between goals that pull in different directions.

Say, for example: "pareto of minimise x^2 and minimise (x-2)^2 for x 0 to 5".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``goals``, ``b`` and ``c``.

**Returns**

- `tuple[str, dict]`: The front, with a picture for two goals.

## sensitivity

```python
sensitivity(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

How much each input changes a result: near the values given, and over ±20 % with their interplay (Sobol indices).

Say, for example: "sensitivity of F*L^3/(3*E*I) at F=100, L=2, E=2e11, I=1e-6".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` and ``at``, such as "a=2, b=3".

**Returns**

- `tuple[str, dict]`: The inputs, most important first.

## gci

```python
gci(values: list[float], ratio: float=2.0) -> dict
```

Mesh convergence by Richardson extrapolation (Celik et al., J. Fluids Eng. 130, 2008).

**Arguments**

- `values` (`list[float]`): One result for each mesh, coarse to fine.
- `ratio` (`float`): How much finer each mesh is than the one before. Defaults to ``2.0``.

**Returns**

- `dict`: ``order``, ``exact``, ``gci`` in percent for the finest mesh, ``kind`` and ``ratio_check`` (near 1 when the meshes are fine enough).

**Raises**

- `ValueError`: With fewer than three meshes, or no change between them.

## mesh_convergence

```python
mesh_convergence(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a simulation is fine enough.

Say, for example: "mesh convergence: 0.95, 0.971, 0.9765 ratio 2".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``v``: results from coarse to fine; ``r``: refinement ratio.

**Returns**

- `tuple[str, dict]`: The verdict.

## cfd_case

```python
cfd_case(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A complete OpenFOAM case for steady flow between two plates, with a mesh and turbulence model that fit.

Say, for example: "make an openfoam case for a channel 1 m by 50 mm at 2 m/s with water".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with length, height, speed and fluid.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The folder and what to expect.

**Raises**

- `ValueError`: When a size is missing.

## run_simulation

```python
run_simulation(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Start CalculiX or OpenFOAM on a case and watch it.

Say, for example: "run the simulation in bracket.inp".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``f``: an .inp file or an OpenFOAM folder.

**Returns**

- `tuple[str, dict]`: How it goes.

**Raises**

- `ValueError`: When the solver or case is missing.

## _plt

```python
_plt() -> Any
```

Matplotlib without a window, in a plain style.

**Returns**

- `Any`: ``pyplot``.

## _save

```python
_save(fig: Any, name: str) -> str
```

Save a figure as a picture and as a vector file.

**Arguments**

- `fig` (`Any`): The figure.
- `name` (`str`): Its name.

**Returns**

- `str`: The picture's path.

## table

```python
table(path: Path) -> Any
```

Read a table of measurements.

**Arguments**

- `path` (`Path`): A text or Excel file.

**Returns**

- `Any`: A pandas DataFrame with clean names and numbers where possible.

**Raises**

- `ValueError`: When there are no numbers in it.

## column

```python
column(df: Any, name: str) -> str
```

The column that is meant.

**Arguments**

- `df` (`Any`): The table.
- `name` (`str`): What you called it.

**Returns**

- `str`: Its real name.

**Raises**

- `ValueError`: When there is none.

## plot

```python
plot(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Curves, contours, surfaces, parameter sweeps, or columns of a file.

Say, for example: "plot sin(x) from 0 to 10".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): The parts of it.

**Returns**

- `tuple[str, dict]`: The picture, as PNG at 300 dpi and SVG.

## analyse_data

```python
analyse_data(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Describe measurements, find outliers, fit a line or curve, or compare two columns.

Say, for example: "analyse the data in run3.csv".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The findings with their uncertainty.

## fit

```python
fit(x: np.ndarray, y: np.ndarray, xn: str, yn: str, want: str='') -> tuple[str, dict]
```

Fit a line, parabola, power law or exponential and say how good it is.

**Arguments**

- `x` (`np.ndarray`): The input.
- `y` (`np.ndarray`): The output.
- `xn` (`str`): The input's name.
- `yn` (`str`): The output's name.
- `want` (`str`): ``quad``, ``pow`` or ``exp``; the simplest that explains the data when empty. Defaults to ``''``.

**Returns**

- `tuple[str, dict]`: The equation with 95 % ranges and a picture.

**Raises**

- `ValueError`: With too few points.
