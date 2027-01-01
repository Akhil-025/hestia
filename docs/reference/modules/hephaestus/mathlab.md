# modules/hephaestus/mathlab.py

[Source](../../../../modules/hephaestus/mathlab.py) · [Index](../../README.md)

Exact and numerical mathematics on expressions you type: SymPy for calculus, equations and matrices, SciPy for integrals,
roots, differential equations and optimisation, Pint for units and CoolProp for the properties of fluids.

SymPy's own reader runs Python code, so nothing you type reaches it unchecked: ``read`` accepts numbers, operators, known
functions and short names only.

## tidy

```python
tidy(text: str) -> str
```

Write an expression the way Python does.

**Arguments**

- `text` (`str`): As typed: ``2x^2 + 3x``.

**Returns**

- `str`: ``2*x**2 + 3*x``.

## check

```python
check(text: str, functions: frozenset=frozenset()) -> ast.AST
```

Make sure that an expression is only mathematics.

**Arguments**

- `text` (`str`): Python notation.
- `functions` (`frozenset`): Unknown functions that may occur, such as ``y`` in a differential equation. Optional.

**Returns**

- `ast.AST`: The parsed expression.

**Raises**

- `ValueError`: When it holds anything else.

## _number

```python
_number(n: ast.AST) -> Any
```

The value of a part that holds only numbers, or None. A power with thousands of digits is refused before it is computed.

**Arguments**

- `n` (`ast.AST`): The node.

**Returns**

- `Any`: The number, or None when there is a name or a function in it.

**Raises**

- `ValueError`: When the number would be too large to work with.

## names

```python
names(text: str) -> list[str]
```

The variables of an expression.

**Arguments**

- `text` (`str`): Python notation.

**Returns**

- `list[str]`: Sorted names without functions and constants.

## read

```python
read(text: str, functions: frozenset=frozenset(), variables: frozenset=frozenset()) -> Any
```

An expression for SymPy.

**Arguments**

- `text` (`str`): As typed.
- `functions` (`frozenset`): Unknown functions that may occur. Optional.
- `variables` (`frozenset`): Names that are variables here even if they usually mean a constant, such as E and I. Optional.

**Returns**

- `Any`: The SymPy expression.

## function

```python
function(text: str, over: list[str]) -> Callable[..., Any]
```

An expression as a fast numerical function.

**Arguments**

- `text` (`str`): As typed.
- `over` (`list[str]`): Its variables, in order.

**Returns**

- `Callable[..., Any]`: Takes numbers or arrays.

**Raises**

- `ValueError`: When it has other variables as well.

## show

```python
show(ex: Any) -> str
```

An exact result in plain characters, with its value.

**Arguments**

- `ex` (`Any`): The SymPy result.

**Returns**

- `str`: Such as ``sqrt(2)/2 ≈ 0.707107``.

## units

```python
units() -> Any
```

The unit registry.

**Returns**

- `Any`: Pint's registry.

**Raises**

- `ValueError`: When Pint isn't installed.

## unit

```python
unit(text: str) -> Any
```

A unit in words.

**Arguments**

- `text` (`str`): Such as ``W/(m^2 K)`` or ``m/s²``.

**Returns**

- `Any`: The Pint unit.

**Raises**

- `ValueError`: When it isn't one.

## dimensions

```python
dimensions(equation: str, given: dict[str, str]) -> dict
```

Whether both sides of an equation, and every sum in it, have the same dimension.

**Arguments**

- `equation` (`str`): Such as ``F = m*a``.
- `given` (`dict[str, str]`): The unit of each variable.

**Returns**

- `dict`: ``ok``, ``left``, ``right`` and ``why``.

**Raises**

- `ValueError`: When a unit is missing or the equation can't be read.

## _dim

```python
_dim(q: Any) -> str
```

A dimension in base units.

**Arguments**

- `q` (`Any`): The quantity.

**Returns**

- `str`: Such as ``kg·m/s²``.

## state

```python
state(text: str) -> tuple[str, dict[str, float]]
```

The fluid and its state from a sentence.

**Arguments**

- `text` (`str`): Such as "steam at 200 C and 10 bar".

**Returns**

- `tuple[str, dict[str, float]]`: CoolProp's name and the inputs in SI units.

**Raises**

- `ValueError`: Without a fluid.

## fluid_property

```python
fluid_property(what: str, fluid: str, at: dict[str, float]) -> tuple[float, str, str]
```

Look up a property of a fluid at a pressure and temperature.

**Arguments**

- `what` (`str`): Its name, as in ``PROPS``.
- `fluid` (`str`): CoolProp's name.
- `at` (`dict[str, float]`): Two inputs in SI units; one with saturation or latent heat.

**Returns**

- `tuple[float, str, str]`: The value, its unit and the phase.

**Raises**

- `ValueError`: When the state is incomplete or impossible.

## ranges

```python
ranges(text: str) -> dict[str, tuple[float, float]]
```

Bounds such as "x 0 to 5" or "0 <= x <= 5".

**Arguments**

- `text` (`str`): The request.

**Returns**

- `dict[str, tuple[float, float]]`: Variable to lower and upper bound.

## minimise

```python
minimise(goal: str, limits: list[str], bounds: dict[str, tuple[float, float]], most: bool=False) -> dict
```

Find the best values of the variables within the limits.

**Arguments**

- `goal` (`str`): The expression.
- `limits` (`list[str]`): Conditions such as ``x + y >= 1``.
- `bounds` (`dict[str, tuple[float, float]]`): The range of every variable.
- `most` (`bool`): Look for the largest value instead. Defaults to ``False``.

**Returns**

- `dict`: ``x`` by name, ``value``, ``ok`` and ``active`` limits.

**Raises**

- `ValueError`: When something can't be read or nothing fits.

## pareto

```python
pareto(goals: list[tuple[str, bool]], bounds: dict[str, tuple[float, float]], limits: list[str], size: int=120, rounds: int=150) -> list[dict]
```

The best compromises between two or more goals (NSGA-II).

**Arguments**

- `goals` (`list[tuple[str, bool]]`): Expression and whether more is better.
- `bounds` (`dict[str, tuple[float, float]]`): The range of every variable.
- `limits` (`list[str]`): Conditions.
- `size` (`int`): Designs in each generation. Defaults to ``120``.
- `rounds` (`int`): Generations. Defaults to ``150``.

**Returns**

- `list[dict]`: ``x`` by name and ``f``, sorted by the first goal.
