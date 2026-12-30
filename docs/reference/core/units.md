# core/units.py

[Source](../../../core/units.py) · [Index](../README.md)

Units: parse engineering quantities out of plain text, convert, and print them sensibly.

Everything inside the calculators is SI (m, kg, s, N, Pa, J, W, K). ``find_quantities`` pulls "5 kN", "2.5 m",
"50x100 mm", "200 GPa", "1/4 in", "20%" out of a sentence with their positions, so the router can work out which
number is which. ``fmt`` prints a value in the unit an engineer would expect (MPa for stress, mm for small lengths,
kN for big forces), with imperial alongside when the user wrote imperial.

## _add

```python
_add(names, factor, dim)
```

Add several spellings of one unit.

**Arguments**

- `names`: The ways to write the unit.
- `factor`: How many base units one of these is.
- `dim`: What the unit measures, such as ``length``.

## Quantity

```python
class Quantity
```

Quantity record.

## _to_float

```python
_to_float(s: str) -> float
```

Read a number, also one with commas or a typographic minus sign.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `float`: The number.

## unit_info

```python
unit_info(unit: str) -> Optional[tuple[float, str]]
```

Find a unit by its spelling: its factor and what it measures.

**Arguments**

- `unit` (`str`): The unit.

**Returns**

- `Optional[tuple[float, str]]`: A unit by its spelling. None when there is nothing to give.

## temp_to_kelvin

```python
temp_to_kelvin(x: float, scale: str) -> float
```

Convert a temperature to kelvin.

**Arguments**

- `x` (`float`): The temperature.
- `scale` (`str`): The temperature scale: ``c``, ``f`` or ``k``.

**Returns**

- `float`: The converted value.

## kelvin_to

```python
kelvin_to(x: float, scale: str) -> float
```

Convert kelvin to another scale.

**Arguments**

- `x` (`float`): The temperature in kelvin.
- `scale` (`str`): The temperature scale: ``c``, ``f`` or ``k``.

**Returns**

- `float`: The converted value.

## find_quantities

```python
find_quantities(text: str) -> list[Quantity]
```

Find every number with a unit in a sentence.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Quantity]`: Every number with a unit in a sentence.

## find_dims

```python
find_dims(text: str) -> list[tuple[list[float], int, int, bool]]
```

'50x100 mm' -> ([0.05, 0.1], start, end, imperial). Unitless defaults to mm.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[tuple[list[float], int, int, bool]]`: The entries, each a ``tuple``.

## parse_quantity

```python
parse_quantity(s, default_unit: str='') -> Optional[Quantity]
```

One value: '5 kN' -> Quantity; numbers pass through (with default_unit applied).

**Arguments**

- `s`: The text.
- `default_unit` (`str`): The unit of numbers without one. Defaults to ``''``.

**Returns**

- `Optional[Quantity]`: The parsed quantity.

## sig

```python
sig(x: float, n: int=4) -> str
```

Write a number with a sensible count of digits.

**Arguments**

- `x` (`float`): The value.
- `n` (`int`): How many digits count. Defaults to ``4``.

**Returns**

- `str`: A number with a sensible count of digits.

## fmt

```python
fmt(value: float, dim: str, imperial: bool=False, n: int=4) -> str
```

Write a quantity with a fitting unit, and in a second system beside it.

**Arguments**

- `value` (`float`): The value to work on.
- `dim` (`str`): What the unit measures, such as ``length``.
- `imperial` (`bool`): Whether to use feet, pounds and the like. Defaults to ``False``.
- `n` (`int`): How many items to return. Defaults to ``4``.

**Returns**

- `str`: The formatted text.

## _together

```python
_together(qs: list, text: str) -> Any
```

Quantities said as one: "5 feet 11 inches", "2 kg 300 g", "1 hour 20 minutes".

**Arguments**

- `qs` (`list`): The quantities, in order.
- `text` (`str`): What they stand in.

**Returns**

- `Any`: Their sum as one quantity; None when they don't belong together.

## convert

```python
convert(text: str) -> Optional[str]
```

'50 psi to MPa', 'convert 3/8 in to mm', '100 F in C', '2 kN·m to lbf-ft'. None if not a conversion.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: The text. None if ``not m`` or ``not qs``.

**Raises**

- `ValueError`: If ``dim != q.dim``.
