# modules/hephaestus/pv_analysis.py

[Source](../../../../modules/hephaestus/pv_analysis.py) · [Index](../../README.md)

Descriptive PV checks using explicit units and one observation per record.

Needed columns: ``setup``, ``tilt_deg``, ``Pm_W`` (W) and ``G_W_m2`` (W/m²). Optional: ``session``, ``time`` and ``fault``.
Pm/G has the unit m². It is not an efficiency, because nothing here knows the module's area.

## numbers

```python
numbers(row)
```

The checked values of one record.

**Arguments**

- `row` (`dict`): Column to text.

**Returns**

- `tuple[str, Decimal, Decimal, Decimal]`: Setup, tilt in degrees, power in W and irradiance in W/m².

**Raises**

- `ValueError`: When one is missing or impossible.

## quality

```python
quality(rows, without=())
```

Decide for every record whether it counts. Nothing is dropped silently.

**Arguments**

- `rows` (`list[list[str]]`): The table with its header first.
- `without` (`Iterable[dict]`): Your own exclusions: ``column`` and ``values``, or ``records`` (numbers from 1), each with a ``why``.

**Returns**

- `list[dict]`: For each record ``record``, ``state``, ``why`` and, when readable, ``setup``, ``tilt``, ``power``, ``irradiance``,
- ``ratio`` and ``session``.

**Raises**

- `ValueError`: When a column is missing, there is no record, or an exclusion matches nothing.

## groups

```python
groups(records)
```

Average the counted records by setup and tilt, and work the averages out again in another way.

**Arguments**

- `records` (`list[dict]`): From ``quality``.

**Returns**

- `list[dict]`: ``setup``, ``tilt``, ``n``, ``mean`` and ``sd`` (None for a single value), in m².

**Raises**

- `ValueError`: When no record counts.
- `ArithmeticError`: When the two calculations differ.

## _quantile

```python
_quantile(df)
```

The 97.5 % point of Student's t.

**Arguments**

- `df` (`float`): Degrees of freedom.

**Returns**

- `Optional[float]`: The value, or None without SciPy.

## compare

```python
compare(records, table)
```

Compare each setup with the plain module at the same tilt, and say what stands in the way of a conclusion.

**Arguments**

- `records` (`list[dict]`): From ``quality``.
- `table` (`list[dict]`): From ``groups``.

**Returns**

- `dict`: ``baseline``, ``rows`` (difference in percent, with a 95 % range where there are at least 3 values on each side), ``limits``
- (sentences) and ``conclusive``.

## study

```python
study(rows, without=())
```

Everything the documents need.

**Arguments**

- `rows` (`list[list[str]]`): The table with its header first.
- `without` (`Iterable[dict]`): Your own exclusions, as for ``quality``.

**Returns**

- `dict`: ``records``, ``groups``, ``compare`` and ``counts``.

**Raises**

- `ArithmeticError`: When records got lost.

## analyse

```python
analyse(rows)
```

The static sheets and report text for ``workshop.py pv``.

**Arguments**

- `rows` (`list[list[str]]`): The table with its header first.

**Returns**

- `tuple[dict, str]`: Sheet name to rows, and the report.
