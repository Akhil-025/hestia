# modules/apollo/labs.py

[Source](../../../../modules/apollo/labs.py) · [Index](../../README.md)

What laboratory values are: their names on reports, usual ranges for adults, and what high and low commonly point to. The range
printed on your own report always goes first, because laboratories differ.

Ranges follow common adult reference values (ABIM, ADA, NCEP, WHO for haemoglobin).

## Test

```python
class Test
```

One laboratory value.

### Test.__init__

```python
__init__(line: str) -> None
```

Read a line of the table.

**Arguments**

- `line` (`str`): Names, then "#", then the fields.

## find

```python
find(name: str, whole: bool=False) -> Optional[Test]
```

The value a name on a report means.

**Arguments**

- `name` (`str`): Such as "S. Creatinine" or "sugar fasting".
- `whole` (`bool`): Whether the words must be the name and nothing more, as in a question. Defaults to ``False``.

**Returns**

- `Optional[Test]`: It, or None.

## same_unit

```python
same_unit(t: Test, value: float, unit: str) -> Optional[float]
```

A value in the unit of the table.

**Arguments**

- `t` (`Test`): The test.
- `value` (`float`): As printed.
- `unit` (`str`): As printed.

**Returns**

- `Optional[float]`: The value, or None when the unit is unknown.

## read_report

```python
read_report(text: str) -> list[dict]
```

The values in the text of a laboratory report.

**Arguments**

- `text` (`str`): Its text, one value a line; columns may also stand on lines of their own.

**Returns**

- `list[dict]`: ``key``, ``name``, ``value``, ``unit``, ``lo`` and ``hi`` for each known value, once.
