# modules/pluto/rules.py

[Source](../../../../modules/pluto/rules.py) · [Index](../../README.md)

The dated Indian tax and scheme figures that Pluto's calculators use, kept in config/india_rules.yaml so that a change in the
law is a data edit, not a code change. This module:

  * holds the built-in DEFAULTS (identical to the YAML shipped in the repo; a test checks they agree),
  * loads the YAML (path from the HESTIA_INDIA_RULES environment variable, else config/india_rules.yaml),
  * validates each section and falls back to the default for any section that is missing or invalid, logging a warning,
  * knows when the figures are due for review, so replies can say so (``stale_note``).

The calculators read ``RULES`` once when they are imported, so a change to the file takes effect on the next start.

## _num

```python
_num(v: Any, lo: float=0.0, hi: float=1000000000000.0) -> bool
```

Whether a value is a number within limits.

**Arguments**

- `v` (`Any`): The value.
- `lo` (`float`): The least allowed value. Defaults to ``0.0``.
- `hi` (`float`): The greatest allowed value. Defaults to ``1000000000000.0``.

**Returns**

- `bool`: True if a value is a number within limits, otherwise False.

## _slabs_ok

```python
_slabs_ok(v: Any) -> bool
```

Whether tax slabs are complete and in order.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- `bool`: True if tax slabs are complete and in order, otherwise False.

## _regime_ok

```python
_regime_ok(r: Any) -> bool
```

Whether a tax regime is complete.

**Arguments**

- `r` (`Any`): The tax regime.

**Returns**

- `bool`: True if a tax regime is complete, otherwise False.

## _income_tax_ok

```python
_income_tax_ok(s: Any) -> bool
```

Whether the income tax part of the rules is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the income tax part of the rules is complete, otherwise False.

## _capital_gains_ok

```python
_capital_gains_ok(s: Any) -> bool
```

Whether the capital gains part of the rules is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the capital gains part of the rules is complete, otherwise False.

## _deductions_ok

```python
_deductions_ok(s: Any) -> bool
```

Whether the deductions part of the rules is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the deductions part of the rules is complete, otherwise False.

## _schemes_ok

```python
_schemes_ok(s: Any) -> bool
```

Whether the part on savings schemes is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the part on savings schemes is complete, otherwise False.

## _advance_tax_ok

```python
_advance_tax_ok(s: Any) -> bool
```

Answer requests such as "when is my advance tax due, estimated tax 2 lakh".

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True for yes, False for no.

## _reinvestment_ok

```python
_reinvestment_ok(s: Any) -> bool
```

Whether the part on reinvested gains is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the part on reinvested gains is complete, otherwise False.

## _losses_ok

```python
_losses_ok(s: Any) -> bool
```

Whether the part on losses is complete.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the part on losses is complete, otherwise False.

## _meta_ok

```python
_meta_ok(s: Any) -> bool
```

Whether the rules say for which year they are and when to review them.

**Arguments**

- `s` (`Any`): This part of the rules.

**Returns**

- `bool`: True if the rules say for which year they are and when to review them, otherwise
  False.

## resolve_path

```python
resolve_path(path: Optional[os.PathLike]=None) -> Path
```

The file with the tax rules.

**Arguments**

- `path` (`Optional[os.PathLike]`): Filesystem path to work on. Optional.

**Returns**

- `Path`: The file with the tax rules.

## load_rules

```python
load_rules(path: Optional[os.PathLike]=None) -> tuple[dict, list[str]]
```

Return (rules, problems). Problems lists every section that was missing or invalid and fell back to its default.

**Arguments**

- `path` (`Optional[os.PathLike]`): Filesystem path to work on. Optional.

**Returns**

- `tuple[dict, list[str]]`: In this order: ``rules`` and ``problems``.

**Raises**

- `ValueError`: If ``not isinstance(raw, dict)``.

## _load_at_import

```python
_load_at_import() -> dict
```

Read the tax rules at the start, and warn about mistakes in them.

**Returns**

- `dict`: The tax rules at the start.

## slabs

```python
slabs(rows: list) -> tuple[tuple[float, float], ...]
```

[[upper, rate], ..., [None, rate]] -> ((upper, rate), ..., (inf, rate)).

**Arguments**

- `rows` (`list`): Database rows.

**Returns**

- `tuple[tuple[float, float], ...]`: The values, in a fixed order: ``tuple[float, float]``.

## pct

```python
pct(rate: float) -> str
```

0.125 -> '12.5%', 0.2 -> '20%'.

**Arguments**

- `rate` (`float`): Rate (as a fraction unless noted).

**Returns**

- `str`: The text.

## stale_note

```python
stale_note(today: date, rules: Optional[dict]=None) -> Optional[str]
```

A sentence to add to tax replies once the figures are due for review, else None.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).
- `rules` (`Optional[dict]`): Rules to apply. Optional.

**Returns**

- `Optional[str]`: A sentence to add to tax replies once the figures are due for review, else
  None.

## status

```python
status(today: date, rules: Optional[dict]=None) -> dict
```

Say for which year the rules are and whether they should be reviewed.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).
- `rules` (`Optional[dict]`): Rules to apply. Optional.

**Returns**

- `dict`: A dictionary with ``financial_year``, ``as_of``, ``review_by``, ``days_to_review``,
  ``stale`` and ``source``.

## dated_reply

```python
dated_reply(method)
```

Decorator for a manager method whose answer rests on the figures in this file (tax slabs, rates, limits, dates).

Once ``meta.review_by`` has passed, the reply gets ``stale_note`` appended so nobody files a return on last year's
numbers without being told. Follow-up questions (confidence 0.5 or below) are left alone, and the decorator can never
break the reply it wraps: any error inside it is logged and the original reply is returned.

**Arguments**

- `method`: The name of the method.

**Returns**

- What came out of it.

## _plain

```python
_plain(v: Any) -> Any
```

Turn dates into text, so that rules can be compared.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- `Any`: The simple value.

## diff_from_defaults

```python
diff_from_defaults(rules: dict) -> list[str]
```

Dotted paths whose value differs from the built-in DEFAULTS (what an edit of the YAML actually changed).

**Arguments**

- `rules` (`dict`): Rules to apply.

**Returns**

- `list[str]`: Dotted paths whose value differs from the built-in DEFAULTS (what an edit of the
  YAML actually changed).

## main

```python
main(argv: Optional[list]=None) -> int
```

python -m modules.pluto.rules [check|show|diff] [--file PATH]

**Arguments**

- `argv` (`Optional[list]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
