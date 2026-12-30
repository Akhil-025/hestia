# modules/tethys/office/pv_book.py

[Source](../../../../../modules/tethys/office/pv_book.py) · [Index](../../../README.md)

Build a Calc workbook with live formulas and a native chart, reopen it and compare every result with the numbers it was given.

Runs in a Python that has LibreOffice's UNO bindings; on Windows that is LibreOffice's own python.exe. Needs only the standard library.
The order comes as a JSON file, so nothing in it is ever part of a command.

## _letter

```python
_letter(n: int) -> str
```

A column's letters.

**Arguments**

- `n` (`int`): The column, counted from 0.

**Returns**

- `str`: Such as ``AB``.

## _fill

```python
_fill(sheet, top: int, rows: list) -> None
```

Write a block of text and numbers at once. Text stays text, also when it looks like a formula.

**Arguments**

- `sheet` (`Any`): The sheet.
- `top` (`int`): The first row, counted from 0.
- `rows` (`list`): Equally long rows.

## _head

```python
_head(sheet, columns: int, row: int=0) -> None
```

Make a row look like a header.

**Arguments**

- `sheet` (`Any`): The sheet.
- `columns` (`int`): How many cells.
- `row` (`int`): Which row, counted from 0. Defaults to ``0``.

## fill

```python
fill(doc, order: dict) -> None
```

Write the sheets, the formulas and the chart.

**Arguments**

- `doc` (`Any`): A new workbook.
- `order` (`dict`): ``records``, ``setups``, ``tilts``, ``groups`` and ``provenance``.

## compare

```python
compare(doc, order: dict) -> dict
```

Recalculate a reopened workbook and hold its results against the expected ones.

**Arguments**

- `doc` (`Any`): The workbook.
- `order` (`dict`): As for ``fill``, with ``mean``, ``sd`` and ``n`` in each group.

**Returns**

- `dict`: ``cells`` compared, the largest relative ``difference`` and the number of ``formulas``.

**Raises**

- `JobError`: When something differs, is missing or shows an error.

## build

```python
build(order: dict, target: Path) -> dict
```

Make the workbook, open it again and check it.

**Arguments**

- `order` (`dict`): What goes in.
- `target` (`Path`): Where to save it; must not exist.

**Returns**

- `dict`: What was compared.

**Raises**

- `JobError`: When the target exists or a check fails.
