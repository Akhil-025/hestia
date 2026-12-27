# core/web_export.py

[Source](../../../core/web_export.py) · [Index](../README.md)

core/web_export.py - per-module data export for the web UI.

``GET /api/export/<module>/<dataset>?format=csv|json`` downloads one table of
one module. The catalog below says which datasets exist; each getter is
read-only and returns a list of flat dicts.

CSV safety: a cell that starts with ``=``, ``+``, ``-``, ``@``, tab or CR is
treated by Excel/Sheets as a formula, and some of these values come from the
outside world (a receipt merchant name, an email-derived reminder). Such text
cells are prefixed with an apostrophe. Real numbers are left alone.

## _facts

```python
_facts(ui) -> list[dict]
```

Read every fact, page by page.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: Every fact.

## _flatten_goal

```python
_flatten_goal(name: str, g: Any) -> dict
```

Write a goal as one row of a table.

**Arguments**

- `name` (`str`): Name to use.
- `g` (`Any`): The goal.

**Returns**

- `dict`: A goal as one row of a table.

## _habit_rows

```python
_habit_rows(ui) -> list[dict]
```

Write each habit as one row of a table.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: Each habit as one row of a table.

## _habit_completions

```python
_habit_completions(ui) -> list[dict]
```

Write each day on which a habit was done as one row.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: Each day on which a habit was done as one row.

## _iris_files

```python
_iris_files(ui) -> list[dict]
```

List the photos without their vectors.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: The photos without their vectors.

## _apollo

```python
_apollo(getter: str) -> Callable[[Any], list[dict]]
```

Make a reader for one kind of health record.

**Arguments**

- `getter` (`str`): The name of the method that reads the data.

**Returns**

- `Callable[[Any], list[dict]]`: A reader for one kind of health record.

## available

```python
available(ui) -> list[dict]
```

The catalog restricted to modules this install actually has.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: The catalog restricted to modules this install actually has.

## get_rows

```python
get_rows(ui, module: str, dataset: str) -> Optional[list[dict]]
```

Rows for one dataset, or None if the module/dataset is unknown or off.

**Arguments**

- `ui`: The web app, which knows all modules.
- `module` (`str`): The module to work with.
- `dataset` (`str`): Which data are wanted, such as ``habits``.

**Returns**

- `Optional[list[dict]]`: Rows for one dataset, or None if the module/dataset is unknown or off.

## _cell

```python
_cell(value: Any) -> Any
```

Write a value for a CSV file; text that a spreadsheet would run as a formula is made
harmless.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Any`: A value for a CSV file.

## to_csv

```python
to_csv(rows: list[dict]) -> str
```

UTF-8 CSV with a BOM (so Excel reads accents) and a stable column order.

**Arguments**

- `rows` (`list[dict]`): Database rows.

**Returns**

- `str`: The CSV text.

## to_json

```python
to_json(module: str, dataset: str, rows: list[dict]) -> str
```

Write it as JSON.

**Arguments**

- `module` (`str`): The module to work with.
- `dataset` (`str`): Which data are wanted, such as ``habits``.
- `rows` (`list[dict]`): Database rows.

**Returns**

- `str`: The JSON text.
