# modules/tethys/office_skills.py

[Source](../../../../modules/tethys/office_skills.py) · [Index](../../README.md)

Change formulas in a copy of a Calc workbook from chat, and undo it.

The work runs in modules/tethys/office/calc_job.py, in a Python that has LibreOffice's UNO bindings.

## _python

```python
_python() -> str
```

Returns a Python that can import uno: a set one, this one, or the one shipped with LibreOffice.

## run_in_office

```python
run_in_office(script: str, *args: str) -> dict
```

Run one of the files in ``modules/tethys/office`` with a Python that can control LibreOffice.

**Arguments**

- `script` (`str`): The file's name.
- `*args` (`str`): Its arguments.

**Returns**

- `dict`: What it printed.

**Raises**

- `ValueError`: With its reason, when it refused or didn't finish.

## _job

```python
_job(*args: str) -> dict
```

Runs the workbook job and returns its receipt, or raises ValueError with its reason.

## _edits

```python
_edits(text: str) -> dict
```

Splits "C1 to =A1/B1 and C2 to =A2/B2" into {cell: formula}.

## calc_edit

```python
calc_edit(te: Any, text: str, m: dict) -> Any
```

Change formulas in a copy of a workbook. Asks first; the original stays as it is.

Say, for example: "in C:/lab/pv.ods sheet Data set C1 to =A1/B1".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file, ``s`` the sheet, ``e`` the changes.

**Returns**

- `Any`: A question, or what was made.

## office_check

```python
office_check(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Reopen the latest changed workbook and count its sheets and formula errors. Changes nothing.

Say, for example: "check the last workbook change".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What was found.

## calc_undo

```python
calc_undo(te: Any, text: str, m: dict) -> Any
```

Remove the latest changed copy and its summary, unless you edited them.

Say, for example: "undo the last workbook change".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``r``, the receipt that was asked about.

**Returns**

- `Any`: A question, or what was removed.
