# modules/hephaestus/maker_skills.py

[Source](../../../../modules/hephaestus/maker_skills.py) · [Index](../../README.md)

Two jobs for the workshop. Small tools of your own: a list of checks first, your OK, then the simplest program that passes them all,
tried out in the sandbox. And figures: what moved in a table since last week, and which explanations hold up against the data.

## _program

```python
_program(code: str, checks: list[dict]) -> str
```

The program that tries a tool with every check.

**Arguments**

- `code` (`str`): The tool, with a function ``run(text)``.
- `checks` (`list[dict]`): ``input`` of each.

**Returns**

- `str`: Python that prints one JSON line with what came out of each.

## passes

```python
passes(check: dict, out: str, err: str) -> bool
```

Whether a check is met.

**Arguments**

- `check` (`dict`): ``kind`` (``contains``, ``equals``, ``number`` or ``message``) and ``expect``.
- `out` (`str`): What the tool gave.
- `err` (`str`): Its error, if it broke.

**Returns**

- `bool`: True if so.

## problem_in

```python
problem_in(code: str) -> str
```

What speaks against running a piece of code.

**Arguments**

- `code` (`str`): The program.

**Returns**

- `str`: A sentence, or "".

## tried

```python
tried(code: str, checks: list[dict], weak: bool=False) -> list[dict]
```

Run a tool with every check, away from your files.

**Arguments**

- `code` (`str`): The tool.
- `checks` (`list[dict]`): The checks.
- `weak` (`bool`): Whether it may run where it can't be shut in properly. Defaults to ``False``.

**Returns**

- `list[dict]`: ``ok``, ``out`` and ``err`` for each check.

**Raises**

- `ValueError`: When this computer can't shut a program in.

## _weak

```python
_weak(he: Any) -> bool
```

Whether the config allows programs that can only be put in a folder.

**Arguments**

- `he` (`Any`): Hephaestus.

**Returns**

- `bool`: ``sandbox.allow_weak``.

## _mark

```python
_mark(checks: list[dict]) -> str
```

A seal on the checks, so that nobody can soften them later.

**Arguments**

- `checks` (`list[dict]`): The checks.

**Returns**

- `str`: Their fingerprint.

## tool_plan

```python
tool_plan(he: Any, text: str, m: dict) -> tuple[str, dict]
```

The checks that would prove a small tool works, for you to approve before anything is built.

Say, for example: "build a tested tool that works out km per litre from distance and fuel".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, what it should do.

**Returns**

- `tuple[str, dict]`: Questions if something important is open, and the checks.

## tool_build

```python
tool_build(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Build a planned tool, run every check, repair what fails and run all of them again; the checks stay as you approved them.

Say, for example: "build the tool mileage".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, the tool.

**Returns**

- `tuple[str, dict]`: How the checks went, and the file.

**Raises**

- `ValueError`: When it isn't planned, or its checks were changed.

## tool_use

```python
tool_use(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Use one of your own tools, also from the phone, or list them.

Say, for example: "use the tool mileage: 300 km and 20 litres".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``q``, what it gets.

**Returns**

- `tuple[str, dict]`: The tool's answer.

**Raises**

- `ValueError`: When there is no such tool, or it broke.

## table

```python
table(path: Path) -> Any
```

A table with its dates found.

**Arguments**

- `path` (`Path`): A .csv, .tsv or .xlsx file.

**Returns**

- `Any`: A pandas DataFrame with a column ``_day``; the count of rows without a date is in ``attrs["undated"]``.

**Raises**

- `ValueError`: When no column holds dates.

## quality

```python
quality(d: Any, value: str) -> dict
```

What is wrong with the rows before anything is concluded.

**Arguments**

- `d` (`Any`): From ``table``.
- `value` (`str`): The column of figures.

**Returns**

- `dict`: ``undated``, ``empty``, ``doubles``, ``odd`` (values far outside the rest) and ``gaps`` (days without a row though most have one).

## _shown

```python
_shown(x: float) -> str
```

A figure in few digits.

**Arguments**

- `x` (`float`): The figure.

**Returns**

- `str`: With thousands separated.

## what_moved

```python
what_moved(he: Any, text: str, m: dict) -> tuple[str, dict]
```

The change that matters most in the latest full week, every explanation the data can test, and which of them hold.

Say, for example: "what moved in sales.csv".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): ``f`` and ``c``, a column.

**Returns**

- `tuple[str, dict]`: The quality of the data, the change, the explanations and a chart.

**Raises**

- `ValueError`: With fewer than three full weeks, or without a column of figures.

## _turn

```python
_turn(v: list[float]) -> int
```

Where a course breaks into two levels best.

**Arguments**

- `v` (`list[float]`): The weeks, oldest first.

**Returns**

- `int`: The place of the first week on the new level.

## _chart

```python
_chart(w: Any, col: str, end: Any, turn: int, name: str) -> Path
```

The weeks as a line, with the turning point marked.

**Arguments**

- `w` (`Any`): Sums by week, oldest first.
- `col` (`str`): What it shows.
- `end` (`Any`): The last day.
- `turn` (`int`): The place of the turning point.
- `name` (`str`): For the file.

**Returns**

- `Path`: The picture.
