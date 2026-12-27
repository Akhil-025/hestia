# modules/artemis/skills.py

[Source](../../../../modules/artemis/skills.py) · [Index](../../README.md)

Artemis's deeper planning: a project with steps that depend on each other (critical path, and thousands of simulated
runs for honest dates), and a reading of each habit's own pattern.

## parse_steps

```python
parse_steps(text: str) -> list[dict]
```

Read "design 5 days; CAD 3-6 days after design; print 2 days after CAD".

**Arguments**

- `text` (`str`): The steps, separated by semicolons, commas or lines.

**Returns**

- `list[dict]`: ``name``, ``low``, ``likely``, ``high`` (working days) and ``after`` (names).

**Raises**

- `ValueError`: If a step has no duration or depends on something unknown.

## order

```python
order(rows: list[dict]) -> list[dict]
```

Put steps after the ones they need.

**Arguments**

- `rows` (`list[dict]`): The steps.

**Returns**

- `list[dict]`: In a workable order.

**Raises**

- `ValueError`: If steps wait for each other in a circle.

## critical

```python
critical(rows: list[dict], length: dict[str, float]) -> tuple[float, dict[str, float], dict[str, float]]
```

Earliest start and spare time of each step.

**Arguments**

- `rows` (`list[dict]`): Steps in order.
- `length` (`dict[str, float]`): How long each takes.

**Returns**

- `tuple[float, dict[str, float], dict[str, float]]`: Total length, starts and spare days (0 is critical).

## workday

```python
workday(first: date, n: float) -> date
```

The date on which the n-th working day ends.

**Arguments**

- `first` (`date`): The first possible day.
- `n` (`float`): Working days of effort.

**Returns**

- `date`: Monday to Friday count.

## project_plan

```python
project_plan(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

A schedule with the critical path and realistic finish dates.

Say, for example: "plan project gearbox by 5 February: design 5 days; CAD 3 to 6 days after
design; print 2 days after CAD".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``steps``, and optionally ``name`` and ``due``.

**Returns**

- `tuple[str, dict]`: A schedule with the critical path and realistic finish dates.

## habit_forecast

```python
habit_forecast(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

How each habit really goes: strong and weak weekdays, whether it is growing, and next week's odds.

Say, for example: "which habits will I miss".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``h`` names one habit.

**Returns**

- `tuple[str, dict]`: The reading, weakest habit first.
