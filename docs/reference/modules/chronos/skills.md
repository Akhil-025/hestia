# modules/chronos/skills.py

[Source](../../../../modules/chronos/skills.py) · [Index](../../README.md)

Chronos's deeper abilities: planning a whole week of tasks into your free time, and showing where your time went.

The planner places every task in pieces of at most 90 minutes. It starts from a good guess (tightest deadline first,
demanding work in the morning) and then improves it by moving pieces about, thousands of times, against one score that
counts late work, unplaced work, split work, tiring days and hours that don't suit the task.

## Job

```python
class Job
```

One thing to fit into the week.

### Job.deep

```python
deep() -> bool
```

Whether it needs a fresh head.

**Returns**

- `bool`: True for writing, studying and design.

## parse_jobs

```python
parse_jobs(text: str, now: datetime) -> list[Job]
```

Read "report 6 hours by Friday, gym 3 times 1 hour, call mom 20 min".

**Arguments**

- `text` (`str`): The list.
- `now` (`datetime`): Now, for the deadlines.

**Returns**

- `list[Job]`: The tasks.

## pieces

```python
pieces(jobs: list[Job], longest: int=90) -> list[tuple[int, int]]
```

Cut the tasks into blocks.

**Arguments**

- `jobs` (`list[Job]`): The tasks.
- `longest` (`int`): Longest block in minutes. Defaults to ``90``.

**Returns**

- `list[tuple[int, int]]`: Task number and minutes.

## solve

```python
solve(jobs: list[Job], slots: list[tuple[datetime, datetime]], rounds: int=6000, seed: int=1, day_limit: int=360) -> tuple[list[tuple[datetime, datetime, int]], list[int]]
```

Place the tasks in the free time.

**Arguments**

- `jobs` (`list[Job]`): The tasks.
- `slots` (`list[tuple[datetime, datetime]]`): Free time.
- `rounds` (`int`): Improvement steps. Defaults to ``6000``.
- `seed` (`int`): Random seed, so the same question gives the same plan. Defaults to ``1``.
- `day_limit` (`int`): Minutes of planned work a day beyond which a day counts as tiring. Defaults to ``360``.

**Returns**

- `tuple[list[tuple[datetime, datetime, int]], list[int]]`: Blocks with their task, and the minutes left over for each task.

## _hm

```python
_hm(minutes: float) -> str
```

Minutes in words.

**Arguments**

- `minutes` (`float`): How many minutes.

**Returns**

- `str`: Such as "2 h 30 min".

## plan_week

```python
plan_week(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Fit a list of tasks into your free time. Only shows the plan; "block" saves it.

Say, for example: "plan my week: thesis 6 hours by Friday, gym 3 times 1 hour, call the bank 20
minutes".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``jobs`` and ``span``.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## time_audit

```python
time_audit(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Where your recorded time went: time blocks, focus sessions and calendar events.

Say, for example: "where did my time go last week".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``when`` and ``unit``.

**Returns**

- `tuple[str, dict]`: Minutes by activity, and planned against kept.

## _dt

```python
_dt(row: Any, key: str) -> datetime
```

A time from a block.

**Arguments**

- `row` (`Any`): The block.
- `key` (`str`): ``start`` or ``end``.

**Returns**

- `datetime`: The time.
