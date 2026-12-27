# modules/apollo/routine.py

[Source](../../../../modules/apollo/routine.py) · [Index](../../README.md)

Two health features built on what you already log:

* **Baselines.** What is normal *for you*: the median of the last four weeks
  for sleep, water, steps and weight, with a typical range (median ± 1.5 ×
  the median absolute deviation). The latest value is flagged when it falls
  outside your range, which says more than a population average would.
* **Regimen.** Things you mean to do on a schedule (stretches, physio
  exercises, a supplement your doctor suggested): add one with its schedule,
  say when you've done it, and see how consistently you keep to it.
  Reminders for it are set by Chronos, which owns reminders; Apollo only
  keeps the list and the log. Apollo never suggests what to take or how
  much.

## _day

```python
_day(ts: Any) -> Optional[date]
```

The local date of a logged row's timestamp.

**Arguments**

- `ts` (`Any`): Timestamp text or date.

**Returns**

- `Optional[date]`: The date, or None.

## daily_series

```python
daily_series(db: Any, days: int=28) -> dict[str, list[tuple[date, float]]]
```

Per-day values of each metric over the last *days* days, oldest first.

**Arguments**

- `db` (`Any`): ApolloDB.
- `days` (`int`): How far back. Defaults to ``28``.

**Returns**

- `dict[str, list[tuple[date, float]]]`: Metric to ``(day, value)``.

## baseline

```python
baseline(values: list[float]) -> Optional[dict[str, float]]
```

Median and typical range of a series.

**Arguments**

- `values` (`list[float]`): Values (at least 7).

**Returns**

- `Optional[dict[str, float]]`: ``median``, ``low``, ``high``, or None with fewer than 7 values.

## baselines_report

```python
baselines_report(db: Any, days: int=28) -> tuple[str, dict]
```

Your normal range for each metric, and whether the latest value is outside it.

**Arguments**

- `db` (`Any`): ApolloDB.
- `days` (`int`): Window. Defaults to ``28``.

**Returns**

- `tuple[str, dict]`: Text and data (metric to baseline plus ``latest`` and ``unusual``).

## _per_week

```python
_per_week(schedule: str) -> int
```

How many times a week a schedule means.

**Arguments**

- `schedule` (`str`): "daily", "every morning", "twice a day", "3 times a week", "weekdays", "mon wed fri".

**Returns**

- `int`: Times per week.

## Regimen

```python
class Regimen
```

Your regimen and its log, in Apollo's database.

### Regimen.__init__

```python
__init__(db: Any) -> None
```

Create the tables in Apollo's database.

**Arguments**

- `db` (`Any`): ApolloDB (``_conn`` and ``_lock``).

### Regimen.add

```python
add(name: str, schedule: str='daily') -> dict
```

Add (or update) an item.

**Arguments**

- `name` (`str`): What it is ("knee stretches").
- `schedule` (`str`): How often, in words. Defaults to ``'daily'``.

**Returns**

- `dict`: The item.

### Regimen.items

```python
items() -> list[dict]
```

The medicines and habits that are planned.

**Returns**

- `list[dict]`: The medicines and habits that are planned.

### Regimen.match

```python
match(words: str) -> Optional[dict]
```

The item a phrase refers to.

**Arguments**

- `words` (`str`): What you said ("did my stretches").

**Returns**

- `Optional[dict]`: The item, or None.

### Regimen.log

```python
log(name_key: str, when: Optional[datetime]=None) -> None
```

Record that you did it.

**Arguments**

- `name_key` (`str`): The item's key.
- `when` (`Optional[datetime]`): The time; now when left out.

### Regimen.adherence

```python
adherence(today: date, days: int=14) -> list[dict]
```

How well each item has been kept over the last *days* days.

**Arguments**

- `today` (`date`): The day that counts as today.
- `days` (`int`): Window. Defaults to ``14``.

**Returns**

- `list[dict]`: ``name``, ``done``, ``expected`` and ``rate`` (0 to 1) per item.
