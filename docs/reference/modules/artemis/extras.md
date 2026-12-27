# modules/artemis/extras.py

[Source](../../../../modules/artemis/extras.py) · [Index](../../README.md)

artemis/extras.py

Pure logic for the Artemis features that sit beside habits and goals:

- focus sessions / Pomodoro
- badges
- typical completion time for smart nudges

Everything works on the tracker's plain-dict state, so it is testable without
a file, a clock or an LLM; ArtemisTracker adds the lock and persistence.

## _iso

```python
_iso(dt: datetime) -> str
```

Write a time as text.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: A time as text.

## _parse

```python
_parse(value: str) -> Optional[datetime]
```

Read a time that was saved as text.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `Optional[datetime]`: The parsed value.

## focus_start

```python
focus_start(focus: dict, now: datetime, minutes: int, task: str='') -> dict
```

Start a session in *focus* (mutated). Returns the active session.

**Arguments**

- `focus` (`dict`): The focus session.
- `now` (`datetime`): Current time (injectable for tests).
- `minutes` (`int`): Duration in minutes.
- `task` (`str`): What you want to work on. Defaults to ``''``.

**Returns**

- `dict`: A dictionary with ``start``, ``planned`` and ``task``.

## focus_finish

```python
focus_finish(focus: dict, now: datetime) -> Optional[dict]
```

Close the active session and log it. Minutes are what actually elapsed, capped at the
planned length (walking away does not earn extra minutes). None when nothing was running.

**Arguments**

- `focus` (`dict`): The focus session.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[dict]`: A dictionary with ``start``, ``minutes``, ``planned``, ``task`` and
  ``completed``. None if ``not active``.

## focus_remaining

```python
focus_remaining(active: dict, now: datetime) -> Optional[float]
```

Minutes left in *active* (negative once over); None if its start can't be read.

**Arguments**

- `active` (`dict`): The focus session that is running.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[float]`: Minutes left in *active* (negative once over); None if its start can't be
  read.

## focus_stats

```python
focus_stats(focus: dict, now: datetime, days: int=7) -> dict[str, Any]
```

Minutes and sessions over the last *days* calendar days (today included), plus all-time.

**Arguments**

- `focus` (`dict`): The focus session.
- `now` (`datetime`): Current time (injectable for tests).
- `days` (`int`): How many days to look at. Defaults to ``7``.

**Returns**

- `dict[str, Any]`: A dictionary with ``days``, ``minutes``, ``sessions``, ``completed``,
  ``total_minutes``, ``total_sessions`` and ``tasks``.

## evaluate_badges

```python
evaluate_badges(habits: dict, goals: dict, focus: dict) -> set[str]
```

Badge ids currently earned. *habits*/*goals* are Habit/Goal objects keyed by name.

**Arguments**

- `habits` (`dict`): *habits*/*goals* are Habit/Goal objects keyed by name.
- `goals` (`dict`): *habits*/*goals* are Habit/Goal objects keyed by name.
- `focus` (`dict`): The focus session.

**Returns**

- `set[str]`: Badge ids currently earned.

## typical_minute

```python
typical_minute(times: list[int]) -> Optional[int]
```

Median minute-of-day a habit is usually logged, or None with too few samples.

**Arguments**

- `times` (`list[int]`): The minutes of the day.

**Returns**

- `Optional[int]`: Median minute-of-day a habit is usually logged, or None with too few samples.

## fmt_minute

```python
fmt_minute(minute: int) -> str
```

Write a minute of the day as a time.

**Arguments**

- `minute` (`int`): The minute of the day.

**Returns**

- `str`: The formatted minute.
