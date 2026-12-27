# modules/apollo/schedule.py

[Source](../../../../modules/apollo/schedule.py) · [Index](../../README.md)

Pure timing logic for Apollo's proactive features.
Nothing here reads the clock or the database: callers pass ``now`` and the
persisted state in, and get a decision (and the new state) back.

## parse_hhmm

```python
parse_hhmm(text: Any, default_min: int) -> int
```

'07:30' -> 450. Falls back to *default_min* on anything malformed.

**Arguments**

- `text` (`Any`): The text to work on.
- `default_min` (`int`): Falls back to *default_min* on anything malformed.

**Returns**

- `int`: The parsed hhmm.

## expected_fraction

```python
expected_fraction(now_min: int, wake_min: int, sleep_min: int) -> float
```

Fraction of the daily target expected by *now_min* (linear over the
waking window; 0 before waking, 1 after bedtime).

**Arguments**

- `now_min` (`int`): The present minute of the day.
- `wake_min` (`int`): The minute of the day at which you get up.
- `sleep_min` (`int`): The minute of the day at which you go to bed.

**Returns**

- `float`: Fraction of the daily target expected by *now_min* (linear over the waking window; 0
  before waking, 1 after bedtime).

## hydration_status

```python
hydration_status(total_ml: float, goal_ml: float, now_min: int, wake_min: int, sleep_min: int) -> dict[str, Any]
```

Actual intake vs the pace needed to reach *goal_ml* by bedtime.

**Arguments**

- `total_ml` (`float`): How much you drank, in millilitres.
- `goal_ml` (`float`): How much you want to drink in a day, in millilitres.
- `now_min` (`int`): The present minute of the day.
- `wake_min` (`int`): The minute of the day at which you get up.
- `sleep_min` (`int`): The minute of the day at which you go to bed.

**Returns**

- `dict[str, Any]`: A dictionary with ``total_ml``, ``goal_ml``, ``expected_ml``, ``behind_ml``,
  ``ahead_ml``, ``fraction_of_day`` and ``phase``.

## nudge_decision

```python
nudge_decision(status: dict[str, Any], state: dict[str, Any], now: datetime, *, threshold_ml: float=400.0, cooldown_min: int=90, daily_cap: int=4) -> tuple[bool, str, dict[str, Any]]
```

Should we nudge now? Returns (send, reason, new_state).

Only nudges when the user is *behind* pace by at least ``threshold_ml``,
inside waking hours (quiet hours never nudge), no more than ``daily_cap``
per day, and not within ``cooldown_min`` of the previous nudge.

**Arguments**

- `status` (`dict[str, Any]`): How much you drank and should have.
- `state` (`dict[str, Any]`): Current state.
- `now` (`datetime`): Current time (injectable for tests).
- `threshold_ml` (`float`): How far behind you must be, in millilitres. Defaults to ``400.0``.
- `cooldown_min` (`int`): How many minutes to wait between two reminders. Defaults to ``90``.
- `daily_cap` (`int`): How many reminders a day are allowed. Defaults to ``4``.

**Returns**

- `tuple[bool, str, dict[str, Any]]`: The values, in a fixed order: ``bool``, ``str``,
  ``dict[str, Any]``.

## iso_week_key

```python
iso_week_key(d: date) -> str
```

Name a day's week, such as ``2026-W05``.

**Arguments**

- `d` (`date`): The day.

**Returns**

- `str`: A day's week.

## weekly_due

```python
weekly_due(now: datetime, last_key: Optional[str], weekday: int=6, hour: int=18) -> bool
```

True once per ISO week, on/after *weekday* at/after *hour*.

Using "on or after" (not "on") means a machine that was off on Sunday
still sends the summary when it comes back, rather than skipping a week.

**Arguments**

- `now` (`datetime`): Current time (injectable for tests).
- `last_key` (`Optional[str]`): The week in which it was last done.
- `weekday` (`int`): The day of the week; Monday is 0. Defaults to ``6``.
- `hour` (`int`): The hour, from 0 to 23. Defaults to ``18``.

**Returns**

- `bool`: True for yes, False for no.

## every_n_days_due

```python
every_n_days_due(today: date, last_iso: Optional[str], n: int) -> bool
```

Cadence check for reminders. ``n <= 0`` means off.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).
- `last_iso` (`Optional[str]`): The day it was last done.
- `n` (`int`): After how many days it is due.

**Returns**

- `bool`: True for yes, False for no.
