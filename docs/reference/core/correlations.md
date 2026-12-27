# core/correlations.py

[Source](../../../core/correlations.py) · [Index](../README.md)

Small, dependency-free statistics shared by Apollo (health-only insights) and
the Oracle (insights that combine several modules' data): habit rate by mood,
weekly spending spikes, and the local-date helper they rely on.

## parse_ts

```python
parse_ts(ts: Any) -> Optional[datetime]
```

Parse a stored timestamp (SQLite ``YYYY-MM-DD HH:MM:SS`` = UTC).

**Arguments**

- `ts` (`Any`): The time.

**Returns**

- `Optional[datetime]`: The parsed ts.

## local_date

```python
local_date(ts: Any, tz: tzinfo) -> Optional[date]
```

The calendar date of *ts* as seen in *tz*.

**Arguments**

- `ts` (`Any`): The time.
- `tz` (`tzinfo`): The time zone.

**Returns**

- `Optional[date]`: The calendar date of *ts* as seen in *tz*.

## habit_rate_by_mood

```python
habit_rate_by_mood(habit_days: set[date], since: Optional[date], mood_by_day: dict[date, float], today: date, high: float=0.5, low: float=-0.5) -> dict[str, Any]
```

How often a habit was kept on high-mood vs low-mood days.

Only days on/after *since* (when completion dates started being
recorded) count; earlier days are unknown, not "missed".

**Arguments**

- `habit_days` (`set[date]`): The days on which the habit was kept.
- `since` (`Optional[date]`): Only days on/after *since* (when completion dates started being recorded)
  count; earlier days are unknown, not "missed".
- `mood_by_day` (`dict[date, float]`): Your mood on each day.
- `today` (`date`): Today's date (injectable for tests).
- `high` (`float`): From which value a day counts as good. Defaults to ``0.5``.
- `low` (`float`): Up to which value a day counts as bad. Defaults to ``-0.5``.

**Returns**

- `dict[str, Any]`: A dictionary with ``n_high``, ``kept_high``, ``n_low``, ``kept_low``,
  ``rate_high`` and ``rate_low``.

## weekly_spend_spike

```python
weekly_spend_spike(expenses: list[dict], today: date, tz: tzinfo, ratio_threshold: float=1.5, min_baseline_weeks: int=3) -> Optional[dict[str, Any]]
```

Last 7 days of spend vs the average of the 4 weeks before.

Returns None when there isn't enough history to call anything a spike.
A weak signal by design: spending rises for many ordinary reasons.

**Arguments**

- `expenses` (`list[dict]`): The expenses.
- `today` (`date`): Today's date (injectable for tests).
- `tz` (`tzinfo`): Time zone to use.
- `ratio_threshold` (`float`): How many times the usual week counts as a jump. Defaults to
  ``1.5``.
- `min_baseline_weeks` (`int`): Minimum baseline weeks. Defaults to ``3``.

**Returns**

- `Optional[dict[str, Any]]`: A dictionary with ``recent``, ``baseline``, ``ratio`` and
  ``spike``. None if ``len(baseline_weeks) < min_baseline_weeks`` or ``baseline <= 0``.
