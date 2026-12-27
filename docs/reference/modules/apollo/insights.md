# modules/apollo/insights.py

[Source](../../../../modules/apollo/insights.py) · [Index](../../README.md)

Pure, dependency-free helpers for Apollo's analytics. Nothing in here touches the database, the
clock (every "today" is passed in), the network or an LLM, so every
function is independently testable and deterministic.

Design rules that apply to everything below
-------------------------------------------
- Reflect the user's own logged data back to them; never diagnose.
- Refuse to report a pattern when the sample is thin. Every comparison
  reports its sample sizes.
- Timestamps in the databases are UTC (SQLite CURRENT_TIMESTAMP). Day
  bucketing into the user's calendar days happens here, via ``local_date``.

## resolve_tz

```python
resolve_tz(name: Optional[str]) -> tzinfo
```

Return a tzinfo for *name*, falling back to UTC on anything unusable.

**Arguments**

- `name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``.

**Returns**

- `tzinfo`: A tzinfo for *name*, falling back to UTC on anything unusable.

## week_start

```python
week_start(d: date) -> date
```

Monday of the ISO week containing *d*.

**Arguments**

- `d` (`date`): The day.

**Returns**

- `date`: Monday of the ISO week containing *d*.

## clamp

```python
clamp(value: float, lo: float, hi: float) -> float
```

Keep a number within limits.

**Arguments**

- `value` (`float`): The value to work on.
- `lo` (`float`): The least allowed value.
- `hi` (`float`): The greatest allowed value.

**Returns**

- `float`: The number.

## mean

```python
mean(values: Iterable[float]) -> Optional[float]
```

The average, or None without any values.

**Arguments**

- `values` (`Iterable[float]`): The values.

**Returns**

- `Optional[float]`: The average, or None without any values.

## _t

```python
_t(n: int) -> str
```

Build the search pattern for a time of day with its own group names.

**Arguments**

- `n` (`int`): How many digits count.

**Returns**

- `str`: The search pattern for a time of day with its own group names.

## _to_minutes

```python
_to_minutes(h: str, m: Optional[str], ap: Optional[str]) -> Optional[int]
```

One clock time -> minutes after midnight, or None if ambiguous/invalid.

A time is only accepted when it is self-sufficient: it has am/pm, or it
has a ``:mm`` part (24-hour form). A bare "6" is ambiguous, so we don't
guess.

**Arguments**

- `h` (`str`): The hour.
- `m` (`Optional[str]`): The minute.
- `ap` (`Optional[str]`): The word ``am`` or ``pm``, if there was one.

**Returns**

- `Optional[int]`: One clock time -> minutes after midnight, or None if ambiguous/invalid.

## min_to_hhmm

```python
min_to_hhmm(minutes: int) -> str
```

Write minutes after midnight as a time of day.

**Arguments**

- `minutes` (`int`): Duration in minutes.

**Returns**

- `str`: The finished text.

## hhmm_to_min

```python
hhmm_to_min(text: Any) -> Optional[int]
```

'23:30' -> 1410. Also accepts anything ``parse_time_of_day`` accepts.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[int]`: The number. None if ``text is None``.

## parse_time_of_day

```python
parse_time_of_day(text: Any) -> Optional[str]
```

Parse a single time such as '11pm', '6:30 am' or '23:15' -> 'HH:MM'.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[str]`: The parsed time of day.

## parse_sleep_window

```python
parse_sleep_window(text: Any) -> Optional[tuple[str, str]]
```

Find a 'bed to wake' pair in free text, e.g. '11pm to 6:30am'.

Returns ('23:00', '06:30') or None. Ambiguous phrasing such as
'slept 7 to 8 hours' is deliberately not treated as a window.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[tuple[str, str]]`: The parsed sleep window.

## window_hours

```python
window_hours(bed: str, wake: str) -> Optional[float]
```

Hours between bed and wake, wrapping past midnight.

**Arguments**

- `bed` (`str`): When you went to bed, as ``HH:MM``.
- `wake` (`str`): When you got up, as ``HH:MM``.

**Returns**

- `Optional[float]`: Hours between bed and wake, wrapping past midnight. None if ``b is None or
  w is None``.

## circular_std_minutes

```python
circular_std_minutes(times_min: list[int]) -> Optional[float]
```

Spread of clock times in minutes, correct across midnight.

23:30 and 00:30 are an hour apart, not 23 hours. Uses the circular
standard deviation of the times mapped onto a 24-hour circle.

**Arguments**

- `times_min` (`list[int]`): The minutes of the day.

**Returns**

- `Optional[float]`: Spread of clock times in minutes, correct across midnight. None if
  ``len(times_min) < 2``.

## duration_score

```python
duration_score(hours: float) -> float
```

Rate the length of a night: 7 to 9 hours are full marks.

**Arguments**

- `hours` (`float`): Duration in hours.

**Returns**

- `float`: The rating.

## consistency_score

```python
consistency_score(bed_times: list[str], wake_times: list[str], min_nights: int=3) -> Optional[float]
```

0-100 from the spread of bed and wake times (100 = within ~15 min).

**Arguments**

- `bed_times` (`list[str]`): When you went to bed on each day.
- `wake_times` (`list[str]`): When you got up on each day.
- `min_nights` (`int`): Minimum nights. Defaults to ``3``.

**Returns**

- `Optional[float]`: The number. None if ``not spreads``.

## rating_score

```python
rating_score(rating: Any=None, quality: Any=None) -> Optional[float]
```

1-5 rating (or a quality word) -> 0-100; None when there's neither.

**Arguments**

- `rating` (`Any`): How well you slept, from 1 to 10. Optional.
- `quality` (`Any`): How well you slept, in words. Optional.

**Returns**

- `Optional[float]`: The number.

## sleep_quality_score

```python
sleep_quality_score(hours: Optional[float], rating: Any=None, quality: Any=None, bed_times: Optional[list[str]]=None, wake_times: Optional[list[str]]=None) -> dict[str, Any]
```

Blend duration, 7-night consistency and the user's own rating.

Components that can't be computed are left out and the remaining
weights are renormalised, and the result says which were missing so the
caller can tell the user instead of quietly scoring on less.

**Arguments**

- `hours` (`Optional[float]`): Duration in hours.
- `rating` (`Any`): How well you slept, from 1 to 10. Optional.
- `quality` (`Any`): How well you slept. Optional.
- `bed_times` (`Optional[list[str]]`): When you went to bed on each day. Optional.
- `wake_times` (`Optional[list[str]]`): When you got up on each day. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``score``, ``components`` and ``missing``.

## mood_score

```python
mood_score(text: Any) -> Optional[float]
```

Score a free-text mood on a -2..+2 scale, or None if unrecognised.

Deliberately a small, auditable word list rather than a model: the
scale is only used to compare the user's own days against each other.
Anything it can't score is left out, not guessed at.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[float]`: The number.

## mood_valence

```python
mood_valence(score: Optional[float]) -> str
```

Name a mood positive, neutral or negative.

**Arguments**

- `score` (`Optional[float]`): Your mood as a number.

**Returns**

- `str`: A mood positive.

## daily_mood

```python
daily_mood(rows: list[dict], tz: tzinfo) -> dict[date, float]
```

Mean scorable mood per calendar day (rows with unscorable text skipped).

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `tz` (`tzinfo`): Time zone to use.

**Returns**

- `dict[date, float]`: Mean scorable mood per calendar day (rows with unscorable text skipped).

## compare_groups

```python
compare_groups(a: list[float], b: list[float], min_n: int=4, min_diff: float=0.5) -> dict[str, Any]
```

Compare mean mood of two groups of days, refusing on thin data.

**Arguments**

- `a` (`list[float]`): The values of the first group.
- `b` (`list[float]`): The values of the second group.
- `min_n` (`int`): How many days each group needs before it is compared. Defaults to ``4``.
- `min_diff` (`float`): Minimum diff. Defaults to ``0.5``.

**Returns**

- `dict[str, Any]`: A dictionary with ``n_a``, ``n_b``, ``min_n``, ``mean_a``, ``mean_b`` and
  ``diff``.

## mood_by_sleep

```python
mood_by_sleep(sleep_by_day: dict[date, float], mood_by_day: dict[date, float], short_below: float=6.0, long_from: float=7.0, min_n: int=4) -> dict[str, Any]
```

Mood on days with short sleep (a) vs long sleep (b). 6-7h is skipped.

**Arguments**

- `sleep_by_day` (`dict[date, float]`): How long you slept on each day.
- `mood_by_day` (`dict[date, float]`): Your mood on each day.
- `short_below` (`float`): Up to how many hours a night counts as short. Defaults to ``6.0``.
- `long_from` (`float`): From how many hours a night counts as long. Defaults to ``7.0``.
- `min_n` (`int`): How many days each group needs before it is compared. Defaults to ``4``.

**Returns**

- `dict[str, Any]`: Mood on days with short sleep (a) vs long sleep (b). 6-7h is skipped.

## mood_by_workout

```python
mood_by_workout(workout_days: set[date], mood_by_day: dict[date, float], min_n: int=4) -> dict[str, Any]
```

Mood on workout days (a) vs non-workout days (b).

**Arguments**

- `workout_days` (`set[date]`): The days on which you trained.
- `mood_by_day` (`dict[date, float]`): Your mood on each day.
- `min_n` (`int`): How many days each group needs before it is compared. Defaults to ``4``.

**Returns**

- `dict[str, Any]`: Mood on workout days (a) vs non-workout days (b).

## consecutive_days

```python
consecutive_days(days: set[date], today: date) -> int
```

Run of consecutive days ending today (or yesterday, so a streak isn't
'broken' just because today's session hasn't happened yet).

**Arguments**

- `days` (`set[date]`): Number of days.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `int`: Run of consecutive days ending today (or yesterday, so a streak isn't 'broken' just
  because today's session hasn't happened yet).

## consecutive_weeks

```python
consecutive_weeks(sessions: list[date], today: date, min_sessions: int=1) -> int
```

Run of consecutive ISO weeks with >= *min_sessions* sessions.

The current week is in progress, so if it hasn't met the bar yet it is
skipped rather than counted as a break.

**Arguments**

- `sessions` (`list[date]`): The days on which you trained.
- `today` (`date`): Today's date (injectable for tests).
- `min_sessions` (`int`): How many times a week count. Defaults to ``1``.

**Returns**

- `int`: Run of consecutive ISO weeks with >= *min_sessions* sessions.

## type_streaks

```python
type_streaks(workouts: list[dict], tz: tzinfo, today: date, min_sessions: int=2) -> dict[str, dict[str, Any]]
```

Per exercise type: consecutive days and consecutive qualifying weeks.

**Arguments**

- `workouts` (`list[dict]`): The workouts.
- `tz` (`tzinfo`): Time zone to use.
- `today` (`date`): Today's date (injectable for tests).
- `min_sessions` (`int`): How many times a week count. Defaults to ``2``.

**Returns**

- `dict[str, dict[str, Any]]`: Per exercise type: consecutive days and consecutive qualifying
  weeks.

## red_flags

```python
red_flags(text: Any) -> list[str]
```

Phrases that should prompt a 'see a clinician' message.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `list[str]`: Phrases that should prompt a 'see a clinician' message.

## guess_body_area

```python
guess_body_area(text: Any) -> Optional[str]
```

Find the part of the body that a sentence speaks of.

**Arguments**

- `text` (`Any`): The text to work on.

**Returns**

- `Optional[str]`: The part of the body that a sentence speaks of. None when there is nothing to
  give.

## pain_summary

```python
pain_summary(rows: list[dict], tz: tzinfo, today: date) -> list[dict[str, Any]]
```

Per-area trend: last 7 days vs the 7 before, once there's enough data.

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `tz` (`tzinfo`): Time zone to use.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

## clinician_advice

```python
clinician_advice(summary: dict[str, Any]) -> Optional[str]
```

A 'see a clinician' nudge for a single area's summary, or None.

**Arguments**

- `summary` (`dict[str, Any]`): The health figures.

**Returns**

- `Optional[str]`: A 'see a clinician' nudge for a single area's summary, or None.

## linear_slope

```python
linear_slope(points: list[tuple[float, float]]) -> Optional[float]
```

Least-squares slope of y over x (units of y per unit of x).

**Arguments**

- `points` (`list[tuple[float, float]]`): Pairs of x and y.

**Returns**

- `Optional[float]`: The number. None if ``len(points) < 2`` or ``den == 0``.

## goal_pace

```python
goal_pace(current: float, target: float, slope_per_day: Optional[float], start: Optional[float]=None, days_left: Optional[int]=None, reached_tolerance: float=0.1) -> dict[str, Any]
```

Distance to target, rate, ETA and on/behind pace.

``slope_per_day`` is the recent trend in the metric's own units (e.g.
kg/day). ``days_left`` comes from an optional deadline. Status is one of
reached, on_pace, behind, moving_away, no_trend, or steady_no_deadline.

**Arguments**

- `current` (`float`): Where you are now.
- `target` (`float`): The target to act on.
- `slope_per_day` (`Optional[float]`): ``slope_per_day`` is the recent trend in the metric's own units (e.g.
- `start` (`Optional[float]`): Start of the range. Optional.
- `days_left` (`Optional[int]`): ``days_left`` comes from an optional deadline.
- `reached_tolerance` (`float`): How close to the goal counts as reached. Defaults to ``0.1``.

**Returns**

- `dict[str, Any]`: A dictionary with ``current``, ``target``, ``start``, ``remaining``,
  ``rate_per_day``, ``eta_days``, ``days_left``, ``required_per_day`` and
  ``progress_pct``.

## fmt_weight

```python
fmt_weight(kg: float, unit: str) -> str
```

Write a weight in your unit.

**Arguments**

- `kg` (`float`): The weight in kilograms.
- `unit` (`str`): The unit.

**Returns**

- `str`: The formatted weight.

## build_weekly_summary

```python
build_weekly_summary(d: dict[str, Any]) -> str
```

Deterministic weekly summary text from pre-computed numbers.

No LLM: this is sent unprompted, so it has to be reproducible and must
never editorialise about weight or food.

**Arguments**

- `d` (`dict[str, Any]`): The figures of the week.

**Returns**

- `str`: Deterministic weekly summary text from pre-computed numbers.
