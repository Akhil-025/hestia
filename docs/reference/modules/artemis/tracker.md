# modules/artemis/tracker.py

[Source](../../../../modules/artemis/tracker.py) · [Index](../../README.md)

artemis/tracker.py

Persistent tracker for habits and goals.
State is stored as JSON; all mutations are written atomically via a
temporary file so a crash mid-write never corrupts the state file.

## TrackerError

```python
class TrackerError(Exception)
```

Base exception for ArtemisTracker failures.

## HabitNotFoundError

```python
class HabitNotFoundError(TrackerError)
```

Raised when an operation targets a habit that does not exist.

## GoalNotFoundError

```python
class GoalNotFoundError(TrackerError)
```

Raised when an operation targets a goal that does not exist.

## StateCorruptedError

```python
class StateCorruptedError(TrackerError)
```

Raised when the persisted state cannot be parsed or is structurally invalid.

## Habit

```python
class Habit
```

In-memory representation of a single habit.

### Habit.__init__

```python
__init__(name: str, streak: int=0, last_done: str='', best_streak: int=0, total_completions: int=0, created_at: str='', history: Optional[list[str]]=None, history_since: str='', grace_days: Optional[int]=None, pauses: Optional[list]=None, times: Optional[list]=None, breaks: Optional[list]=None) -> None
```

Initialise the ``Habit``.

**Arguments**

- `name` (`str`): Name to use.
- `streak` (`int`): How many days in a row. Defaults to ``0``.
- `last_done` (`str`): The day on which it was last done. Defaults to ``''``.
- `best_streak` (`int`): The longest streak so far. Defaults to ``0``.
- `total_completions` (`int`): How often it was done altogether. Defaults to ``0``.
- `created_at` (`str`): When it was made. Defaults to ``''``.
- `history` (`Optional[list[str]]`): Conversation or value history. Optional.
- `history_since` (`str`): From which day on the days are known. Defaults to ``''``.
- `grace_days` (`Optional[int]`): How many days may be missed without losing the streak.
  Optional.
- `pauses` (`Optional[list]`): The times in which the habit rests. Optional.
- `times` (`Optional[list]`): When it was usually done. Optional.
- `breaks` (`Optional[list]`): Notes on why streaks ended. Optional.

### Habit.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

### Habit.from_dict

```python
from_dict(name: str, raw: dict[str, Any]) -> 'Habit'
```

Build an instance from dict.

**Arguments**

- `name` (`str`): Name to use.
- `raw` (`dict[str, Any]`): The saved data.

**Returns**

- `'Habit'`: An instance from dict.

### Habit._record_history

```python
_record_history(day_iso: str) -> None
```

Note that the habit was done on a day.

**Arguments**

- `day_iso` (`str`): The day as ``YYYY-MM-DD``.

### Habit.paused_on

```python
paused_on(day: date) -> bool
```

Whether the habit was paused on a day.

**Arguments**

- `day` (`date`): The day to use.

**Returns**

- `bool`: True if the habit was paused on a day, otherwise False.

### Habit.pause

```python
pause(today: date, days: Optional[int]=None) -> bool
```

Pause from *today* (for *days* days, or until resumed). False if already paused today.

**Arguments**

- `today` (`date`): The day that counts as today.
- `days` (`Optional[int]`): For how many days. Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### Habit.resume

```python
resume(today: date) -> bool
```

End the pause covering *today*, so *today* counts as a normal day. False if not paused.

**Arguments**

- `today` (`date`): The day that counts as today.

**Returns**

- `bool`: True for yes, False for no.

### Habit.missed_days

```python
missed_days(today: date) -> int
```

Days strictly between the last completion and *today* that were neither done nor paused.

**Arguments**

- `today` (`date`): The day that counts as today.

**Returns**

- `int`: Days strictly between the last completion and *today* that were neither done nor
  paused.

### Habit.streak_alive

```python
streak_alive(today: date, default_grace: int=0) -> bool
```

Would completing the habit today continue the streak (rather than restart it)?

**Arguments**

- `today` (`date`): Today's date (injectable for tests).
- `default_grace` (`int`): How many days may be missed without losing the streak. Defaults to
  ``0``.

**Returns**

- `bool`: True for yes, False for no.

### Habit.streak_ends_if_skipped_today

```python
streak_ends_if_skipped_today(today: date, default_grace: int=0) -> bool
```

An alive streak that today's skip would break: no grace left, not paused, not done today.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).
- `default_grace` (`int`): How many days may be missed without losing the streak. Defaults to
  ``0``.

**Returns**

- `bool`: True for yes, False for no.

### Habit._grace

```python
_grace(default_grace: int) -> int
```

How many missed days don't break the streak.

**Arguments**

- `default_grace` (`int`): How many days may be missed without losing the streak.

**Returns**

- `int`: How many missed days don't break the streak.

### Habit.window_stats

```python
window_stats(start: date, end: date, today: date) -> tuple[int, int]
```

(days done, days possible) over start..end inclusive. A day is "possible" only if the
habit's history covers it and it wasn't paused; today is possible only once done, since
the day isn't over. (0, 0) when the habit has no history that reaches the window.

**Arguments**

- `start` (`date`): Start of the range.
- `end` (`date`): End of the range.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `tuple[int, int]`: In this order: ``done`` and ``possible``.

### Habit.complete

```python
complete(today: date, default_grace: int=0, at_minute: Optional[int]=None) -> dict[str, Any]
```

Mark the habit as completed for *today*, updating the streak,
best streak, and completion count.

Rules
-----
- Same day  → no-op (idempotent), reports the existing state.
- Yesterday → extend streak.
- Missed days → extend if they fit the habit's grace period (``grace_days``, else
  *default_grace*); days the habit was paused never count as missed.
- Older / never done → reset streak to 1.
- Completing a paused habit resumes it.

**Arguments**

- `today` (`date`): The day that counts as today.
- `default_grace` (`int`): - Missed days → extend if they fit the habit's grace period (``grace_days``,
  else *default_grace*); days the habit was paused never count as missed.
- `at_minute` (`Optional[int]`): The minute of the day at which it was done. Optional.

**Returns**

- dict with ``already_done``, ``streak``, ``best_streak``,
- ``is_new_best``, and ``total_completions`` — enough for the
- caller to build a milestone callout without re-reading state.

### Habit._just_broken

```python
_just_broken(today_iso: str) -> int
```

The length of a streak that broke today and hasn't been talked about.

**Arguments**

- `today_iso` (`str`): The present day as text.

**Returns**

- `int`: The length of a streak that broke today and hasn't been talked about.

### Habit.add_break_note

```python
add_break_note(note: str, today: date, default_grace: int=0) -> dict[str, Any]
```

Attach *note* to the most recent un-noted break from the last 30 days. If there is none but the streak
has lapsed (missed days beyond the grace period), record the break now with the note. Raises ValueError when
there is no broken streak to explain.

**Arguments**

- `note` (`str`): Why it was missed.
- `today` (`date`): Today's date (injectable for tests).
- `default_grace` (`int`): How many days may be missed without losing the streak. Defaults to
  ``0``.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `ValueError`: If ``not note``.

### Habit.consistency_pct

```python
consistency_pct(today: date) -> float
```

Percentage of days since this habit was added that it's been
completed. Unlike ``streak`` (which a single missed day resets
to zero), this doesn't erase history on a break — it's a
best-effort figure since ``created_at`` may be absent on habits
persisted before this field existed, in which case 0.0 is
returned rather than guessing.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `float`: Percentage of days since this habit was added that it's been completed.

## Goal

```python
class Goal
```

In-memory representation of a single goal.

### Goal.__init__

```python
__init__(name: str, progress: float=0.0, status: str='active', created_at: str='', updated_at: str='', due_date: Optional[str]=None, priority: Optional[str]=None, milestones: Optional[list]=None, completed_at: Optional[str]=None) -> None
```

Initialise the ``Goal``.

**Arguments**

- `name` (`str`): Name to use.
- `progress` (`float`): How far it is, from 0 to 1. Defaults to ``0.0``.
- `status` (`str`): The state to look for or to set. Defaults to ``'active'``.
- `created_at` (`str`): When it was made. Defaults to ``''``.
- `updated_at` (`str`): When it was last changed. Defaults to ``''``.
- `due_date` (`Optional[str]`): The day by which it should be done. Optional.
- `priority` (`Optional[str]`): How urgent it is. Optional.
- `milestones` (`Optional[list]`): The steps on the way to the goal. Optional.
- `completed_at` (`Optional[str]`): When it was reached, if that is known. Optional.

### Goal.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

### Goal.from_dict

```python
from_dict(name: str, raw: dict[str, Any]) -> 'Goal'
```

Build an instance from dict.

**Arguments**

- `name` (`str`): Name to use.
- `raw` (`dict[str, Any]`): The saved data.

**Returns**

- `'Goal'`: An instance from dict.

### Goal.update_progress

```python
update_progress(progress: float) -> None
```

Clamp *progress* to [0, 1] and update the goal.

**Arguments**

- `progress` (`float`): How far it is, from 0 to 1.

### Goal.set_milestones

```python
set_milestones(titles: list[Any]) -> None
```

Replace the milestones (keeping "done" for titles that survive) and re-derive progress.

**Arguments**

- `titles` (`list[Any]`): The names of the steps.

### Goal.complete_milestone

```python
complete_milestone(ref: Any) -> Optional[dict[str, Any]]
```

Tick a milestone by 1-based number or title fragment; None if nothing matches.

**Arguments**

- `ref` (`Any`): The number or name of the step.

**Returns**

- `Optional[dict[str, Any]]`: What was collected, with ``str`` keys.

### Goal._sync_progress

```python
_sync_progress() -> None
```

Work out the progress of a goal from its finished steps.

### Goal.set_status

```python
set_status(status: str) -> None
```

Change a goal's state, such as done or given up.

**Arguments**

- `status` (`str`): The state to look for or to set.

**Raises**

- `ValueError`: If ``status not in self._VALID_STATUSES``.

### Goal.days_until_due

```python
days_until_due(today: date) -> Optional[int]
```

Days remaining until ``due_date`` (negative if overdue), or
``None`` if no due date is set.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `Optional[int]`: Days remaining until ``due_date`` (negative if overdue), or ``None`` if
  no due date is set.

## _utc_now

```python
_utc_now() -> str
```

The present time in UTC, as text.

**Returns**

- `str`: The present time in UTC, as text.

## _clean_history

```python
_clean_history(dates: list[Any]) -> list[str]
```

Valid, unique ISO dates, oldest first, capped to HISTORY_CAP_DAYS.

**Arguments**

- `dates` (`list[Any]`): The days to tidy.

**Returns**

- `list[str]`: The cleaned history.

## _clean_times

```python
_clean_times(values: list[Any]) -> list[int]
```

Valid minute-of-day ints, newest last, capped.

**Arguments**

- `values` (`list[Any]`): The values.

**Returns**

- `list[int]`: The cleaned times.

## _clean_breaks

```python
_clean_breaks(items: list[Any]) -> list[dict[str, Any]]
```

[{"date": iso, "streak": int, "note": str}], malformed entries dropped, oldest first, newest 50 kept.

**Arguments**

- `items` (`list[Any]`): Items to work on.

**Returns**

- `list[dict[str, Any]]`: The cleaned breaks.

## _clean_milestones

```python
_clean_milestones(items: list[Any]) -> list[dict[str, Any]]
```

[{"title": str, "done": bool}], blank/duplicate titles dropped.

**Arguments**

- `items` (`list[Any]`): Items to work on.

**Returns**

- `list[dict[str, Any]]`: The cleaned milestones.

## _match_milestone

```python
_match_milestone(milestones: list[dict[str, Any]], ref: Any) -> Optional[int]
```

Index of the first not-yet-done milestone matching *ref* (1-based number or title fragment).

**Arguments**

- `milestones` (`list[dict[str, Any]]`): The steps on the way to the goal.
- `ref` (`Any`): The number or name of the step.

**Returns**

- `Optional[int]`: Index of the first not-yet-done milestone matching *ref* (1-based number or
  title fragment). None when there is nothing to give.

## _clean_grace

```python
_clean_grace(value: Any) -> Optional[int]
```

A grace period in whole days within 0..MAX_GRACE_DAYS, or None (use the default).

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: The cleaned grace.

## _clean_pauses

```python
_clean_pauses(pauses: list[Any]) -> list[list[str]]
```

Valid [start, end] pairs, oldest first; zero-length or inverted pauses are dropped.

**Arguments**

- `pauses` (`list[Any]`): The times in which the habit rests.

**Returns**

- `list[list[str]]`: The cleaned pauses.

## _load_tz

```python
_load_tz(name: str)
```

Load a time zone; UTC when the name is unknown.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- A time zone.

## _validate_name

```python
_validate_name(name: str, max_len: int, label: str) -> None
```

Refuse an empty or overlong name.

**Arguments**

- `name` (`str`): Name to use.
- `max_len` (`int`): How many characters at most.
- `label` (`str`): Label text.

**Raises**

- `ValueError`: If ``len(name) > max_len``.

## _validate_due_date

```python
_validate_due_date(due_date: Optional[str]) -> Optional[str]
```

Return a normalised ISO date string, or None. Raises ValueError if unparsable.

**Arguments**

- `due_date` (`Optional[str]`): The day by which it should be done.

**Returns**

- `Optional[str]`: A normalised ISO date string.

**Raises**

- `ValueError`: When the wrapped operation fails.

## _validate_priority

```python
_validate_priority(priority: Optional[str]) -> Optional[str]
```

Return a normalised priority string, or None. Raises ValueError if invalid.

**Arguments**

- `priority` (`Optional[str]`): How urgent it is.

**Returns**

- `Optional[str]`: A normalised priority string.

**Raises**

- `ValueError`: If ``key not in _VALID_PRIORITIES``.

## ArtemisTracker

```python
class ArtemisTracker
```

Persistent, thread-safe tracker for habits and goals.

All state is stored in a single JSON file. Writes are atomic: data is
first written to a sibling temp file, then renamed over the target path.
This ensures the state file is never left in a partial state after a
crash or power loss.

Parameters
----------
path:
    Path to the JSON state file.
timezone_name:
    IANA zone used to read the clock for completion times and focus sessions.
default_grace_days:
    Missed days a habit's streak survives unless that habit sets its own.
    0 (the default) keeps the strict "miss a day and it resets" behaviour.

### ArtemisTracker.__init__

```python
__init__(path: str | Path=_DEFAULT_PATH, default_grace_days: int=0, timezone_name: str='UTC') -> None
```

Initialise the ``ArtemisTracker``.

**Arguments**

- `path` (`str | Path`): Path to the JSON state file. Defaults to ``_DEFAULT_PATH``.
- `default_grace_days` (`int`): Missed days a habit's streak survives unless that habit sets its own. 0
  (the default) keeps the strict "miss a day and it resets" behaviour.
- `timezone_name` (`str`): IANA zone used to read the clock for completion times and focus sessions.
  Defaults to ``'UTC'``.

### ArtemisTracker._ensure_state_file

```python
_ensure_state_file() -> None
```

Create the state file and its parent directories if absent.

### ArtemisTracker._read_raw

```python
_read_raw() -> dict[str, Any]
```

Read and parse the state file.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `StateCorruptedError`: If the file cannot be parsed or is missing required top-level keys.

### ArtemisTracker._write_raw

```python
_write_raw(data: dict[str, Any]) -> None
```

Atomically write *data* to the state file.

Writes to a temporary file in the same directory, then renames it
over the target.  The rename is atomic on POSIX systems.

**Arguments**

- `data` (`dict[str, Any]`): Everything to save.

**Raises**

- `TrackerError`: When the wrapped operation fails.

### ArtemisTracker.add_habit

```python
add_habit(name: str) -> None
```

Register a new habit.  Silently no-ops if the habit already exists.

**Arguments**

- `name` (`str`): Raises: ValueError: If *name* is empty or too long.

**Raises**

- `ValueError`: If *name* is empty or too long.

### ArtemisTracker.now

```python
now() -> datetime
```

The current moment in the tracker's timezone.

**Returns**

- `datetime`: The current moment in the tracker's timezone.

### ArtemisTracker.today

```python
today() -> date
```

Today's date where you are. Habits used to be dated in UTC, which put anything ticked off before
5:30 AM in India on the previous day.

**Returns**

- `date`: The local date.

### ArtemisTracker.complete_habit

```python
complete_habit(name: str, today: Optional[date]=None, at: Optional[datetime]=None) -> dict[str, Any]
```

Mark *name* as completed for today (or an injected *today* for testing).

**Arguments**

- `name` (`str`): The name.
- `today` (`Optional[date]`): The day that counts as today. Optional.
- `at` (`Optional[datetime]`): When it was done; now when left out.

**Returns**

- The milestone dict from ``Habit.complete()`` — ``already_done``,
- ``streak``, ``best_streak``, ``is_new_best``, ``total_completions``.

**Raises**

- `ValueError`: If *name* is empty.
- `HabitNotFoundError`: If the habit does not exist.

### ArtemisTracker._mutate_habit

```python
_mutate_habit(name: str, fn) -> Any
```

Change a habit and save it, with nobody else writing in between.

**Arguments**

- `name` (`str`): Name to use.
- `fn`: Function to call.

**Returns**

- `Any`: What came out of it.

**Raises**

- `HabitNotFoundError`: If ``raw is None``.

### ArtemisTracker.set_habit_grace

```python
set_habit_grace(name: str, days: Optional[int]) -> Optional[int]
```

Set how many missed days *name*'s streak survives (0 = strict; None = use the default).
Returns the value stored. Raises ValueError outside 0..MAX_GRACE_DAYS.

**Arguments**

- `name` (`str`): The name.
- `days` (`Optional[int]`): Number of days.

**Returns**

- `Optional[int]`: The value stored.

**Raises**

- `ValueError`: If ``days is not None and (isinstance(days, bool) or not 0 <= int(days) ...``.

### ArtemisTracker.pause_habit

```python
pause_habit(name: str, days: Optional[int]=None, today: Optional[date]=None) -> dict[str, Any]
```

Pause *name* from today for *days* days, or until it is resumed. Streak survives the break.

**Arguments**

- `name` (`str`): The name.
- `days` (`Optional[int]`): For how many days. Optional.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `ValueError`: If ``days is not None and (not 1 <= int(days) <= 365)``.

### ArtemisTracker.resume_habit

```python
resume_habit(name: str, today: Optional[date]=None) -> dict[str, Any]
```

End a habit's pause.

**Arguments**

- `name` (`str`): Name to use.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

### ArtemisTracker.weekly_review

```python
weekly_review(today: Optional[date]=None, days: int=7) -> dict[str, Any]
```

Consistency over the last *days* days against the *days* before. Paused days and
days before a habit's history begins are left out of the denominator rather than counted
as misses; a habit with no usable history is listed with ``pct`` None.

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.
- `days` (`int`): How many days to look at. Defaults to ``7``.

**Returns**

- `dict[str, Any]`: A dictionary with ``start``, ``end``, ``habits``, ``overall_pct``,
  ``strongest`` and ``weakest``.

### ArtemisTracker.note_streak_break

```python
note_streak_break(name: str, note: str, today: Optional[date]=None) -> dict[str, Any]
```

Record why *name*'s streak broke. Raises HabitNotFoundError, or ValueError when there is no
broken streak (or no note).

**Arguments**

- `name` (`str`): Record why *name*'s streak broke.
- `note` (`str`): Note text.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

### ArtemisTracker.streak_breaks

```python
streak_breaks(name: Optional[str]=None, limit: int=10) -> list[dict[str, Any]]
```

Recorded streak breaks, newest first: [{"habit", "date", "streak", "note"}].

**Arguments**

- `name` (`Optional[str]`): Name to use. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict[str, Any]]`: Recorded streak breaks, newest first: [{"habit", "date", "streak",
  "note"}].

### ArtemisTracker.remove_habit

```python
remove_habit(name: str) -> None
```

Delete a habit permanently.

**Arguments**

- `name` (`str`): Name to use.

**Raises**

- `HabitNotFoundError`: If the habit does not exist.

### ArtemisTracker.get_habits

```python
get_habits() -> dict[str, Habit]
```

Return all habits as ``{name: Habit}``.

**Returns**

- `dict[str, Habit]`: All habits as ``{name.

### ArtemisTracker.habit_history

```python
habit_history() -> dict[str, dict[str, Any]]
```

Read-only per-habit completion history for correlations/heatmaps.

``{name: {"dates": [iso, ...], "since": iso-or-"", "streak": int,
"last_done": iso-or-"", "paused": bool, "ends_if_skipped_today": bool}}``. Habits with no recorded history are
still listed (empty ``dates``) so callers can say "not enough data
yet" rather than silently omitting them.

**Returns**

- `dict[str, dict[str, Any]]`: What was collected, with ``str`` keys.

### ArtemisTracker.get_habit

```python
get_habit(name: str) -> Habit
```

Return a single habit by name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Habit`: A single habit by name.

**Raises**

- `HabitNotFoundError`: If the habit does not exist.

### ArtemisTracker.add_goal

```python
add_goal(name: str, due_date: Optional[str]=None, priority: Optional[str]=None, milestones: Optional[list[str]]=None) -> None
```

Register a new goal.  Silently no-ops if the goal already exists
(its due_date/priority are left untouched — use
``set_goal_metadata()`` to change an existing goal).

**Arguments**

- `name` (`str`): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO date, or
  *priority* isn't one of the accepted values.
- `due_date` (`Optional[str]`): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO
  date, or *priority* isn't one of the accepted values. Optional.
- `priority` (`Optional[str]`): Raises: ValueError: If *name* is empty/too long, *due_date* isn't an ISO
  date, or *priority* isn't one of the accepted values. Optional.
- `milestones` (`Optional[list[str]]`): The steps on the way to the goal. Optional.

**Raises**

- `ValueError`: If *name* is empty/too long, *due_date* isn't an ISO date, or *priority* isn't one of
  the accepted values.

### ArtemisTracker.update_goal

```python
update_goal(name: str, progress: float) -> None
```

Set *progress* (0.0 – 1.0) for *name*, auto-completing at 1.0.

**Arguments**

- `name` (`str`): The name.
- `progress` (`float`): How far it is, from 0 to 1.

**Raises**

- `ValueError`: If *name* is empty or *progress* is not a finite number.
- `GoalNotFoundError`: If the goal does not exist.

### ArtemisTracker.set_goal_status

```python
set_goal_status(name: str, status: str) -> None
```

Manually set the status of a goal (``active``, ``completed``, ``abandoned``).

**Arguments**

- `name` (`str`): Name to use.
- `status` (`str`): ValueError: If *status* is not one of the accepted values.

**Raises**

- `GoalNotFoundError`: If the goal does not exist.
- `ValueError`: If *status* is not one of the accepted values.

### ArtemisTracker.set_goal_metadata

```python
set_goal_metadata(name: str, due_date: Optional[str]=None, priority: Optional[str]=None) -> None
```

Update ``due_date`` and/or ``priority`` on an existing goal. Pass
``None`` (the default) for a field to leave it as-is — there's no
way to clear a value once set, matching ``update_goal()``'s
no-partial-clear semantics. A call with both fields ``None`` is a
no-op.

**Arguments**

- `name` (`str`): Name to use.
- `due_date` (`Optional[str]`): The day by which it should be done. Optional.
- `priority` (`Optional[str]`): How urgent it is. Optional.

**Raises**

- `GoalNotFoundError`: If the goal does not exist.
- `ValueError`: If *due_date* isn't an ISO date or *priority* is invalid.

### ArtemisTracker.get_at_risk_goals

```python
get_at_risk_goals(days_threshold: int=7, progress_threshold: float=0.5, today: Optional[date]=None) -> dict[str, Goal]
```

Return active goals that are due within *days_threshold* days
(including already overdue ones) and below *progress_threshold*
progress. Goals without a ``due_date`` are never at risk — there's
nothing to measure them against.

**Arguments**

- `days_threshold` (`int`): How close the date must be, in days. Defaults to ``7``.
- `progress_threshold` (`float`): How far a goal must be to count as safe. Defaults to
  ``0.5``.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict[str, Goal]`: Active goals that are due within *days_threshold* days (including
  already overdue ones) and below *progress_threshold* progress.

### ArtemisTracker.set_goal_milestones

```python
set_goal_milestones(name: str, titles: list[str]) -> list[dict[str, Any]]
```

Replace *name*'s milestones; progress is re-derived from them.

**Arguments**

- `name` (`str`): The name.
- `titles` (`list[str]`): The names of the steps.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

**Raises**

- `GoalNotFoundError`: If ``raw is None``.

### ArtemisTracker.complete_goal_milestone

```python
complete_goal_milestone(name: str, ref: Any) -> Optional[dict[str, Any]]
```

Tick a milestone (1-based number or title fragment). None when *ref* matches nothing.

**Arguments**

- `name` (`str`): Name to use.
- `ref` (`Any`): None when *ref* matches nothing.

**Returns**

- `Optional[dict[str, Any]]`: A dictionary with ``title``, ``done``, ``total``, ``progress``
  and ``goal_completed``. None if ``hit is None``.

**Raises**

- `GoalNotFoundError`: If ``raw is None``.

### ArtemisTracker.remove_goal

```python
remove_goal(name: str) -> None
```

Delete a goal permanently.

**Arguments**

- `name` (`str`): Name to use.

**Raises**

- `GoalNotFoundError`: If the goal does not exist.

### ArtemisTracker.get_goals

```python
get_goals() -> dict[str, Goal]
```

Return all goals as ``{name: Goal}``.

**Returns**

- `dict[str, Goal]`: All goals as ``{name.

### ArtemisTracker.get_goal

```python
get_goal(name: str) -> Goal
```

Return a single goal by name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Goal`: A single goal by name.

**Raises**

- `GoalNotFoundError`: If the goal does not exist.

### ArtemisTracker._update_state

```python
_update_state(fn: Callable[[dict[str, Any]], Any]) -> Any
```

Run *fn(data)* under the lock and persist the result.

**Arguments**

- `fn` (`Callable[[dict[str, Any]], Any]`): Function to call.

**Returns**

- `Any`: What came out of it.

### ArtemisTracker._peek_state

```python
_peek_state() -> dict[str, Any]
```

Read the saved state without changing it.

**Returns**

- `dict[str, Any]`: The saved state without changing it.

### ArtemisTracker.start_focus

```python
start_focus(minutes: int=extras.DEFAULT_FOCUS_MINUTES, task: str='', now: Optional[datetime]=None) -> dict[str, Any]
```

Start a focus session. Raises ValueError on a bad length or if one is already running.

**Arguments**

- `minutes` (`int`): Duration in minutes. Defaults to ``extras.DEFAULT_FOCUS_MINUTES``.
- `task` (`str`): What you want to work on. Defaults to ``''``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `ValueError`: If ``isinstance(minutes, bool) or not 1 <= int(minutes) <= extras.MAX_FO...``.

### ArtemisTracker.stop_focus

```python
stop_focus(now: Optional[datetime]=None) -> Optional[dict[str, Any]]
```

End the running session and log it; None when nothing was running.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[dict[str, Any]]`: What was collected, with ``str`` keys.

### ArtemisTracker.active_focus

```python
active_focus(now: Optional[datetime]=None) -> Optional[dict[str, Any]]
```

The running session with ``remaining`` minutes added, or None.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[dict[str, Any]]`: The running session with ``remaining`` minutes added, or None.

### ArtemisTracker.completed_focus_today

```python
completed_focus_today(now: Optional[datetime]=None) -> int
```

Finished focus sessions that started today (local), for the long-break rule.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `int`: Finished focus sessions that started today (local), for the long-break rule.

### ArtemisTracker.focus_stats

```python
focus_stats(now: Optional[datetime]=None, days: int=7) -> dict[str, Any]
```

Add up your focus time of the last days.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `dict[str, Any]`: Your focus time of the last days.

### ArtemisTracker.earned_badges

```python
earned_badges() -> dict[str, str]
```

{badge id: ISO date earned}.

**Returns**

- `dict[str, str]`: What was collected, with ``str`` keys.

### ArtemisTracker.award_badges

```python
award_badges(today: Optional[date]=None) -> list[str]
```

Record any newly earned badges and return their ids (empty when nothing is new).

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `list[str]`: The entries, each a ``str``.

### ArtemisTracker.habits_due_for_nudge

```python
habits_due_for_nudge(now: Optional[datetime]=None, lateness_minutes: int=60, day_end_minute: int=22 * 60) -> list[dict[str, Any]]
```

Habits usually logged by a certain time that haven't been today, and haven't been
nudged today. A habit is due once *lateness_minutes* have passed its usual time;
nothing is due after *day_end_minute*. Paused habits are skipped.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `lateness_minutes` (`int`): A habit is due once *lateness_minutes* have passed its usual time; nothing
  is due after *day_end_minute*. Defaults to ``60``.
- `day_end_minute` (`int`): A habit is due once *lateness_minutes* have passed its usual time; nothing
  is due after *day_end_minute*. Defaults to ``22 * 60``.

**Returns**

- `list[dict[str, Any]]`: Habits usually logged by a certain time that haven't been today,
  and haven't been nudged today.

### ArtemisTracker.mark_nudged

```python
mark_nudged(name: str, today: Optional[date]=None) -> None
```

Note that you were reminded of a habit today, so that it happens once.

**Arguments**

- `name` (`str`): Name to use.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

### ArtemisTracker.summary

```python
summary() -> dict[str, Any]
```

Return a lightweight summary suitable for logging or a status API.

**Returns**

- `dict[str, Any]`: A dictionary with ``total_habits``, ``top_streak``, ``total_goals``,
  ``active_goals`` and ``completed_goals``.
