# modules/apollo/db.py

[Source](../../../../modules/apollo/db.py) · [Index](../../README.md)

The health records: sleep, moods, workouts, weight, water, meals, pain and goals (SQLite).

## _add_column_if_missing

```python
_add_column_if_missing(conn, table: str, column: str, decl: str) -> None
```

Add a column to an older database.

**Arguments**

- `conn`: Open database connection.
- `table` (`str`): The name of the table.
- `column` (`str`): The name of the column.
- `decl` (`str`): The type of the new column.

## _migrate_1

```python
_migrate_1(conn) -> None
```

Sleep times/rating, goal pace, profile, meals,
pain, imported steps, reminder state.

**Arguments**

- `conn`: Open database connection.

## ApolloDB

```python
class ApolloDB
```

Apollo DB.

### ApolloDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``ApolloDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### ApolloDB._migrate

```python
_migrate() -> None
```

Bring an older database up to the present form.

### ApolloDB.schema_version

```python
schema_version() -> int
```

The version of the database's structure.

**Returns**

- `int`: The version of the database's structure.

### ApolloDB._init_schema

```python
_init_schema()
```

Create the tables that don't exist yet.

### ApolloDB.log_workout

```python
log_workout(type_: str, duration: int, notes: str, logged_at: Optional[str]=None) -> int
```

Save a workout.

**Arguments**

- `type_` (`str`): Which kind it is.
- `duration` (`int`): How many minutes it took.
- `notes` (`str`): Notes text.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.get_workouts

```python
get_workouts(days: int=7) -> list[dict]
```

The workouts of the last days, the newest first.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `list[dict]`: The workouts of the last days, the newest first.

### ApolloDB.workout_count

```python
workout_count(days: int=7) -> int
```

Count the workouts of the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `int`: How many workouts of the last days.

### ApolloDB.log_sleep

```python
log_sleep(hours: float, quality: str, notes: str, bed_time: Optional[str]=None, wake_time: Optional[str]=None, rating: Optional[int]=None, logged_at: Optional[str]=None) -> int
```

Save a night, with bed and wake times where known.

**Arguments**

- `hours` (`float`): Duration in hours.
- `quality` (`str`): How well you slept.
- `notes` (`str`): Notes text.
- `bed_time` (`Optional[str]`): When you went to bed. Optional.
- `wake_time` (`Optional[str]`): When you got up. Optional.
- `rating` (`Optional[int]`): How well you slept, from 1 to 10. Optional.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.delete_sleep

```python
delete_sleep(entry: int) -> None
```

Remove one night.

**Arguments**

- `entry` (`int`): The number of the entry.

### ApolloDB.get_sleep

```python
get_sleep(days: int=7) -> list[dict]
```

The nights of the last days, the newest first.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `list[dict]`: The nights of the last days, the newest first.

### ApolloDB.avg_sleep

```python
avg_sleep(days: int=7) -> Optional[float]
```

The average hours of sleep in the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `Optional[float]`: The average hours of sleep in the last days.

### ApolloDB.log_mood

```python
log_mood(mood: str, notes: str, logged_at: Optional[str]=None) -> int
```

Save a mood.

**Arguments**

- `mood` (`str`): How you felt.
- `notes` (`str`): Notes text.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.get_mood

```python
get_mood(days: int=7) -> list[dict]
```

The moods of the last days, the newest first.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `list[dict]`: The moods of the last days, the newest first.

### ApolloDB.recent_moods

```python
recent_moods(limit: int=5) -> list[str]
```

The latest moods, for noticing a run of bad ones.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[str]`: The latest moods, for noticing a run of bad ones.

### ApolloDB.log_weight

```python
log_weight(weight_kg: float, notes: str, logged_at: Optional[str]=None) -> int
```

Weight is always persisted in kg; unit conversion happens in the engine.

**Arguments**

- `weight_kg` (`float`): The weight in kilograms.
- `notes` (`str`): Notes text.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.get_weight

```python
get_weight(days: int=30) -> list[dict]
```

The weights of the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``30``.

**Returns**

- `list[dict]`: The weights of the last days.

### ApolloDB.latest_weight

```python
latest_weight() -> Optional[dict]
```

The latest weight.

**Returns**

- `Optional[dict]`: The latest weight.

### ApolloDB.previous_weight

```python
previous_weight() -> Optional[dict]
```

The second-most-recent entry, used to compute a log-to-log delta.

**Returns**

- `Optional[dict]`: The second-most-recent entry, used to compute a log-to-log delta.

### ApolloDB.log_water

```python
log_water(amount_ml: int, logged_at: Optional[str]=None) -> int
```

Save a drink of water.

**Arguments**

- `amount_ml` (`int`): The amount in millilitres.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.water_today

```python
water_today(since_utc: Optional[str]=None) -> int
```

The water drunk since midnight, in ml.

**Arguments**

- `since_utc` (`Optional[str]`): Start of your day in UTC ("YYYY-MM-DD HH:MM:SS"). The UTC day when omitted.

**Returns**

- `int`: The water drunk since midnight, in ml.

### ApolloDB.get_water

```python
get_water(days: int=7) -> list[dict]
```

The drinks of the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `list[dict]`: The drinks of the last days.

### ApolloDB.set_goal

```python
set_goal(goal_type: str, target_value: float, start_value: Optional[float]=None, deadline: Optional[str]=None) -> None
```

Upsert a goal. ``start_value``/``deadline`` are kept from the
previous row when not supplied, so re-setting a target doesn't wipe
the pace baseline.

**Arguments**

- `goal_type` (`str`): The kind of goal, such as steps.
- `target_value` (`float`): What you want to reach.
- `start_value` (`Optional[float]`): ``start_value``/``deadline`` are kept from the previous row when
  not supplied, so re-setting a target doesn't wipe the pace baseline. Optional.
- `deadline` (`Optional[str]`): ``start_value``/``deadline`` are kept from the previous row when not
  supplied, so re-setting a target doesn't wipe the pace baseline. Optional.

### ApolloDB.get_goal

```python
get_goal(goal_type: str) -> Optional[dict]
```

Your goal of one kind, such as steps or sleep.

**Arguments**

- `goal_type` (`str`): The kind of goal, such as steps.

**Returns**

- `Optional[dict]`: Your goal of one kind, such as steps or sleep.

### ApolloDB.get_all_goals

```python
get_all_goals() -> list[dict]
```

All your health goals.

**Returns**

- `list[dict]`: All your health goals.

### ApolloDB.workout_dates

```python
workout_dates(days: int=60) -> list[str]
```

Distinct calendar dates (YYYY-MM-DD, newest first) with >=1 workout.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``60``.

**Returns**

- `list[str]`: Distinct calendar dates (YYYY-MM-DD, newest first) with >=1 workout.

### ApolloDB.get_profile

```python
get_profile() -> dict
```

What you told Apollo about yourself, such as height and units.

**Returns**

- `dict`: What you told Apollo about yourself, such as height and units.

### ApolloDB.set_profile

```python
set_profile(key: str, value: str) -> None
```

Remember something about you, such as height or units.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

### ApolloDB.log_meal

```python
log_meal(name: str, kcal: Optional[float], protein_g: Optional[float]=None, grams: Optional[float]=None, estimated: bool=False, source: Optional[str]=None, notes: Optional[str]=None, logged_at: Optional[str]=None) -> int
```

Save a meal with its calories and whether they are an estimate.

**Arguments**

- `name` (`str`): Name to use.
- `kcal` (`Optional[float]`): The energy in kilocalories.
- `protein_g` (`Optional[float]`): The protein in grams. Optional.
- `grams` (`Optional[float]`): How much it was, in grams. Optional.
- `estimated` (`bool`): Whether the energy is only an estimate. Defaults to ``False``.
- `source` (`Optional[str]`): Where the data came from. Optional.
- `notes` (`Optional[str]`): Notes text. Optional.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.get_meals

```python
get_meals(days: int=7) -> list[dict]
```

The meals of the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.

**Returns**

- `list[dict]`: The meals of the last days.

### ApolloDB.log_pain

```python
log_pain(area: str, severity: int, notes: Optional[str]=None, logged_at: Optional[str]=None) -> int
```

Save a pain with its place and strength.

**Arguments**

- `area` (`str`): The part of the body.
- `severity` (`int`): How strong the pain was, from 1 to 10.
- `notes` (`Optional[str]`): Notes text. Optional.
- `logged_at` (`Optional[str]`): When it happened; now when left out.

**Returns**

- `int`: The number of the new entry.

### ApolloDB.get_pain

```python
get_pain(days: int=30, area: Optional[str]=None) -> list[dict]
```

The pains of the last days, perhaps only in one place.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``30``.
- `area` (`Optional[str]`): Only pain in this part of the body. Optional.

**Returns**

- `list[dict]`: The pains of the last days, perhaps only in one place.

### ApolloDB.from_device

```python
from_device(device: str, name: str, what: str, value: float, day: str) -> str
```

Keep a day's figure from a phone or watch. Sending the same day again corrects it instead of adding to it.

**Arguments**

- `device` (`str`): The device's id.
- `name` (`str`): Its name, for the note.
- `what` (`str`): ``sleep_hours``, ``weight_kg``, ``workout_minutes`` or ``water_ml``.
- `value` (`float`): The figure.
- `day` (`str`): The day, as YYYY-MM-DD.

**Returns**

- `str`: ``inserted``, ``updated``, ``unchanged`` or ``ignored``.

### ApolloDB.upsert_steps

```python
upsert_steps(day: str, steps: int, source: Optional[str]=None) -> str
```

Insert or replace one day's steps. Returns inserted/updated/unchanged
so re-importing the same file is idempotent and reports honestly.

**Arguments**

- `day` (`str`): The day to use.
- `steps` (`int`): How many steps you walked.
- `source` (`Optional[str]`): Where the data came from. Optional.

**Returns**

- `str`: The text.

### ApolloDB.get_steps

```python
get_steps(days: int=30) -> list[dict]
```

The steps of each of the last days.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``30``.

**Returns**

- `list[dict]`: The steps of each of the last days.

### ApolloDB.get_state

```python
get_state(key: str) -> Optional[str]
```

Read a note that Apollo left for himself, such as when he last reminded you.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[str]`: A note that Apollo left for himself.

### ApolloDB.set_state

```python
set_state(key: str, value: str) -> None
```

Leave a note, such as when Apollo last reminded you.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.
