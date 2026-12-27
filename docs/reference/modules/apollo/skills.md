# modules/apollo/skills.py

[Source](../../../../modules/apollo/skills.py) · [Index](../../README.md)

Apollo's deeper readings: how ready you are today, whether your training is building up too fast, and a training plan
that starts from what you really do. They describe your own logs; they don't diagnose anything.

## loads

```python
loads(workouts: list[dict], today: date, days: int=84) -> list[float]
```

Training load for each day.

**Arguments**

- `workouts` (`list[dict]`): Logged workouts.
- `today` (`date`): The day that counts as today.
- `days` (`int`): How far back. Defaults to ``84``.

**Returns**

- `list[float]`: Minutes times effort, oldest first, ending today.

## form

```python
form(load: list[float]) -> dict[str, float]
```

Fitness and tiredness from the load of past days.

**Arguments**

- `load` (`list[float]`): Daily load, oldest first.

**Returns**

- `dict[str, float]`: ``fitness`` (42-day average), ``tired`` (7-day average), ``ratio`` and ``week`` (the last 7 days together).

## training_load

```python
training_load(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether your training is steady, growing safely, or jumping.

Say, for example: "am I training too much".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The reading.

## _against

```python
_against(value: float, usual: list[float], better_up: bool=True) -> Optional[float]
```

Where a value stands against your own usual ones.

**Arguments**

- `value` (`float`): Today's.
- `usual` (`list[float]`): Earlier ones.
- `better_up` (`bool`): Whether more is better. Defaults to ``True``.

**Returns**

- `Optional[float]`: From 0 to 100, with 65 for a usual day; None with fewer than five earlier values.

## readiness

```python
readiness(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How ready you are for a demanding day, compared with your own usual.

Say, for example: "how ready am I today" or "should I run today".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: A score from 0 to 100 and its reasons.

## training_plan

```python
training_plan(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Weeks of training that grow from what you do now, with easier weeks and a taper.

Say, for example: "make me an 8 week running plan".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``weeks``, ``sport``, ``aim`` and ``when``.

**Returns**

- `tuple[str, dict]`: Weeks of training that grow from what you do now, with easier weeks and a
  taper.
