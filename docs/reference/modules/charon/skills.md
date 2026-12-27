# modules/charon/skills.py

[Source](../../../../modules/charon/skills.py) · [Index](../../README.md)

Charon's deeper planning: the best dates for a trip, weighing the weather against days of leave and what else is
going on, and a plan that shifts your body clock before a long flight.

## window

```python
window(text: str, today: date) -> tuple[date, date]
```

The period to look in.

**Arguments**

- `text` (`str`): Such as "between January and March" or "in February".
- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[date, date]`: First and last day; the next year when no month is named.

## blend

```python
blend(climate: dict[str, dict], d: date) -> dict[str, float]
```

Usual weather on a date, between the middles of two months.

**Arguments**

- `climate` (`dict[str, dict]`): The months.
- `d` (`date`): The date.

**Returns**

- `dict[str, float]`: ``high``, ``low``, ``rain`` and ``wet``.

## best_dates

```python
best_dates(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

The best stretches for a trip: pleasant weather, few days of leave, nothing else in the way.

Say, for example: "when should I go to Goa for 5 days between January and March".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``x`` the place, ``n`` and ``u`` the length, ``when`` the period.

**Returns**

- `tuple[str, dict]`: Three suggestions.

## shift_plan

```python
shift_plan(hours: float, wake: int, bed: int, days: int) -> list[dict]
```

Daily bed, wake and light times that move the body clock towards a new time zone.

**Arguments**

- `hours` (`float`): Time difference; positive is east (earlier).
- `wake` (`int`): Usual waking time in minutes, at home.
- `bed` (`int`): Usual bedtime in minutes, at home.
- `days` (`int`): Days before the flight to begin.

**Returns**

- `list[dict]`: For each day before leaving: ``bed``, ``wake``, ``light`` and ``dark`` as minutes, and ``moved`` hours.

## jet_lag

```python
jet_lag(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

When to sleep and see light before and after a long flight.

Say, for example: "make me a jet lag plan for New York on 3 May".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``x`` the place and ``when`` the day.

**Returns**

- `tuple[str, dict]`: The plan.
