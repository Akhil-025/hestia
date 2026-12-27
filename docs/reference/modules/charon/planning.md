# modules/charon/planning.py

[Source](../../../../modules/charon/planning.py) · [Index](../../README.md)

Trips, the plan for each day, facts about places, and who comes along.

## Planning

```python
class Planning(Shared)
```

Trips, itineraries, destinations and companions.

### Planning._do_trip

```python
_do_trip(req: Request) -> dict
```

Create or change a trip.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If a date or stop isn't there.

### Planning._create

```python
_create(a: dict) -> dict
```

Start a trip.

**Arguments**

- `a` (`dict`): What was said.

**Returns**

- `dict`: The reply.

### Planning._move

```python
_move(t: dict, ds: list[date]) -> dict
```

Give a trip new dates and shift its day plan along.

**Arguments**

- `t` (`dict`): The trip.
- `ds` (`list[date]`): New first day, and last day when given.

**Returns**

- `dict`: The reply.

### Planning._optimise

```python
_optimise(t: dict) -> dict
```

Put a trip's stops in the shortest order, starting from where you live when that is known.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `dict`: The new route.

### Planning._do_trips

```python
_do_trips(req: Request) -> dict
```

List trips.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The list.

### Planning._do_itinerary

```python
_do_itinerary(req: Request) -> dict
```

Plan, change, show or export the days of a trip.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If the day or the activity isn't in the trip.

### Planning._auto

```python
_auto(t: dict) -> dict
```

Fill the free days of a trip with sights, area by area.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `dict`: The plan.

### Planning._days

```python
_days(t: dict) -> list[tuple[str, list[str]]]
```

Everything on each day of a trip, in order: bookings and plans.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `list[tuple[str, list[str]]]`: ISO day and its lines.

### Planning._show_days

```python
_show_days(t: dict, a: dict) -> dict
```

The plan of a trip, or of one day.

**Arguments**

- `t` (`dict`): The trip.
- `a` (`dict`): ``day`` or ``y`` for one day.

**Returns**

- `dict`: The plan.

### Planning._export

```python
_export(t: dict) -> dict
```

Save a trip as a page and a calendar file that work without internet.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `dict`: Where the files are.

### Planning._do_destination

```python
_do_destination(req: Request) -> dict
```

Answer about a place, from public sources.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The answer.

### Planning._safety

```python
_safety(x: str) -> dict
```

What the UK government says about safety in a country.

**Arguments**

- `x` (`str`): The country or a place in it.

**Returns**

- `dict`: The advice.

### Planning._season

```python
_season(a: dict) -> dict
```

The best months for a place, or good places for a month.

**Arguments**

- `a` (`dict`): ``x`` for a place, or ``month``.

**Returns**

- `dict`: The answer.

**Raises**

- `ValueError`: If the month doesn't exist.

### Planning._weather

```python
_weather(a: dict) -> dict
```

The weather on a trip or in a month: a forecast when near, else what is usual.

**Arguments**

- `a` (`dict`): ``x`` and ``month``, or ``trip``.

**Returns**

- `dict`: The weather, and what to pack.

**Raises**

- `ValueError`: If the trip has no dates.

### Planning._join

```python
_join(t: dict, names: list[str]) -> dict
```

Add people to a trip.

**Arguments**

- `t` (`dict`): The trip.
- `names` (`list[str]`): The people.

**Returns**

- `dict`: The reply.

### Planning._do_companion

```python
_do_companion(req: Request) -> dict
```

Look after the people you travel with.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### Planning._visa_line

```python
_visa_line(country: str) -> str
```

The visa rule for a country; ``papers.py`` has the real one.

**Arguments**

- `country` (`str`): The name of the country.

**Returns**

- `str`: The sentence.

### Planning._paper_problems

```python
_paper_problems(t: dict) -> list[str]
```

Papers that won't do for a trip; ``papers.py`` has the real one.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `list[str]`: One warning per problem.
