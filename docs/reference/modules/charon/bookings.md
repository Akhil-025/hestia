# modules/charon/bookings.py

[Source](../../../../modules/charon/bookings.py) · [Index](../../README.md)

Bookings from the search to the refund, and help when something is late, cancelled, missed or lost.

## Bookings

```python
class Bookings(Shared)
```

Searching, booking records and disruptions.

### Bookings._trip_for

```python
_trip_for(day: str, place: str) -> Optional[dict]
```

The trip a booking belongs to: one that goes there around that day, else one that covers the day.

**Arguments**

- `day` (`str`): ISO day.
- `place` (`str`): The destination.

**Returns**

- `Optional[dict]`: The trip a booking belongs to: one that goes there around that day, else
  one that covers the day.

### Bookings._do_booking

```python
_do_booking(req: Request) -> dict
```

Save or change a booking.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If a change has no new detail in it.

### Bookings._cancelled

```python
_cancelled(text: str) -> dict
```

The booking a refund is about: a cancelled one first.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `dict`: The booking.

### Bookings._add_booking

```python
_add_booking(a: dict) -> dict
```

Save a booking from your words or a pasted confirmation.

**Arguments**

- `a` (`dict`): What was said.

**Returns**

- `dict`: What was understood.

### Bookings._waited

```python
_waited(b: dict) -> int
```

How long a refund has been awaited.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `int`: Days since it was cancelled.

### Bookings._do_bookings

```python
_do_bookings(req: Request) -> dict
```

List bookings, refunds or check-in times.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The list.

### Bookings._checkin

```python
_checkin(req: Request, now: datetime) -> dict
```

When and where to check in.

**Arguments**

- `req` (`Request`): The request.
- `now` (`datetime`): The time.

**Returns**

- `dict`: The times.

### Bookings._do_search

```python
_do_search(req: Request) -> dict
```

Find ways to travel or places to stay, or compare what you saved.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: Links and estimates.

### Bookings._compare

```python
_compare(kind: str, t: dict) -> dict
```

The options you saved, cheapest first.

**Arguments**

- `kind` (`str`): Which kind.
- `t` (`dict`): The trip.

**Returns**

- `dict`: The comparison.

### Bookings._look_for

```python
_look_for(kind: str, x: str, cabin: str='') -> dict
```

Links to look for something, with your journey and preferences filled in.

**Arguments**

- `kind` (`str`): What.
- `x` (`str`): The rest of the request.
- `cabin` (`str`): The cabin you asked for; your usual one when empty. Defaults to ``''``.

**Returns**

- `dict`: The links.

### Bookings._ways

```python
_ways(a: str, b: str, by: str) -> dict
```

Ways to get from one place to another, with rough times.

**Arguments**

- `a` (`str`): From.
- `b` (`str`): The place you are going to.
- `by` (`str`): Only this way, or empty.

**Returns**

- `dict`: Ways to get from one place to another, with rough times.

### Bookings._rights

```python
_rights(b: dict) -> str
```

Where to ask for a refund or complain.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `str`: The advice.

### Bookings._do_disruption

```python
_do_disruption(req: Request) -> dict
```

Help when something is late, cancelled, missed or lost.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: What to do.

### Bookings._connections

```python
_connections() -> dict
```

Whether there is enough time between your coming journeys.

**Returns**

- `dict`: One line per connection.

### Bookings._late

```python
_late(b: dict, minutes: int) -> dict
```

Record a delay and see what it does to the rest of the journey.

**Arguments**

- `b` (`dict`): The booking.
- `minutes` (`int`): The delay.

**Returns**

- `dict`: What it means.

### Bookings._check_now

```python
_check_now(a: dict) -> dict
```

Look up the journeys of the next two days.

**Arguments**

- `a` (`dict`): ``k`` for one kind.

**Returns**

- `dict`: What was found.

### Bookings._emergency

```python
_emergency(a: dict, passport: bool) -> dict
```

Emergency numbers, the embassy, your contacts, and the fastest way out.

**Arguments**

- `a` (`dict`): ``x`` for where you are, ``to`` for where to go.
- `passport` (`bool`): Whether a passport is lost.

**Returns**

- `dict`: The help.
