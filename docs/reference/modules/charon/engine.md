# modules/charon/engine.py

[Source](../../../../modules/charon/engine.py) · [Index](../../README.md)

Charon looks after your trips from the first idea to the last refund: where and when, who comes, what is booked, what
to do each day, which papers you need, what it costs, and what to do when something is cancelled.

* It never books, pays or cancels with a company. It opens the right site with your journey filled in, and keeps track
  of what you booked there.
* Facts about places come from public sources (``info.py``), are named with their source, and are kept for offline use.
  Entry rules change, so it says when it looked and to check with the embassy.
* In the background it looks ahead: papers that run out, check-in that opens, refunds that are late, flights that are
  delayed, travel advice that changed.

## CharonEngine

```python
class CharonEngine(Papers, Planning, Bookings, BaseModule)
```

The travel module.

### CharonEngine.__init__

```python
__init__(store: Optional[TripStore]=None, info: Optional[Info]=None, config: Optional[dict]=None, clock: Callable[[], datetime]=datetime.now, convert: Optional[Callable[[float, str, str], float]]=None, drive: Any=None) -> None
```

Create the module.

**Arguments**

- `store` (`Optional[TripStore]`): Your trips; in memory when omitted. Optional.
- `info` (`Optional[Info]`): Looks up facts about places. Optional.
- `config` (`Optional[dict]`): The ``charon`` settings. Optional.
- `clock` (`Callable[[], datetime]`): The time now; for tests. Defaults to ``datetime.now``.
- `convert` (`Optional[Callable[[float, str, str], float]]`): Converts money; the shared rate service when omitted. Optional.
- `drive` (`Any`): Estimates driving time (``core.travel_time``). Optional.

### CharonEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Whether this module has the intent.

**Arguments**

- `intent` (`str`): Intent name, with or without the ``charon_`` prefix.

**Returns**

- `bool`: True if so.

### CharonEngine.query_itinerary_constraints

```python
query_itinerary_constraints(params: dict) -> dict
```

Times when you are travelling, without booking or document numbers.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### CharonEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer a request.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): ``raw_query``, or a half-finished request and the ``answer`` to the question it raised.
- `context` (`dict`): Conversation context, unused.

**Returns**

- `dict`: The response envelope.

### CharonEngine._tell

```python
_tell(key: str, text: str, urgency: str='normal') -> int
```

Alert you once about something.

**Arguments**

- `key` (`str`): What it is; the same key is told only once, also after a restart.
- `text` (`str`): The message.
- `urgency` (`str`): ``normal`` or ``high``. Defaults to ``'normal'``.

**Returns**

- `int`: 1 if you were told, 0 if you had been before.

### CharonEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Look ahead. One part failing doesn't stop the others.

**Returns**

- `int`: How many alerts were raised.

### CharonEngine._watch_papers

```python
_watch_papers() -> int
```

Papers that run out soon: a passport nine months ahead, because many countries want six months left.

**Returns**

- `int`: Alerts raised.

### CharonEngine._watch_trips

```python
_watch_trips() -> int
```

Trips about to start, papers that won't do for them, and changed travel advice.

**Returns**

- `int`: Alerts raised.

### CharonEngine._watch_bookings

```python
_watch_bookings() -> int
```

Late refunds, open check-ins and today's flights.

**Returns**

- `int`: Alerts raised.

### CharonEngine._watch_flight

```python
_watch_flight(b: dict, now: datetime) -> int
```

Look a flight up at most once an hour, and alert when it seems late or cancelled.

**Arguments**

- `b` (`dict`): The booking.
- `now` (`datetime`): The time.

**Returns**

- `int`: 1 if you were told.

### CharonEngine._watch_points

```python
_watch_points() -> int
```

Loyalty points that run out within two months.

**Returns**

- `int`: Alerts raised.
