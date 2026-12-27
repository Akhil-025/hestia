# modules/charon/base.py

[Source](../../../../modules/charon/base.py) · [Index](../../README.md)

What every part of Charon shares: finding the trip or booking you mean, places, money and wording.

## ok

```python
ok(text: str, **data: Any) -> dict
```

A reply.

**Arguments**

- `text` (`str`): What to say.
- `**data` (`Any`): Structured details.

**Returns**

- `dict`: The response envelope.

## join

```python
join(names: list[str]) -> str
```

Names in a sentence.

**Arguments**

- `names` (`list[str]`): The names.

**Returns**

- `str`: Such as ``A, B and C``.

## span

```python
span(minutes: float) -> str
```

A duration in words.

**Arguments**

- `minutes` (`float`): How many minutes.

**Returns**

- `str`: Such as ``2 h 15 min``.

## need

```python
need(question: str, sentence: str) -> dict
```

Ask for one missing thing; the next message fills it in.

**Arguments**

- `question` (`str`): What to ask.
- `sentence` (`str`): The request to run then, with ``{}`` for the answer.

**Returns**

- `dict`: The question.

## Shared

```python
class Shared
```

Lookups used by all of Charon's parts.

### Shared.currency

```python
currency() -> str
```

Your own currency.

**Returns**

- `str`: Its code.

### Shared.home_country

```python
home_country() -> str
```

The country you live in.

**Returns**

- `str`: Its name.

### Shared.home_city

```python
home_city() -> str
```

Where your trips start.

**Returns**

- `str`: The city, or empty.

### Shared._today

```python
_today() -> date
```

Today's date.

**Returns**

- `date`: The day.

### Shared._trips

```python
_trips() -> list[dict]
```

Every trip, with its state worked out from the dates.

**Returns**

- `list[dict]`: The trips, earliest first; trips without dates last.

### Shared._maybe_trip

```python
_maybe_trip() -> Optional[dict]
```

The trip under way, the one last talked about, or the next one.

**Returns**

- `Optional[dict]`: The trip, or None.

### Shared._trip

```python
_trip(name: str='') -> dict
```

The trip some words mean; without a name, the one meant by the context.

**Arguments**

- `name` (`str`): Words from its name or a stop. Defaults to ``''``.

**Returns**

- `dict`: The trip some words mean; without a name, the one meant by the context.

**Raises**

- `ValueError`: If there is none.

### Shared._place

```python
_place(name: str) -> dict
```

Where a place is.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `dict`: Where a place is.

**Raises**

- `ValueError`: If there is no such place.

### Shared._country

```python
_country(name: str) -> str
```

A country, from its name or a place in it.

**Arguments**

- `name` (`str`): The words.

**Returns**

- `str`: The country's name.

### Shared._quiet_country

```python
_quiet_country(name: str) -> str
```

A place's country, or nothing when offline.

**Arguments**

- `name` (`str`): The place.

**Returns**

- `str`: A place's country, or nothing when offline.

### Shared._quiet_advice

```python
_quiet_advice(country: str) -> Optional[dict]
```

Travel advice, or nothing when offline.

**Arguments**

- `country` (`str`): The name of the country.

**Returns**

- `Optional[dict]`: Travel advice, or nothing when offline. None if ``LookupFailed`` is
  caught.

### Shared._abroad

```python
_abroad(t: dict) -> list[str]
```

The foreign countries on a trip.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `list[str]`: Their names, in order.

### Shared._money

```python
_money(amount: float, currency: str='') -> str
```

An amount to show.

**Arguments**

- `amount` (`float`): How much.
- `currency` (`str`): Its code; your own when empty. Defaults to ``''``.

**Returns**

- `str`: Such as ``₹5,400``.

### Shared._home

```python
_home(amount: float, currency: str) -> Optional[float]
```

An amount in your own currency.

**Arguments**

- `amount` (`float`): How much.
- `currency` (`str`): Its code.

**Returns**

- `Optional[float]`: The amount, or None when no rate is available.

### Shared._bookings

```python
_bookings(**where: Any) -> list[dict]
```

Bookings, earliest first.

**Arguments**

- `**where` (`Any`): Columns that must have these values.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### Shared._short

```python
_short(b: dict) -> str
```

A booking in a few words.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `str`: Such as ``flight AI 542 to Goa on Sun 3 Jan, 06:40``.

### Shared._long

```python
_long(b: dict) -> str
```

A booking with everything known about it.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `str`: One line.

### Shared._find

```python
_find(a: dict, live: bool=True, first: bool=False) -> dict
```

The booking some words mean.

**Arguments**

- `a` (`dict`): ``id``, ``n`` (number), ``k`` (kind) and ``to``.
- `live` (`bool`): Prefer bookings that still stand. Defaults to ``True``.
- `first` (`bool`): Take the next one when several fit, instead of asking. Defaults to ``False``.

**Returns**

- `dict`: The booking.

**Raises**

- `ValueError`: If there is none, or several fit.

### Shared._note

```python
_note(b: dict, what: str, **fields: Any) -> dict
```

Change a booking and keep a line about it in its history.

**Arguments**

- `b` (`dict`): The booking.
- `what` (`str`): What happened.
- `**fields` (`Any`): New values.

**Returns**

- `dict`: The booking as it is now.

### Shared._next_leg

```python
_next_leg(b: dict) -> Optional[tuple[dict, float]]
```

The next journey after a booking, when it follows within sixteen hours.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `Optional[tuple[dict, float]]`: The next booking and the minutes between them, delays included; None when
  there is none or a time is missing.

### Shared._tight

```python
_tight(b: dict) -> str
```

A warning when the connection before or after a booking is too short.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `str`: The warning, or empty.

### Shared._alternatives

```python
_alternatives(b: dict) -> str
```

Other ways to make a journey, on its day or today.

**Arguments**

- `b` (`dict`): The booking.

**Returns**

- `str`: One link for each kind of transport.
