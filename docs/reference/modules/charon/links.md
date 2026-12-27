# modules/charon/links.py

[Source](../../../../modules/charon/links.py) · [Index](../../README.md)

Links that open a booking site with your journey already filled in. Charon never books or pays: you do that on the
site, then tell it what you booked.

## options

```python
options(kind: str, origin: str='', dest: str='', start: str='', end: str='', people: int=1, cabin: str='', india: bool=True) -> list[tuple[str, str]]
```

Where to look for something.

**Arguments**

- `kind` (`str`): A kind of booking.
- `origin` (`str`): From. Defaults to ``''``.
- `dest` (`str`): To, or where to stay. Defaults to ``''``.
- `start` (`str`): First ISO day. Defaults to ``''``.
- `end` (`str`): Last ISO day. Defaults to ``''``.
- `people` (`int`): Travellers. Defaults to ``1``.
- `cabin` (`str`): Preferred cabin. Defaults to ``''``.
- `india` (`bool`): Whether to add Indian sites. Defaults to ``True``.

**Returns**

- `list[tuple[str, str]]`: Site name and address.

## checkin

```python
checkin(provider: str, number: str) -> str
```

Where to check in for a flight.

**Arguments**

- `provider` (`str`): The airline's name.
- `number` (`str`): The flight number.

**Returns**

- `str`: The airline's page when known, else a search.
