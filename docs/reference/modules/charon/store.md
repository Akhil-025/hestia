# modules/charon/store.py

[Source](../../../../modules/charon/store.py) · [Index](../../README.md)

Your trips: plans, bookings, documents, companions, loyalty accounts and what each trip cost. Lives at
``data/charon/charon.db``. Passport, membership and booking numbers are encrypted when ``security.encrypt_at_rest`` is on.

## TripStore

```python
class TripStore
```

SQLite store for travel.

### TripStore.__init__

```python
__init__(path: str=':memory:') -> None
```

Open or create the store.

**Arguments**

- `path` (`str`): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.

### TripStore._pack

```python
_pack(table: str, fields: dict) -> dict
```

Put values in the form they are stored in.

**Arguments**

- `table` (`str`): The name of the table.
- `fields` (`dict`): The values.

**Returns**

- `dict`: The stored values.

### TripStore.add

```python
add(table: str, **fields: Any) -> int
```

Add a row.

**Arguments**

- `table` (`str`): One of the store's tables.
- `**fields` (`Any`): Its values.

**Returns**

- `int`: Its id.

### TripStore.set

```python
set(table: str, id: int, **fields: Any) -> None
```

Change a row.

**Arguments**

- `table` (`str`): The name of the table.
- `id` (`int`): The row.
- `**fields` (`Any`): New values.

### TripStore.rows

```python
rows(table: str, order: str='id', **where: Any) -> list[dict]
```

Read rows.

**Arguments**

- `table` (`str`): The name of the table.
- `order` (`str`): Column to sort by. Defaults to ``'id'``.
- `**where` (`Any`): Columns that must have these values.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### TripStore.drop

```python
drop(table: str, id: Any, key: str='id') -> int
```

Delete rows.

**Arguments**

- `table` (`str`): The name of the table.
- `id` (`Any`): The value to match.
- `key` (`str`): The column to match. Defaults to ``'id'``.

**Returns**

- `int`: How many went.

### TripStore.drop_trip

```python
drop_trip(trip: int) -> None
```

Delete a trip with everything planned in it. Documents and expenses' owners stay.

**Arguments**

- `trip` (`int`): The number of the trip.

### TripStore.travellers

```python
travellers(trip: int) -> list[str]
```

Who comes along on a trip, besides you.

**Arguments**

- `trip` (`int`): The number of the trip.

**Returns**

- `list[str]`: Names.

### TripStore.add_traveller

```python
add_traveller(trip: int, name: str) -> None
```

Add someone to a trip.

**Arguments**

- `trip` (`int`): The number of the trip.
- `name` (`str`): The person.

### TripStore.companion

```python
companion(name: str, **fields: str) -> dict
```

A travel companion's profile, created or changed.

**Arguments**

- `name` (`str`): The person.
- `**fields` (`str`): Any of ``relation``, ``emergency``, ``diet`` and ``needs``.

**Returns**

- `dict`: The profile.

### TripStore.companions

```python
companions() -> list[dict]
```

Everyone you travel with.

**Returns**

- `list[dict]`: The profiles.

### TripStore.preference

```python
preference(key: str, value: Optional[str]=None) -> str
```

Read or set a preference.

**Arguments**

- `key` (`str`): Such as ``seat``.
- `value` (`Optional[str]`): The new value; only read when omitted. Optional.

**Returns**

- `str`: The value, or empty.

### TripStore.preferences

```python
preferences() -> dict[str, str]
```

All preferences.

**Returns**

- `dict[str, str]`: Name -> value.

### TripStore.cached

```python
cached(key: str) -> Optional[tuple[float, Any]]
```

Something looked up earlier.

**Arguments**

- `key` (`str`): What.

**Returns**

- `Optional[tuple[float, Any]]`: When, and the answer; None if never.

### TripStore.cache

```python
cache(key: str, body: Any) -> None
```

Keep something looked up, so it also works offline later.

**Arguments**

- `key` (`str`): What.
- `body` (`Any`): The answer.
