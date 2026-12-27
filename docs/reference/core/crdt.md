# core/crdt.py

[Source](../../../core/crdt.py) · [Index](../README.md)

A list that several devices can change at the same time, also offline, and that ends up the same everywhere without asking
a server who was first (a last-writer-wins map with version vectors).

Every change carries a stamp: the time, a counter and the device. The later stamp wins, for each field on its own. A change
also says which stamp it was made on; when two people changed the same text without seeing each other's change, the text
that loses is kept beside the winner under ``other`` instead of disappearing. ``static/board.js`` follows the same rules.

## read

```python
read(stamp: str) -> Stamp
```

A stamp in parts.

**Arguments**

- `stamp` (`str`): ``time-counter-device``.

**Returns**

- `Stamp`: Comparable parts.

## Board

```python
class Board
```

One device's copy.

### Board.__init__

```python
__init__(device: str, rows: Iterable[dict]=(), clock: Callable[[], float]=time.time) -> None
```

Load a copy.

**Arguments**

- `device` (`str`): Its name, unique among the devices.
- `rows` (`Iterable[dict]`): Changes known already. Optional.
- `clock` (`Callable[[], float]`): The time. Defaults to the system's.

### Board._stamp

```python
_stamp() -> str
```

A stamp later than every stamp seen, even if this device's clock is slow.

**Returns**

- `str`: A stamp later than every stamp seen, even if this device's clock is slow.

### Board.set

```python
set(item: str, field: str, value: Any) -> dict
```

Change a field.

**Arguments**

- `item` (`str`): The mark of the entry.
- `field` (`str`): The field; ``gone`` set to true deletes the item.
- `value` (`Any`): Its value.

**Returns**

- `dict`: The change, to send to the others.

### Board.merge

```python
merge(rows: Iterable[dict]) -> int
```

Take in changes; the order and repeats don't matter.

**Arguments**

- `rows` (`Iterable[dict]`): The changes.

**Returns**

- `int`: How many fields changed here.

### Board._apart

```python
_apart(win: dict, lose: dict) -> bool
```

Whether two changes were made without knowing each other.

**Arguments**

- `win` (`dict`): The later change.
- `lose` (`dict`): The earlier one.

**Returns**

- `bool`: True when the later one was made on something older than the earlier one.

### Board.seen

```python
seen() -> dict[str, str]
```

The newest stamp known from each device (the version vector).

**Returns**

- `dict[str, str]`: Device to stamp.

### Board.since

```python
since(seen: dict[str, str]) -> list[dict]
```

What another copy doesn't have yet.

**Arguments**

- `seen` (`dict[str, str]`): Its version vector.

**Returns**

- `list[dict]`: The changes.

### Board.items

```python
items() -> list[dict]
```

The list as you see it.

**Returns**

- `list[dict]`: Items that weren't deleted, oldest first.
