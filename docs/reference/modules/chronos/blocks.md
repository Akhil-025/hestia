# modules/chronos/blocks.py

[Source](../../../../modules/chronos/blocks.py) · [Index](../../README.md)

Time blocks: time you set aside for something ("block 2 to 4 tomorrow for
thesis writing"). They show in your agenda, count as busy when looking for
free time, and Chronos checks in when one ends ("done, or want more
time?").

Backward planning works from a deadline: "I need 6 hours for the report
before Friday" becomes blocks placed in your free time, latest first, so the
work sits as close to the deadline as it can without running into it, and
nothing lands on top of what is already booked.

Kept in the ``time_blocks`` table of Chronos's database.

## Busy

```python
class Busy
```

A busy stretch, shaped like an agenda item for ``clock.free_slots``.

## TimeBlocks

```python
class TimeBlocks
```

SQLite store of time blocks.

### TimeBlocks.__init__

```python
__init__(db_path: str | Path) -> None
```

Open (and create) the table.

**Arguments**

- `db_path` (`str | Path`): Chronos's database file, or ``:memory:``.

### TimeBlocks.add

```python
add(title: str, start: datetime, end: datetime, plan: str='') -> int
```

Add a block.

**Arguments**

- `title` (`str`): What the time is for.
- `start` (`datetime`): Start (aware).
- `end` (`datetime`): End (aware).
- `plan` (`str`): Name of the backward plan it belongs to. Defaults to ``''``.

**Returns**

- `int`: The block id.

**Raises**

- `ValueError`: When the end is not after the start.

### TimeBlocks.get

```python
get(block_id: int) -> Optional[dict]
```

Return one block.

**Arguments**

- `block_id` (`int`): Its id.

**Returns**

- `Optional[dict]`: The block, or None.

### TimeBlocks.between

```python
between(start: datetime, end: datetime, status: Optional[str]='planned') -> list[dict]
```

Blocks overlapping [start, end), earliest first.

**Arguments**

- `start` (`datetime`): From.
- `end` (`datetime`): The end of the time.
- `status` (`Optional[str]`): Only this status; None for all. Defaults to ``'planned'``.

**Returns**

- `list[dict]`: Blocks.

### TimeBlocks.busy_for

```python
busy_for(day: date, tz: Any) -> list[Busy]
```

Planned blocks on *day*, as busy stretches.

**Arguments**

- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone.

**Returns**

- `list[Busy]`: Busy stretches.

### TimeBlocks.agenda_items

```python
agenda_items(day: date, tz: Any) -> list[Any]
```

Planned blocks on *day* as agenda items.

**Arguments**

- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone.

**Returns**

- `list[Any]`: ``AgendaItem`` objects with source ``block``.

### TimeBlocks.set_status

```python
set_status(block_id: int, status: str) -> bool
```

Mark a block done or cancelled.

**Arguments**

- `block_id` (`int`): Its id.
- `status` (`str`): One of ``STATUSES``.

**Returns**

- `bool`: True when a block was changed.

### TimeBlocks.extend

```python
extend(block_id: int, minutes: int) -> Optional[dict]
```

Move a block's end later.

**Arguments**

- `block_id` (`int`): Its id.
- `minutes` (`int`): How much longer.

**Returns**

- `Optional[dict]`: The block, or None.

### TimeBlocks.just_ended

```python
just_ended(now: datetime, within_minutes: int=30) -> list[dict]
```

Planned blocks that ended in the last *within_minutes* and haven't been checked in on.

**Arguments**

- `now` (`datetime`): Now (aware).
- `within_minutes` (`int`): How recent. Defaults to ``30``.

**Returns**

- `list[dict]`: Blocks.

### TimeBlocks.mark_checked_in

```python
mark_checked_in(block_id: int) -> None
```

Remember that Chronos asked about this block.

**Arguments**

- `block_id` (`int`): Its id.

### TimeBlocks.latest_today

```python
latest_today(now: datetime) -> Optional[dict]
```

The block that ended most recently today, or is running now.

**Arguments**

- `now` (`datetime`): Now (aware).

**Returns**

- `Optional[dict]`: The block, or None.

## _row

```python
_row(r: sqlite3.Row) -> dict
```

Convert a row, parsing its times.

**Arguments**

- `r` (`sqlite3.Row`): The row.

**Returns**

- `dict`: The block.

## plan_backward

```python
plan_backward(total_minutes: int, deadline: datetime, now: datetime, busy_for: Callable[[date], Iterable[Any]], tz: Any, *, chunk_minutes: int=90, min_minutes: int=30, window: tuple[int, int]=(9, 21), max_per_day_minutes: int=180) -> tuple[list[tuple[datetime, datetime]], int]
```

Place *total_minutes* of work in free time before *deadline*, latest first.

**Arguments**

- `total_minutes` (`int`): How much work.
- `deadline` (`datetime`): When it must be done (aware).
- `now` (`datetime`): Now (aware); nothing is placed before it.
- `busy_for` (`Callable[[date], Iterable[Any]]`): Busy items for a day (agenda items and blocks).
- `tz` (`Any`): Time zone.
- `chunk_minutes` (`int`): Longest single block. Defaults to ``90``.
- `min_minutes` (`int`): Shortest block worth making. Defaults to ``30``.
- `window` (`tuple[int, int]`): Working hours. Defaults to ``(9, 21)``.
- `max_per_day_minutes` (`int`): Most work placed on one day, so it spreads out. Defaults to ``180``.

**Returns**

- `tuple[list[tuple[datetime, datetime]], int]`: The blocks (earliest first) and the minutes that didn't fit.

## next_free_start

```python
next_free_start(busy: Iterable[Any], now: datetime, tz: Any, min_minutes: int=15, window: tuple[int, int]=(8, 22)) -> Optional[datetime]
```

The start of the next free stretch today (for "snooze until I'm free").

**Arguments**

- `busy` (`Iterable[Any]`): Today's busy items.
- `now` (`datetime`): Now (aware).
- `tz` (`Any`): Time zone.
- `min_minutes` (`int`): Shortest gap that counts. Defaults to ``15``.
- `window` (`tuple[int, int]`): Hours to look in. Defaults to ``(8, 22)``.

**Returns**

- `Optional[datetime]`: When you are next free, or None when nothing is free today.
