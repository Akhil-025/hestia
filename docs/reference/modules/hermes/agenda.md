# modules/hermes/agenda.py

[Source](../../../../modules/hermes/agenda.py) · [Index](../../README.md)

Hestia's own calendar, kept on this computer, so that appointments work without any account. It can also show calendars that others
publish as a link (an iCal address of Google, Outlook, Apple or a college); those are read, never changed.

## _unfold

```python
_unfold(text: str) -> list[str]
```

The lines of a calendar file.

**Arguments**

- `text` (`str`): The file.

**Returns**

- `list[str]`: Whole lines.

## _clean

```python
_clean(v: str) -> str
```

A text value without its escapes.

**Arguments**

- `v` (`str`): The value.

**Returns**

- `str`: The words.

## _time

```python
_time(v: str, params: str, tz: Any) -> Any
```

A time of a calendar file.

**Arguments**

- `v` (`str`): Such as ``20270202T150000Z``.
- `params` (`str`): Such as ``TZID=Asia/Kolkata``.
- `tz` (`Any`): Your time zone, when none is given.

**Returns**

- `Any`: A time with its zone, or a date for a whole day.

## parse

```python
parse(text: str, tz: Any) -> list[dict]
```

The appointments of a calendar file.

**Arguments**

- `text` (`str`): The file.
- `tz` (`Any`): Your time zone.

**Returns**

- `list[dict]`: ``uid``, ``title``, ``start``, ``end``, ``location``, ``notes``, ``rule``, ``without`` and ``instead``.

## occurrences

```python
occurrences(rows: list[dict], start: datetime, end: datetime, tz: Any) -> Iterator[tuple[dict, Any, Any]]
```

When appointments take place within a time, repeated ones each time.

**Arguments**

- `rows` (`list[dict]`): From ``parse``.
- `start` (`datetime`): From.
- `end` (`datetime`): To.
- `tz` (`Any`): Your time zone.

**Yields**

- `tuple[dict, Any, Any]`: The appointment, its start and its end.

## Agenda

```python
class Agenda
```

Your appointments on this computer, and calendars behind links.

### Agenda.__init__

```python
__init__(path: str='data/hermes/agenda.db', tz: str='Asia/Kolkata', links: Optional[dict[str, str]]=None, fetch: Optional[Callable[[str], str]]=None) -> None
```

Open the calendar.

**Arguments**

- `path` (`str`): The file. Defaults to ``'data/hermes/agenda.db'``.
- `tz` (`str`): Your time zone. Defaults to ``'Asia/Kolkata'``.
- `links` (`Optional[dict[str, str]]`): Name to iCal address. Optional.
- `fetch` (`Optional[Callable[[str], str]]`): Gets an address. Optional.

### Agenda._db

```python
_db() -> sqlite3.Connection
```

The file.

**Returns**

- `sqlite3.Connection`: A new connection.

### Agenda._own

```python
_own() -> list[dict]
```

Your own appointments in the form of ``parse``.

**Returns**

- `list[dict]`: All of them.

### Agenda._linked

```python
_linked() -> list[tuple[str, dict]]
```

Appointments behind your links, fetched at most every ten minutes.

**Returns**

- `list[tuple[str, dict]]`: The calendar's name and the appointment.

### Agenda.between

```python
between(start: datetime, end: datetime, most: int=50) -> list[CalendarEvent]
```

What takes place within a time.

**Arguments**

- `start` (`datetime`): From.
- `end` (`datetime`): To.
- `most` (`int`): How many at most. Defaults to ``50``.

**Returns**

- `list[CalendarEvent]`: The soonest first.

### Agenda.add

```python
add(title: str, start: Any, end: Any, location: str='', notes: str='', rule: str='', waiting: bool=False) -> str
```

Write an appointment down.

**Arguments**

- `title` (`str`): What.
- `start` (`Any`): From; a date for a whole day.
- `end` (`Any`): To.
- `location` (`str`): Where. Defaults to ``''``.
- `notes` (`str`): More words. Defaults to ``''``.
- `rule` (`str`): How it repeats, in the form of calendar files. Defaults to ``''``.
- `waiting` (`bool`): Whether it should go to Google once that works again. Defaults to ``False``.

**Returns**

- `str`: Its id.

### Agenda.drop

```python
drop(event_id: str, all_times: bool=False) -> bool
```

Take an appointment out; of a repeated one only that time.

**Arguments**

- `event_id` (`str`): From ``between``.
- `all_times` (`bool`): Every time of a repeated one. Defaults to ``False``.

**Returns**

- `bool`: Whether it was there.

**Raises**

- `PostError`: For a calendar that is only read.

### Agenda.waiting

```python
waiting() -> list[dict]
```

Appointments that Google hasn't got yet.

**Returns**

- `list[dict]`: In the form of ``parse``.

## _get

```python
_get(url: str) -> str
```

Fetch a calendar.

**Arguments**

- `url` (`str`): Its address; ``webcal`` counts as ``https``.

**Returns**

- `str`: The file.

**Raises**

- `PostError`: When it isn't a calendar.
