# modules/hermes/workflows.py

[Source](../../../../modules/hermes/workflows.py) · [Index](../../README.md)

modules/hermes/workflows.py - email templates, follow-ups and meeting load

Three things Hermes keeps locally (``data/hermes/hermes.db``), none of which needs Google to work:

* **Templates**: reusable emails with ``{placeholders}`` ("Hi {name}, running {minutes} minutes late").
  ``fill_template`` fills what it can and lists what is still missing, instead of sending "{name}" to someone.
* **Follow-ups**: "remind me to follow up with Priya about the invoice in 3 days". When asked (or when the Hestia
  inbox is opened) Hermes looks in Gmail for a reply from that person since the follow-up was set; one that has been
  answered is closed automatically, one that is due and unanswered goes to the inbox.
* **Meeting load** (``meeting_load``): pure arithmetic over calendar events: hours in meetings against working
  hours, the busiest day, meeting-free days and the longest free block in working hours.

## HermesStore

```python
class HermesStore
```

Hermes store.

### HermesStore.__init__

```python
__init__(db_path: Optional[str | Path]=None) -> None
```

Initialise the ``HermesStore``.

**Arguments**

- `db_path` (`Optional[str | Path]`): Path of the SQLite database file. Optional.

### HermesStore.save_template

```python
save_template(name: str, body: str, subject: str='') -> bool
```

Save (or replace) a template. Returns True if it replaced one.

**Arguments**

- `name` (`str`): Name to use.
- `body` (`str`): Body text.
- `subject` (`str`): Subject line. Defaults to ``''``.

**Returns**

- `bool`: True if that was done, otherwise False.

### HermesStore.get_template

```python
get_template(name: str) -> Optional[dict]
```

Read an e-mail template.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: An e-mail template.

### HermesStore.templates

```python
templates() -> list[dict]
```

All e-mail templates.

**Returns**

- `list[dict]`: All e-mail templates.

### HermesStore.add_follow_up

```python
add_follow_up(person: str, address: str, about: str, now: datetime, due: datetime) -> int
```

Remember to ask again when somebody doesn't answer.

**Arguments**

- `person` (`str`): The person's name.
- `address` (`str`): The person's e-mail address.
- `about` (`str`): What it is about.
- `now` (`datetime`): Current time (injectable for tests).
- `due` (`datetime`): When to look at it again.

**Returns**

- `int`: The number of the new entry.

### HermesStore.open_follow_ups

```python
open_follow_ups() -> list[dict]
```

The answers you are waiting for.

**Returns**

- `list[dict]`: The answers you are waiting for.

### HermesStore.close_follow_up

```python
close_follow_up(fid: int, why: str, now: datetime) -> None
```

Stop waiting for an answer, and note why.

**Arguments**

- `fid` (`int`): The number of the reminder.
- `why` (`str`): Why it is closed.
- `now` (`datetime`): Current time (injectable for tests).

## placeholders

```python
placeholders(text: str) -> list[str]
```

Find the gaps in a template, such as ``{name}``.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The gaps in a template.

## fill_template

```python
fill_template(text: str, values: dict) -> tuple[str, list[str]]
```

(*text* with every {placeholder} it has a value for filled in, placeholders still missing).

**Arguments**

- `text` (`str`): The text.
- `values` (`dict`): The values.

**Returns**

- `tuple[str, list[str]]`: (*text* with every {placeholder} it has a value for filled in,
  placeholders still missing).

## MeetingLoad

```python
class MeetingLoad
```

Meeting load record.

### MeetingLoad.total_minutes

```python
total_minutes() -> int
```

The minutes in meetings altogether.

**Returns**

- `int`: The minutes in meetings altogether.

### MeetingLoad.share

```python
share() -> float
```

The share of your working time that goes into meetings.

**Returns**

- `float`: The share of your working time that goes into meetings.

### MeetingLoad.summary

```python
summary(label: str) -> str
```

Say how full of meetings the days are.

**Arguments**

- `label` (`str`): Label text.

**Returns**

- `str`: The finished text.

## _merge

```python
_merge(intervals: list[tuple[datetime, datetime]]) -> list[tuple[datetime, datetime]]
```

Join stretches of time that overlap.

**Arguments**

- `intervals` (`list[tuple[datetime, datetime]]`): The busy times.

**Returns**

- `list[tuple[datetime, datetime]]`: The entries, each a ``tuple``.

## meeting_load

```python
meeting_load(bounds: Iterable[tuple[datetime, datetime]], days: list[date], work_hours: tuple[int, int], tz=None) -> MeetingLoad
```

Minutes of meetings per working day, clipped to working hours, with overlaps counted once; and the longest
free block inside working hours. *bounds* are (start, end) of timed events (all-day events excluded).

**Arguments**

- `bounds` (`Iterable[tuple[datetime, datetime]]`): *bounds* are (start, end) of timed events (all-day
  events excluded).
- `days` (`list[date]`): Number of days.
- `work_hours` (`tuple[int, int]`): Your working hours.
- `tz`: Time zone to use. Optional.

**Returns**

- `MeetingLoad`: Minutes of meetings per working day, clipped to working hours, with overlaps
  counted once; and the longest free block inside working hours.
