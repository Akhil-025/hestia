# modules/chronos/ics.py

[Source](../../../../modules/chronos/ics.py) · [Index](../../README.md)

Minimal, dependency-free iCalendar (RFC 5545) reader/writer for Chronos
reminders ("ICS export/import so Chronos reminders can
round-trip with any standard calendar app").

Scope, deliberately narrow
--------------------------
*Write*: one VEVENT per reminder, each with a display VALARM so a calendar
app actually alerts at the due time. Recurring reminders carry an RRULE.

*Read*: VEVENT and VTODO components, with the properties that matter for a
reminder - SUMMARY, DTSTART / DUE (UTC, TZID, floating and all-day forms),
RRULE, a relative VALARM TRIGGER (so "15 minutes before" becomes a reminder
15 minutes early), STATUS:CANCELLED (skipped). Constructs Chronos cannot
represent faithfully (EXDATE, RECURRENCE-ID overrides, nth-weekday-of-month
rules) are reported as warnings instead of being imported as something
subtly different.

This module knows nothing about the database: it converts between iCalendar
text and plain dicts / ``ParsedItem`` objects, and ``ChronosEngine`` does
the persistence.

## escape_text

```python
escape_text(value: str) -> str
```

Escape a TEXT value (RFC 5545 section 3.3.11).

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `str`: The finished text.

## unescape_text

```python
unescape_text(value: str) -> str
```

Read the special characters in a calendar file's text.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `str`: The special characters in a calendar file's text.

## fold_line

```python
fold_line(line: str) -> str
```

Fold *line* at 75 **octets** (not characters) without ever splitting a
multi-byte UTF-8 sequence, joining segments with CRLF + one space.

**Arguments**

- `line` (`str`): The line of the calendar file.

**Returns**

- `str`: The text.

## _fmt_utc

```python
_fmt_utc(dt: datetime) -> str
```

Write a time in the form that calendars use.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: The formatted utc.

## build_ics

```python
build_ics(items: Iterable[dict[str, Any]], *, now: Optional[datetime]=None, calendar_name: str='Hestia reminders') -> str
```

Serialise *items* to an iCalendar document (CRLF line endings).

Each item is a plain dict with:
  ``uid``           str    stable identifier
  ``summary``       str    reminder text
  ``start``         datetime (aware) - the (next) due moment
  ``tzid``          str|None - IANA zone; when set the DTSTART is written
                    in that zone's local time (needed for recurring rules
                    to keep their wall-clock time across DST). Otherwise
                    DTSTART is written in UTC.
  ``rrule``         str|None - RRULE value
  ``description``   str|None

**Arguments**

- `items` (`Iterable[dict[str, Any]]`): The entries.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `calendar_name` (`str`): The name that the calendar app shows. Defaults to ``'Hestia
  reminders'``.

**Returns**

- `str`: The text.

## ParsedItem

```python
class ParsedItem
```

One importable VEVENT/VTODO, before it is turned into a reminder.

## unfold

```python
unfold(text: str) -> list[str]
```

Undo RFC 5545 line folding; tolerates CRLF, LF and stray CRs.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The entries, each a ``str``.

## _split_property

```python
_split_property(line: str) -> tuple[str, dict[str, str], str]
```

``NAME;P=V;P2="v:x":value`` -> (NAME, {P: V, ...}, value). The first
colon *outside double quotes* separates the parameters from the value.

**Arguments**

- `line` (`str`): One line of text.

**Returns**

- `tuple[str, dict[str, str], str]`: In this order: ``name``, ``params`` and ``value``.

## parse_duration

```python
parse_duration(value: str) -> Optional[timedelta]
```

RFC 5545 DURATION, e.g. ``-PT15M``, ``PT0S``, ``-P1DT2H``, ``P1W``.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `Optional[timedelta]`: The parsed duration.

## _parse_dt

```python
_parse_dt(value: str, params: dict[str, str]) -> tuple['datetime | date', Optional[str], bool, bool, Optional[str]]
```

Read a date or time of a calendar file.

Gives (value, tzid, is_utc, is_all_day, warning). Raises ValueError if
the value is unparseable.

**Arguments**

- `value` (`str`): The value to work on.
- `params` (`dict[str, str]`): The details beside the date, such as its time zone.

**Returns**

- The parsed dt.

## parse_ics

```python
parse_ics(text: str) -> tuple[list[ParsedItem], list[str]]
```

Parse *text* into importable items.

Returns ``(items, notes)`` where *notes* are document-level problems
(no calendar found, malformed components skipped). Per-item problems live
on ``ParsedItem.warnings``. Never raises on malformed input.

**Arguments**

- `text` (`str`): Parse *text* into importable items.

**Returns**

- `tuple[list[ParsedItem], list[str]]`: The parsed ics.

## _component_to_item

```python
_component_to_item(comp: dict[str, Any]) -> Optional[ParsedItem]
```

Turn an entry of a calendar file into a reminder.

**Arguments**

- `comp` (`dict[str, Any]`): One entry of the calendar file.

**Returns**

- `Optional[ParsedItem]`: The ``ParsedItem``. None if ``status == 'CANCELLED'`` or
  ``'RECURRENCE-ID' in props``.

**Raises**

- `ValueError`: When the wrapped operation fails.

## own_reminder_id

```python
own_reminder_id(uid: Optional[str]) -> Optional[int]
```

If *uid* is one Chronos itself exported, the reminder id inside it.

**Arguments**

- `uid` (`Optional[str]`): The mark that the calendar gave the entry.

**Returns**

- `Optional[int]`: The number. None if ``not uid``.

## make_uid

```python
make_uid(reminder_id: int) -> str
```

Build a uid.

**Arguments**

- `reminder_id` (`int`): Identifier of the reminder.

**Returns**

- `str`: A uid.
