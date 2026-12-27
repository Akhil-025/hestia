# core/dates.py

[Source](../../../core/dates.py) · [Index](../README.md)

modules/mnemosyne/dates.py

Free-text date phrases -> a local calendar range, for dated recall and
EXIF photo search. Pure stdlib (no dateparser) so it behaves the same in
every environment. Returns None for anything that is not clearly a date, so a
caller can fall through to another interpretation instead of guessing.

## DateRange

```python
class DateRange
```

Date range record.

## _n

```python
_n(s: str) -> int
```

Read a small number in words or digits.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `int`: A small number in words or digits.

## _mk

```python
_mk(y: int, m: int, d: int) -> Optional[date]
```

Make a date; None when there is no such day.

**Arguments**

- `y` (`int`): The year.
- `m` (`int`): The month.
- `d` (`int`): The day of the month.

**Returns**

- `Optional[date]`: A date.

## _month_range

```python
_month_range(y: int, m: int, today: date) -> DateRange
```

The first and last day of a month; the current one ends today.

**Arguments**

- `y` (`int`): The year.
- `m` (`int`): The month.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `DateRange`: The first and last day of a month; the current one ends today.

## resolve_range

```python
resolve_range(text: str, today: Optional[date]=None) -> Optional[DateRange]
```

Find the past period that a sentence means, such as "last Tuesday", "in March" or "two weeks
ago".

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Optional[DateRange]`: Response dict with the reply text under ``response``.

## _day_in_month

```python
_day_in_month(day: int, mon: int, year_s: Optional[str], today: date, phrase: str) -> Optional[DateRange]
```

Make a single day from day, month and perhaps a year; without one, the latest that has
passed.

**Arguments**

- `day` (`int`): The day to use.
- `mon` (`int`): The month.
- `year_s` (`Optional[str]`): The year as you said it.
- `today` (`date`): Today's date (injectable for tests).
- `phrase` (`str`): The words that name the day.

**Returns**

- `Optional[DateRange]`: A single day from day. None if ``not _MIN_YEAR <= y <= today.year`` or
  ``d is None``.

## resolve_day

```python
resolve_day(text: str, today: Optional[date]=None) -> Optional[date]
```

A single calendar day, or None when the phrase is absent or spans several days.

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Optional[date]`: A single calendar day, or None when the phrase is absent or spans several
  days.

## local_day_bounds_utc

```python
local_day_bounds_utc(start: date, end: date) -> tuple[str, str]
```

[start 00:00 local, end+1 00:00 local) as 'YYYY-MM-DD HH:MM:SS' UTC strings,
the format SQLite's CURRENT_TIMESTAMP writes - so a local "yesterday" that
straddles UTC midnight is still selected correctly.

**Arguments**

- `start` (`date`): Start of the range.
- `end` (`date`): End of the range.

**Returns**

- `tuple[str, str]`: The values, in a fixed order: ``str``, ``str``.

## future_day

```python
future_day(text: str, today: Optional[date]=None) -> Optional[date]
```

A day in plain words, read as the next such day rather than the last one (for deadlines).

"Friday" is the coming Friday, "1 March" is the next 1 March, and an
explicit year is kept as given.

**Arguments**

- `text` (`str`): The words ("by Friday", "1 March", "2027-03-01").
- `today` (`Optional[date]`): The day that counts as today. Optional.

**Returns**

- `Optional[date]`: The day, or None when no date is found.
