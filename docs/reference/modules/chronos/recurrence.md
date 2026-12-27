# modules/chronos/recurrence.py

[Source](../../../../modules/chronos/recurrence.py) · [Index](../../README.md)

Pure (no I/O, no DB, no network) helpers for Chronos's recurring reminders.

Covers three features that share one data model:

  - Recurring reminders (daily / weekly / monthly / yearly / every-N-units
       / cron-like), not just one-shot.
  - Natural-language recurring-rule parsing ("every weekday at 7am").
  - Per-reminder timezone override ("at 9am London time", "9am EST").

Design
------
A rule is a small frozen ``Recurrence`` dataclass, serialised to JSON for
storage in the ``reminders.recurrence`` column and convertible to/from an
iCalendar ``RRULE`` (used by the ICS export/import).

``next_after(rule, after, tz)`` is the single scheduling primitive: given an
aware datetime it returns the first occurrence strictly after it, computed on
the *local wall clock of the rule's timezone* so "every day at 7am" keeps
firing at 7am local across a DST change instead of drifting by an hour.

Everything here is deterministic given its inputs, which is what makes it
cheap to test exhaustively.

## Recurrence

```python
class Recurrence
```

A recurrence rule.

Attributes
----------
freq:
    One of the ``FREQ_*`` constants.
interval:
    Every *interval* units of ``freq`` (>= 1). Ignored for ``cron``.
byday:
    Weekday numbers, 0 = Monday .. 6 = Sunday. For ``weekly`` the set of
    weekdays to fire on (empty = the anchor's weekday). For ``daily`` an
    optional filter ("every weekday" is daily-or-weekly restricted to
    Mon-Fri; it is stored as weekly + byday).
bymonthday:
    Day of month for ``monthly`` rules (clamped to the month's length,
    so "the 31st" fires on the 30th/28th in shorter months).
hour, minute:
    Local wall-clock time of day. Unused for minutely/hourly.
cron:
    The 5-field cron expression when ``freq == "cron"``.
anchor:
    ISO datetime (UTC) of the first occurrence. Needed to make
    ``interval > 1`` well defined ("every 2 weeks" - which weeks?) and
    as the phase reference for minutely/hourly rules.
until:
    Inclusive ISO date (YYYY-MM-DD, in the rule's timezone) after which
    the rule stops. ``None`` = forever.
count:
    Remaining number of occurrences including the next one. ``None`` =
    unlimited. Decremented by ``consume()`` each time one fires.

### Recurrence.__post_init__

```python
__post_init__() -> None
```

Validate and normalise fields after dataclass initialisation.

### Recurrence.to_json

```python
to_json() -> str
```

Write it as JSON.

**Returns**

- `str`: The JSON text.

### Recurrence.from_json

```python
from_json(raw: Optional[str]) -> Optional['Recurrence']
```

Inverse of ``to_json``. Returns ``None`` for empty/garbage input
rather than raising - a corrupt stored rule must never take down the
scheduler loop.

**Arguments**

- `raw` (`Optional[str]`): The rule as JSON.

**Returns**

- `Optional['Recurrence']`: Inverse of ``to_json``. None when there is nothing to give.

### Recurrence.with_anchor

```python
with_anchor(first_occurrence: datetime) -> 'Recurrence'
```

Return a copy anchored at *first_occurrence* (aware datetime).

**Arguments**

- `first_occurrence` (`datetime`): When it happens for the first time.

**Returns**

- `'Recurrence'`: A copy anchored at *first_occurrence* (aware datetime).

### Recurrence.consume

```python
consume() -> Optional['Recurrence']
```

Record that one occurrence has fired. Returns the updated rule, or
``None`` if that was the last one (count exhausted).

**Returns**

- `Optional['Recurrence']`: The updated rule, or ``None`` if that was the last one . None if
  ``remaining <= 0``.

### Recurrence.describe

```python
describe(tz: Any=None) -> str
```

Human/TTS-friendly description, e.g. "every weekday at 7:00 AM".

``tz`` is only needed for yearly rules, whose month and day live in
the anchor (stored in UTC) and must be read back in the reminder's own
zone. Callers add any time-zone note themselves.

**Arguments**

- `tz` (`Any`): ``tz`` is only needed for yearly rules, whose month and day live in the anchor (stored
  in UTC) and must be read back in the reminder's own zone. Optional.

**Returns**

- `str`: The text.

## resolve_timezone_name

```python
resolve_timezone_name(name: Optional[str]) -> Optional[str]
```

Resolve a user-supplied zone *name* to a valid IANA zone string.

Accepts an IANA name (``"Europe/Berlin"``), an abbreviation (``"EST"``)
or a city (``"Tokyo"``). Returns ``None`` if it can't be resolved -
callers must treat that as "no override", never guess.

**Arguments**

- `name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``.

**Returns**

- `Optional[str]`: A user-supplied zone *name* to a valid IANA zone string. None when there is
  nothing to give.

## extract_timezone

```python
extract_timezone(text: str) -> tuple[Optional[str], str]
```

Find a per-reminder timezone in *text*.

Returns ``(iana_or_None, text_with_the_tz_phrase_removed)``. The removal
matters: the leftover text feeds task extraction and date parsing, and a
stray "London time" would otherwise end up inside the task label.

Only phrases that resolve to a real zone are consumed; "quality time" or
"free time" resolve to nothing and are left untouched.

**Arguments**

- `text` (`str`): The words, such as "every Monday at 8".

**Returns**

- `tuple[Optional[str], str]`: The parsed timezone.

## _squash

```python
_squash(text: str) -> str
```

Remove needless spaces.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

## to_zoneinfo

```python
to_zoneinfo(name: Optional[str], default: Any) -> Any
```

ZoneInfo for *name*, or *default* if it's empty/invalid.

**Arguments**

- `name` (`Optional[str]`): The name.
- `default` (`Any`): The time zone to use when this one is unknown.

**Returns**

- `Any`: ZoneInfo for *name*, or *default* if it's empty/invalid.

## _CronSpec

```python
class _CronSpec
```

Cron spec record.

## _cron_field

```python
_cron_field(field: str, lo: int, hi: int, names: Optional[dict[str, int]]=None) -> frozenset[int]
```

Read one field of a cron line, such as ``1-5`` or ``*/15``.

**Arguments**

- `field` (`str`): One of the five parts of a cron rule.
- `lo` (`int`): The least allowed value.
- `hi` (`int`): The greatest allowed value.
- `names` (`Optional[dict[str, int]]`): Names such as ``mon`` and their numbers. Optional.

**Returns**

- `frozenset[int]`: One field of a cron line.

**Raises**

- `ValueError`: If ``start < lo or end > hi or start > end``.

## _cron_num

```python
_cron_num(token: str, names: Optional[dict[str, int]]) -> int
```

Read a number or a name such as ``mon`` in a cron line.

**Arguments**

- `token` (`str`): One part of the rule.
- `names` (`Optional[dict[str, int]]`): Names such as ``mon`` and their numbers.

**Returns**

- `int`: A number or a name such as ``mon`` in a cron line.

**Raises**

- `ValueError`: If ``not token.isdigit()``.

## _parse_cron

```python
_parse_cron(expr: str) -> _CronSpec
```

Read a whole cron line.

**Arguments**

- `expr` (`str`): The rule in cron form, such as ``0 9 * * 1``.

**Returns**

- `_CronSpec`: The parsed cron.

**Raises**

- `ValueError`: If ``len(parts) != 5``.

## _cron_dow_numbers_to_python

```python
_cron_dow_numbers_to_python(field: str) -> str
```

Rewrite numeric cron weekdays (0/7 = Sun, 1 = Mon .. 6 = Sat) to
Python numbering (0 = Mon .. 6 = Sun), leaving names/steps/stars alone.

**Arguments**

- `field` (`str`): One of the five parts of a cron rule.

**Returns**

- `str`: The text.

**Raises**

- `ValueError`: If ``lo > hi``.

## parse_cron

```python
parse_cron(expr: str, *, anchor: Optional[datetime]=None) -> Recurrence
```

Build a ``cron`` Recurrence from a 5-field expression (validated).

**Arguments**

- `expr` (`str`): The rule in cron form, such as ``0 9 * * 1``.
- `anchor` (`Optional[datetime]`): The first occurrence, for rules such as "every second week".
  Optional.

**Returns**

- `Recurrence`: The parsed cron.

## _month_index

```python
_month_index(d: date) -> int
```

Number the months without gaps, for counting between them.

**Arguments**

- `d` (`date`): The day.

**Returns**

- `int`: Number the months without gaps, for counting between them.

## _last_day_of_month

```python
_last_day_of_month(year: int, month: int) -> int
```

The last day of a month.

**Arguments**

- `year` (`int`): The year.
- `month` (`int`): The month, from 1 to 12.

**Returns**

- `int`: The last day of a month.

## _anchor_local

```python
_anchor_local(rule: Recurrence, tz: Any) -> Optional[datetime]
```

When a repetition began, in local time.

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[datetime]`: When a repetition began, in local time. None if ``not rule.anchor`` or
  ``ValueError`` is caught.

## _date_matches

```python
_date_matches(rule: Recurrence, d: date, anchor_d: Optional[date]) -> bool
```

Does calendar date *d* satisfy the rule's date constraints?

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `d` (`date`): The day.
- `anchor_d` (`Optional[date]`): The day of the first occurrence.

**Returns**

- `bool`: True for yes, False for no.

## _cron_date_matches

```python
_cron_date_matches(spec: _CronSpec, d: date) -> bool
```

Whether a day fits a cron line.

**Arguments**

- `spec` (`_CronSpec`): The cron rule, already read.
- `d` (`date`): The day.

**Returns**

- `bool`: True if a day fits a cron line, otherwise False.

## _combine

```python
_combine(d: date, hour: int, minute: int, tz: Any) -> datetime
```

Aware datetime for local wall-clock *d hour:minute* in *tz*.

A time that doesn't exist (spring-forward gap) is nudged forward by
round-tripping through UTC, which is what most calendar apps do.

**Arguments**

- `d` (`date`): The day.
- `hour` (`int`): The hour, from 0 to 23.
- `minute` (`int`): The minute, from 0 to 59.
- `tz` (`Any`): The time zone.

**Returns**

- `datetime`: Aware datetime for local wall-clock *d hour:minute* in *tz*.

## next_after

```python
next_after(rule: Recurrence, after: datetime, tz: Any) -> Optional[datetime]
```

First occurrence of *rule* strictly after *after*, as an aware datetime in
*tz*, or ``None`` if the rule has ended (``until`` passed / count spent /
nothing within the search horizon).

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `after` (`datetime`): The time after which the next one is wanted.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[datetime]`: The time.

## _fmt_time

```python
_fmt_time(hour: int, minute: int) -> str
```

Write a time in the way of "8:30 AM".

**Arguments**

- `hour` (`int`): The hour, from 0 to 23.
- `minute` (`int`): The minute, from 0 to 59.

**Returns**

- `str`: The formatted time.

## _describe_days

```python
_describe_days(days: tuple[int, ...]) -> str
```

Name some weekdays; Monday to Friday become "weekdays".

**Arguments**

- `days` (`tuple[int, ...]`): Number of days.

**Returns**

- `str`: The text.

## _ordinal

```python
_ordinal(n: int) -> str
```

Write 1 as "1st".

**Arguments**

- `n` (`int`): The number.

**Returns**

- `str`: The finished text.

## _anchor_date_for_describe

```python
_anchor_date_for_describe(rule: Recurrence, tz: Any=None) -> Optional[date]
```

Calendar date a yearly rule repeats on: its anchor, read in *tz*
(UTC when no zone is given).

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `tz` (`Any`): The time zone. Optional.

**Returns**

- `Optional[date]`: Calendar date a yearly rule repeats on: its anchor, read in *tz* (UTC when
  no zone is given). None if ``not rule.anchor`` or ``ValueError`` is caught.

## _describe_core

```python
_describe_core(rule: Recurrence, tz: Any=None) -> str
```

Say a repetition in words.

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `tz` (`Any`): Time zone to use. Optional.

**Returns**

- `str`: The text.

## unsupported_recurrence_reason

```python
unsupported_recurrence_reason(text: str) -> Optional[str]
```

Explain why *text* asks for a repeat pattern Chronos can't do, or
return ``None`` when nothing in it is unsupported.

**Arguments**

- `text` (`str`): The words, such as "every Monday at 8".

**Returns**

- `Optional[str]`: The finished text.

## parse_time_of_day

```python
parse_time_of_day(text: str) -> Optional[tuple[int, int, tuple[int, int]]]
```

Find a clock time in *text*. Returns ``(hour, minute, (span_start, span_end))``
or ``None``. Handles ``7am``, ``7:30 pm``, ``19:00``, ``noon``, ``midnight``.

**Arguments**

- `text` (`str`): The words, such as "every Monday at 8".

**Returns**

- `Optional[tuple[int, int, tuple[int, int]]]`: The parsed time of day.

## _num

```python
_num(token: str) -> int
```

Read a number in words or digits.

**Arguments**

- `token` (`str`): One part of the rule.

**Returns**

- `int`: A number in words or digits.

## _parse_weekdays

```python
_parse_weekdays(text: str) -> tuple[int, ...]
```

Find the weekdays in a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[int, ...]`: The parsed weekdays.

## _rule

```python
_rule(pattern: str)
```

Connect a phrase with the function that reads it.

**Arguments**

- `pattern` (`str`): Pattern to match.

**Returns**

- The function that adds it.

## _r_subdaily

```python
_r_subdaily(m)
```

Read "every 15 minutes".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``interval``.

## _r_other

```python
_r_other(m)
```

Read "every other day".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``interval``.

## _r_every_n

```python
_r_every_n(m)
```

Read "every 3 weeks", perhaps with weekdays.

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``interval``.

## _r_monthday

```python
_r_monthday(m)
```

Read "on the 5th of every month".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``bymonthday``. None if ``not 1 <= day <= 31``.

## _r_monthday_of

```python
_r_monthday_of(m)
```

Read "every month on the 5th".

**Arguments**

- `m`: What was found in the text.

**Returns**

- What came out of it.

## _r_weekdays

```python
_r_weekdays(m)
```

Read "on weekdays".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``byday``.

## _r_weekends

```python
_r_weekends(m)
```

Read "at weekends".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``byday``.

## _r_named_days

```python
_r_named_days(m)
```

Read "every Monday and Friday".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``byday``.

## _r_part_of_day

```python
_r_part_of_day(m)
```

Read "every morning".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq`` and ``_part``.

## _r_daily

```python
_r_daily(m)
```

Read "every day".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq``.

## _r_weekly

```python
_r_weekly(m)
```

Read "every week".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq``.

## _r_monthly

```python
_r_monthly(m)
```

Read "every month".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq``.

## _r_yearly

```python
_r_yearly(m)
```

Read "every year".

**Arguments**

- `m`: What was found in the text.

**Returns**

- A dictionary with ``freq``.

## extract_recurrence

```python
extract_recurrence(text: str, now_local: datetime, tz: Any) -> tuple[Optional[Recurrence], str]
```

Parse a recurrence rule out of free text.

Returns ``(rule_or_None, text_with_rule_phrases_removed)``. The rule is
*anchored* at its first occurrence (the first slot strictly after
*now_local*), so ``next_after`` is well defined for ``interval > 1``.

Never raises: unparseable input yields ``(None, text)`` unchanged, so the
caller falls back to one-shot reminder handling.

**Arguments**

- `text` (`str`): The text to work on.
- `now_local` (`datetime`): The rule is *anchored* at its first occurrence (the first slot strictly after
  *now_local*), so ``next_after`` is well defined for ``interval > 1``.
- `tz` (`Any`): Time zone to use.

**Returns**

- `tuple[Optional[Recurrence], str]`: The parsed recurrence.

## _parse_until_date

```python
_parse_until_date(phrase: str, now_local: datetime) -> Optional[str]
```

Best-effort 'until <date>' -> ISO date. Uses dateparser lazily so this
module stays importable (and testable) without it.

**Arguments**

- `phrase` (`str`): What you said.
- `now_local` (`datetime`): The present time where you are.

**Returns**

- `Optional[str]`: The parsed until date.

## parse_duration

```python
parse_duration(text: str) -> Optional[timedelta]
```

Parse a relative duration: ``"10 minutes"``, ``"an hour"``, ``"half an
hour"``, ``"1h30m"``, ``"2 hours 15 minutes"``, ``"1.5 hours"``.

Returns ``None`` when nothing duration-like is found (so callers can fall
back to a default or an absolute time), and a non-positive result is
treated as "not a duration".

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[timedelta]`: The parsed duration.

## strip_duration

```python
strip_duration(text: str) -> str
```

Remove relative-duration phrases (and a dangling "for" / "by" / "another"
in front of them) so what is left can be used as a reminder-name hint.

``"snooze the gym reminder for 10 minutes"`` -> ``"snooze the gym reminder"``
``"snooze 1h30m"`` -> ``"snooze"``

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned duration.

## to_rrule

```python
to_rrule(rule: Recurrence, tz: Any) -> Optional[str]
```

Convert *rule* to an RFC 5545 ``RRULE`` value (without the ``RRULE:``
prefix), or ``None`` if it has no faithful RRULE form (complex cron).

``UNTIL`` is emitted as a UTC date-time at end of the local day, which is
the form every calendar app accepts for a DTSTART with a time component.

**Arguments**

- `rule` (`Recurrence`): The rule for repeating.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[str]`: The converted value.

## _simple_cron_to_rrule

```python
_simple_cron_to_rrule(rule: Recurrence) -> Optional[list[str]]
```

Only the cron shapes that map cleanly: single minute+hour, with either
all days, a weekday list, or a single day-of-month.

**Arguments**

- `rule` (`Recurrence`): The rule to apply.

**Returns**

- `Optional[list[str]]`: Only the cron shapes that map cleanly: single minute+hour, with either
  all days, a weekday list, or a single day-of-month. None when there is nothing to give.

## from_rrule

```python
from_rrule(rrule: str, dtstart_local: datetime, tz: Any) -> Recurrence
```

Build a ``Recurrence`` from an RFC 5545 RRULE *value* and its DTSTART.

Raises ``ValueError`` for rules Chronos can't represent faithfully
(e.g. ``BYDAY=1MO`` "first Monday of the month", ``BYSETPOS``, ``BYWEEKNO``)
- the importer catches that and falls back to a one-shot reminder with a
warning rather than silently importing a *different* schedule.

**Arguments**

- `rrule` (`str`): The rule as calendars write it.
- `dtstart_local` (`datetime`): The first occurrence, in your time.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Recurrence`: A ``Recurrence`` from an RFC 5545 RRULE *value* and its DTSTART.

**Raises**

- `ValueError`: When the wrapped operation fails.
