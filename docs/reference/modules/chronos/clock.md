# modules/chronos/clock.py

[Source](../../../../modules/chronos/clock.py) · [Index](../../README.md)

Chronos' clock maths: world time, converting a time between zones, a meeting planner across zones, date
arithmetic in plain English, and finding free time in a day. Pure functions (the clock is passed in), so every rule
is testable without waiting for midnight.

## Place

```python
class Place
```

Place record.

## find_places

```python
find_places(text: str) -> list[Place]
```

Places and zones named in *text*, in order: cities ("Tokyo"), abbreviations ("PST", "IST"), IANA names.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[Place]`: Places and zones named in *text*, in order: cities ("Tokyo"), abbreviations
  ("PST", "IST"), IANA names.

## _offset

```python
_offset(dt: datetime) -> str
```

Write how far a zone is from UTC.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: How far a zone is from UTC.

## _clock

```python
_clock(dt: datetime) -> str
```

Write a time as people say it.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: A time as people say it.

## _day_word

```python
_day_word(dt: datetime, ref: datetime) -> str
```

Say how a day lies to today: tomorrow, yesterday or its date.

**Arguments**

- `dt` (`datetime`): The time.
- `ref` (`datetime`): The day to count from.

**Returns**

- `str`: The finished text.

## difference

```python
difference(a: datetime, b: datetime) -> str
```

'4 hours 30 minutes ahead' of b, from a's offset minus b's.

**Arguments**

- `a` (`datetime`): The first time.
- `b` (`datetime`): The second time.

**Returns**

- `str`: The text.

## world_time

```python
world_time(places: list[Place], now_utc: datetime, home: ZoneInfo, home_label: str='you') -> str
```

Say what time it is in some places and how far that is from home.

**Arguments**

- `places` (`list[Place]`): The places.
- `now_utc` (`datetime`): The present time in UTC.
- `home` (`ZoneInfo`): Your time zone.
- `home_label` (`str`): What to call the place where you are. Defaults to ``'you'``.

**Returns**

- `str`: The finished text.

## convert

```python
convert(text: str, now_utc: datetime, home: ZoneInfo) -> Optional[dict]
```

'3 pm IST in London', 'convert 9am PST to IST', 'what time is 6 pm New York here', 'when it's 10 am in
Tokyo what time is it for me'. Returns {'from','to','src','dst','text'} or None.

**Arguments**

- `text` (`str`): The text to work on.
- `now_utc` (`datetime`): The present time in UTC.
- `home` (`ZoneInfo`): Your time zone.

**Returns**

- `Optional[dict]`: A dictionary with ``src``, ``dst``, ``from``, ``to`` and ``text``. None if
  ``tod is None`` or ``not places``.

## meeting_slots

```python
meeting_slots(zones: list[tuple[str, str]], day: date, work: tuple[int, int]=(9, 18), ok: tuple[int, int]=(8, 21)) -> dict
```

Hours on *day* that are inside working hours everywhere (else inside 'acceptable' hours, else the least bad
hour). *zones*: [(label, iana)], the first is the user's. Times are given in every zone.

**Arguments**

- `zones` (`list[tuple[str, str]]`): *zones*: [(label, iana)], the first is the user's.
- `day` (`date`): The day it is about.
- `work` (`tuple[int, int]`): The working hours. Defaults to ``(9, 18)``.
- `ok` (`tuple[int, int]`): The hours that suit everyone. Defaults to ``(8, 21)``.

**Returns**

- `dict`: A dictionary with ``level``, ``windows`` and ``utc``.

## parse_day

```python
parse_day(text: str, today: date, prefer: str='future', named: Optional[Callable[[str], Optional[date]]]=None) -> Optional[date]
```

A date in plain words, relative to *today* ('15 Jan', 'next Friday', '2027-03-01', 'Christmas'). *named* maps
saved countdown names ('my thesis defence') to dates.

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`date`): The day that counts as today.
- `prefer` (`str`): Whether a day without a year lies ahead or behind. Defaults to ``'future'``.
- `named` (`Optional[Callable[[str], Optional[date]]]`): *named* maps saved countdown names ('my thesis
  defence') to dates. Optional.

**Returns**

- `Optional[date]`: The parsed day.

## _span

```python
_span(days: int) -> str
```

Write a number of days, with weeks or months for longer ones.

**Arguments**

- `days` (`int`): Number of days.

**Returns**

- `str`: A number of days.

## working_days

```python
working_days(a: date, b: date, holidays: Iterable[date]=()) -> int
```

Mon-Fri days after *a* up to and including *b* (a < b), minus *holidays*.

**Arguments**

- `a` (`date`): The first day.
- `b` (`date`): The last day.
- `holidays` (`Iterable[date]`): The days that don't count as working days. Defaults to ``()``.

**Returns**

- `int`: The number.

## age

```python
age(born: date, on: date) -> tuple[int, int, int]
```

(years, months, days) from *born* to *on*.

**Arguments**

- `born` (`date`): The date of birth.
- `on` (`date`): The day for which the age is wanted.

**Returns**

- `tuple[int, int, int]`: In this order: ``y``, ``m`` and ``(on - last).days``.

## _n

```python
_n(s: str) -> int
```

Read a small number in words or digits.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `int`: A small number in words or digits.

## _shift

```python
_shift(d: date, n: int, unit: str) -> date
```

Move a date by days, weeks, months or years.

**Arguments**

- `d` (`date`): The day.
- `n` (`int`): How many.
- `unit` (`str`): The unit.

**Returns**

- `date`: The date.

## date_answer

```python
date_answer(text: str, today: date, named: Optional[Callable[[str], Optional[date]]]=None, holidays: Iterable[date]=()) -> Optional[dict]
```

Plain-English date questions. Returns {'text', ...} or None when it isn't one.

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`date`): Today's date (injectable for tests).
- `named` (`Optional[Callable[[str], Optional[date]]]`): Finds a day by its name, such as a
  holiday. Optional.
- `holidays` (`Iterable[date]`): The days that don't count as working days. Defaults to ``()``.

**Returns**

- `Optional[dict]`: A dictionary with ``text`` and ``week``. None when there is nothing to give.

## Slot

```python
class Slot
```

Slot record.

### Slot.minutes

```python
minutes() -> int
```

The length in minutes.

**Returns**

- `int`: The length in minutes.

## free_slots

```python
free_slots(items: Iterable[Any], day: date, tz: Any, now: datetime, *, window: tuple[int, int]=(9, 21), min_minutes: int=30, default_minutes: int=30) -> list[Slot]
```

Gaps of at least *min_minutes* between timed agenda items on *day*, inside *window* hours, after *now*.

**Arguments**

- `items` (`Iterable[Any]`): Items to work on.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone to use.
- `now` (`datetime`): The present time.
- `window` (`tuple[int, int]`): The hours of the day to look at. Defaults to ``(9, 21)``.
- `min_minutes` (`int`): How long a free time must be, in minutes. Defaults to ``30``.
- `default_minutes` (`int`): How long a free time must be when you don't say it. Defaults to
  ``30``.

**Returns**

- `list[Slot]`: Gaps of at least *min_minutes* between timed agenda items on *day*, inside
  *window* hours, after *now*.
