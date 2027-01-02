# modules/hermes/day_skills.py

[Source](../../../../modules/hermes/day_skills.py) · [Index](../../README.md)

Your calendar in plain words: a day, the next appointment, whether you are free, moving and cancelling one by its name, and putting what a
mail says into the calendar.

## _when

```python
_when(iso: str, tz: Any) -> Any
```

A time of the calendar on your clock.

**Arguments**

- `iso` (`str`): As the calendar gives it.
- `tz` (`Any`): Your time zone.

**Returns**

- `Any`: A time, or a date for a whole day.

## clock

```python
clock(t: Any) -> str
```

A time in words.

**Arguments**

- `t` (`Any`): The time.

**Returns**

- `str`: Such as ``3 PM`` or ``3:30 PM``.

## named

```python
named(d: date, today: date) -> str
```

A day in words.

**Arguments**

- `d` (`date`): The day.
- `today` (`date`): Today.

**Returns**

- `str`: Such as ``Tomorrow, Saturday 2 January``.

## _on

```python
_on(d: date, today: date) -> str
```

A day inside a sentence.

**Arguments**

- `d` (`date`): The day.
- `today` (`date`): Today.

**Returns**

- `str`: Such as `` on Friday 5 February`` or `` tomorrow, Saturday 2 January``.

## line

```python
line(e: Any, tz: Any) -> str
```

One appointment in words.

**Arguments**

- `e` (`Any`): It.
- `tz` (`Any`): Your time zone.

**Returns**

- `str`: The line.

## span

```python
span(text: str, today: date) -> tuple[date, date, str]
```

The days that somebody asks about.

**Arguments**

- `text` (`str`): The request.
- `today` (`date`): Today.

**Returns**

- `tuple[date, date, str]`: First day, the day after the last, and a name for it.

## show_days

```python
show_days(he: Any, entities: dict) -> dict
```

The appointments of the days somebody asks about.

**Arguments**

- `he` (`Any`): Hermes.
- `entities` (`dict`): The request and what was understood.

**Returns**

- `dict`: The reply.

## complete

```python
complete(he: Any, entities: dict) -> dict
```

What is needed for a new appointment, from your words. What you didn't say is asked for, never invented.

**Arguments**

- `he` (`Any`): Hermes.
- `entities` (`dict`): The request and what the language model understood.

**Returns**

- `dict`: The details, or a reply with a question.

## find

```python
find(he: Any, words: str, now: datetime, days: int=120) -> list[Any]
```

Coming appointments that words describe.

**Arguments**

- `he` (`Any`): Hermes.
- `words` (`str`): Such as "my dentist appointment tomorrow".
- `now` (`datetime`): The present time.
- `days` (`int`): How far to look. Defaults to ``120``.

**Returns**

- `list[Any]`: The soonest first.

## cancel

```python
cancel(he: Any, entities: dict) -> dict
```

Take appointments out of the calendar: one by its name, or a day. It always says which ones and asks.

**Arguments**

- `he` (`Any`): Hermes.
- `entities` (`dict`): The request and what was understood.

**Returns**

- `dict`: The reply.

## _d

```python
_d(e: Any, tz: Any) -> date
```

The day of an appointment.

**Arguments**

- `e` (`Any`): It.
- `tz` (`Any`): Your time zone.

**Returns**

- `date`: The day.

## _cal

```python
_cal(he: Any) -> Any
```

The calendars.

**Arguments**

- `he` (`Any`): Hermes.

**Returns**

- `Any`: The connections.

**Raises**

- `ValueError`: When there is none.

## cancel_event

```python
cancel_event(he: Any, text: str, m: dict) -> dict
```

Cancel one appointment by its name; it asks first and touches nothing else.

Say, for example: "cancel my meeting with Raj tomorrow".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` names it.

**Returns**

- `dict`: A question, or why not.

## next_event

```python
next_event(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Your next appointment, or when a certain one is.

Say, for example: "when is my next meeting".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``who``, ``w2`` or ``w3`` name one.

**Returns**

- `tuple[str, dict]`: When, where and in how long.

## _left

```python
_left(d: timedelta) -> str
```

How long until something.

**Arguments**

- `d` (`timedelta`): The time.

**Returns**

- `str`: In words.

## am_i_free

```python
am_i_free(he: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether you are free at a time or in a part of a day.

Say, for example: "am I free tomorrow at 4".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` names the time.

**Returns**

- `tuple[str, dict]`: Yes, or what is in the way.

## move_event

```python
move_event(he: Any, text: str, m: dict) -> Any
```

Move an appointment to another time, keeping its length and place.

Say, for example: "move my dentist appointment to Friday at 5 pm".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` names it, ``t`` the new time.

**Returns**

- `Any`: A question, then what was done.

**Raises**

- `ValueError`: When it isn't found or the new time isn't clear.

## mail_to_event

```python
mail_to_event(he: Any, text: str, m: dict) -> Any
```

Put what the open mail invites to into your calendar.

Say, for example: "add this to my calendar".

**Arguments**

- `he` (`Any`): Hermes.
- `text` (`str`): The request.
- `m` (`dict`): The details once you said yes.

**Returns**

- `Any`: A question with what was found, then what was done.

**Raises**

- `ValueError`: When no mail is open or it names no time.
