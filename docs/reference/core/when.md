# core/when.py

[Source](../../../core/when.py) · [Index](../README.md)

Reads a day and a time out of a request, in English and everyday Hinglish: "on friday at 5", "in an hour and a half",
"at quarter to seven tomorrow evening", "on the 15th at 4 pm", "kal subah 7 baje".

It is made of plain rules, reads days before months (5/1 is 5 January), and never guesses in silence: what it had to assume
is in ``Found.note``, and what it can't read gives None, so that the caller asks.

## _rx

```python
_rx(p: str) -> re.Pattern
```

Compile a rule for whole words.

**Arguments**

- `p` (`str`): The rule.

**Returns**

- `re.Pattern`: The compiled rule.

## Found

```python
class Found
```

A day and a time that were read.

## _num

```python
_num(w: str) -> float
```

A number in digits or words.

**Arguments**

- `w` (`str`): Such as ``45`` or ``six``.

**Returns**

- `float`: Its value.

## _day_in

```python
_day_in(y: int, m: int, d: int) -> Optional[date]
```

A date, if there is such a day.

**Arguments**

- `y` (`int`): Year.
- `m` (`int`): Month.
- `d` (`int`): Day.

**Returns**

- `Optional[date]`: The date, or None.

## _coming

```python
_coming(m: int, d: int, year: Optional[str], today: date) -> Optional[date]
```

The next such day of a month.

**Arguments**

- `m` (`int`): Month.
- `d` (`int`): Day.
- `year` (`Optional[str]`): The year, when it was named.
- `today` (`date`): Today.

**Returns**

- `Optional[date]`: The date, or None when it doesn't exist.

## _find_day

```python
_find_day(t: str, today: date) -> tuple[Optional[date], list, str, str]
```

The day that is named.

**Arguments**

- `t` (`str`): The request in lower case.
- `today` (`date`): Today.

**Returns**

- `tuple[Optional[date], list, str, str]`: The day, where it stands, how ("weekday", "in", "" or "day"), and a note.

## _hour

```python
_hour(h: int, mi: int, ap: Optional[str], part: str, base: datetime, day: Optional[date], how: str) -> tuple[Optional[datetime], str]
```

Put an hour on a day, deciding between morning and evening when it wasn't said.

**Arguments**

- `h` (`int`): The hour as said.
- `mi` (`int`): The minutes.
- `ap` (`Optional[str]`): ``am`` or ``pm``, if said.
- `part` (`str`): The part of the day, if said.
- `base` (`datetime`): Now.
- `day` (`Optional[date]`): The day, if said.
- `how` (`str`): How the day was said.

**Returns**

- `tuple[Optional[datetime], str]`: The moment and a note about what was assumed.

## passed

```python
passed(text: str, base: datetime) -> bool
```

Whether a request names a time today that is over already, such as "tonight at 11" at half past.

**Arguments**

- `text` (`str`): The request.
- `base` (`datetime`): Now.

**Returns**

- `bool`: True if so.

## read

```python
read(text: str, base: datetime) -> Optional[Found]
```

The day and time in a request.

**Arguments**

- `text` (`str`): The request.
- `base` (`datetime`): Now; its time zone is ignored.

**Returns**

- `Optional[Found]`: What was read, or None when nothing was, when it lies in the past or can't be made out.

## _rest

```python
_rest(text: str, spans: list) -> str
```

The request without some of its parts.

**Arguments**

- `text` (`str`): The request.
- `spans` (`list`): The parts to leave out.

**Returns**

- `str`: What is left, tidied.
