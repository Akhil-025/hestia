# modules/hermes/event_words.py

[Source](../../../../modules/hermes/event_words.py) · [Index](../../README.md)

Reads an appointment out of a sentence by fixed rules: when it begins and ends, where, and what it is. A language model invents a date when
none was said; this doesn't, so Hermes can ask.

## Found

```python
class Found
```

What a sentence says about an appointment; what it doesn't say is None or empty.

## _clock

```python
_clock(h: str, ap: str, hint: str='') -> Optional[time]
```

An hour as said.

**Arguments**

- `h` (`str`): Such as ``5``, ``5:30`` or ``five``.
- `ap` (`str`): ``am``, ``pm`` or "".
- `hint` (`str`): ``morning``, ``afternoon``, ``evening`` or ``night`` from elsewhere. Defaults to ``''``.

**Returns**

- `Optional[time]`: The time. Without am or pm the usual hours of a day count: 7 to 11 in the morning, 12 to 6 after noon.

## day_of

```python
day_of(text: str, today: date) -> Optional[date]
```

The day that a sentence names.

**Arguments**

- `text` (`str`): The sentence.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[date]`: The coming such day.

## times

```python
times(text: str) -> tuple[Optional[time], Optional[time], str]
```

When something begins and ends.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `tuple[Optional[time], Optional[time], str]`: Begin, end, and the sentence without them.

## read_event

```python
read_event(text: str, now: datetime) -> Found
```

What a sentence says about an appointment.

**Arguments**

- `text` (`str`): Such as "dentist on Friday 4 to 5 pm at Ruby Hall".
- `now` (`datetime`): The present time.

**Returns**

- `Found`: What was said, and nothing else.
