# modules/charon/words.py

[Source](../../../../modules/charon/words.py) · [Index](../../README.md)

Reads travel details out of a sentence or a pasted confirmation: dates, times, places, prices, booking references,
flight and train numbers. No language model, so a date is never invented: what isn't there stays empty.

## smarten

```python
smarten(text: str) -> str
```

Give names their capitals when a request has none, as in speech: "a hotel taj fort aguada in goa".

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The request; unchanged when it has capitals of its own.

## _year

```python
_year(y: Optional[str], m: int, d: int, today: date) -> Optional[date]
```

A date, with the year worked out when it isn't given: the next time that day comes.

**Arguments**

- `y` (`Optional[str]`): The year, two or four digits. Optional.
- `m` (`int`): Month.
- `d` (`int`): Day.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[date]`: The date, or None if there is none.

## dates

```python
dates(text: str, today: Optional[date]=None) -> list[date]
```

Every date in a text, in order. "3 to 8 January" gives both.

**Arguments**

- `text` (`str`): The text.
- `today` (`Optional[date]`): The day that counts as today. Optional.

**Returns**

- `list[date]`: Every date in a text, in order.

## times

```python
times(text: str) -> list[str]
```

Every clock time in a text.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: Times as ``HH:MM``, in order.

## money

```python
money(text: str) -> Optional[tuple[float, str]]
```

The price in a text.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `Optional[tuple[float, str]]`: Amount and currency code (empty when none is written), or None.

## kind_of

```python
kind_of(text: str) -> str
```

The kind of booking a text is about.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: A key of ``KINDS``, or empty.

## _place

```python
_place(s: Optional[str]) -> str
```

Tidy a place name.

**Arguments**

- `s` (`Optional[str]`): The words. Optional.

**Returns**

- `str`: The name.

## route

```python
route(text: str) -> tuple[str, str]
```

Where a journey starts and ends.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `tuple[str, str]`: From and to; empty when not given.

## where

```python
where(text: str) -> str
```

The place something is in ("hotels in Goa").

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: The place, or empty.

## people

```python
people(text: str) -> int
```

How many travel.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `int`: The number; 0 when not given.

## booking

```python
booking(text: str, today: Optional[date]=None) -> dict[str, Any]
```

Read a booking from your words or a pasted confirmation.

**Arguments**

- `text` (`str`): The text.
- `today` (`Optional[date]`): The day that counts as today. Optional.

**Returns**

- `dict[str, Any]`: ``kind``, ``number``, ``ref``, ``origin``, ``dest``, ``start``, ``end`` (ISO), ``price``,
  ``currency``, ``seat``, ``provider``; only what was found.

## nice

```python
nice(iso: str, year: bool=False) -> str
```

A date or date-time to show.

**Arguments**

- `iso` (`str`): Such as ``2027-01-03T06:40``.
- `year` (`bool`): Always show the year, and not only for a day far away. Defaults to ``False``.

**Returns**

- `str`: Such as ``Sun 3 Jan, 06:40``.
