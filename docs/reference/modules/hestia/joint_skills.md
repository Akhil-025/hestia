# modules/hestia/joint_skills.py

[Source](../../../../modules/hestia/joint_skills.py) · [Index](../../README.md)

Everyday jobs that need several modules: a study week, colliding deadlines, a receipt, a trip and a week of meals.

Each only looks, through the modules' named questions, and never asks for more than it needs. What would change something becomes a plan
that waits for "approve plan". What it couldn't look at is said, so that a gap isn't taken for good news. Titles that others may see in a
calendar name the task, never a reason from your health or money.

## _mine

```python
_mine() -> None
```

Keep these answers to yourself.

**Raises**

- `ValueError`: When a guest asks, or a speaker that everyone in the room hears.

## _offer

```python
_offer(core: Any, title: str, steps: list) -> str
```

Put changes into a plan that waits for you.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `title` (`str`): What it is for.
- `steps` (`list`): The plan's steps.

**Returns**

- `str`: What to say about it.

## _span

```python
_span(slot: dict) -> tuple[datetime, datetime]
```

A free stretch as times, beginning at a full quarter of an hour.

**Arguments**

- `slot` (`dict`): ``start`` and ``end``.

**Returns**

- `tuple[datetime, datetime]`: They.

## _calendar

```python
_calendar(core: Any, days: int) -> tuple[list, str]
```

The events of your online calendar.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `days` (`int`): How many days ahead, up to 14.

**Returns**

- `tuple[list, str]`: The events, and a warning when they couldn't be read.

## place

```python
place(topics: list, slots: list, minutes: int, a_day: int=2) -> tuple[list, int]
```

Put study sessions into free time. Topics you are weak in come first and come back two days later; no session overlaps another.

**Arguments**

- `topics` (`list`): ``name``, ``mastery``, ``tried`` and ``needs``.
- `slots` (`list`): Free stretches in order.
- `minutes` (`int`): How much to study in all.
- `a_day` (`int`): Sessions on one day at most. Defaults to ``2``.

**Returns**

- `tuple[list, int]`: Sessions with ``topic``, ``start`` and ``end``, and the minutes that didn't fit.

## study

```python
study(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Fit a week of study into your free time, weak topics first and repeated.

Say, for example: "plan my study week for gate with 10 hours".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` the subject and ``h`` the hours (10 when not said).

**Returns**

- `tuple[str, dict]`: The sessions, offered as a plan.

**Raises**

- `ValueError`: Without a syllabus or free time.

## _needs

```python
_needs(text: str, today: date) -> list[dict]
```

The work you name with its hours and day.

**Arguments**

- `text` (`str`): Such as "thesis 6 hours by friday; assignment 2 hours by tomorrow".
- `today` (`date`): The day that counts as today.

**Returns**

- `list[dict]`: ``name``, ``minutes`` and ``due``.

**Raises**

- `ValueError`: When a day can't be read.

## fit

```python
fit(work: list, slots: list, whole: bool=True) -> tuple[list, list]
```

Do the most urgent first and see what doesn't fit before its day ends.

**Arguments**

- `work` (`list`): ``name``, ``minutes`` and ``due``.
- `slots` (`list`): Free stretches in order.
- `whole` (`bool`): Whether the day it is due may be used itself. Defaults to ``True``.

**Returns**

- `tuple[list, list]`: Pieces with ``name``, ``start`` and ``end``, and what is short with ``name`` and ``minutes``.

## deadlines

```python
deadlines(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything that is due, next to the time you have. With hours for each task it says what fits. It moves no appointment.

Say, for example: "sort out my deadlines: thesis 6 hours by friday; assignment 2 hours by tomorrow".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the time, ``l`` your tasks with hours.

**Returns**

- `tuple[str, dict]`: What is due and what fits, with the work blocks as an offer.

## receipt

```python
receipt(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Read a receipt, show what it says, and log it once you agree. The same receipt isn't logged twice.

Say, for example: "turn the receipt C:/photos/bill.jpg into an expense".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``f``, the picture.

**Returns**

- `tuple[str, dict]`: What was read, and the entry as an offer.

**Raises**

- `ValueError`: When the picture can't be found or read.

## _dates

```python
_dates(a: str, b: str, today: date) -> tuple[date, date]
```

The first and last day of a trip.

**Arguments**

- `a` (`str`): Such as "3" or "3 January".
- `b` (`str`): Such as "8 January".
- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[date, date]`: They.

**Raises**

- `ValueError`: When they can't be read or are in the wrong order.

## trip

```python
trip(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Hold a trip against your calendar, deadlines and budget. It books and pays nothing.

Say, for example: "check my trip to Pune from 10 to 12 January under 15000".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` the place, ``a`` and ``b`` the days, ``m`` the money.

**Returns**

- `tuple[str, dict]`: What is in the way, and the trip as an offer.

## meals

```python
meals(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Check what a week of meals has to respect, then offer the plan and its shopping list. It orders nothing.

Say, for example: "weekly meals and shopping within 1500 rupees".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` days and ``m`` the money.

**Returns**

- `tuple[str, dict]`: What is respected and what isn't known, with the plan as an offer.
