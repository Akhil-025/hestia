# modules/mnemosyne/spaced_repetition.py

[Source](../../../../modules/mnemosyne/spaced_repetition.py) · [Index](../../README.md)

Spaced-repetition scheduling for facts tagged as study material. When a card comes back is decided by FSRS-6, a model of forgetting that
was fitted on hundreds of millions of real reviews; SM-2, which did it before, still keeps the card's ease.

Design
------
* ``sm2_update`` is a pure function: (ease, interval, reps, quality) in,
  new scheduling state out. Every constant is visible and unit-tested; no
  clock, no database.
* ``StudyStore`` persists one "card" per tagged fact. A card is just a
  pointer (``fact_key``) plus scheduling state — the fact's text stays in
  Mnemosyne's ``facts`` table, so editing or forgetting a fact never leaves
  a stale copy here. The engine removes a card when its fact is forgotten.
* Like ``core/quiz_store.py`` this owns its own table (created with
  ``CREATE TABLE IF NOT EXISTS`` on open), so an existing Mnemosyne
  database needs no migration.

Dates are plain ``YYYY-MM-DD`` strings and every method that needs "today"
takes it as a parameter (default: the machine's local date), which is what
makes the due-today logic testable without patching the clock.

## sm2_update

```python
sm2_update(ease: float, interval_days: int, reps: int, quality: int) -> dict
```

Apply one SM-2 review.

Returns ``{"ease", "interval_days", "reps", "lapsed"}``. A quality
below 3 is a lapse: repetitions reset and the card comes back tomorrow
(ease is still adjusted, so a card you keep failing gets reviewed more
often than an easy one once it recovers).

**Arguments**

- `ease` (`float`): How easy the card was so far.
- `interval_days` (`int`): The days until the last review.
- `reps` (`int`): How often you knew it in a row.
- `quality` (`int`): How well you knew it, from 0 to 5.

**Returns**

- `dict`: A dictionary with ``ease``, ``interval_days``, ``reps`` and ``lapsed``.

## _norm

```python
_norm(text: str) -> str
```

Write a text without capitals and marks, for comparing.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text without capitals and marks.

## grade_recall

```python
grade_recall(answer: str, expected: str) -> int
```

Auto-grade a free-text recall attempt into an SM-2 quality (0-5).

Deliberately simple and deterministic so it is predictable by voice:
an (almost) exact match is "good" (or "easy" when it is exact), a
partial match is "hard", anything else — or an explicit "I don't
know" — is a lapse. The caller always reveals the expected answer, so
a harsh grade is corrected in front of the user rather than hidden.

**Arguments**

- `answer` (`str`): The text of the answer.
- `expected` (`str`): The right answer.

**Returns**

- `int`: The number.

## remembered

```python
remembered(stability: float, days: float) -> float
```

The chance of still knowing something.

**Arguments**

- `stability` (`float`): Days after which it is 90%.
- `days` (`float`): Days since the last review.

**Returns**

- `float`: From 0 to 1.

## _start

```python
_start(grade: int) -> float
```

How hard a card looks after its first review.

**Arguments**

- `grade` (`int`): 1 (forgotten) to 4 (easy).

**Returns**

- `float`: Not yet held between 1 and 10.

## fsrs_update

```python
fsrs_update(stability: Optional[float], difficulty: Optional[float], days: int, quality: int) -> dict
```

Apply one review with FSRS-6.

**Arguments**

- `stability` (`Optional[float]`): Days after which the card is known with 90%; None before the first review.
- `difficulty` (`Optional[float]`): From 1 to 10; None before the first review.
- `days` (`int`): Days since the last review.
- `quality` (`int`): How well you knew it, from 0 to 5: below 3 is forgotten, 3 was hard, 4 and 5 are good. A typed answer that fits word for word isn't called easy, since nobody asked.

**Returns**

- `dict`: ``stability``, ``difficulty`` and ``interval_days``.

## from_sm2

```python
from_sm2(ease: float, interval_days: int) -> tuple[float, float]
```

A card that SM-2 has looked after, in the terms of FSRS: its interval is how long it holds, and its ease says how hard it is.

**Arguments**

- `ease` (`float`): 1.3 to about 3.
- `interval_days` (`int`): The last interval.

**Returns**

- `tuple[float, float]`: Stability and difficulty.

## _today

```python
_today(today: Optional[date]) -> date
```

Today, unless a test sets another day.

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests).

**Returns**

- `date`: Today, unless a test sets another day.

## StudyStore

```python
class StudyStore
```

SQLite-backed scheduling state for study cards.

### StudyStore.__init__

```python
__init__(db_path: str) -> None
```

Initialise the ``StudyStore``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### StudyStore.add_card

```python
add_card(fact_key: str, subject: Optional[str]=None, today: Optional[date]=None) -> bool
```

Tag *fact_key* as study material. Returns False if already tagged.

**Arguments**

- `fact_key` (`str`): Tag *fact_key* as study material.
- `subject` (`Optional[str]`): Subject line. Optional.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `bool`: True if there was something to change, otherwise False.

**Raises**

- `ValueError`: If ``not fact_key``.

### StudyStore.remove_card

```python
remove_card(fact_key: str) -> bool
```

Remove a study card.

**Arguments**

- `fact_key` (`str`): The name of the fact.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### StudyStore.get_card

```python
get_card(fact_key: str) -> Optional[dict]
```

Read a study card.

**Arguments**

- `fact_key` (`str`): The name of the fact.

**Returns**

- `Optional[dict]`: A study card.

### StudyStore.list_cards

```python
list_cards(limit: int=200) -> list[dict]
```

The study cards, the ones due first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``200``.

**Returns**

- `list[dict]`: The study cards, the ones due first.

### StudyStore.due_cards

```python
due_cards(today: Optional[date]=None, limit: int=50) -> list[dict]
```

Cards due on or before *today*, most overdue first.

**Arguments**

- `today` (`Optional[date]`): The day that counts as today. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: Cards due on or before *today*, most overdue first.

### StudyStore.review

```python
review(fact_key: str, quality: int, today: Optional[date]=None) -> Optional[dict]
```

Record a review and reschedule. Returns the updated card, or None
if *fact_key* isn't a study card (never raises for an unknown key —
a misheard reference must not crash a review session).

**Arguments**

- `fact_key` (`str`): Returns the updated card, or None if *fact_key* isn't a study card (never raises
  for an unknown key — a misheard reference must not crash a review session).
- `quality` (`int`): How well you knew it, from 0 to 5.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Optional[dict]`: The updated card, or None if *fact_key* isn't a study card . None if
  ``card is None``.

### StudyStore.stats

```python
stats(today: Optional[date]=None) -> dict
```

Count the cards: all, due and new.

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary with ``total``, ``due`` and ``new``.
