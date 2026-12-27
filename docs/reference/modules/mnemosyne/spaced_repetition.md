# modules/mnemosyne/spaced_repetition.py

[Source](../../../../modules/mnemosyne/spaced_repetition.py) · [Index](../../README.md)

Spaced-repetition scheduling (SM-2) for facts tagged as study material.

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
