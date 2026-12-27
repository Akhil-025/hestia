# modules/ares/journal.py

[Source](../../../../modules/ares/journal.py) · [Index](../../README.md)

The decision journal for decisions you log by hand: what you decided, why,
what you expect, and when to look back. Money decisions ("bought 50 HDFCBANK
because the valuation is low, expect 15% in a year") live here too, because
Ares owns decisions; Pluto used to keep its own journal and its rows are
copied across once on start-up.

## _verdict_to_outcome

```python
_verdict_to_outcome(verdict: str) -> str
```

Map a free-form verdict onto Ares's outcome scale.

**Arguments**

- `verdict` (`str`): What you said about it ("worked", "wrong", "so-so").

**Returns**

- `str`: ``success``, ``failure`` or ``mixed``.

## _num

```python
_num(e: dict, key: str) -> Optional[float]
```

Read a number from the entities, if it is one.

**Arguments**

- `e` (`dict`): Entities.
- `key` (`str`): Entity name.

**Returns**

- `Optional[float]`: The number, or None.

## JournalMixin

```python
class JournalMixin
```

Logged-decision handlers for AresEngine (needs ``self._db``, an AresDB).

### JournalMixin._journal_today

```python
_journal_today() -> date
```

Return today's date (a seam for tests).

**Returns**

- `date`: Today's date (a seam for tests).

### JournalMixin._log_decision

```python
_log_decision(e: dict) -> dict
```

Log a decision with its reason, what you expect and a review date.

Say, for example: "log decision bought HDFCBANK because valuation is low expect 15% review
in 12 months".

**Arguments**

- `e` (`dict`): ``decision`` (or ``what``), ``reason``, ``expected`` and ``review_months`` (default 12).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### JournalMixin._review_decisions

```python
_review_decisions(e: Optional[dict]=None) -> dict
```

Record how a logged decision turned out, or list the journal and what is due for review.

Say, for example: "review my financial decisions".

**Arguments**

- `e` (`Optional[dict]`): ``id`` with ``outcome`` or ``verdict`` to record one. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## migrate_decisions_from

```python
migrate_decisions_from(old_db: str, db: Any) -> int
```

Copy Pluto's old decision journal into Ares's, once.

Rows are copied only when Ares has no hand-logged decisions yet, so calling
this on every start is safe.

**Arguments**

- `old_db` (`str`): Pluto's database path.
- `db` (`Any`): Ares's AresDB.

**Returns**

- `int`: Number of decisions copied.
