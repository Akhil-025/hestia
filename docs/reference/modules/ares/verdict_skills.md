# modules/ares/verdict_skills.py

[Source](../../../../modules/ares/verdict_skills.py) · [Index](../../README.md)

Ares on plans, past choices and deals: attacking a plan until its weakest assumption shows, with a cheap test decided beforehand; a
fuller entry in the decision journal, looked back on after 90 days; how sure you were against how often you were right; and open deals
judged by what the buyer did, not by how hopeful your notes sound.

## _grade

```python
_grade(x: Any) -> int
```

A mark from 1 to 5.

**Arguments**

- `x` (`Any`): What the model wrote, such as "4/5".

**Returns**

- `int`: The mark; 3 when there is none.

## break_plan

```python
break_plan(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything that must be true for a plan, the assumption most likely to sink it, how that would go, and a two-week test.

Say, for example: "break my plan: quit in March and sell sensor kits to colleges".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``plan``.

**Returns**

- `tuple[str, dict]`: The weak points in order, the test and the one change.

## parse_entry

```python
parse_entry(q: str, today: date) -> dict
```

Read "chose A over B because C, expect D by 1 June, 70% sure, type career".

**Arguments**

- `q` (`str`): The entry.
- `today` (`date`): The day that counts as today.

**Returns**

- `dict`: ``chose``, ``rejected``, ``reason``, ``expected``, ``by`` (ISO), ``sure`` (0 to 1 or None) and ``type``.

## decision_entry

```python
decision_entry(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Put a choice into the journal with what you turned down, why, what you expect, by when and how sure you are.

Say, for example: "log a decision: chose the Pune offer over the masters because of the pay, expect a raise by 1 June, 70% sure, type career".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the entry.

**Returns**

- `tuple[str, dict]`: The confirmation, and what the entry doesn't say.

**Raises**

- `ValueError`: When it isn't clear what you chose.

## _entry

```python
_entry(row: dict) -> dict
```

The details of a journal row.

**Arguments**

- `row` (`dict`): The row.

**Returns**

- `dict`: The fields; empty for an old entry without them.

## look_back

```python
look_back(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Your own words from back then first, and only then what really happened.

Say, for example: "look back at decision 12", then "decision 12 turned out: right, the raise came, decided well but lucky".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, and ``how`` it went.

**Returns**

- `tuple[str, dict]`: The old entry with a question, or the record.

**Raises**

- `ValueError`: When there is no such entry, or it isn't clear whether you were right.

## calibration

```python
calibration(rows: list[dict]) -> dict
```

How sure somebody was against how often they were right.

**Arguments**

- `rows` (`list[dict]`): ``sure`` (0 to 1), ``came_true`` and ``type``.

**Returns**

- `dict`: ``sure`` and ``right`` on average, ``gap``, ``brier`` (0 is perfect, 0.25 is guessing), ``types`` and ``bands``.

## judgement

```python
judgement(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

How sure you were against how often you were right, by type of decision, with one pattern as a rule.

Say, for example: "how good is my judgement".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The comparison.

**Raises**

- `ValueError`: With fewer than ten finished entries.

## deal_set

```python
deal_set(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Add an open deal or what you learned about it, or say that it is won or lost.

Say, for example: "deal with Acme Pumps: 4 lakh, contact priya@acme.example, problem: seals fail, budget: approved, next: 12 January".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` with ``q``, or ``name2`` with ``s``.

**Returns**

- `tuple[str, dict]`: What is known and what is missing.

**Raises**

- `ValueError`: When a deal to close isn't there.

## judge

```python
judge(deal: dict, mails: Optional[list], events: Optional[list], today: date) -> dict
```

The risk of a deal from what the buyer did.

**Arguments**

- `deal` (`dict`): The deal.
- `mails` (`Optional[list]`): Mail with them, newest first; None when it can't be read.
- `events` (`Optional[list]`): Coming calendar events; None when they can't be read.
- `today` (`date`): The day that counts as today.

**Returns**

- `dict`: ``risk`` (0 to 100), ``signs`` (what they did), ``gaps`` (what isn't known), ``quiet`` (days since they last wrote, or None), ``over`` (whether it looks finished) and ``read`` (whether the mail could be read).

## _move

```python
_move(d: dict, j: dict) -> tuple[str, str, str]
```

What went wrong, what to do and what to write, without a model.

**Arguments**

- `d` (`dict`): The deal.
- `j` (`dict`): From ``judge``.

**Returns**

- `tuple[str, str, str]`: Cause, move and message.

## deal_review

```python
deal_review(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Your open deals by risk, judged on what the buyers did, with a move and a message for the three weakest.

Say, for example: "which deals are going cold".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The ranking.

**Raises**

- `ValueError`: Without any open deal.
