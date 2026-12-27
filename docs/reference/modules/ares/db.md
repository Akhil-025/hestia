# modules/ares/db.py

[Source](../../../../modules/ares/db.py) · [Index](../../README.md)

Small SQLite store for the parts of Ares that need to remember things
between sessions, beyond what Mnemosyne facts can hold:

  decisions   every plan / decision / career ranking Ares produced, so it
              can be revisited later and given an outcome.
  playbooks   saved, named analysis templates.

Same conventions as modules/dionysus/db.py: one connection, one lock,
WAL when on disk, schema created idempotently on open.

## _now

```python
_now() -> str
```

The present time in UTC, as text.

**Returns**

- `str`: The present time in UTC, as text.

## _tokens

```python
_tokens(text: str) -> set[str]
```

Take the words that carry meaning out of a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `set[str]`: The words, without fillers.

## AresDB

```python
class AresDB
```

Ares DB.

### AresDB.__init__

```python
__init__(db_path: str=':memory:')
```

Initialise the ``AresDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file. Defaults to ``':memory:'``.

### AresDB._init_schema

```python
_init_schema() -> None
```

Create the tables that don't exist yet.

### AresDB.add_decision

```python
add_decision(kind: str, topic: str, summary: str='', options: list | None=None, predicted_confidence: float | None=None) -> int
```

Save a decision with the options and how sure you were.

**Arguments**

- `kind` (`str`): Kind of item.
- `topic` (`str`): The subject.
- `summary` (`str`): The decision in short. Defaults to ``''``.
- `options` (`list | None`): Settings. Optional.
- `predicted_confidence` (`float | None`): How sure the advice was. Optional.

**Returns**

- `int`: The number of the new entry.

### AresDB.get_decision

```python
get_decision(decision_id: int) -> dict | None
```

Read one decision.

**Arguments**

- `decision_id` (`int`): Identifier of the decision.

**Returns**

- `dict | None`: One decision.

### AresDB.find_decision

```python
find_decision(topic: str, open_only: bool=False) -> dict | None
```

Best match for *topic* among the 200 most recent rows: most shared
meaningful words wins, newest wins ties. With no topic, returns the
newest row. None when nothing overlaps.

**Arguments**

- `topic` (`str`): The subject.
- `open_only` (`bool`): Whether only decisions without a result count. Defaults to ``False``.

**Returns**

- `dict | None`: The newest row. None if ``not rows``.

### AresDB.set_review

```python
set_review(decision_id: int, review_at: str) -> None
```

Set when a decision should be looked at again.

**Arguments**

- `decision_id` (`int`): Identifier of the decision.
- `review_at` (`str`): When to look back at it.

### AresDB.record_outcome

```python
record_outcome(decision_id: int, outcome: str, note: str='') -> None
```

Save how a decision turned out.

**Arguments**

- `decision_id` (`int`): Identifier of the decision.
- `outcome` (`str`): How it turned out.
- `note` (`str`): Note text. Defaults to ``''``.

### AresDB.resolved_with_confidence

```python
resolved_with_confidence() -> list[dict]
```

The decisions with both a forecast and an outcome, for measuring how sure you should be.

**Returns**

- `list[dict]`: The decisions with both a forecast and an outcome, for measuring how sure
  you should be.

### AresDB.recent

```python
recent(limit: int=5) -> list[dict]
```

The latest decisions.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: The latest decisions.

### AresDB.outcome_counts

```python
outcome_counts() -> dict
```

Count the decisions by outcome.

**Returns**

- `dict`: A dictionary with the details.

### AresDB.due_reviews

```python
due_reviews(now_iso: str) -> list[dict]
```

Unresolved decisions whose review date has passed.

**Arguments**

- `now_iso` (`str`): The present time as text.

**Returns**

- `list[dict]`: Unresolved decisions whose review date has passed.

### AresDB._key

```python
_key(name: str) -> str
```

Write a playbook's name so that spellings can be compared.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: A playbook's name so that spellings can be compared.

### AresDB.save_playbook

```python
save_playbook(name: str, analysis: str, criteria: str='', topic: str='', options: str='') -> bool
```

Insert or replace. Returns True if a playbook of that name already existed.

**Arguments**

- `name` (`str`): Name to use.
- `analysis` (`str`): What the advisor said at the time.
- `criteria` (`str`): What counts for this kind of decision. Defaults to ``''``.
- `topic` (`str`): The subject. Defaults to ``''``.
- `options` (`str`): Settings. Defaults to ``''``.

**Returns**

- `bool`: True for yes, False for no.

### AresDB.get_playbook

```python
get_playbook(name: str) -> dict | None
```

Read a playbook by name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `dict | None`: A playbook by name.

### AresDB.list_playbooks

```python
list_playbooks() -> list[dict]
```

All playbooks.

**Returns**

- `list[dict]`: All playbooks.

### AresDB.find_playbook_in_text

```python
find_playbook_in_text(text: str) -> dict | None
```

Longest saved playbook name that appears in *text*, if any.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `dict | None`: Longest saved playbook name that appears in *text*, if any.

### AresDB.touch_playbook

```python
touch_playbook(name: str) -> None
```

Note that a playbook was used.

**Arguments**

- `name` (`str`): Name to use.

### AresDB.delete_playbook

```python
delete_playbook(name: str) -> bool
```

Delete a playbook.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if there was something to change, otherwise False.
