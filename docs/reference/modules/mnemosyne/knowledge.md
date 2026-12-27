# modules/mnemosyne/knowledge.py

[Source](../../../../modules/mnemosyne/knowledge.py) · [Index](../../README.md)

Four things Mnemosyne keeps about what she knows:

* **Provenance.** Every change to a fact is recorded: the old value, the new
  one, where each came from and when. "How do you know my city is Pune?"
  answers from this.
* **Contradictions.** Something you said yourself is never overwritten by
  something a module inferred. When the two disagree the inferred value is
  set aside as a contradiction for you to settle ("keep the new one").
* **People.** Who someone is to you and what you've said about them ("Priya
  is my manager, she likes green tea").
* **Lifelog.** A dated line for the things you do that modules report
  (habits done, workouts, books finished, words written, reminders that
  fired, documents added, focus sessions), so "what did I do last week?" has
  an answer. Events marked secret (money) are never logged.

Kept in ``knowledge.db`` next to Mnemosyne's main database.

## _now

```python
_now() -> str
```

Return the current UTC time as ISO text.

**Returns**

- `str`: The time.

## _name_key

```python
_name_key(name: str) -> str
```

Normalise a person's name for lookup.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `str`: Lower-case, single-spaced.

## KnowledgeStore

```python
class KnowledgeStore
```

SQLite store for fact history, contradictions, people and the lifelog.

### KnowledgeStore.__init__

```python
__init__(db_path: str | Path) -> None
```

Open (and create) the store.

**Arguments**

- `db_path` (`str | Path`): The SQLite file, or ``:memory:``.

### KnowledgeStore.record_change

```python
record_change(key: str, old: Optional[str], old_source: Optional[str], new: str, new_source: str) -> None
```

Record one change to a fact.

**Arguments**

- `key` (`str`): The fact key.
- `old` (`Optional[str]`): Previous value (None for a new fact).
- `old_source` (`Optional[str]`): Where the previous value came from.
- `new` (`str`): The new value.
- `new_source` (`str`): Where the new value came from.

### KnowledgeStore.history

```python
history(key: str, limit: int=10) -> list[dict]
```

Return a fact's changes, newest first.

**Arguments**

- `key` (`str`): The fact key.
- `limit` (`int`): How many. Defaults to ``10``.

**Returns**

- `list[dict]`: Change rows.

### KnowledgeStore.add_conflict

```python
add_conflict(key: str, kept: str, kept_source: str, other: str, other_source: str) -> int
```

Set aside a value that contradicts one you stated.

**Arguments**

- `key` (`str`): The fact key.
- `kept` (`str`): The value kept (yours).
- `kept_source` (`str`): Its source.
- `other` (`str`): The contradicting value.
- `other_source` (`str`): Where it came from.

**Returns**

- `int`: The conflict id (an open one for the same key and value is reused).

### KnowledgeStore.open_conflicts

```python
open_conflicts() -> list[dict]
```

Return unsettled contradictions, oldest first.

**Returns**

- `list[dict]`: Conflict rows.

### KnowledgeStore.resolve

```python
resolve(conflict_id: int, how: str) -> Optional[dict]
```

Mark a contradiction settled.

**Arguments**

- `conflict_id` (`int`): Its id.
- `how` (`str`): ``kept`` or ``replaced``.

**Returns**

- `Optional[dict]`: The conflict, or None when there is no open one with that id.

### KnowledgeStore.note_person

```python
note_person(name: str, relation: str='', note: str='') -> dict
```

Add or update someone: who they are to you, and one more thing about them.

**Arguments**

- `name` (`str`): Their name.
- `relation` (`str`): Who they are to you ("my manager"). Defaults to ``''``.
- `note` (`str`): Something about them. Defaults to ``''``.

**Returns**

- `dict`: The person as stored.

### KnowledgeStore.person

```python
person(name: str) -> Optional[dict]
```

Return one person.

**Arguments**

- `name` (`str`): Their name.

**Returns**

- `Optional[dict]`: ``name``, ``relation``, ``notes``, ``updated``, or None.

### KnowledgeStore.people

```python
people() -> list[dict]
```

Return everyone, most recently updated first.

**Returns**

- `list[dict]`: Everyone, most recently updated first.

### KnowledgeStore.log

```python
log(module: str, kind: str, text: str, at: Optional[datetime]=None) -> None
```

Add a lifelog line.

**Arguments**

- `module` (`str`): The module that reported it.
- `kind` (`str`): Event type.
- `text` (`str`): What happened.
- `at` (`Optional[datetime]`): When (local time). Optional; now.

### KnowledgeStore.days

```python
days(start: date, end: date) -> list[dict]
```

Lifelog lines from *start* to *end* inclusive, oldest first.

**Arguments**

- `start` (`date`): First day.
- `end` (`date`): Last day.

**Returns**

- `list[dict]`: Lines (``day``, ``at``, ``module``, ``kind``, ``text``).

## lifelog_line

```python
lifelog_line(etype: str, payload: dict) -> Optional[str]
```

Word one event as a lifelog line.

**Arguments**

- `etype` (`str`): Event type.
- `payload` (`dict`): Its payload.

**Returns**

- `Optional[str]`: The line, or None when the event isn't one the lifelog keeps.

## _Blank

```python
class _Blank(dict)
```

A format map that leaves missing fields blank.

### _Blank.__missing__

```python
__missing__(key: str) -> str
```

Return an empty string for a missing field.

**Arguments**

- `key` (`str`): Field name.

**Returns**

- `str`: An empty string for a missing field.

## parse_period

```python
parse_period(text: str, today: date) -> tuple[date, date, str]
```

Read the period a lifelog question asks about.

**Arguments**

- `text` (`str`): The question ("what did I do yesterday", "last week", "on 2026-03-02").
- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[date, date, str]`: ``(start, end, label)``; today when no period is named.

## KnowledgeMixin

```python
class KnowledgeMixin
```

Provenance, contradiction, people and lifelog handlers for MnemosyneEngine (needs ``self.knowledge``).

### KnowledgeMixin._knowledge_store

```python
_knowledge_store() -> Optional[KnowledgeStore]
```

Return the store, or None when it couldn't be opened.

**Returns**

- `Optional[KnowledgeStore]`: The store.

### KnowledgeMixin.check_fact_change

```python
check_fact_change(key: str, value: str, source: str) -> str
```

Decide what a new value does to a stored fact, and record it.

**Arguments**

- `key` (`str`): The fact key.
- `value` (`str`): The new value.
- `source` (`str`): Where it came from.

**Returns**

- `str`: ``new``, ``same``, ``changed`` or ``conflict`` (a non-user source contradicting a value you
  stated; the caller keeps yours).

### KnowledgeMixin.on_life_event

```python
on_life_event(envelope: dict) -> None
```

Add a lifelog line for an activity another module reported.

**Arguments**

- `envelope` (`dict`): The event envelope.

### KnowledgeMixin._dispatch_knowledge

```python
_dispatch_knowledge(intent: str, entities: dict, raw: str) -> dict
```

Answer one of ``KNOWLEDGE_INTENTS``.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### KnowledgeMixin._k_fact_provenance

```python
_k_fact_provenance(entities: dict, raw: str) -> dict
```

Where a fact came from and how it has changed.

**Arguments**

- `entities` (`dict`): ``key`` (or ``topic``).
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_contradictions

```python
_k_contradictions(entities: dict, raw: str) -> dict
```

List values modules reported that disagree with what you told me.

**Arguments**

- `entities` (`dict`): Unused.
- `raw` (`str`): Unused.

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_resolve_contradiction

```python
_k_resolve_contradiction(entities: dict, raw: str) -> dict
```

Settle a contradiction: keep your value, or take the new one.

**Arguments**

- `entities` (`dict`): ``id``; ``keep`` (``mine`` or ``new``).
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_person_note

```python
_k_person_note(entities: dict, raw: str) -> dict
```

Remember who someone is to you, or something about them.

**Arguments**

- `entities` (`dict`): ``name``, ``relation`` and ``note``.
- `raw` (`str`): The user's words ("Priya is my manager", "remember Priya likes green tea").

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_person_info

```python
_k_person_info(entities: dict, raw: str) -> dict
```

What you've told me about someone.

**Arguments**

- `entities` (`dict`): ``name``.
- `raw` (`str`): The user's words ("who is Priya").

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_people_list

```python
_k_people_list(entities: dict, raw: str) -> dict
```

Everyone you've told me about.

**Arguments**

- `entities` (`dict`): Unused.
- `raw` (`str`): Unused.

**Returns**

- `dict`: Response dict.

### KnowledgeMixin._k_lifelog

```python
_k_lifelog(entities: dict, raw: str) -> dict
```

What you did on a day or over a period, from what modules reported.

**Arguments**

- `entities` (`dict`): ``period`` or ``date``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.
