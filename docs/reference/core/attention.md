# core/attention.py

[Source](../../../core/attention.py) · [Index](../README.md)

core/attention.py - what deserves your attention, and when to say it

Modules raise things (a bill due, a risk the Oracle sees, a follow-up nobody
answered, a goal falling behind). None of them decides whether to interrupt
you: that is Hestia's job, and this is where it is done.

Every item gets a score from how urgent its module says it is, what kind of
thing it is and how you have reacted to that kind before. Then:

* **urgent** items are spoken at once (focus mode lets them through when
  ``focus.allow_reminders`` is on);
* items scoring at least ``speak_threshold`` are spoken, at most
  ``max_spoken_per_hour`` of them an hour;
* everything else goes to the inbox, and the highest-scoring open items lead
  the morning brief (``top``).

The same text from the same kind is not repeated within ``dedupe_hours``.
Kinds you mute ("stop telling me about price alerts") are kept in the inbox
but never spoken. Muted kinds and your reactions are saved in
``data/attention.json``.

## AttentionItem

```python
class AttentionItem
```

One thing that wants your attention.

### AttentionItem.to_dict

```python
to_dict() -> dict
```

Write the item as a plain dictionary, so that it can be saved as JSON.

**Returns**

- `dict`: Its fields.

## item_from_envelope

```python
item_from_envelope(env: dict) -> Optional[AttentionItem]
```

Turn a watched event into an item, or None for anything else.

**Arguments**

- `env` (`dict`): A module event envelope (``type``, ``source``, ``payload``).

**Returns**

- `Optional[AttentionItem]`: The item, or None.

## AttentionEngine

```python
class AttentionEngine
```

Ranks what modules raise and decides between speaking now, the inbox and the brief.

### AttentionEngine.__init__

```python
__init__(speak: Callable[[dict], None], inbox: Any=None, config: Optional[dict]=None, state_path: Optional[str | Path]=None, clock: Callable[[], float]=time.time) -> None
```

Initialise the engine.

**Arguments**

- `speak` (`Callable[[dict], None]`): Emits a ``speak`` event (``text``, ``module``, ``priority``).
- `inbox` (`Any`): core.inbox.InboxStore for items not spoken. Optional.
- `config` (`Optional[dict]`): The ``attention:`` config section. Optional.
- `state_path` (`Optional[str | Path]`): JSON file for muted kinds and reactions. Optional (in memory).
- `clock` (`Callable[[], float]`): Time source (seconds). Defaults to ``time.time``.

### AttentionEngine._load

```python
_load() -> None
```

Read muted kinds and reactions from disk, when a state file is set.

### AttentionEngine._save

```python
_save() -> None
```

Write muted kinds and reactions to disk, when a state file is set.

### AttentionEngine.score

```python
score(item: AttentionItem, etype: str='') -> float
```

Score an item: urgency, kind of event, and how you reacted to this kind before.

**Arguments**

- `item` (`AttentionItem`): What wants your attention.
- `etype` (`str`): Its event type. Defaults to ``''``.

**Returns**

- `float`: The score (higher is more deserving).

### AttentionEngine.on_event

```python
on_event(env: dict) -> Optional[AttentionItem]
```

Take one module event; watched types are scored and delivered, anything else is ignored.

**Arguments**

- `env` (`dict`): The event envelope.

**Returns**

- `Optional[AttentionItem]`: The item as delivered, or None when ignored or a repeat.

### AttentionEngine.offer

```python
offer(item: AttentionItem, etype: str='') -> Optional[AttentionItem]
```

Score an item and deliver it: speak now, or keep it in the inbox and for the brief.

**Arguments**

- `item` (`AttentionItem`): What wants your attention.
- `etype` (`str`): Its event type. Defaults to ``''``.

**Returns**

- `Optional[AttentionItem]`: The item as delivered, or None when it repeats one delivered recently.

### AttentionEngine.top

```python
top(n: int=3, max_age_hours: float=36.0) -> list[dict]
```

The highest-scoring recent items, newest first among equals (for the morning brief).

**Arguments**

- `n` (`int`): How many. Defaults to ``3``.
- `max_age_hours` (`float`): Ignore items older than this. Defaults to ``36.0``.

**Returns**

- `list[dict]`: Items as dicts, best first.

### AttentionEngine.brief_lines

```python
brief_lines(n: int=3) -> list[str]
```

Lines for the morning brief: what most needs attention.

**Arguments**

- `n` (`int`): How many. Defaults to ``3``.

**Returns**

- `list[str]`: One sentence each.

### AttentionEngine.mute

```python
mute(kind: str) -> bool
```

Stop speaking items of *kind* (they still reach the inbox).

**Arguments**

- `kind` (`str`): An item kind (``price``, ``bill``, ``follow_up``, ``risk:burnout`` ...).

**Returns**

- `bool`: True when it was not muted before.

### AttentionEngine.unmute

```python
unmute(kind: str) -> bool
```

Speak items of *kind* again.

**Arguments**

- `kind` (`str`): An item kind.

**Returns**

- `bool`: True when it was muted.

### AttentionEngine.muted

```python
muted() -> list[str]
```

The kinds of message that you switched off.

**Returns**

- `list[str]`: Sorted kinds.

### AttentionEngine.react

```python
react(kind: str, useful: bool) -> None
```

Record that an item of *kind* was useful, or dismissed; later items of that kind score accordingly.

**Arguments**

- `kind` (`str`): The item kind.
- `useful` (`bool`): True for useful, False for dismissed.

### AttentionEngine.known_kinds

```python
known_kinds() -> list[str]
```

Kinds seen so far (for matching "mute price alerts" to a kind).

**Returns**

- `list[str]`: Sorted kinds.

## match_kind

```python
match_kind(words: str, known: list[str]) -> str
```

Find the kind of message that your words name; "price alerts" gives ``price``.

**Arguments**

- `words` (`str`): What you said.
- `known` (`list[str]`): Kinds seen so far.

**Returns**

- `str`: The kind, or the cleaned phrase when nothing known matches.
