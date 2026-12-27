# modules/hecate/toolbox.py

[Source](../../../../modules/hecate/toolbox.py) · [Index](../../README.md)

Which of Hestia's abilities could help with a goal. Hecate already knows which module answers a request; the toolbox
turns that round for the agent (``core/agent.py``): given a goal in your words, it ranks every ability.

The ranking is BM25 over each ability's name and its example phrases, plus a nudge from experience: an ability that
helped with similar goals before rises, and one that failed sinks (a Beta average, so a few tries never dominate).

## _words

```python
_words(text: str) -> list[str]
```

Words that carry meaning, cut to a rough stem.

**Arguments**

- `text` (`str`): Any text.

**Returns**

- `list[str]`: Words that carry meaning, cut to a rough stem.

## Toolbox

```python
class Toolbox
```

Ranks abilities for a goal.

### Toolbox.__init__

```python
__init__(examples: Optional[dict[str, list[str]]]=None, path: Optional[str]=None, web: bool=False) -> None
```

Index the abilities.

**Arguments**

- `examples` (`Optional[dict[str, list[str]]]`): Intent -> example phrases; read from the NLU examples when omitted.
  Optional.
- `path` (`Optional[str]`): Where experience is kept; memory only when omitted. Optional.
- `web` (`bool`): Whether web searches count as looking. Defaults to ``False``.

### Toolbox._read_examples

```python
_read_examples() -> dict[str, list[str]]
```

Example phrases for every ability, and in ``details`` the names of the values each one takes.

**Returns**

- `dict[str, list[str]]`: Intent -> phrases.

### Toolbox.allowed

```python
allowed(intent: str) -> bool
```

Whether the agent may use an ability at all.

**Arguments**

- `intent` (`str`): The registry name.

**Returns**

- `bool`: False for conversation and for Hestia's own switches.

### Toolbox.risk

```python
risk(intent: str) -> Optional[str]
```

Whether an ability only looks or changes something, as far as the agent is concerned.

**Arguments**

- `intent` (`str`): The registry name.

**Returns**

- `Optional[str]`: ``READ``, another risk class, or None for an unknown name.

### Toolbox.rank

```python
rank(goal: str, k: int=20, modules: Optional[Iterable[str]]=None) -> list[dict]
```

The abilities most likely to help.

**Arguments**

- `goal` (`str`): What you want.
- `k` (`int`): How many. Defaults to ``20``.
- `modules` (`Optional[Iterable[str]]`): Only these modules. Optional.

**Returns**

- `list[dict]`: ``intent``, ``module``, ``example``, ``details``, ``risk`` and ``score``, best first.

### Toolbox.plain

```python
plain(text: str) -> tuple[str, str]
```

The lookup that a short request names outright, for when no language model is there to read it.

**Arguments**

- `text` (`str`): Such as "check my reminders".

**Returns**

- `tuple[str, str]`: The ability and the wording it understands; both empty when it isn't clear.

### Toolbox.trust

```python
trust(intent: str) -> float
```

How often an ability helped, from 0 to 1; 0.5 when never tried.

**Arguments**

- `intent` (`str`): The registry name.

**Returns**

- `float`: The average.

### Toolbox.learn

```python
learn(intent: str, helped: bool) -> None
```

Remember whether an ability gave something useful. Older experience fades.

**Arguments**

- `intent` (`str`): The registry name.
- `helped` (`bool`): Whether it did.
