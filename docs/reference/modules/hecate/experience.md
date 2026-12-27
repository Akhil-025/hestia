# modules/hecate/experience.py

[Source](../../../../modules/hecate/experience.py) · [Index](../../README.md)

What Hecate learns from working with the team: which ability delivers what is needed, and how fast, so that the better one is asked
first and one that never helps is left out; plans of a language model that worked, so that a similar goal needs no planning; and your own
wishes, such as leaving the weather out of trips.

## _key

```python
_key(goal: str) -> list[str]
```

What makes a goal this goal: its words that carry meaning, and its figures.

**Arguments**

- `goal` (`str`): The goal.

**Returns**

- `list[str]`: In a fixed order.

## Experience

```python
class Experience
```

How the team did, kept in one file.

### Experience.__init__

```python
__init__(path: Optional[str]=None) -> None
```

Read what is known.

**Arguments**

- `path` (`Optional[str]`): The file; memory only when omitted. Optional.

### Experience._save

```python
_save() -> None
```

Write it down.

### Experience.note

```python
note(intent: str, grade: float, seconds: float=0.0, weight: float=1.0) -> None
```

Remember how an ability did.

**Arguments**

- `intent` (`str`): The ability.
- `grade` (`float`): 0 to 1.
- `seconds` (`float`): How long it took. Defaults to ``0.0``.
- `weight` (`float`): How much this counts. Defaults to ``1.0``.

### Experience.trust

```python
trust(intent: str) -> float
```

How likely an ability is to help.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `float`: 0 to 1; about 0.67 for one that was never tried.

### Experience.seconds

```python
seconds(intent: str) -> float
```

How long an ability usually takes.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `float`: Seconds; 0 when it was never tried.

### Experience.order

```python
order(s: Strength) -> list[Way]
```

The ways to a strength, the most promising first. The usual order counts until experience clearly speaks against it.

**Arguments**

- `s` (`Strength`): What is needed.

**Returns**

- `list[Way]`: The ways.

### Experience.hopeless

```python
hopeless(s: Strength) -> bool
```

Whether nothing useful has come from any way to a strength in several tries.

**Arguments**

- `s` (`Strength`): What is needed.

**Returns**

- `bool`: True if so; after ten more goals it gets another chance.

### Experience.wish

```python
wish(kind: str, strength: str, add: bool) -> None
```

Remember what you want to have in or out.

**Arguments**

- `kind` (`str`): The kind of goal, or ``*`` for all.
- `strength` (`str`): How strong the word or wish is.
- `add` (`bool`): Whether to include it.

### Experience.wishes

```python
wishes(kind: str) -> dict[str, bool]
```

What you want to have in or out for a kind of goal.

**Arguments**

- `kind` (`str`): Which kind it is.

**Returns**

- `dict[str, bool]`: Strength -> whether to include it.

### Experience.keep_plan

```python
keep_plan(goal: str, steps: list[dict], score: float) -> None
```

Keep a plan that a language model made, when it worked.

**Arguments**

- `goal` (`str`): The goal.
- `steps` (`list[dict]`): The steps, as the model gave them.
- `score` (`float`): How well it went, 0 to 1.

### Experience.plan_for

```python
plan_for(goal: str) -> list[dict]
```

A plan that worked for the same goal in other words or another order.

**Arguments**

- `goal` (`str`): The goal.

**Returns**

- `list[dict]`: Its steps; empty when there is none. Another place or amount is another goal.

### Experience.forget_plan

```python
forget_plan(goal: str) -> None
```

Throw away the plan for a goal that went badly.

**Arguments**

- `goal` (`str`): The goal.

### Experience.report

```python
report() -> list[dict]
```

Every ability the team has used.

**Returns**

- `list[dict]`: ``intent``, ``trust``, ``seconds`` and ``uses``, the most used first.
