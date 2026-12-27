# core/event_rules.py

[Source](../../../core/event_rules.py) · [Index](../README.md)

core/event_rules.py - "when this happens, do that"

Rules you set in plain words: "when I finish a focus session, log a glass of
water", "when a receipt is detected, log it", "when I log a workout, remind
me to stretch in 10 minutes". A rule pairs one contracted event type
(contracts/events/) with one action, which is classified once, when the rule
is made, into an intent and its entities.

When the event happens, the action runs as a one-step plan with origin
``rule`` (core/plans.py), so the autonomy policy decides as it always does:
read-only and trusted steps run, anything that sends, spends or deletes waits
for your yes. A rule's plan runs under a correlation id starting ``rule-``,
and events carrying such an id never fire rules, so two rules cannot set
each other off in a loop.

Rules are kept in ``data/event_rules.json``.

## parse_trigger

```python
parse_trigger(text: str) -> Optional[str]
```

Map the trigger half of a rule ("when I finish a focus session") to an event type.

**Arguments**

- `text` (`str`): The trigger words; "when", "whenever" and "after" are ignored.

**Returns**

- `Optional[str]`: The event type, or None when no known event matches.

## split_rule

```python
split_rule(text: str) -> Optional[tuple[str, str]]
```

Split "when X, do Y" (or "do Y when X") into its trigger and action.

**Arguments**

- `text` (`str`): The whole rule.

**Returns**

- `Optional[tuple[str, str]]`: ``(trigger, action)``, or None when it isn't a when-then sentence.

## Rule

```python
class Rule
```

One "when X, do Y" rule.

### Rule.to_dict

```python
to_dict() -> dict
```

Return the rule as a plain dict.

**Returns**

- `dict`: Its fields.

## RuleStore

```python
class RuleStore
```

Rules on disk (JSON), or in memory when no path is given.

### RuleStore.__init__

```python
__init__(path: Optional[str | Path]=None) -> None
```

Open the store.

**Arguments**

- `path` (`Optional[str | Path]`): JSON file. Optional (in memory).

### RuleStore._save

```python
_save() -> None
```

Write the rules to disk, when a path is set.

### RuleStore.add

```python
add(event_type: str, intent: str, args: dict, text: str) -> Rule
```

Add a rule.

**Arguments**

- `event_type` (`str`): Contracted event type to wait for.
- `intent` (`str`): Registry intent to run.
- `args` (`dict`): Its entities.
- `text` (`str`): The rule as you said it.

**Returns**

- `Rule`: The new rule.

**Raises**

- `ValueError`: When there are already ``MAX_RULES`` rules.

### RuleStore.delete

```python
delete(rule_id: int) -> Optional[Rule]
```

Delete a rule.

**Arguments**

- `rule_id` (`int`): Its number.

**Returns**

- `Optional[Rule]`: The deleted rule, or None when there was none.

### RuleStore.all

```python
all() -> list[Rule]
```

Return every rule, oldest first.

**Returns**

- `list[Rule]`: The rules.

### RuleStore.for_type

```python
for_type(event_type: str) -> list[Rule]
```

Return the enabled rules waiting for *event_type*.

**Arguments**

- `event_type` (`str`): The name of the event.

**Returns**

- `list[Rule]`: Matching rules.

### RuleStore.mark_fired

```python
mark_fired(rule: Rule, when: float) -> None
```

Count a firing.

**Arguments**

- `rule` (`Rule`): The rule that was used.
- `when` (`float`): When it fired.

## RuleEngine

```python
class RuleEngine
```

Runs a rule's action, through the plan runner, when its event happens.

### RuleEngine.__init__

```python
__init__(store: RuleStore, plans: Any, clock: Callable[[], float]=time.time, min_gap_seconds: float=60.0) -> None
```

Initialise the engine.

**Arguments**

- `store` (`RuleStore`): The rules.
- `plans` (`Any`): The plan runner (``create`` and ``run``), or a callable returning it.
- `clock` (`Callable[[], float]`): Time source. Defaults to ``time.time``.
- `min_gap_seconds` (`float`): A rule fires at most once in this many seconds. Defaults to ``60.0``.

### RuleEngine._runner

```python
_runner() -> Any
```

Give the part that runs plans.

**Returns**

- `Any`: The part that runs plans.

### RuleEngine.on_event

```python
on_event(env: dict) -> list[str]
```

Fire every rule waiting for this event's type.

**Arguments**

- `env` (`dict`): The event envelope.

**Returns**

- `list[str]`: Ids of the plans started.
