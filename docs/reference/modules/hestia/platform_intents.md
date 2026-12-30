# modules/hestia/platform_intents.py

[Source](../../../../modules/hestia/platform_intents.py) · [Index](../../README.md)

Your say over how Hestia works on her own: plans waiting for a yes, how much
she may do without asking (and how much trust each action has earned), your
"when this happens, do that" rules, and which alerts are spoken.

All of these are Hestia's own (the orchestrator runs plans and rules; the
attention engine decides what to say), so they are answered by the core
module. ``CoreModule.attach_platform`` connects the pieces.

## _ok

```python
_ok(text: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a reply.

**Arguments**

- `text` (`str`): The reply.
- `data` (`Optional[dict]`): Structured data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict.

## _number

```python
_number(entities: dict, raw: str, *keys: str) -> Optional[str]
```

Find an id or number the user gave ("plan 2", "rule 3", "the abc123 plan").

**Arguments**

- `entities` (`dict`): The details that were read out of the request.
- `raw` (`str`): The user's words.
- `*keys` (`str`): Entity names to try first.

**Returns**

- `Optional[str]`: The id as text, or None.

## _names_same_thing

```python
_names_same_thing(action: str, intent: str) -> bool
```

Whether an intent the classifier guessed is really what *action* describes: they must share a
meaningful word ("logging water" and ``apollo_log_water``). A permission must never rest on a guess.

**Arguments**

- `action` (`str`): The user's words for the action.
- `intent` (`str`): The guessed intent.

**Returns**

- `bool`: True if so.

## PlatformIntentsMixin

```python
class PlatformIntentsMixin
```

Plan, autonomy, rule and attention handlers for CoreModule.

### PlatformIntentsMixin.attach_platform

```python
attach_platform(plans: Optional[Callable[[], Any]]=None, rules: Any=None, attention: Any=None, classify: Optional[Callable[[str], dict]]=None) -> None
```

Connect the plan runner, the rules, the attention engine and the NLU.

**Arguments**

- `plans` (`Optional[Callable[[], Any]]`): Returns the orchestrator's PlanRunner. Optional.
- `rules` (`Any`): core.event_rules.RuleStore. Optional.
- `attention` (`Any`): core.attention.AttentionEngine. Optional.
- `classify` (`Optional[Callable[[str], dict]]`): Text to NLU result, used to understand a rule's action.
  Optional.

### PlatformIntentsMixin._platform

```python
_platform(intent: str, entities: dict, raw: str) -> dict
```

Answer one of ``PLATFORM_INTENTS``.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlatformIntentsMixin._runner

```python
_runner() -> Any
```

Return the plan runner, or None.

**Returns**

- `Any`: The plan runner.

### PlatformIntentsMixin._find_plan

```python
_find_plan(entities: dict, raw: str, statuses: tuple=_OPEN) -> Any
```

Find the plan meant: by id, or the newest one in *statuses*.

**Arguments**

- `entities` (`dict`): The details that were read out of the request.
- `raw` (`str`): The user's words.
- `statuses` (`tuple`): Statuses to look in when no id is given. Defaults to the open ones.

**Returns**

- `Any`: The plan, or None.

### PlatformIntentsMixin._pf_plans_pending

```python
_pf_plans_pending(entities: dict, raw: str) -> dict
```

List plans waiting for you: proposals, and plans paused at a step that needs a yes.

**Arguments**

- `entities` (`dict`): Unused.
- `raw` (`str`): Unused.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_plan_approve

```python
_pf_plan_approve(entities: dict, raw: str) -> dict
```

Approve a plan (the newest waiting one when no id is given) and run it.

**Arguments**

- `entities` (`dict`): ``plan_id``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_plan_settle

```python
_pf_plan_settle(entities: dict, raw: str) -> dict
```

Record whether an unclear step happened.

**Arguments**

- `entities` (`dict`): ``plan_id``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_plan_cancel

```python
_pf_plan_cancel(entities: dict, raw: str) -> dict
```

Cancel a plan that hasn't finished.

**Arguments**

- `entities` (`dict`): ``plan_id``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_plan_undo

```python
_pf_plan_undo(entities: dict, raw: str) -> dict
```

Undo everything a plan wrote, as one action (the newest finished plan when no id is given).

**Arguments**

- `entities` (`dict`): ``plan_id``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._resolve_intent

```python
_resolve_intent(entities: dict, raw: str) -> Optional[str]
```

Work out which registry intent the user means ("logging water" -> ``apollo_log_water``).

**Arguments**

- `entities` (`dict`): ``intent`` or ``action``.
- `raw` (`str`): The user's words.

**Returns**

- `Optional[str]`: The intent, or None.

### PlatformIntentsMixin._policy

```python
_policy() -> Any
```

Return the autonomy policy, or None.

**Returns**

- `Any`: The autonomy policy.

### PlatformIntentsMixin._pf_autonomy_status

```python
_pf_autonomy_status(entities: dict, raw: str) -> dict
```

What Hestia may do without asking, and what trust each action has earned.

**Arguments**

- `entities` (`dict`): ``intent`` or ``action`` to ask about one. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_autonomy_grant

```python
_pf_autonomy_grant(entities: dict, raw: str) -> dict
```

Let an action run without asking (act and tell), or silently, within its hard ceiling.

**Arguments**

- `entities` (`dict`): ``intent`` or ``action``; ``level`` (``silent`` or ``tell``). Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_autonomy_reset

```python
_pf_autonomy_reset(entities: dict, raw: str) -> dict
```

Put an action back to its default level (asking first, where that is the default).

**Arguments**

- `entities` (`dict`): ``intent`` or ``action``.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_rule_add

```python
_pf_rule_add(entities: dict, raw: str) -> dict
```

Make a "when this happens, do that" rule.

**Arguments**

- `entities` (`dict`): ``trigger`` and ``action``, or the whole sentence in the raw query.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_rule_list

```python
_pf_rule_list(entities: dict, raw: str) -> dict
```

List your rules.

**Arguments**

- `entities` (`dict`): Unused.
- `raw` (`str`): Unused.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_rule_delete

```python
_pf_rule_delete(entities: dict, raw: str) -> dict
```

Delete a rule by its number.

**Arguments**

- `entities` (`dict`): ``rule_id``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_attention_mute

```python
_pf_attention_mute(entities: dict, raw: str) -> dict
```

Stop reading out one kind of alert (it still reaches the inbox).

**Arguments**

- `entities` (`dict`): ``kind``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_attention_unmute

```python
_pf_attention_unmute(entities: dict, raw: str) -> dict
```

Read out one kind of alert again.

**Arguments**

- `entities` (`dict`): ``kind``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict.

### PlatformIntentsMixin._pf_attention_top

```python
_pf_attention_top(entities: dict, raw: str) -> dict
```

What most needs your attention right now, ranked.

**Arguments**

- `entities` (`dict`): Unused.
- `raw` (`str`): Unused.

**Returns**

- `dict`: Response dict.
