# modules/base.py

[Source](../../../modules/base.py) · [Index](../README.md)

What every module has in common.

A module inherits from ``BaseModule`` and answers requests in ``handle``. ``CONTRIBUTING.md`` shows how to
write one.

## _NoEvents

```python
class _NoEvents
```

Stand-in until the orchestrator registers the module and injects the real port (core/module_events.py), so a
module built on its own (tests, scripts) can publish without checking first. Publishing is never an error.

### _NoEvents.publish

```python
publish(event: str, payload: Optional[dict]=None, **kwargs) -> None
```

Accept and drop an event (no bus is attached yet).

**Arguments**

- `event` (`str`): Event name or contracted type.
- `payload` (`Optional[dict]`): Event payload. Optional.
- `**kwargs`: Extra publish options such as ``subject_ref``, ignored.

## _offer_skills

```python
_offer_skills(cls: type) -> None
```

Let an engine answer its skills' intents before its own.

**Arguments**

- `cls` (`type`): An engine class with ``SKILLS`` set and its own ``can_handle`` and ``handle``.

## BaseModule

```python
class BaseModule(ABC)
```

Mandatory contract for every Hestia module.
Hestia calls only: can_handle(), handle(), get_context().
Internal methods (query, search, remember, etc.) are private implementation details.

Intent naming convention: `_INTENTS` (if defined by a subclass) must contain
unprefixed, lowercase snake_case intent names (e.g. "analyse_risk"). Do NOT
include the module prefix (e.g. "ares_") — the orchestrator strips it before
dispatching, so a prefixed entry in `_INTENTS` will never match.

### BaseModule.__init_subclass__

```python
__init_subclass__(**kwargs) -> None
```

Hook run when a subclass is created.

**Arguments**

- `**kwargs`: Extra keyword arguments, passed through.

**Raises**

- `ValueError`: If ``not _INTENT_RE.match(intent)``.

### BaseModule.can_handle

```python
can_handle(intent: str) -> bool
```

Return True if this module can process the given intent.

**Arguments**

- `intent` (`str`): Intent name.

### BaseModule.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Process the intent and return a response dict.
Must always return:
    {
        "response": str,        # spoken/displayed output
        "data": dict,           # structured payload (may be empty)
        "confidence": float,    # 0.0–1.0
    }
Optionally include:
    "context_update": dict      # merged into Hestia's shared context

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

### BaseModule.get_context

```python
get_context() -> dict
```

Return ambient context this module wants to share with others.
Called by Hestia before dispatching to secondary modules.
Default: empty — override where useful.

**Returns**

- `dict`: Ambient context this module wants to share with others.
