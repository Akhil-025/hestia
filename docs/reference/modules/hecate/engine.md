# modules/hecate/engine.py

[Source](../../../../modules/hecate/engine.py) · [Index](../../README.md)

Hecate, who decides which module answers a request.

She tries several ways one after another, from the certain to the vague: the registry of intents, words
that belong to one module, the name of the intent, and at last a plain conversation.

## _DecisionContext

```python
class _DecisionContext
```

What every routing tier reads: the normalised query, intent and confidence, plus the raw NLU result,
the modules that are active and the trace each tier appends to.

## HecateEngine

```python
class HecateEngine(BaseModule)
```

Decision engine. The only component allowed to perform routing.
Hestia calls decide() once per query. No module calls decide() on another module.

Routing tiers, in order:
  1. Registry lookup       — any intent registered in intent_registry.py
                              dispatches directly, O(1). This covers
                              every module and intent Hestia has; it
                              used to be ~15 separate hand-written
                              `if intent in {...}` / `.startswith()`
                              blocks here (one per module, added
                              piecemeal over time), each a chance for a
                              new intent to be forgotten or for tier
                              ordering to shadow another tier's match.
                              See intent_registry.py's module docstring
                              for the drift that caused in practice.
  2. Text-trigger fallback — only reached when the NLU didn't return a
                              registered intent (typically "chat", or
                              something unrecognised). These compensate
                              for classification misses in phrasing the
                              small local model struggles with — that's
                              a model-accuracy problem, not a routing-
                              table problem, so it still needs explicit
                              handling here.
  3. Prefix fallback       — defense-in-depth for an intent that still
                              carries a real module's prefix but isn't
                              in the registry (e.g. a hallucinated
                              provider response, or a new module intent
                              added to a module before its registry
                              entry). Best-effort; the target module's
                              own can_handle() has final say.
  4. Keyword / cross-module — Artemis keyword matching and
                              compare/combine cross-module synthesis.
  5. Confidence-based       — generic high/low-confidence fallback to
                              core chat.

Two additions sit alongside the tiers:

  * Conference — a ``conference`` intent is not routed to
    one module. Hecate picks 2–3 modules whose data bears on the topic
    and marks the decision with ``conference=[...]``; the orchestrator
    then gathers each module's perspective and merges them. Hecate
    still only *decides*; she never calls a module.
  * Audit trail — every decision carries ``checked``, the
    ordered list of what was examined and what each check concluded,
    so "what did you check before answering that?" has a real answer
    rather than a reconstruction.

### HecateEngine.__init__

```python
__init__(classifier=None) -> None
```

Initialise the ``HecateEngine``.

**Arguments**

- `classifier`: The fast classifier. Optional.

### HecateEngine.attach_classifier

```python
attach_classifier(classifier) -> None
```

Install (or clear, with None) a ``ClassifierService``.

**Arguments**

- `classifier`: The fast classifier.

### HecateEngine._classifier_pick

```python
_classifier_pick(query: str, active_modules: list, trace: list)
```

A (intent, probability) the classifier is confident about for a
registered intent whose module is active, else None. Never raises.

**Arguments**

- `query` (`str`): The user's query.
- `active_modules` (`list`): The modules that are switched on.
- `trace` (`list`): The steps of the decision, for explaining it later.

**Returns**

- In this order: ``pred.intent`` and ``pred.probability``.

### HecateEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### HecateEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Refuse: Hecate decides who answers and answers nothing herself.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.

### HecateEngine.get_context

```python
get_context() -> dict
```

Share nothing; Hecate has no data of her own.

**Returns**

- `dict`: What other modules may know; empty when there is nothing.

### HecateEngine.decide

```python
decide(query: str, nlu_result: dict, active_modules: list) -> dict
```

Single routing decision. Returns:
    {
        "primary":    str,        # module name to dispatch to
        "secondary":  list[str],  # modules to call get_context() on first
        "confidence": float,
        "reason":     str,
        "synthesize": bool,
        "intent":     str | None, # overrides the NLU intent when set
        "conference": list[str] | None,  # modules seated
        "checked":    list[str],  # audit trail, in order
    }

**Arguments**

- `query` (`str`): The user's query.
- `nlu_result` (`dict`): What was understood of the request.
- `active_modules` (`list`): The modules that are switched on.

**Returns**

- `dict`: What was decided, with the keys above.

### HecateEngine._decide

```python
_decide(query: str, nlu_result: dict, active_modules: list, trace: list) -> dict
```

The tiered decision itself. Appends one line to *trace* for each
thing it examines, whether or not that check ended up deciding.

**Arguments**

- `query` (`str`): The user's query.
- `nlu_result` (`dict`): What was understood of the request.
- `active_modules` (`list`): The modules that are switched on.
- `trace` (`list`): Appends one line to *trace* for each thing it examines, whether or not that check
  ended up deciding.

**Returns**

- `dict`: The tiered decision itself.

### HecateEngine._decision_context

```python
_decision_context(query: str, nlu_result: dict, active_modules: list, trace: list) -> '_DecisionContext'
```

Normalise the NLU result into what every tier reads: lower-cased query, intent (case-folded, and
unwrapped from a generic PLATFORM_ACTION envelope) and a confidence that is always a float.

**Arguments**

- `query` (`str`): The user's query.
- `nlu_result` (`dict`): What was understood of the request.
- `active_modules` (`list`): The modules that are switched on.
- `trace` (`list`): The steps of the decision, for explaining it later.

**Returns**

- `'_DecisionContext'`: The value in its usual form.

### HecateEngine._tier_clarify

```python
_tier_clarify(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 0.5: low-confidence clarification. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_conference

```python
_tier_conference(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 0.7: conference. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_classifier_primary

```python
_tier_classifier_primary(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 0.8: trained classifier, "primary" mode. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_registry

```python
_tier_registry(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 1: Registry-driven direct dispatch. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_text_triggers

```python
_tier_text_triggers(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 2: Text trigger matching. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_prefix

```python
_tier_prefix(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 3: Prefix fallback (defense-in-depth). A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_keywords

```python
_tier_keywords(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 4: Keyword matching. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_cross_module

```python
_tier_cross_module(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 4.5: Cross-module queries. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_classifier_assist

```python
_tier_classifier_assist(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 4.9: trained classifier, "assist" mode. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_high_confidence

```python
_tier_high_confidence(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 5: High-confidence NLU non-chat intent. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._tier_low_confidence

```python
_tier_low_confidence(ctx: '_DecisionContext') -> Optional[dict]
```

Tier 6: Low-confidence -> force chat. A decision, or None to let the next tier try.

**Arguments**

- `ctx` (`'_DecisionContext'`): Conversation context (recent turns, user details and similar).

**Returns**

- `Optional[dict]`: A dictionary with the details. None when there is nothing to give.

### HecateEngine._conference_modules

```python
_conference_modules(q: str, entities: dict, active_modules: list) -> list
```

Pick the modules to seat at a conference.

An explicit ``entities["modules"]`` list (from the NLU, or a caller)
wins; otherwise modules are ranked by how many topic words the query
contains. Unknown or inactive modules are dropped, order is stable
(declaration order breaks ties), and the result is capped.

**Arguments**

- `q` (`str`): The search query.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `active_modules` (`list`): The modules that are switched on.

**Returns**

- `list`: The modules to seat at a conference.

### HecateEngine._match

```python
_match(text: str, triggers: list) -> bool
```

Whether one of the words that call for a module is in the request.

**Arguments**

- `text` (`str`): The text to work on.
- `triggers` (`list`): The rules, with the module that each calls for.

**Returns**

- `bool`: True if one of the words that call for a module is in the request, otherwise
  False.

### HecateEngine._route

```python
_route(primary: str, secondary: list, confidence: float, reason: str, synthesize: bool=False, intent: str=None, conference: list=None) -> dict
```

`intent`, when set, OVERRIDES the intent the orchestrator dispatches
to `primary` with (instead of the NLU's raw intent, stripped of its
module prefix).

This matters for text-trigger tiers (Tier 2 / Tier 4.5): those match
on the raw query string, not on `nlu_result["intent"]`, precisely
*because* the NLU intent is unreliable or absent for these phrasings
(e.g. it commonly falls back to "chat"). If Hecate names `primary`
without also correcting the intent, the orchestrator calls
`primary.can_handle(<unreliable NLU intent>)`, that returns False,
and the query gets silently rerouted to whichever OTHER module
happens to declare that intent (usually "core", via its chat
fallback) — discarding this routing decision entirely even though
Hecate matched it with full confidence. Tiers whose match already
comes from a trustworthy intent (Tier 1 / 3) don't need this; they
leave `intent` unset and the NLU's own intent is used as-is.

**Arguments**

- `primary` (`str`): The module that answers first.
- `secondary` (`list`): The modules that add something.
- `confidence` (`float`): How sure the answer is, from 0 to 1.
- `reason` (`str`): Why.
- `synthesize` (`bool`): Whether the answers of several modules are joined. Defaults to
  ``False``.
- `intent` (`str`): Intent name. Optional.
- `conference` (`list`): The modules that should talk it over. Optional.

**Returns**

- `dict`: A dictionary with ``primary``, ``secondary``, ``confidence``, ``reason``,
  ``synthesize``, ``intent`` and ``conference``.
