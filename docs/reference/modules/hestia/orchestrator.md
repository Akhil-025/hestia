# modules/hestia/orchestrator.py

[Source](../../../../modules/hestia/orchestrator.py) · [Index](../../README.md)

HestiaOrchestrator: routes queries through Hecate to registered modules.

Responsibilities
----------------
- Accept module registrations during startup.
- Accept a Hecate routing engine.
- For each query: normalise intent → enrich context → dispatch → optionally
  synthesise → update rolling context → return a plain string response.

Hestia (main.py) owns initialisation and wiring.
Orchestrator owns dispatch logic only.

## _registry_name

```python
_registry_name(module: str, intent: str) -> str
```

The registry's name for *intent* as dispatched to *module*. Dispatch strips the module prefix
("iris_forget_faces" -> "forget_faces"), but the risk table and ORCHESTRATOR_CONFIRMED use registry names, so
checking the stripped name let five destructive intents skip their confirmation step.

**Arguments**

- `module` (`str`): The name of the module.
- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `str`: The registry's name for *intent* as dispatched to *module*.

## _classify_yes_no

```python
_classify_yes_no(text: str) -> Optional[bool]
```

Read a short reply as yes or no. Only clear words count.

**Arguments**

- `text` (`str`): The reply.

**Returns**

- `Optional[bool]`: True for yes, False for no, None for anything else.

## OrchestratorError

```python
class OrchestratorError(Exception)
```

Base exception for orchestrator failures.

## ModuleNotRegisteredError

```python
class ModuleNotRegisteredError(OrchestratorError)
```

Raised when a required module is not found in the registry.

## DispatchResult

```python
class DispatchResult
```

Normalised output from a module's handle() call.

## PendingSlotFill

```python
class PendingSlotFill
```

A single missing entity value a module is waiting on.

Distinct from PendingConfirmation: that one waits for a yes/no verdict
on an already-fully-specified action; this one waits for the ONE
piece of information (a recipient, a title, a body) a module said it
was missing before it could even form a request to confirm. The
entire next raw query is taken verbatim as that value — see
HestiaOrchestrator._resolve_pending_slot for why that's the right
contract here even though it isn't for yes/no.

## _who_asks

```python
_who_asks() -> tuple[str, str, str]
```

Where a request comes from, so that only the same place can answer a question it raised.

**Returns**

- `tuple[str, str, str]`: The channel, the person or chat, and the device; all empty at this computer.

## PendingConfirmation

```python
class PendingConfirmation
```

A confirmation-gated action awaiting the user's next reply.

Held as single, instance-level state on the orchestrator (not per-
session) because Hestia is a single-user, single-conversation
assistant — see HestiaOrchestrator's class docstring.

## OrchestratorContext

```python
class OrchestratorContext
```

Rolling context passed to every module on each turn.

Kept as a dataclass so the shape is explicit and type-checked.

### OrchestratorContext.as_dict

```python
as_dict() -> dict[str, Any]
```

The conversation so far as a plain dict, as the modules get it.

**Returns**

- `dict[str, Any]`: A dictionary with ``recent_intents``, ``entities``, ``active_modules``,
  ``time_context`` and ``memory_context``.

### OrchestratorContext.push_intent

```python
push_intent(intent: str) -> None
```

Remember what was asked last; only the latest stay.

**Arguments**

- `intent` (`str`): Intent name.

### OrchestratorContext.apply_update

```python
apply_update(update: dict[str, Any]) -> None
```

Take over what a module wants to be remembered; unknown fields are refused.

**Arguments**

- `update` (`dict[str, Any]`): The incoming Telegram update.

### OrchestratorContext.maybe_expire_session

```python
maybe_expire_session(now: float, ttl_seconds: float) -> bool
```

Clear conversational state (recent_intents, entities,
time_context, memory_context — everything EXCEPT active_modules,
which is process-lifetime registration state, not conversation
state) if more than *ttl_seconds* has elapsed since the last turn.

Returns True if a reset happened. Called at the top of every
dispatch: without this, "add it to my list" three
hours after an unrelated conversation about a completely different
topic still had that topic's entities and recent_intents sitting
in context, because nothing ever cleared them between turns short
of a full restart.

**Arguments**

- `now` (`float`): Current time (injectable for tests).
- `ttl_seconds` (`float`): How many seconds it counts.

**Returns**

- `bool`: True if that was done, otherwise False.

## HestiaOrchestrator

```python
class HestiaOrchestrator
```

Routes all queries through Hecate to registered modules.

Thread-safety
-------------
Thread-safe for context mutations via an internal lock.

Concurrent dispatch calls are allowed, but may observe slightly stale
context snapshots (eventual consistency model). If strict consistency
is required, wrap dispatch() with an external lock.

### HestiaOrchestrator.__init__

```python
__init__(ollama_cfg: Optional[dict]=None, session_ttl_seconds: float=1800.0) -> None
```

Initialise the ``HestiaOrchestrator``.

**Arguments**

- `ollama_cfg` (`Optional[dict]`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `session_ttl_seconds` (`float`): After how many quiet seconds a conversation ends. Defaults
  to ``1800.0``.

### HestiaOrchestrator.register_hecate

```python
register_hecate(hecate: HecateEngine) -> None
```

Attach the Hecate routing engine.

**Arguments**

- `hecate` (`HecateEngine`): Hecate, who decides which module answers.

**Raises**

- `TypeError`: If ``not isinstance(hecate, HecateEngine)``.

### HestiaOrchestrator.register

```python
register(module: BaseModule) -> None
```

Register a module.

Call once per module during Hestia startup.

**Arguments**

- `module` (`BaseModule`): Raises: TypeError: If *module* does not implement BaseModule.

**Raises**

- `TypeError`: If *module* does not implement BaseModule.

### HestiaOrchestrator.unregister

```python
unregister(name: str) -> None
```

Remove a module from the registry at runtime.

**Arguments**

- `name` (`str`): Name to use.

### HestiaOrchestrator.attach_plans

```python
attach_plans(store_path: Optional[str]=None, policy_path: Optional[str]=None) -> Any
```

Create the plan runner, keeping plans and the autonomy policy on disk when paths are given.

**Arguments**

- `store_path` (`Optional[str]`): SQLite file for plans. Optional; in memory when omitted.
- `policy_path` (`Optional[str]`): JSON file for autonomy levels and the trust ledger. Optional.

**Returns**

- `Any`: The ``PlanRunner``.

### HestiaOrchestrator.plans

```python
plans() -> Any
```

The plan runner, created in memory on first use if ``attach_plans`` was not called.

**Returns**

- `Any`: The ``PlanRunner``.

### HestiaOrchestrator.registered_modules

```python
registered_modules() -> list[str]
```

Names of all currently registered modules.

**Returns**

- `list[str]`: Names of all currently registered modules.

### HestiaOrchestrator.attach_consensus

```python
attach_consensus(consensus: Optional[Any]) -> None
```

Install (or clear, with None) the tension-surfacing layer.

**Arguments**

- `consensus` (`Optional[Any]`): Finds out whether modules agree.

### HestiaOrchestrator.attach_conference

```python
attach_conference(conference: Optional[Any]) -> None
```

Install (or clear, with None) the multi-module conference.

**Arguments**

- `conference` (`Optional[Any]`): Lets several modules talk something over.

### HestiaOrchestrator.inbox_providers

```python
inbox_providers() -> dict[str, Any]
```

{module name: its ``inbox_items`` callable} for every registered module that offers one.
The orchestrator holds the modules, so it is the one place that can gather them; no module reads another.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

### HestiaOrchestrator.daily_score_providers

```python
daily_score_providers() -> dict[str, Any]
```

{module name: its ``daily_score_parts`` callable}, gathered here like inbox_providers.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

### HestiaOrchestrator.attach_whatif

```python
attach_whatif(whatif: Optional[Any]) -> None
```

Install (or clear, with None) the what-if simulator.

**Arguments**

- `whatif` (`Optional[Any]`): Answers questions that begin with "what if".

### HestiaOrchestrator.attach_event_bus

```python
attach_event_bus(bus: Optional[Any]) -> Optional[Any]
```

Let modules publish and subscribe to each other's events.

Gives every registered module (and any registered later) a ``.events``
publishing port and subscribes its ``EVENT_SUBSCRIPTIONS``; see
core/module_events.py. Pass None to turn it off. Returns the wiring
(its ``.ledger`` is the record of what was published).

**Arguments**

- `bus` (`Optional[Any]`): Event bus to publish to.

**Returns**

- `Optional[Any]`: The wiring . None if ``bus is None``.

### HestiaOrchestrator.attach_classifier

```python
attach_classifier(classifier: Optional[Any]) -> None
```

Give Hecate the trained intent classifier; None removes it.

**Arguments**

- `classifier` (`Optional[Any]`): The fast classifier.

### HestiaOrchestrator.attach_shadow

```python
attach_shadow(recorder: Optional[Any]) -> None
```

Install (or clear, with None) the shadow-mode recorder.

**Arguments**

- `recorder` (`Optional[Any]`): Compares two ways of deciding.

### HestiaOrchestrator.event_ledger

```python
event_ledger() -> Optional[Any]
```

The record of events between modules, if it is kept.

**Returns**

- `Optional[Any]`: The record of events between modules, if it is kept.

### HestiaOrchestrator._publish_handled

```python
_publish_handled(module: str, intent: str, ok: bool, ms: float) -> None
```

Publish ``intent.handled`` (never raises).

**Arguments**

- `module` (`str`): The module to work with.
- `intent` (`str`): Intent name.
- `ok` (`bool`): Whether it went well.
- `ms` (`float`): How long it took, in milliseconds.

### HestiaOrchestrator._act

```python
_act(mod: Any, name: str, intent: str, entities: dict, context: Optional[dict]) -> Any
```

``_acts``, and the screen shows who is at work.

**Arguments**

- `mod` (`Any`): The module.
- `name` (`str`): Its name.
- `intent` (`str`): Intent name, with or without the module's prefix.
- `entities` (`dict`): The details.
- `context` (`Optional[dict]`): Conversation context.

**Returns**

- `Any`: The module's answer, or a refusal.

### HestiaOrchestrator._acts

```python
_acts(mod: Any, name: str, intent: str, entities: dict, context: Optional[dict]) -> Any
```

Let a module answer, if your rules allow it, and note down everything that had consequences.

**Arguments**

- `mod` (`Any`): The module.
- `name` (`str`): Its name.
- `intent` (`str`): Intent name, with or without the module's prefix.
- `entities` (`dict`): The details.
- `context` (`Optional[dict]`): Conversation context.

**Returns**

- `Any`: The module's answer, or a refusal.

### HestiaOrchestrator.call_module

```python
call_module(name: str, intent: str, entities: dict, context: Optional[dict]=None) -> Optional[dict]
```

Ask one registered module a question on behalf of a layer that
spans modules (the conference). Goes through the same per-module
circuit breaker as a normal dispatch, never raises, and returns the
module's response dict, or None if it can't be asked.

This is the one sanctioned way for cross-module reasoning to read a
module: a module never holds another module, the orchestrator does.

**Arguments**

- `name` (`str`): Name to use.
- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`Optional[dict]`): Conversation context (recent turns, user details and similar). Optional.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### HestiaOrchestrator.dispatch

```python
dispatch(raw_query: str, nlu_result: dict[str, Any]) -> str
```

Route a query to the appropriate module and return a response string.

Runs inside a request trace (``core/trace.py``), so every event, plan step
and Query Port read caused by this query shares one correlation id.

**Arguments**

- `raw_query` (`str`): The user's text.
- `nlu_result` (`dict[str, Any]`): The NLU result for it.

**Returns**

- `str`: The reply text.

### HestiaOrchestrator._dispatch_untraced

```python
_dispatch_untraced(raw_query: str, nlu_result: dict[str, Any]) -> str
```

Route a query to the appropriate module and return a response string.

Steps
-----
1. Normalise the intent (strip module prefix).
2. Ask Hecate for a routing decision.
3. Enrich context from secondary modules.
4. Dispatch to the primary module.
5. Optionally synthesise secondary context into the response.
6. Update rolling context.

Never raises; all internal errors produce a graceful string response.

**Arguments**

- `raw_query` (`str`): Your own words.
- `nlu_result` (`dict[str, Any]`): What was understood of the request.

**Returns**

- `str`: The text.

### HestiaOrchestrator._stand_in

```python
_stand_in(response: 'DispatchResult', name: str, intent: str, raw_query: str) -> None
```

When a lookup failed because its source is down, let another module that can deliver the same answer it.

**Arguments**

- `response` (`'DispatchResult'`): The failed answer; replaced in place.
- `name` (`str`): The module that failed.
- `intent` (`str`): What it was asked for.
- `raw_query` (`str`): Your request.

### HestiaOrchestrator.try_stream_chat

```python
try_stream_chat(raw_query: str, nlu_result: dict[str, Any])
```

Return a generator of text chunks for a plain conversational turn
that can be streamed straight into TTS as it's produced, or
``None`` when this turn needs the full dispatch() machinery
instead.

Streams "core module, chat intent, nothing pending confirmation"
turns — including ones Hecate flagged for secondary-module
synthesis. In the blocking dispatch() path, synthesis costs a
second, fully-blocking LLM call after the first has already
finished (see _synthesize()); here, secondary context is folded
into the *same* streamed generation via core.stream_chat's
context_block (see its docstring), so synthesis no longer
disqualifies a turn from streaming. Any other case (any other
primary module, a non-chat intent, an awaited yes/no) still
returns None and the caller falls back to the ordinary blocking
dispatch(). That keeps this additive: it never changes *what*
gets answered, only whether — and how — the answer gets to start
speaking before the whole thing exists.

**Arguments**

- `raw_query` (`str`): Your own words.
- `nlu_result` (`dict[str, Any]`): What was understood of the request.

**Returns**

- A generator of text chunks for a plain conversational turn that can be streamed straight
  into TTS as it's produced.

### HestiaOrchestrator._is_new_request

```python
_is_new_request(raw_query: str, nlu_result: dict[str, Any]) -> bool
```

Whether the words after a question ("What's the email address for Priya?") are another request instead of the answer.

"What time is it" was taken as the address, and so was everything after it. Only a request that is certain counts:
one that a fixed phrase or a labelled example recognised, never the language model's opinion.

**Arguments**

- `raw_query` (`str`): Your words.
- `nlu_result` (`dict[str, Any]`): What was understood of them.

**Returns**

- `bool`: True to forget the question.

### HestiaOrchestrator._resolve_pending_slot

```python
_resolve_pending_slot(raw_query: str) -> Optional[str]
```

If a module is waiting on exactly one missing entity value from a
previous turn's clarifying question, consume this query VERBATIM
as that value and re-dispatch straight to the module, bypassing
Hecate and the NLU.

The whole-query-is-the-answer contract is deliberate, not a
shortcut: after "Who should I send it to?", running the reply
back through intent classification would be actively wrong — "raj
at gmail dot com" or "the usual group" isn't a new command, it's
an answer, and the NLU has no slot for "email recipient" to put it
in anyway. A wrong fill here costs exactly what a wrong fill would
have cost if the user had gotten it right the first time — for
send_email specifically, the existing yes/no confirmation gate
still stands between this and anything actually being sent.

Returns None if there is nothing pending (or it just expired), in
which case *raw_query* should be routed normally instead.

**Arguments**

- `raw_query` (`str`): Returns None if there is nothing pending (or it just expired), in which case
  *raw_query* should be routed normally instead.

**Returns**

- `Optional[str]`: The text. None if ``pending is None`` or ``module is None``.

### HestiaOrchestrator.is_pending_reply

```python
is_pending_reply(text: str) -> bool
```

True if a confirmation is pending and *text* is a clear yes/no.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `bool`: True if a confirmation is pending and *text* is a clear yes/no, otherwise False.

### HestiaOrchestrator._resolve_pending

```python
_resolve_pending(raw_query: str, intent: str='chat') -> Optional[str]
```

If a confirmation-gated action is awaiting a reply, consume this
query as that reply and return the resulting response string.
Returns None if there is nothing pending (or it just expired), in
which case *raw_query* should be routed normally instead.

An ambiguous reply (neither a clear yes nor a clear no) silently
drops the pending action rather than guessing — e.g. asking a
follow-up question about something unrelated must not later have a
stray "yes" accidentally send the email. The user simply has to
re-ask if they actually wanted it.

**Arguments**

- `raw_query` (`str`): Returns None if there is nothing pending (or it just expired), in which case
  *raw_query* should be routed normally instead.
- `intent` (`str`): What the words were recognised as. Defaults to ``'chat'``.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### HestiaOrchestrator._execute_confirmed

```python
_execute_confirmed(pending: PendingConfirmation) -> str
```

Actually perform a previously-confirmed action by re-dispatching
straight to the module that asked for confirmation, bypassing
Hecate — the routing decision was already made when the
confirmation question was first asked.

**Arguments**

- `pending` (`PendingConfirmation`): The step that waits for your yes.

**Returns**

- `str`: The text.

### HestiaOrchestrator.circuit_breaker_status

```python
circuit_breaker_status() -> dict[str, dict]
```

Per-module circuit breaker state, for diagnostics.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

### HestiaOrchestrator.last_decision

```python
last_decision() -> Optional[dict[str, Any]]
```

The most recent routing decision, or None before the first query.

A copy, so a caller inspecting it (the routing log, the
explain_routing intent) can't mutate the orchestrator's state.

**Returns**

- `Optional[dict[str, Any]]`: The most recent routing decision, or None before the first
  query.

### HestiaOrchestrator._route

```python
_route(raw_query: str, nlu_result: dict[str, Any]) -> dict[str, Any]
```

Return a Hecate routing decision, falling back gracefully.

**Arguments**

- `raw_query` (`str`): Your own words.
- `nlu_result` (`dict[str, Any]`): What was understood of the request.

**Returns**

- `dict[str, Any]`: A Hecate routing decision.

### HestiaOrchestrator._cross_module_reply

```python
_cross_module_reply(response: 'DispatchResult', intent: str, raw_query: str, entities: dict[str, Any], decision: dict[str, Any], context: dict[str, Any]) -> None
```

Replace *response* in place with the conference / what-if result
when that layer is attached and produced one. Never raises.

**Arguments**

- `response` (`'DispatchResult'`): What the first module answered.
- `intent` (`str`): Intent name.
- `raw_query` (`str`): Your own words.
- `entities` (`dict[str, Any]`): Entities the NLU extracted for this request.
- `decision` (`dict[str, Any]`): Which modules answer.
- `context` (`dict[str, Any]`): Conversation context (recent turns, user details and similar).

### HestiaOrchestrator._enrich_context

```python
_enrich_context(context: dict[str, Any], module_names: list[str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]
```

Update *context* in-place with each secondary module's get_context().

Failures are logged and skipped; a partial enrichment is always
better than aborting the request.

**Arguments**

- `context` (`dict[str, Any]`): What is known around the request.
- `module_names` (`list[str]`): The names of the modules.

**Returns**

- `tuple[dict[str, Any], dict[str, dict[str, Any]]]`: In this order: ``context`` and
  ``cache``.

### HestiaOrchestrator._dispatch_primary

```python
_dispatch_primary(*, primary_name: str, intent: str, raw_intent: str, entities: dict[str, Any], context: dict[str, Any], raw_query: str, nlu_result: dict[str, Any]) -> DispatchResult | str
```

Invoke the primary module's handle() and return a DispatchResult.

Falls back to chat on routing or capability mismatches.

**Arguments**

- `primary_name` (`str`): The module that answered first.
- `intent` (`str`): Intent name.
- `raw_intent` (`str`): The intent as the model wrote it.
- `entities` (`dict[str, Any]`): Entities the NLU extracted for this request.
- `context` (`dict[str, Any]`): Conversation context (recent turns, user details and similar).
- `raw_query` (`str`): Your own words.
- `nlu_result` (`dict[str, Any]`): What was understood of the request.

**Returns**

- `DispatchResult | str`: The module's answer.

### HestiaOrchestrator._find_alternate_module

```python
_find_alternate_module(intent: str, exclude: str) -> Optional[tuple[str, BaseModule]]
```

Look for a registered module (other than *exclude*) whose
``can_handle(intent)`` returns True.

Used only as a recovery path when Hecate's routing decision names
a module that doesn't actually support the (prefix-stripped)
intent — see ``_dispatch_primary``. Every module's ``can_handle``
is exact-set membership (never a wildcard), so this can't
accidentally hijack an unrelated query; it only catches genuinely
misrouted-but-validly-named intents.

**Arguments**

- `intent` (`str`): Intent name.
- `exclude` (`str`): The module that must not be chosen.

**Returns**

- `Optional[tuple[str, BaseModule]]`: In this order: ``name`` and ``candidate``. None when
  there is nothing to give.

### HestiaOrchestrator._synthesize

```python
_synthesize(query: str, primary_name: str, primary_response: str, secondary_context: dict[str, dict[str, Any]]) -> str
```

Ask the LLM to merge the primary response with secondary context.

Returns *primary_response* unchanged if synthesis fails.

**Arguments**

- `query` (`str`): The user's query.
- `primary_name` (`str`): The module that answered first.
- `primary_response` (`str`): Returns *primary_response* unchanged if synthesis fails.
- `secondary_context` (`dict[str, dict[str, Any]]`): What the other modules know.

**Returns**

- `str`: The finished text.

### HestiaOrchestrator._chat_fallback

```python
_chat_fallback(nlu_result: dict[str, Any], raw_query: str='') -> str
```

Answer as in a conversation when no module can.

**Arguments**

- `nlu_result` (`dict[str, Any]`): What was understood of the request.
- `raw_query` (`str`): Your own words. Defaults to ``''``.

**Returns**

- `str`: The finished text.

## _model_silent

```python
_model_silent(raw: Any, down: Optional[Callable[[], bool]]) -> Any
```

Name the reason when an ability failed because the language model doesn't run.

**Arguments**

- `raw` (`Any`): The module's reply.
- `down` (`Optional[Callable[[], bool]]`): Says whether the model can't be reached. Optional.

**Returns**

- `Any`: The reply, with the reason where it is certain.

## _short

```python
_short(text: Any) -> str
```

A request as a label.

**Arguments**

- `text` (`Any`): The request.

**Returns**

- `str`: At most sixty characters.

## _to_dispatch_result

```python
_to_dispatch_result(raw: Any) -> DispatchResult
```

Coerce a module's handle() return value to a DispatchResult.

Modules are expected to return a dict with at least a ``response`` key,
but we handle strings and unexpected types defensively.

**Arguments**

- `raw` (`Any`): What the module gave back.

**Returns**

- `DispatchResult`: The value as dispatch result.

## _build_context_block

```python
_build_context_block(secondary_context: dict[str, dict[str, Any]]) -> str
```

Render secondary context dicts as a readable block for the prompt.

**Arguments**

- `secondary_context` (`dict[str, dict[str, Any]]`): What the other modules know.

**Returns**

- `str`: The finished text.

## _build_synthesis_prompt

```python
_build_synthesis_prompt(query: str, primary_name: str, primary_response: str, context_block: str) -> str
```

Build the LLM synthesis prompt.

**Arguments**

- `query` (`str`): The user's query.
- `primary_name` (`str`): The module that answered first.
- `primary_response` (`str`): What that module answered.
- `context_block` (`str`): What other modules know about it.

**Returns**

- `str`: The LLM synthesis prompt.
