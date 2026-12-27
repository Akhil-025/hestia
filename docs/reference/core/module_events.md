# core/module_events.py

[Source](../../../core/module_events.py) · [Index](../README.md)

Module-to-module events through the bus, without modules ever
calling each other.

Why
---
``core/event_bus.py`` also carries front-end notifications (``speak``,
``wake_detected``, ``morning_brief_requested``). This layer adds facts that
modules publish about what they have done, so "when I log a workout, Artemis
should know" never needs one module to import another, which the architecture
forbids.

The contract
------------
* A module PUBLISHES with ``self.events.publish("expense_logged", {...})``. The
  orchestrator injects ``module.events`` when the module registers. The topic on
  the bus is ``"<module>.<event>"`` (``"pluto.expense_logged"``).
* A module SUBSCRIBES by declaring a class attribute::

      EVENT_SUBSCRIPTIONS = {"pluto.expense_logged": "on_expense_logged"}

  and a method ``on_expense_logged(self, envelope: dict) -> None``. A pattern
  ending in ``.*`` (``"pluto.*"``) matches every event from that module.
* The subscriber is given a plain-data *envelope*, never a reference to the
  publisher: ``id`` (increasing int), ``uid`` (globally unique), ``topic``,
  ``type`` (the canonical ``noun.verb`` name from ``contracts/events``),
  ``source``, ``ts``, ``payload``, ``subject_ref``, ``schema_version``,
  ``correlation_id`` (the user request), ``causation_id`` (the event that led
  to this one) and ``sensitivity``.
* Contracts (``core/event_contracts.py``): an event with a contract may only be
  published by its owner and only with a valid payload; anything else is
  refused and recorded. A subscription may name the topic
  (``artemis.habit_completed``) or the type (``habit.completed``).
* Delivery is at-least-once safe: each subscriber ignores an envelope ``uid``
  it has already handled.
* Delivery is asynchronous (the bus's worker pool), so a slow or failing
  subscriber can never delay or break the publisher, and a module is never
  handed its own events back. A failing subscriber counts toward its module's
  circuit breaker (the same breakers a normal dispatch uses), and the failure
  is recorded in the ledger as a dead letter instead of vanishing into a log.
* The orchestrator itself publishes ``intent.handled`` for every dispatched
  intent: ``{"module", "intent", "ok", "ms"}``.

Subscriber methods run on bus worker threads: they must be thread-safe.

## make_envelope

```python
make_envelope(topic: str, source: str, payload: Any, *, type_name: Optional[str]=None, subject_ref: Optional[dict]=None, schema_version: int=1, sensitivity: str='normal') -> dict
```

Build an event envelope.

The correlation and causation ids are taken from the current trace
(``core/trace.py``).

**Arguments**

- `topic` (`str`): Bus topic, ``<module>.<event>``.
- `source` (`str`): The publishing module.
- `payload` (`Any`): Event payload; None becomes ``{}``.
- `type_name` (`Optional[str]`): Canonical ``noun.verb`` type; defaults to the topic.
- `subject_ref` (`Optional[dict]`): Reference to the thing the event is about, such as
  ``{"noun": "expense", "id": 42}``. Optional.
- `schema_version` (`int`): Version of the payload schema. Defaults to ``1``.
- `sensitivity` (`str`): ``normal``, ``private`` or ``secret``. Defaults to ``'normal'``.

**Returns**

- `dict`: A dictionary with ``id``, ``uid``, ``topic``, ``type``, ``source``, ``ts``,
  ``payload``, ``subject_ref``, ``schema_version``, ``correlation_id``, ``causation_id``
  and ``sensitivity``.

## EventLedger

```python
class EventLedger
```

Bounded record of what was published and what failed to be delivered.

Subscribes to the bus wildcard, so it sees every event from every source
(including the audio/heartbeat ones), but only keeps the envelope metadata
for module events and counts the rest.

### EventLedger.__init__

```python
__init__(size: int=200) -> None
```

Initialise the ``EventLedger``.

**Arguments**

- `size` (`int`): How many events to remember. Defaults to ``200``.

### EventLedger.__call__

```python
__call__(data: Any) -> None
```

Listen to every event without doing anything, so that the event bus passes them all on.

**Arguments**

- `data` (`Any`): Input data.

### EventLedger.record_published

```python
record_published(envelope: dict) -> None
```

Note that an event was sent, without its content.

**Arguments**

- `envelope` (`dict`): The message with its number, sender and content.

### EventLedger.record_dead_letter

```python
record_dead_letter(envelope: dict, subscriber: str, error: BaseException) -> None
```

Note that a listener failed to handle an event.

**Arguments**

- `envelope` (`dict`): The message with its number, sender and content.
- `subscriber` (`str`): Who should have heard it.
- `error` (`BaseException`): What went wrong.

### EventLedger.record_refused

```python
record_refused(source: str, event: str, reason: str) -> None
```

Record an event a module tried to publish but was not allowed to.

**Arguments**

- `source` (`str`): The module that tried to publish.
- `event` (`str`): The event name or type.
- `reason` (`str`): Why it was refused.

### EventLedger.refused

```python
refused() -> list[dict]
```

Return the refused publishes, oldest first.

**Returns**

- `list[dict]`: One dict per refusal with ``source``, ``event``, ``reason`` and ``ts``.

### EventLedger.recent

```python
recent(limit: int=20) -> list[dict]
```

List the latest events.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: The latest events.

### EventLedger.dead_letters

```python
dead_letters() -> list[dict]
```

List the events that a listener failed on.

**Returns**

- `list[dict]`: The events that a listener failed on.

### EventLedger.counts

```python
counts() -> dict[str, int]
```

Count the events of each topic.

**Returns**

- `dict[str, int]`: What was collected, with ``str`` keys.

### EventLedger.summary

```python
summary() -> str
```

Say in a sentence how many events were sent and which were most common.

**Returns**

- `str`: The finished text.

## ModuleEventPort

```python
class ModuleEventPort
```

The publishing handle a module gets as ``self.events``.

### ModuleEventPort.__init__

```python
__init__(bus, module: str, ledger: Optional[EventLedger]=None) -> None
```

Initialise the ``ModuleEventPort``.

**Arguments**

- `bus`: Event bus to publish to.
- `module` (`str`): The module to work with.
- `ledger` (`Optional[EventLedger]`): Remembers which events were handled. Optional.

### ModuleEventPort.publish

```python
publish(event: str, payload: Optional[dict]=None, *, subject_ref: Optional[dict]=None) -> Optional[int]
```

Publish an event from this module.

*event* is the module-local name (``habit_completed``, published as
``<module>.habit_completed``) or a contracted type (``alert.raised``).
Never raises: publishing must not break a handler that has already done
its real work, so a refused event is logged and recorded instead.

**Arguments**

- `event` (`str`): Event name or contracted type.
- `payload` (`Optional[dict]`): Event payload. Optional.
- `subject_ref` (`Optional[dict]`): Reference to the thing the event is about. Optional.

**Returns**

- `Optional[int]`: The envelope id, or None when the event was refused.

### ModuleEventPort._refuse

```python
_refuse(event: str, reason: str) -> None
```

Record a refused publish in the ledger.

**Arguments**

- `event` (`str`): The event name or type that was refused.
- `reason` (`str`): Why it was refused.

## publish_envelope

```python
publish_envelope(bus, ledger: Optional[EventLedger], env: dict) -> None
```

Note an event in the ledger and send it to whoever listens.

**Arguments**

- `bus`: Event bus to publish to.
- `ledger` (`Optional[EventLedger]`): Remembers which events were handled.
- `env` (`dict`): The environment variables; the real ones when left out.

## _bus_key

```python
_bus_key(pattern: str) -> str
```

Return the bus event a subscription *pattern* must listen on.

Wildcards and shared contract types listen on ``*``; a contracted type
listens on its contract's topic; anything else is already a topic.

**Arguments**

- `pattern` (`str`): The subscription pattern.

**Returns**

- `str`: The bus event name to register on.

## topic_matches

```python
topic_matches(pattern: str, topic: str) -> bool
```

Whether an event's topic fits a pattern such as ``apollo.*``.

**Arguments**

- `pattern` (`str`): Pattern to match.
- `topic` (`str`): The name of the event.

**Returns**

- `bool`: True if an event's topic fits a pattern such as ``apollo.*``, otherwise False.

## _is_wild

```python
_is_wild(pattern: str) -> bool
```

Return whether wild.

**Arguments**

- `pattern` (`str`): Pattern to match.

**Returns**

- `bool`: True if wild, otherwise False.

## valid_pattern

```python
valid_pattern(pattern: str) -> bool
```

Whether a pattern is well formed.

**Arguments**

- `pattern` (`str`): Pattern to match.

**Returns**

- `bool`: True if a pattern is well formed, otherwise False.

## ModuleEventWiring

```python
class ModuleEventWiring
```

Connects modules' ``EVENT_SUBSCRIPTIONS`` to the bus.

Owned by the orchestrator. ``guard`` is the orchestrator's circuit-breaker
hook: ``guard.before(module)`` raises when the module's breaker is open,
``guard.success(module)`` / ``guard.failure(module)`` record the outcome.

### ModuleEventWiring.__init__

```python
__init__(bus, guard, ledger: Optional[EventLedger]=None) -> None
```

Initialise the ``ModuleEventWiring``.

**Arguments**

- `bus`: Event bus to publish to.
- `guard`: Notices events that answer each other without end.
- `ledger` (`Optional[EventLedger]`): Remembers which events were handled. Optional.

### ModuleEventWiring.attach

```python
attach(module) -> list[str]
```

Give *module* its publishing port and subscribe its handlers.
Returns the patterns subscribed. Bad declarations are skipped with a
warning rather than failing registration.

**Arguments**

- `module`: The module.

**Returns**

- `list[str]`: The patterns subscribed.

### ModuleEventWiring.detach

```python
detach(name: str) -> None
```

Stop a module from listening.

**Arguments**

- `name` (`str`): Name to use.

### ModuleEventWiring._make_callback

```python
_make_callback(module: str, pattern: str, handler: Callable) -> Callable
```

Build a callback.

**Arguments**

- `module` (`str`): The module to work with.
- `pattern` (`str`): Pattern to match.
- `handler` (`Callable`): Handler to call.

**Returns**

- `Callable`: A callback.

### ModuleEventWiring.subscriptions

```python
subscriptions() -> dict[str, list[str]]
```

List which module listens to what.

**Returns**

- `dict[str, list[str]]`: Which module listens to what.
