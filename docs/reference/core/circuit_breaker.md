# core/circuit_breaker.py

[Source](../../../core/circuit_breaker.py) · [Index](../README.md)

Per-module circuit breakers.

Why
---
Before this, a module whose `handle()` kept raising — Pluto's Postgres
pool exhausted, Athena's Ollama call timing out on every request — was
still called fresh on every single query that routed to it. Each call
paid the full cost of failing (a network timeout, a DB connection
attempt) before `_dispatch_primary`'s existing try/except caught it and
fell back to a generic error string. A crashing module didn't take down
dispatch, but it did make every query that happened to route there slow
and useless for as long as the module stayed broken.

Design
------
Standard three-state breaker, one instance per module name:

  CLOSED     — normal. Calls go through. N consecutive failures opens it.
  OPEN       — calls are skipped entirely and a fast, honest fallback
               response is returned instead, until `cooldown_seconds`
               has elapsed.
  HALF_OPEN  — after cooldown, exactly one call is let through as a
               probe. Success closes the breaker; failure reopens it and
               resets the cooldown clock.

Deliberately per-module, not global: Pluto being down says nothing about
whether Athena is down, and `HestiaOrchestrator._dispatch_primary`'s
existing `_find_alternate_module` recovery path already assumes modules
fail independently.

This wraps `_dispatch_primary`'s try/except; it does not replace it. An
exception from `mod.handle()` is still caught there and turned into
`_GENERIC_ERROR` — the breaker's job is purely to avoid making that call
in the first place once a module has proven itself unreliable.

## CircuitState

```python
class CircuitState(Enum)
```

Possible circuit state values.

## _ModuleBreaker

```python
class _ModuleBreaker
```

Module breaker record.

## CircuitBreakerOpen

```python
class CircuitBreakerOpen(Exception)
```

Raised by :meth:`CircuitBreakerRegistry.guard` instead of calling
through, when the named module's breaker is open.

### CircuitBreakerOpen.__init__

```python
__init__(module: str, retry_after: float) -> None
```

Initialise the ``CircuitBreakerOpen``.

**Arguments**

- `module` (`str`): The module to work with.
- `retry_after` (`float`): How many seconds to wait before the next try.

## CircuitBreakerRegistry

```python
class CircuitBreakerRegistry
```

Owns one breaker per module name. Thread-safe: dispatch can be called
concurrently (see HestiaOrchestrator's own thread-safety note).

### CircuitBreakerRegistry.__init__

```python
__init__(failure_threshold: int=_DEFAULT_FAILURE_THRESHOLD, cooldown_seconds: float=_DEFAULT_COOLDOWN_SECONDS) -> None
```

Initialise the ``CircuitBreakerRegistry``.

**Arguments**

- `failure_threshold` (`int`): After how many failures in a row the module rests. Defaults to
  ``_DEFAULT_FAILURE_THRESHOLD``.
- `cooldown_seconds` (`float`): How many seconds to wait before the next try or message.
  Defaults to ``_DEFAULT_COOLDOWN_SECONDS``.

### CircuitBreakerRegistry._get

```python
_get(module: str) -> _ModuleBreaker
```

Find a module's circuit breaker, and make one on first use.

**Arguments**

- `module` (`str`): The module to work with.

**Returns**

- `_ModuleBreaker`: A module's circuit breaker.

### CircuitBreakerRegistry.before_call

```python
before_call(module: str) -> None
```

Call immediately before invoking *module*'s handler.

Raises :class:`CircuitBreakerOpen` if the call should be skipped.
Transitions OPEN -> HALF_OPEN once the cooldown has elapsed,
letting exactly one probe call through (the caller must report its
outcome via :meth:`record_success`/:meth:`record_failure`).

**Arguments**

- `module` (`str`): The name of the module.

**Raises**

- `CircuitBreakerOpen`: If ``elapsed < self.cooldown_seconds``.

### CircuitBreakerRegistry.record_success

```python
record_success(module: str) -> None
```

Call after a successful handle() — resets and closes the breaker.

**Arguments**

- `module` (`str`): The module to work with.

### CircuitBreakerRegistry.record_failure

```python
record_failure(module: str) -> None
```

Call after a failed handle() (an exception, per
`_dispatch_primary`'s existing except clause).

A failure during HALF_OPEN reopens immediately — the probe
failed, so there's no reason to let more real queries through
before the cooldown runs again.

**Arguments**

- `module` (`str`): The module to work with.

### CircuitBreakerRegistry._trip

```python
_trip(module: str, breaker: _ModuleBreaker) -> None
```

Open a module's breaker, so that it is left alone for the cool-down time.

**Arguments**

- `module` (`str`): The module to work with.
- `breaker` (`_ModuleBreaker`): The record of the module that failed.

### CircuitBreakerRegistry.state_of

```python
state_of(module: str) -> CircuitState
```

Say whether a module's breaker is closed, open or half open.

**Arguments**

- `module` (`str`): The module to work with.

**Returns**

- `CircuitState`: The ``CircuitState``.

### CircuitBreakerRegistry.reset

```python
reset(module: Optional[str]=None) -> None
```

Force-close one breaker, or every breaker if *module* is None.

**Arguments**

- `module` (`Optional[str]`): The name of the module. Optional.

### CircuitBreakerRegistry.snapshot

```python
snapshot() -> dict[str, dict]
```

Per-module state for diagnostics (surfaced via
Diagnostics.module_status() as an extra field, and readable from
modules_status).

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.
