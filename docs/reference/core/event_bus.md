# core/event_bus.py

[Source](../../../core/event_bus.py) · [Index](../README.md)

A thread-safe, priority-aware event bus with sync and async dispatch,
one-shot listeners, wildcard subscriptions, per-event error handling,
and structured logging.

## EventBusError

```python
class EventBusError(Exception)
```

Base exception for EventBus failures.

## CallbackError

```python
class CallbackError(EventBusError)
```

Raised (in sync mode) when a callback raises and no error handler is set.

## _Subscription

```python
class _Subscription
```

A registered callback with associated metadata.

Ordering is by priority (higher = earlier), so the list can be sorted
once after each `on()` call rather than on every `emit()`.

### _Subscription.__post_init__

```python
__post_init__() -> None
```

Validate and normalise fields after dataclass initialisation.

## EventBus

```python
class EventBus
```

Thread-safe event bus with sync and async dispatch.

Features
--------
- **Priority ordering**: callbacks with higher priority fire first.
- **One-shot listeners**: auto-unregister after the first firing.
- **Wildcard subscriptions**: subscribe to ``"*"`` to receive every event.
- **Error handler**: register a per-bus error callback; defaults to
  logging the exception without swallowing it in sync mode.
- **Thread naming**: async threads are named for easier debugging.
- **`listeners_for`**: introspect registered callbacks without locking
  internals.

Thread-safety
-------------
All mutations to the subscription registry are guarded by a single
``RLock`` (re-entrant so that error handlers can safely call `emit`).
The callback list is copied before iteration so that callbacks may
safely call `on` / `off` without deadlocking.

### EventBus.__init__

```python
__init__(error_handler: Optional[Callable[[str, BaseException], None]]=None) -> None
```

Initialise the ``EventBus``.

**Arguments**

- `error_handler`: Optional callable ``(event_name, exception) -> None`` invoked whenever a callback
  raises.  If *None*, exceptions are logged at ERROR level.  In sync mode the exception is also
  re-raised as a ``CallbackError`` after all callbacks have been attempted.

### EventBus.on

```python
on(event: str, callback: Callable[..., Any], *, priority: int=_DEFAULT_PRIORITY, one_shot: bool=False) -> None
```

Subscribe *callback* to *event*.

**Arguments**

- `event`: The event name, or ``"*"`` to receive all events.
- `callback`: Any callable; receives a single positional argument (the payload).
- `priority`: Higher values fire earlier.  Default is 0.
- `one_shot`: If ``True``, the subscription is removed after the first firing.

**Raises**

- `ValueError`: If *event* is an empty string.
- `TypeError`: If *callback* is not callable.

### EventBus.once

```python
once(event: str, callback: Callable[..., Any], *, priority: int=_DEFAULT_PRIORITY) -> None
```

Convenience wrapper for ``on(..., one_shot=True)``.

**Arguments**

- `event` (`str`): The event to handle.
- `callback` (`Callable[..., Any]`): Function to call.
- `priority` (`int`): Who hears it first; higher comes first. Defaults to
  ``_DEFAULT_PRIORITY``.

### EventBus.off

```python
off(event: str, callback: Callable[..., Any]) -> None
```

Unregister *callback* from *event*.

No-ops silently if the callback is not registered.

**Arguments**

- `event` (`str`): Unregister *callback* from *event*.
- `callback` (`Callable[..., Any]`): Unregister *callback* from *event*.

**Raises**

- `ValueError`: If *event* is an empty string.

### EventBus.clear

```python
clear(event: Optional[str]=None) -> None
```

Remove all subscriptions for *event*, or for every event if *None*.

**Arguments**

- `event`: Target event name, or ``None`` to clear everything.

### EventBus.emit

```python
emit(event: str, data: Any=None) -> None
```

Fire all callbacks for *event* asynchronously (one daemon thread each).

Wildcard subscribers registered with ``"*"`` are also notified.
One-shot subscriptions are removed before the thread is spawned.

**Arguments**

- `event` (`str`): The name of the event.
- `data` (`Any`): Input data. Optional.

**Raises**

- `ValueError`: If *event* is an empty string.

### EventBus.emit_sync

```python
emit_sync(event: str, data: Any=None) -> None
```

Fire all callbacks for *event* synchronously in the caller's thread.

**Arguments**

- `event` (`str`): The name of the event.
- `data` (`Any`): Input data. Optional.

**Raises**

- `ValueError`: If *event* is an empty string.
- `CallbackError`: If one or more callbacks raised and no custom error handler is set. All callbacks
  are attempted before the error is raised.

### EventBus.listeners_for

```python
listeners_for(event: str) -> list[Callable[..., Any]]
```

Return a snapshot of callbacks registered for *event*.

**Arguments**

- `event` (`str`): The name of the event.

**Returns**

- `list[Callable[..., Any]]`: A snapshot of callbacks registered for *event*.

### EventBus.events

```python
events() -> list[str]
```

Return a snapshot of all event names that have at least one subscriber.

**Returns**

- `list[str]`: A snapshot of all event names that have at least one subscriber.

### EventBus.subscriber_count

```python
subscriber_count(event: Optional[str]=None) -> int
```

Return the number of subscriptions for *event*, or the total if *None*.

**Arguments**

- `event` (`Optional[str]`): The name of the event. Optional.

**Returns**

- `int`: The number of subscriptions for *event*, or the total if *None*.

### EventBus._collect

```python
_collect(event: str, *, remove_one_shots: bool) -> list[Callable[..., Any]]
```

Return a deduplicated, ordered list of callbacks for *event* plus
wildcard subscribers.

One-shot subscriptions are atomically removed from the registry
before the list is returned.

**Arguments**

- `event` (`str`): The name of the event.
- `remove_one_shots` (`bool`): Whether to remove listeners that only wanted one event.

**Returns**

- `list[Callable[..., Any]]`: A deduplicated.

### EventBus._spawn

```python
_spawn(event: str, callback: Callable[..., Any], data: Any) -> None
```

Run a listener in the background, so that a slow one doesn't hold up the others.

**Arguments**

- `event` (`str`): The event to handle.
- `callback` (`Callable[..., Any]`): Function to call.
- `data` (`Any`): Input data.

### EventBus.shutdown

```python
shutdown() -> None
```

Wait for the running listeners and accept no more.

### EventBus._default_error_handler

```python
_default_error_handler(event: str, exc: BaseException) -> None
```

Log the exception; do not swallow it in sync paths.

**Arguments**

- `event` (`str`): The event to handle.
- `exc` (`BaseException`): The exception that was raised.

## _validate_event

```python
_validate_event(event: str) -> None
```

Refuse an empty event name.

**Arguments**

- `event` (`str`): The event to handle.

**Raises**

- `ValueError`: If ``not event or not event.strip()``.

## _validate_callback

```python
_validate_callback(callback: Callable[..., Any]) -> None
```

Refuse a listener that can't be called.

**Arguments**

- `callback` (`Callable[..., Any]`): Function to call.

**Raises**

- `TypeError`: If ``not callable(callback)``.

## _callback_name

```python
_callback_name(callback: Callable[..., Any]) -> str
```

Return a human-readable name for *callback* for use in log messages.

**Arguments**

- `callback` (`Callable[..., Any]`): The function that listens.

**Returns**

- `str`: A human-readable name for *callback* for use in log messages.
