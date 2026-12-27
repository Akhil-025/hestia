# core/trace.py

[Source](../../../core/trace.py) · [Index](../README.md)

Request tracing: one ``correlation_id`` follows a user request through routing,
plans, events and every module it touches, and a ``causation_id`` records which
event led to the current piece of work.

Both live in context variables, so they follow the code path (including
threads started with :func:`run_in_context`) without being passed by hand.

## new_id

```python
new_id() -> str
```

Return a new random identifier.

**Returns**

- `str`: A 32-character hexadecimal id.

## current_correlation

```python
current_correlation() -> Optional[str]
```

Return the correlation id of the request being handled, if any.

**Returns**

- `Optional[str]`: The correlation id, or None outside a traced request.

## current_causation

```python
current_causation() -> Optional[str]
```

Return the id of the event that caused the current work, if any.

**Returns**

- `Optional[str]`: The event id, or None when the work was not triggered by an event.

## request

```python
request(correlation_id: Optional[str]=None) -> Iterator[str]
```

Trace one request: everything inside shares one correlation id.

An id already in force is kept, so nested calls (a plan step inside a
request) stay on the same trace.

**Arguments**

- `correlation_id` (`Optional[str]`): Id to use; a new one is made when omitted and none is active.

**Yields**

- `str`: The correlation id in force inside the block.

## caused_by

```python
caused_by(envelope: dict) -> Iterator[None]
```

Mark the work inside the block as caused by *envelope*.

The envelope's correlation id is adopted too, so a chain of events keeps
the id of the request that started it.

**Arguments**

- `envelope` (`dict`): The event envelope being handled.

**Yields**

- `None`: Nothing; the ids are set for the duration of the block.

## run_in_context

```python
run_in_context(fn: Callable[..., Any]) -> Callable[..., Any]
```

Wrap *fn* so it runs with the trace ids that are active now.

Use it when handing work to another thread.

**Arguments**

- `fn` (`Callable[..., Any]`): The function to wrap.

**Returns**

- `Callable[..., Any]`: A function that runs *fn* inside a copy of the current context.
