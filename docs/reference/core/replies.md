# core/replies.py

[Source](../../../core/replies.py) · [Index](../README.md)

The few small helpers that the module engines share for reading a request and shaping a reply.

## ok

```python
ok(response: str, data: Optional[dict[str, Any]]=None, confidence: float=0.9) -> dict[str, Any]
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict[str, Any]]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## err

```python
err(response: str) -> dict[str, Any]
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## clarify

```python
clarify(question: str) -> dict[str, Any]
```

Build a question back to you.

**Arguments**

- `question` (`str`): The user's question.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## extract

```python
extract(entities: dict, *keys: str) -> str
```

Return the first non-empty string value found under any of *keys*.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `str`: The parsed value.

## truthy

```python
truthy(value: Any) -> bool
```

True for True or a spoken-ish yes ("yes", "true", "review it"); False
for None, False and anything else.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `bool`: True for yes, False for no.

## bounded_int

```python
bounded_int(value: Any, default: int, low: int, high: int) -> int
```

Read a whole number and keep it within limits; the default when it isn't one.

**Arguments**

- `value` (`Any`): The value to work on.
- `default` (`int`): Value to fall back to.
- `low` (`int`): The least allowed value.
- `high` (`int`): The greatest allowed value.

**Returns**

- `int`: The number, within the limits.
