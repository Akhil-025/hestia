# core/later.py

[Source](../../../core/later.py) · [Index](../README.md)

Work that takes long doesn't keep you waiting: what isn't ready after a few seconds goes on in the background, and the result
comes to your Hestia inbox.

## run

```python
run(fn: Callable[[], Any], label: str, deliver: Optional[Callable[[str, str], None]], wait: Optional[float]=None) -> Any
```

Do something now, or go on with it in the background.

**Arguments**

- `fn` (`Callable[[], Any]`): The work; its result is a response dict.
- `label` (`str`): Your request, for the message.
- `deliver` (`Optional[Callable[[str, str], None]]`): Gets the request and the finished text. Without it, the work is waited for.
- `wait` (`Optional[float]`): Seconds to wait first. Defaults to ``WAIT``.

**Returns**

- `Any`: The result, or a response that says it goes on.

**Raises**

- `Exception`: Whatever the work raises while it is waited for.
