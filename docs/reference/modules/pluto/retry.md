# modules/pluto/retry.py

[Source](../../../../modules/pluto/retry.py) · [Index](../../README.md)

Retry decorator with exponential backoff and jitter.

## retry

```python
retry(max_retries: int=3, exceptions: Tuple[Type[Exception], ...]=(Exception,), delay: float=1.0, backoff: float=2.0, jitter: float=0.5, give_up_on: Tuple[Type[Exception], ...]=(), on_retry: Optional[Callable[[int, Exception, float], None]]=None) -> Callable
```

Retry decorator with exponential backoff and jitter.

``give_up_on``: exception types that propagate at once, without a retry
(for example a rate-limit error, where retrying only makes it worse).
``on_retry(attempt, exc, wait_seconds)``: called just before each sleep,
so callers can count retries. Both default to the old
behaviour.

**Arguments**

- `max_retries` (`int`): Maximum retries. Defaults to ``3``.
- `exceptions` (`Tuple[Type[Exception], ...]`): The errors after which it is tried again. Defaults
  to ``(Exception,)``.
- `delay` (`float`): How many seconds to wait between tries. Defaults to ``1.0``.
- `backoff` (`float`): By how much the wait grows after each failure. Defaults to ``2.0``.
- `jitter` (`float`): How much chance is in the wait, so that not all ask at once. Defaults to
  ``0.5``.
- `give_up_on` (`Tuple[Type[Exception], ...]`): ``give_up_on``: exception types that propagate at once,
  without a retry (for example a rate-limit error, where retrying only makes it worse). Defaults to
  ``()``.
- `on_retry` (`Optional[Callable[[int, Exception, float], None]]`): Is told about each new try.
  Optional.

**Returns**

- `Callable`: The ``Callable``.
