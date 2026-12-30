# core/online.py

[Source](../../../core/online.py) · [Index](../README.md)

Whether this computer reaches the internet at all, so that "I couldn't ask" is never said as "there is nothing".

## offline

```python
offline(remember: float=20.0) -> bool
```

Whether no well-known server answers.

**Arguments**

- `remember` (`float`): How many seconds an answer stays valid. Defaults to ``20``.

**Returns**

- `bool`: True when there seems to be no internet.
