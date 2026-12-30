# core/ack.py

[Source](../../../core/ack.py) · [Index](../README.md)

"On it." A person says something at once when an answer takes a while, and so does Hestia: only when nothing came within about a
second, once per request, and never when the answer is already there.

## words

```python
words() -> str
```

The next thing to say.

**Returns**

- `str`: Such as "On it."

## Ack

```python
class Ack
```

Speaks after a while unless it is called off.

### Ack.__init__

```python
__init__(say: Callable[[str], None], after: float) -> None
```

Start waiting.

**Arguments**

- `say` (`Callable[[str], None]`): Speaks without stopping anything else.
- `after` (`float`): Seconds to wait; 0 for never.

### Ack._go

```python
_go() -> None
```

Speak, unless the answer came in this very moment.

### Ack.off

```python
off() -> bool
```

The answer is there.

**Returns**

- `bool`: Whether something was said before.
