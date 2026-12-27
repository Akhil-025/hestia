# modules/demeter/cook.py

[Source](../../../../modules/demeter/cook.py) · [Index](../../README.md)

Cooking a dish step by step, hands free. One dish is on the stove at a time; it is kept in Demeter's book, so a restart of
Hestia loses nothing. ``live()`` tells the phrases that only mean something while you cook ("next", "how much salt").

## live

```python
live() -> bool
```

Whether something is being cooked.

**Returns**

- `bool`: True if so.

## Stove

```python
class Stove
```

The dish being cooked.

### Stove.__init__

```python
__init__(engine: Any) -> None
```

Pick up where it stopped.

**Arguments**

- `engine` (`Any`): Demeter.

### Stove.get

```python
get() -> Optional[dict]
```

The session.

**Returns**

- `Optional[dict]`: ``recipe``, ``serves``, ``at`` (the step, from 0), ``tv``, ``started``; or None.

### Stove.need

```python
need() -> dict
```

The session, or a sentence.

**Returns**

- `dict`: As ``get``.

**Raises**

- `ValueError`: When nothing is being cooked.

### Stove.start

```python
start(r: dict, serves: float, tv: bool=False) -> dict
```

Begin a dish.

**Arguments**

- `r` (`dict`): The recipe.
- `serves` (`float`): For how many.
- `tv` (`bool`): Whether the TV follows along. Defaults to ``False``.

**Returns**

- `dict`: The session.

### Stove.clear

```python
clear() -> None
```

End it.

### Stove.go

```python
go(to: int) -> str
```

Open a step.

**Arguments**

- `to` (`int`): Its place from 0; -1 is the ingredients.

**Returns**

- `str`: What to say.

### Stove.words

```python
words(s: dict) -> str
```

The open step in words.

**Arguments**

- `s` (`dict`): The session.

**Returns**

- `str`: The step with the amounts it needs.

### Stove.used

```python
used(s: dict, step: str) -> list[str]
```

The amounts of what a step mentions.

**Arguments**

- `s` (`dict`): The session.
- `step` (`str`): Its text.

**Returns**

- `list[str]`: Such as "2 tbsp ghee".

### Stove.ask

```python
ask(what: str) -> str
```

How much of something.

**Arguments**

- `what` (`str`): The ingredient.

**Returns**

- `str`: The amount.

**Raises**

- `ValueError`: When the dish has none of it.
