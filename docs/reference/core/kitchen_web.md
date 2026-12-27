# core/kitchen_web.py

[Source](../../../core/kitchen_web.py) · [Index](../README.md)

The kitchen page (``/kitchen``) for a phone or tablet beside the stove: the open step in large letters, timers, the
ingredients to tick, the shopping list and what can be cooked. It does what the spoken commands do, through the same code.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.demeter`` is the module.

## _do

```python
_do(d: Any, what: str, b: dict) -> dict
```

Carry out one button.

**Arguments**

- `d` (`Any`): Demeter.
- `what` (`str`): The button.
- `b` (`dict`): Its details.

**Returns**

- `dict`: ``say``; and ``confirm`` with the question whether Apollo may log the meal.

**Raises**

- `ValueError`: When it is unknown or can't be done.
