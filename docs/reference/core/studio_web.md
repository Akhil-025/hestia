# core/studio_web.py

[Source](../../../core/studio_web.py) · [Index](../README.md)

The studio page (``/studio``): say what should be made, watch how far it is, listen, watch and download. It does what the spoken
commands do, through the same code (``modules/orpheus/studio.py``). Files are given out only when they belong to a work.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.orpheus`` is the module.

## _state

```python
_state(s: Any) -> dict
```

What the page shows.

**Arguments**

- `s` (`Any`): The studio.

**Returns**

- `dict`: The works, newest first, and what can be chosen.

## _do

```python
_do(s: Any, b: dict) -> None
```

Carry out a button.

**Arguments**

- `s` (`Any`): The studio.
- `b` (`dict`): ``do`` and its details.

**Raises**

- `ValueError`: When it can't be done.
