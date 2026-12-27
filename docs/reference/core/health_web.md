# core/health_web.py

[Source](../../../core/health_web.py) · [Index](../README.md)

Apollo's page (``/apollo``): first aid that also opens without the internet, a beat for CPR, guided breathing, your vital
signs with their course, today's medicines and how you are doing. It uses the same code as the spoken commands.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.apollo`` is the module.

## state

```python
state(ap: Any) -> dict
```

What the page shows.

**Arguments**

- `ap` (`Any`): Apollo.

**Returns**

- `dict`: Areas, vital signs with 60 days, and today's medicines.

## _do

```python
_do(ap: Any, what: str, b: dict) -> dict
```

Carry out one button.

**Arguments**

- `ap` (`Any`): Apollo.
- `what` (`str`): The button.
- `b` (`dict`): Its details.

**Returns**

- `dict`: ``say`` and ``level``.

**Raises**

- `ValueError`: When it is unknown or a figure can't be right.
