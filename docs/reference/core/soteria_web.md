# core/soteria_web.py

[Source](../../../core/soteria_web.py) · [Index](../README.md)

The Soteria page (``/soteria``) and what it asks for. A button on the page is your yes; the page shows what will happen
first. Changes follow the same rule as in chat: only from this computer or a device you marked as trusted.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.soteria`` is the module.

## _numbers

```python
_numbers(rows: Any) -> list[int]
```

Whole numbers from a request.

**Arguments**

- `rows` (`Any`): What was sent.

**Returns**

- `list[int]`: Whole numbers from a request.

## _do

```python
_do(s: Any, what: str, b: dict, here: bool) -> dict
```

Carry out one button.

**Arguments**

- `s` (`Any`): Soteria.
- `what` (`str`): The button.
- `b` (`dict`): Its details.
- `here` (`bool`): Whether the request comes from this computer or a trusted device.

**Returns**

- `dict`: What came of it.

**Raises**

- `ValueError`: When it isn't allowed or unknown.
