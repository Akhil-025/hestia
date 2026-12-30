# modules/hestia/confirm_skills.py

[Source](../../../../modules/hestia/confirm_skills.py) · [Index](../../README.md)

A checklist of what can only be proved on your own hardware. Tests with pretended devices can't show that your television reacts, so each
item stays unconfirmed until you say what you saw.

## _seen

```python
_seen() -> dict[int, dict]
```

What you reported so far.

**Returns**

- `dict[int, dict]`: Item number to its record.

## checks

```python
checks(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What to try on your own devices, and what you confirmed so far.

Say, for example: "show the hardware checklist".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list with your results.

## check_set

```python
check_set(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep what you saw on a real device.

Say, for example: "check 9 works".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` the item, ``how`` it went and a ``note``.

**Returns**

- `tuple[str, dict]`: What was kept and what is left.

**Raises**

- `ValueError`: When there is no such item.
