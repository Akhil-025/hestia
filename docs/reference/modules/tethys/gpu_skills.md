# modules/tethys/gpu_skills.py

[Source](../../../../modules/tethys/gpu_skills.py) · [Index](../../README.md)

Asking what the graphics card does for Hestia, and emptying it for other programs.

## graphics_card

```python
graphics_card(te: Any, text: str, m: dict) -> tuple[str, dict]
```

What the graphics card does, and taking the language model off it.

Say, for example: "are you using my GPU" or "free my GPU".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``free`` to empty the card.

**Returns**

- `tuple[str, dict]`: Sentences and the figures.
