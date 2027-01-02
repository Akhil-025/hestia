# modules/hestia/hearing_skills.py

[Source](../../../../modules/hestia/hearing_skills.py) · [Index](../../README.md)

Teaches Hestia the words that she always hears wrongly, and shows what she was taught.

## hear_teach

```python
hear_teach(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Remember what you mean by a word that she hears wrongly.

Say, for example: "when you hear notion bad, I mean Notepad".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``h`` is what she hears, ``w`` what you mean, ``off`` what to forget.

**Returns**

- `tuple[str, dict]`: What she does from now on.

**Raises**

- `ValueError`: When a guest asks, or the words can't be used.

## hear_taught

```python
hear_taught(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The words you taught her to put right.

Say, for example: "what words do you correct".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What she hears, with what you mean.

**Raises**

- `ValueError`: When a guest asks.
