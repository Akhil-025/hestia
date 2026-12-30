# core/entity_ground.py

[Source](../../../core/entity_ground.py) · [Index](../README.md)

A number the language model takes out of a request must stand in the request. A small model turns "log 300 for tea" into 3000
now and then, and that would be saved as your expense. ``ground`` puts the number from your own words back where there can be
no doubt which one is meant, and otherwise leaves the value out, so that the module asks.

## figures

```python
figures(text: str) -> list[float]
```

Every number in a text, in digits or words.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `list[float]`: The numbers.

## _scales

```python
_scales(key: str) -> tuple[float, ...]
```

What a value may have been converted by.

**Arguments**

- `key` (`str`): The name of the value.

**Returns**

- `tuple[float, ...]`: Factors.

## ground

```python
ground(entities: dict[str, Any], text: str) -> dict[str, Any]
```

Keep only numbers that stand in the request.

**Arguments**

- `entities` (`dict[str, Any]`): What the language model took out of it.
- `text` (`str`): The request.

**Returns**

- `dict[str, Any]`: The same, with invented numbers put right or left out.
