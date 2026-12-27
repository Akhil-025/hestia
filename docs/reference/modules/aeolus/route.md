# modules/aeolus/route.py

[Source](../../../../modules/aeolus/route.py) · [Index](../../README.md)

Decides, without a language model, whether a request is about the house and what it asks.

Commands ("turn off the fan") and automations ("at sunset, turn on the porch light") have their own readers. The phrases
below cover the rest. Each names the house, a kind of device or a home measurement, so nothing is taken from another
module: "what's the temperature" alone is the weather, "what's the temperature in the bedroom" is the house.

## Request

```python
class Request
```

What a request asks of the house.

## _about_home

```python
_about_home(intent: str, action: str, a: dict) -> bool
```

Whether a loosely worded phrase really names something in the house.

**Arguments**

- `intent` (`str`): The intent it would be.
- `action` (`str`): What should be done, such as ``turn_on``.
- `a` (`dict`): The captured words.

**Returns**

- `bool`: True if it does.

## understand

```python
understand(text: str) -> Optional[Request]
```

Work out what a request asks of the house.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[Request]`: The request, or None if it isn't about the house.

## classify

```python
classify(text: str) -> Optional[str]
```

The Aeolus intent for a request, for the router.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: Such as ``"aeolus_control"``, or None if the request isn't about the house.
