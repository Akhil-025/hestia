# modules/charon/route.py

[Source](../../../../modules/charon/route.py) · [Index](../../README.md)

Decides, without a language model, whether a request is about travel and what it asks.

Each phrase names a trip, a journey, a booking or a travel document. "What's the weather in Goa" stays with Chronos,
"convert 100 dollars" with Pluto and "status of flight AI 542" with Prometheus.

## Request

```python
class Request
```

What a request asks about travel.

## _sound

```python
_sound(intent: str, action: str, g: dict, body: str) -> bool
```

Whether a loosely worded phrase is really about travel.

**Arguments**

- `intent` (`str`): The intent it would be.
- `action` (`str`): Which kind of travel request it is.
- `g` (`dict`): The captured words.
- `body` (`str`): The whole request.

**Returns**

- `bool`: True if so.

## understand

```python
understand(text: str) -> Optional[Request]
```

Work out what a request asks about travel.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[Request]`: The request, or None if it isn't about travel.

## classify

```python
classify(text: str) -> Optional[str]
```

The Charon intent for a request, for the router.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: Such as ``"charon_trip"``, or None if the request isn't about travel.
