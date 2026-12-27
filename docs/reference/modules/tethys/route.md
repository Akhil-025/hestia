# modules/tethys/route.py

[Source](../../../../modules/tethys/route.py) · [Index](../../README.md)

Decides, without a language model, whether a request is for Tethys and what it asks.

Two kinds of request count: an operation from the catalogue (``catalog.parse``), and the phrases below for Tethys's
own work (history, undo, snapshots, reports, scripts and routines). Those always name the laptop, so they never take
"show my notes" or "undo that" away from another module.

## Request

```python
class Request
```

What a request asks Tethys to do.

## _check

```python
_check(text: str) -> Optional[dict]
```

Read the condition of an "if" request.

**Arguments**

- `text` (`str`): The condition.

**Returns**

- `Optional[dict]`: Its title, script and values, or None if it isn't one Tethys can check.

## understand

```python
understand(text: str) -> Optional[Request]
```

Work out what a request asks of Tethys.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[Request]`: The request, or None if it isn't for Tethys.

**Raises**

- `BadValue`: If it is for Tethys but a value in it can't be used.

## classify

```python
classify(text: str) -> Optional[str]
```

The Tethys intent for a request, for the router.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: Such as ``"tethys_change"``, or None if the request isn't for Tethys.

## is_one_request

```python
is_one_request(text: str) -> bool
```

Whether a sentence with "and" in it is a single request for Tethys and must not be split in two.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True if so.
