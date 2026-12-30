# core/outcome.py

[Source](../../../core/outcome.py) · [Index](../README.md)

What a module's answer proves: done, waiting for a yes, still going, failed, or unknown.

## consequential

```python
consequential(intent: str) -> bool
```

Whether repeating or wrongly assuming this could matter outside Hestia: a send, a payment, a deletion.

## _did_nothing

```python
_did_nothing(raw: dict, message: str) -> bool
```

Whether a reply without a status says that a change wasn't made: an excuse, a question back, or a module that is unsure itself.

**Arguments**

- `raw` (`dict`): The module's response.
- `message` (`str`): Its words.

**Returns**

- `bool`: True if so.

## outcome

```python
outcome(raw: Any, *, writes: bool=False, proof: bool=False) -> str
```

Classifies a response.

**Arguments**

- `raw` (`Any`): The module's response.
- `writes` (`bool`): The request changes something, so an unfamiliar status is not taken as success.
- `proof` (`bool`): Words alone are not enough: a done status or a true ``ok``/``success`` is needed.
