# modules/prometheus/nav/route.py

[Source](../../../../../modules/prometheus/nav/route.py) · [Index](../../../README.md)

Deterministic routing for browsing requests (before any model call, so it also works with Ollama down). Like the
engineering router it only fires on unmistakable wording; everything else goes through the normal NLU.

## classify

```python
classify(text: str) -> Optional[str]
```

Recognise a request that needs the web.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: A request that needs the web. None when there is nothing to give.
