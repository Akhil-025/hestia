# modules/prometheus/headline_skills.py

[Source](../../../../modules/prometheus/headline_skills.py) · [Index](../../README.md)

Today's headlines, straight from a news feed. No page is opened and no language model writes anything, so it takes about a second.

## headlines

```python
headlines(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The headlines now, of a place, or about a subject.

Say, for example: "what is the news in Mumbai".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the place or subject.

**Returns**

- `tuple[str, dict]`: Seven headlines with their papers.

**Raises**

- `ValueError`: When the news can't be reached or has nothing.
