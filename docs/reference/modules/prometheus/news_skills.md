# modules/prometheus/news_skills.py

[Source](../../../../modules/prometheus/news_skills.py) · [Index](../../README.md)

The same subject in every newspaper and news service that is ready, side by side.

## news_sources

```python
news_sources(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The same subject in several newspapers and news services, side by side.

Say, for example: "headlines from every source about batteries".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the subject.

**Returns**

- `tuple[str, dict]`: Headlines per service.

**Raises**

- `ValueError`: When none answers.

## news

```python
news(q: str, each: int=5) -> list[dict]
```

Headlines about a subject from every news service that is ready.

**Arguments**

- `q` (`str`): The subject.
- `each` (`int`): How many from each. Defaults to ``5``.

**Returns**

- `list[dict]`: ``title``, ``url``, ``date``, ``from`` and ``via``.
