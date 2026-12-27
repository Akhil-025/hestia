# core/citations.py

[Source](../../../core/citations.py) · [Index](../README.md)

Citation checking shared by every module that writes cited answers (Prometheus's navigator, Athena).

``verify(text, sources)`` looks at each sentence that cites [n]: the sentence's content words must mostly appear in
the cited source(s), and every number in it must appear in one of them. Sentences that fail are marked
"⚠(...)", references to sources that don't exist are removed, and a stats dict says how many claims were checked,
supported and flagged. Pure functions, no dependencies.

## verify

```python
verify(text: str, sources: Mapping[int, str], min_coverage: float=0.4) -> tuple[str, dict]
```

Compare each sentence that cites a source with that source, and mark the ones it doesn't
back.

**Arguments**

- `text` (`str`): The text to work on.
- `sources` (`Mapping[int, str]`): The sources.
- `min_coverage` (`float`): Minimum coverage. Defaults to ``0.4``.

**Returns**

- `tuple[str, dict]`: The comparison.

## note

```python
note(stats: dict) -> str
```

A one-line footnote for the reply, or ''.

**Arguments**

- `stats` (`dict`): What was found.

**Returns**

- `str`: A one-line footnote for the reply, or ''.
