# modules/prometheus/past_skills.py

[Source](../../../../modules/prometheus/past_skills.py) · [Index](../../README.md)

The web as it was: old copies of a page in the Internet Archive's Wayback Machine, what changed since, and keeping a page there.

## moment

```python
moment(text: str) -> str
```

A time in words as the archive writes it.

**Arguments**

- `text` (`str`): "2015", "March 2020", "3 years ago" or "last year".

**Returns**

- `str`: ``YYYYMMDD``.

## copy

```python
copy(url: str, near: str) -> dict
```

The kept copy closest to a day.

**Arguments**

- `url` (`str`): The address.
- `near` (`str`): ``YYYYMMDD``.

**Returns**

- `dict`: ``when`` (a date), ``url`` (to look at) and ``page`` (its text).

**Raises**

- `ValueError`: When none is kept.

## page_past

```python
page_past(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A page as it was at some time.

Say, for example: "what did wikipedia.org look like in 2010".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address, ``when`` the time.

**Returns**

- `tuple[str, dict]`: What it said, and the link to look at it.

## compare

```python
compare(old: str, new: str) -> tuple[list[str], list[str]]
```

Which sentences came and which went.

Say, for example: "compare my open tabs".

**Arguments**

- `old` (`str`): The earlier text.
- `new` (`str`): The later text.

**Returns**

- `tuple[list[str], list[str]]`: Added and removed ones, in their order.

## page_changes

```python
page_changes(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What a page says now that it didn't, and what it no longer says.

Say, for example: "what changed on example.com since last year".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address, ``when`` the time.

**Returns**

- `tuple[str, dict]`: The differences.

## page_archive

```python
page_archive(engine: Any, text: str, m: dict) -> Any
```

Ask the Internet Archive to keep a page, after a yes: the copy is public.

Say, for example: "archive https://example.com/article".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `Any`: The question, or where the copy is.
