# modules/prometheus/feeds.py

[Source](../../../../modules/prometheus/feeds.py) · [Index](../../README.md)

Follow anything that has a feed: sites, blogs, YouTube channels, subreddits, GitHub projects, or a subject in the news.
Hestia looks every hour, keeps what is new, and says so in the inbox instead of interrupting you.

## _when

```python
_when(text: str) -> float
```

A date in a feed as a time.

**Arguments**

- `text` (`str`): As RFC 822 or ISO 8601.

**Returns**

- `float`: Seconds since 1970, or 0.

## read

```python
read(body: bytes, url: str='') -> dict
```

Read a feed: RSS, Atom, RDF or JSON Feed.

**Arguments**

- `body` (`bytes`): What came.
- `url` (`str`): Its address, for relative links. Defaults to ``''``.

**Returns**

- `dict`: ``title`` and ``items`` with ``title``, ``url``, ``when`` and ``about``.

**Raises**

- `ValueError`: When it is no feed.

## find

```python
find(what: str) -> tuple[str, dict]
```

The feed of a site, channel, subreddit or project, or of the news about a subject.

**Arguments**

- `what` (`str`): An address or "news about solid-state batteries".

**Returns**

- `tuple[str, dict]`: Its address and content.

**Raises**

- `ValueError`: When there is none.

## _mark

```python
_mark(item: dict) -> str
```

What tells an entry apart.

**Arguments**

- `item` (`dict`): The entry.

**Returns**

- `str`: Its address without tracking values.

## look

```python
look(f: dict) -> list[dict]
```

Fetch a followed feed and keep what is new.

**Arguments**

- `f` (`dict`): The feed's record.

**Returns**

- `list[dict]`: The new entries.

## check_all

```python
check_all(force: bool=False) -> int
```

Look at every feed whose turn it is. Runs in the background.

**Arguments**

- `force` (`bool`): Whether to look now, whatever the time. Defaults to ``False``.

**Returns**

- `int`: How many entries are new.

## follow

```python
follow(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Follow a site, channel, subreddit, project or subject.

Say, for example: "follow news about solid-state batteries".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is what.

**Returns**

- `tuple[str, dict]`: What is followed now.

**Raises**

- `ValueError`: When it has no feed or is followed already.

## feed_news

```python
feed_news(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What came in since you last asked.

Say, for example: "what's new in my feeds".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is a word to filter by.

**Returns**

- `tuple[str, dict]`: The new entries by feed.

**Raises**

- `ValueError`: When nothing is followed.

## feed_list

```python
feed_list(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What you follow.

Say, for example: "which feeds do I follow".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: What you follow.

## _mine

```python
_mine(name: Optional[str]) -> Optional[dict]
```

The followed feed with a name.

**Arguments**

- `name` (`Optional[str]`): What you called it.

**Returns**

- `Optional[dict]`: The record, or None.

## feed_stop

```python
feed_stop(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Stop following something.

Say, for example: "unfollow the verge".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is what.

**Returns**

- `tuple[str, dict]`: What was dropped.

**Raises**

- `ValueError`: When you don't follow it.

## inbox

```python
inbox() -> list[dict]
```

One line for the inbox when something came in.

**Returns**

- `list[dict]`: One item or none.
