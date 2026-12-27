# modules/prometheus/sites.py

[Source](../../../../modules/prometheus/sites.py) · [Index](../../README.md)

Learn a whole site and ask it questions, offline: a manual, documentation, a course page. Hestia walks through it politely
(robots.txt is obeyed, one page at a time), keeps the text on this computer and answers with the pages it used.

## _db

```python
_db() -> sqlite3.Connection
```

The store of learned sites.

**Returns**

- `sqlite3.Connection`: Open and ready.

## known

```python
known() -> list[dict]
```

The sites that were learned.

**Returns**

- `list[dict]`: ``site``, ``start``, ``learned`` and ``pages``.

## _rules

```python
_rules(base: str) -> urllib.robotparser.RobotFileParser
```

What the site allows programs to read.

**Arguments**

- `base` (`str`): Scheme and host.

**Returns**

- `urllib.robotparser.RobotFileParser`: Its rules; everything when it has none.

## learn

```python
learn(start: str, most: int=MOST_PAGES, pause: float=PAUSE, state: Optional[dict]=None) -> dict
```

Walk through a site from a page, staying below its folder.

**Arguments**

- `start` (`str`): Where to begin.
- `most` (`int`): Most pages. Defaults to 80.
- `pause` (`float`): Seconds between two pages.
- `state` (`Optional[dict]`): Gets ``pages`` while it runs, and may carry ``stop``. Optional.

**Returns**

- `dict`: ``site``, ``pages`` and ``words``.

**Raises**

- `ValueError`: When nothing could be read.

## _named

```python
_named(text: str) -> Optional[str]
```

The learned site that a request names.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `Optional[str]`: Its name, or None.

## site_learn

```python
site_learn(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Read a site in the background, up to 80 pages.

Say, for example: "learn the site docs.openfoam.com".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When it is being read already.

## site_ask

```python
site_ask(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Answer from a learned site.

Say, for example: "ask docs.openfoam.com how to set up a mesh".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is the site, ``q`` the question.

**Returns**

- `tuple[str, dict]`: The answer with its pages.

**Raises**

- `ValueError`: When the site isn't known or says nothing.

## site_known

```python
site_known(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The learned sites, or forget one.

Say, for example: "which sites have you learned".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` when one is to be forgotten, ``s`` its name.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: When it wasn't learned.
