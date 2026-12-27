# modules/prometheus/nav/history.py

[Source](../../../../../modules/prometheus/nav/history.py) · [Index](../../../README.md)

Search your browsing history (read-only, on this computer): Chrome, Edge, Brave, Chromium, Vivaldi, Opera and
Firefox, every profile, plus the full text of every page Hestia itself read for you. The history files are copied
before reading, so the browser can stay open.

## Visit

```python
class Visit
```

Visit record.

## history_files

```python
history_files(extra_dirs: Optional[list]=None) -> list[tuple[str, str, str]]
```

[(browser, kind chromium|firefox, path)] that exist.

**Arguments**

- `extra_dirs` (`Optional[list]`): More folders with browser data. Optional.

**Returns**

- `list[tuple[str, str, str]]`: The entries, each a ``tuple``.

## _read

```python
_read(kind: str, path: str, since: float, limit: int=20000) -> list[tuple]
```

Read a browser's history from a copy, so that the browser isn't disturbed.

**Arguments**

- `kind` (`str`): Kind of item.
- `path` (`str`): Filesystem path to work on.
- `since` (`float`): Only from this time on.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20000``.

**Returns**

- `list[tuple]`: A browser's history from a copy.

## time_window

```python
time_window(text: str, now: Optional[datetime]=None) -> tuple[float, str]
```

Read the period that a request names.

**Arguments**

- `text` (`str`): The text to work on.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `tuple[float, str]`: The period that a request names.

## search

```python
search(query: str, since: float, files: Optional[list]=None, limit: int=10) -> list[Visit]
```

Find pages you have visited.

**Arguments**

- `query` (`str`): The user's query.
- `since` (`float`): Only from this time on.
- `files` (`Optional[list]`): The files. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[Visit]`: The entries, each a ``Visit``.
