# core/db_maintenance.py

[Source](../../../core/db_maintenance.py) · [Index](../README.md)

core/db_maintenance.py  (DB maintenance)

Off-peak housekeeping for Hestia's SQLite files. SQLite doesn't hand freed
pages back to the OS: a database that had lots of rows deleted stays big until
it is VACUUMed. This checks how much of each file is free space and only
vacuums when that is worth doing.

Safety properties (each is tested):
- Never deletes or changes data: VACUUM only rebuilds the file.
- Skips a database that is busy/locked and reports it, so the caller retries
  on its next tick instead of blocking a live module.
- Checks free disk first (VACUUM can need up to ~2x the file size).
- At most once per ``min_interval_days`` per database.
- Only touches files that really are SQLite databases.

## DBMaintenance

```python
class DBMaintenance
```

DB maintenance.

### DBMaintenance.__init__

```python
__init__(paths: Optional[Iterable[str | Path]]=None, root: Optional[Path]=None, *, discover: bool=True, free_ratio_threshold: float=0.2, min_free_pages: int=64, min_interval_days: int=7, state_path: Optional[Path]=None, busy_timeout_ms: int=2000, disk_headroom: float=2.0) -> None
```

Initialise the ``DBMaintenance``.

**Arguments**

- `paths` (`Optional[Iterable[str | Path]]`): The files. Optional.
- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `discover` (`bool`): Whether to look for every database under ``data/``. Defaults to
  ``True``.
- `free_ratio_threshold` (`float`): How much of the file may be empty before it is packed, as
  a share. Defaults to ``0.2``.
- `min_free_pages` (`int`): Minimum free pages. Defaults to ``64``.
- `min_interval_days` (`int`): Minimum interval days. Defaults to ``7``.
- `state_path` (`Optional[Path]`): The file that remembers the last run. Optional.
- `busy_timeout_ms` (`int`): How long to wait for a database that is in use, in milliseconds.
  Defaults to ``2000``.
- `disk_headroom` (`float`): How many times the file's size must be free on the disk. Defaults
  to ``2.0``.

### DBMaintenance.databases

```python
databases() -> list[Path]
```

Find every SQLite database that needs upkeep.

**Returns**

- `list[Path]`: Every SQLite database that needs upkeep.

### DBMaintenance._load_state

```python
_load_state() -> dict[str, str]
```

Read when each database was last looked after.

**Returns**

- `dict[str, str]`: When each database was last looked after.

### DBMaintenance._save_state

```python
_save_state(state: dict[str, str]) -> None
```

Save when each database was last looked after, without ever leaving half a file.

**Arguments**

- `state` (`dict[str, str]`): Current state.

### DBMaintenance._is_sqlite

```python
_is_sqlite(path: Path) -> bool
```

Return whether sqlite.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `bool`: True if sqlite, otherwise False.

### DBMaintenance.inspect

```python
inspect(path: Path) -> dict[str, Any]
```

Free-page statistics, read-only.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `dict[str, Any]`: A dictionary with ``pages``, ``free_pages``, ``page_size``,
  ``free_ratio`` and ``size_bytes``.

### DBMaintenance.maintain

```python
maintain(path: Path, now: Optional[datetime]=None, state: Optional[dict[str, str]]=None) -> dict[str, Any]
```

One database. Returns ``{"path", "status", ...}``.

status: missing | not_sqlite | recent | healthy | vacuumed | locked |
no_space | error. Only ``healthy`` and ``vacuumed`` count as done.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `state` (`Optional[dict[str, str]]`): Current state. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``path`` and ``status``.

### DBMaintenance.run

```python
run(now: Optional[datetime]=None) -> list[dict[str, Any]]
```

Maintain every known database; returns one result per database.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

### DBMaintenance.needs_retry

```python
needs_retry(results: list[dict[str, Any]]) -> bool
```

True if any database was skipped for a transient reason.

**Arguments**

- `results` (`list[dict[str, Any]]`): What was done with each database.

**Returns**

- `bool`: True if any database was skipped for a transient reason, otherwise False.
