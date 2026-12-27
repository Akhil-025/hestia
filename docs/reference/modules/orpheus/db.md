# modules/orpheus/db.py

[Source](../../../../modules/orpheus/db.py) · [Index](../../README.md)

The works that Orpheus made, with all their versions (SQLite).

## OrpheusDB

```python
class OrpheusDB
```

Persistence for Orpheus creations, with per-creation version history.

Model
-----
``creations`` holds one row per piece and always reflects the *latest*
text (so every existing reader — recall, search, export — keeps working
unchanged). ``creation_versions`` holds every version of that text,
including version 1: the original draft exactly as first generated.

Versions are append-only. Revising, polishing or restoring a piece adds
a new version; nothing ever updates or deletes a version row, so an
edit can never overwrite the original.

Existing databases are upgraded in place on open: the
``current_version`` column is added if missing and every creation that
has no version rows gets its current text recorded as version 1 (before
this feature no edit path existed, so that text *is* the original).

### OrpheusDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``OrpheusDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### OrpheusDB._init_schema

```python
_init_schema()
```

Create the tables that don't exist yet, and add missing first versions.

### OrpheusDB.save

```python
save(type_: str, content: str, title: str='', metadata: str='') -> int
```

Insert a creation and record its text as version 1.

**Arguments**

- `type_` (`str`): Which kind it is.
- `content` (`str`): Content to work on.
- `title` (`str`): Title text. Defaults to ``''``.
- `metadata` (`str`): More about the work. Defaults to ``''``.

**Returns**

- `int`: The number of the new entry.

### OrpheusDB.add_version

```python
add_version(creation_id: int, content: str, note: str='', metadata: str='') -> int
```

Append a new version and make it the creation's current text.

Returns the new version number. Earlier versions are untouched.

**Arguments**

- `creation_id` (`int`): Raises: KeyError: If *creation_id* does not exist.
- `content` (`str`): Content to work on.
- `note` (`str`): Note text. Defaults to ``''``.
- `metadata` (`str`): More about the work. Defaults to ``''``.

**Returns**

- `int`: The new version number.

**Raises**

- `KeyError`: If *creation_id* does not exist.

### OrpheusDB.get

```python
get(creation_id: int) -> dict | None
```

Read one work.

**Arguments**

- `creation_id` (`int`): Identifier of the creation.

**Returns**

- `dict | None`: One work.

### OrpheusDB.get_versions

```python
get_versions(creation_id: int) -> list[dict]
```

All versions of a creation, oldest first.

**Arguments**

- `creation_id` (`int`): Identifier of the creation.

**Returns**

- `list[dict]`: All versions of a creation, oldest first.

### OrpheusDB.get_version

```python
get_version(creation_id: int, version: int) -> dict | None
```

Read an earlier version of a work.

**Arguments**

- `creation_id` (`int`): Identifier of the creation.
- `version` (`int`): The number of the version.

**Returns**

- `dict | None`: An earlier version of a work.

### OrpheusDB.get_recent

```python
get_recent(type_: str, limit: int=10) -> list[dict]
```

The latest works of one kind.

**Arguments**

- `type_` (`str`): Which kind it is.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The latest works of one kind.

### OrpheusDB.get_all

```python
get_all(limit: int=50) -> list[dict]
```

The latest works of every kind.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: The latest works of every kind.

### OrpheusDB.search

```python
search(type_: str | None=None, keyword: str | None=None, limit: int=10) -> list[dict]
```

Return past creations, optionally filtered by exact `type_` and/or a
`keyword` matched against title/content (case-insensitive substring).

Both filters are optional and combine with AND. `limit` bounds the
result set; callers are expected to have already clamped it.

**Arguments**

- `type_` (`str | None`): Which kind it is. Optional.
- `keyword` (`str | None`): A word it must hold. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: Past creations.
