# core/migrations.py

[Source](../../../core/migrations.py) · [Index](../README.md)

Numbered, reversible changes to a database's layout.

Each step is ``(name, up, down)``: SQL (or a function that takes the connection) to go forward and to go back. A copy of
the file is made before anything changes, every step runs in a transaction, and a table in the database records what ran
with a fingerprint, so an edited old step is noticed instead of being trusted.

## MigrationError

```python
class MigrationError(RuntimeError)
```

A database can't be brought to the version that was asked for.

## _print

```python
_print(change: Change) -> str
```

A fingerprint of a change.

**Arguments**

- `change` (`Change`): SQL or a function.

**Returns**

- `str`: Its hash; a function counts by name.

## _apply

```python
_apply(db: sqlite3.Connection, change: Change) -> None
```

Carry out one change inside the open transaction.

**Arguments**

- `db` (`sqlite3.Connection`): The database.
- `change` (`Change`): SQL statements, separated by semicolons, or a function.

## version

```python
version(db: sqlite3.Connection) -> int
```

How many steps a database has had.

**Arguments**

- `db` (`sqlite3.Connection`): The database.

**Returns**

- `int`: The number.

## migrate

```python
migrate(db: sqlite3.Connection, steps: Sequence[Step], to: int=-1) -> int
```

Bring a database forward or back.

**Arguments**

- `db` (`sqlite3.Connection`): The database.
- `steps` (`Sequence[Step]`): Every step ever released, in order.
- `to` (`int`): The version wanted; the newest when negative. Defaults to ``-1``.

**Returns**

- `int`: The version it has now.

**Raises**

- `MigrationError`: When it was made by a newer Hestia, an old step was edited, or a step fails.

## _copy

```python
_copy(db: sqlite3.Connection, now: int) -> None
```

Keep the file as it was before a change of layout.

**Arguments**

- `db` (`sqlite3.Connection`): The database.
- `now` (`int`): Its version; a new database needs no copy.

## status

```python
status(db: sqlite3.Connection, steps: Sequence[Step]) -> dict[str, Any]
```

Where a database stands.

**Arguments**

- `db` (`sqlite3.Connection`): The database.
- `steps` (`Sequence[Step]`): Every step.

**Returns**

- `dict[str, Any]`: ``version``, ``newest`` and ``waiting`` names.
