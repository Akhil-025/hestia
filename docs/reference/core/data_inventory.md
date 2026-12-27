# core/data_inventory.py

[Source](../../../core/data_inventory.py) · [Index](../README.md)

core/data_inventory.py - "what does Hestia know about me?"

A read-only map of every piece of personal data Hestia keeps on disk, grouped by the module that owns it:
each SQLite database with its tables, how many rows each holds and the date range they cover, plus vector
stores (ChromaDB) and other stored files by size. It reports counts and dates only, never contents, so the
report itself is safe to show on screen or paste into an issue.

    python -m core.data_inventory            # human-readable report
    python -m core.data_inventory --json     # machine-readable

Spoken through the ``hestia_data_inventory`` intent ("what do you know about me", "what data do you keep").

## TableInfo

```python
class TableInfo
```

Table info record.

## StoreInfo

```python
class StoreInfo
```

Store info record.

### StoreInfo.rows

```python
rows() -> int
```

The rows of all tables of this store.

**Returns**

- `int`: The rows of all tables of this store.

## _owner

```python
_owner(rel_parts: tuple[str, ...]) -> str
```

The module a path under data/ belongs to: its first folder, or the database's name for files in data/.

**Arguments**

- `rel_parts` (`tuple[str, ...]`): The folders in which the file lies.

**Returns**

- `str`: The module a path under data/ belongs to: its first folder, or the database's name for
  files in data/.

## _size

```python
_size(path: Path) -> int
```

Add up the size of a file or a folder.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `int`: The size of a file or a folder.

## _date_range

```python
_date_range(conn: sqlite3.Connection, table: str) -> tuple[Optional[str], Optional[str]]
```

Find the oldest and the newest date in a table.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.
- `table` (`str`): The name of the table.

**Returns**

- `tuple[Optional[str], Optional[str]]`: The oldest and the newest date in a table.

## inspect_database

```python
inspect_database(path: Path) -> list[TableInfo]
```

Every user table with its row count and, where a date-like column exists, the dates it covers. Read-only.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[TableInfo]`: Every user table with its row count and, where a date-like column exists,
  the dates it covers.

## collect

```python
collect(root: Optional[Path]=None, extra: Iterable[Path]=()) -> list[StoreInfo]
```

Everything under ``<root>/data`` (and any *extra* paths), largest owners first. Never raises for one bad file.

**Arguments**

- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `extra` (`Iterable[Path]`): More files to look at. Defaults to ``()``.

**Returns**

- `list[StoreInfo]`: What was collected.

## _human

```python
_human(n: int) -> str
```

Write a size as B, KB, MB or GB.

**Arguments**

- `n` (`int`): The size in bytes.

**Returns**

- `str`: The size, such as ``1.5 MB``.

## by_module

```python
by_module(stores: list[StoreInfo]) -> dict[str, dict]
```

Add up stores, rows and sizes for each module.

**Arguments**

- `stores` (`list[StoreInfo]`): The stores of data.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

## spoken_summary

```python
spoken_summary(stores: list[StoreInfo], top: int=5) -> str
```

Say in a few sentences how much is stored and where the most is.

**Arguments**

- `stores` (`list[StoreInfo]`): The stores of data.
- `top` (`int`): How many to name. Defaults to ``5``.

**Returns**

- `str`: The finished text.

## format_report

```python
format_report(stores: list[StoreInfo]) -> str
```

Write which data are stored, by module.

**Arguments**

- `stores` (`list[StoreInfo]`): The stores of data.

**Returns**

- `str`: The formatted report.

## to_json

```python
to_json(stores: list[StoreInfo]) -> dict
```

Write it as JSON.

**Arguments**

- `stores` (`list[StoreInfo]`): The stores of data.

**Returns**

- `dict`: The JSON text.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

List what Hestia stores, from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: What Hestia stores.
