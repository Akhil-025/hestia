# core/undo.py

[Source](../../../core/undo.py) · [Index](../README.md)

core/undo.py - an undo window for everything that is saved, changed or deleted, in every module

Before an intent that changes something runs (log an expense, set a reminder, delete notes, remove a habit...), the module's local data is snapshotted: every SQLite database it has open and
every JSON state file it keeps. After the action, the snapshot is compared with the new state and only the
difference is kept: the rows that were added, deleted or changed, and the JSON entries likewise. Of long tables only the newest rows are
watched, and logs of the conversation are left out. What happened outside (a sent mail, a light) can't be put back; such an
action leaves a ``barrier``, so that "undo that" says so instead of undoing something older.

"Undo that" puts back exactly those rows and entries. Anything else written since (a newly logged expense, the
conversation log) is left alone, and a row that has been changed again since the deletion is not overwritten: it is
reported as skipped instead. Entries expire after ``window_minutes`` (default 30); at most ``max_entries`` are kept.

Only local data can be restored. A Google Calendar deletion (Hermes) happens in Google and is not journalled; the
reply says so. Vector-store entries (ChromaDB) are not snapshotted: a module that keeps one can implement
``after_undo(restored)`` to re-index the rows that came back (Mnemosyne does).

## _db_file

```python
_db_file(conn: sqlite3.Connection) -> Optional[Path]
```

Find the file behind a database connection.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.

**Returns**

- `Optional[Path]`: The file behind a database connection. None when there is nothing to give.

## discover_data_files

```python
discover_data_files(obj: Any, max_depth: int=3) -> tuple[list[Path], list[Path]]
```

(SQLite database files, JSON state files) that *obj* (a module) uses, found by walking its attributes:
open ``sqlite3.Connection`` objects and path attributes ending in ``.json`` / ``.db``. A module can override
this by defining ``undo_paths() -> list[str | Path]``.

**Arguments**

- `obj` (`Any`): The object whose files are looked for.
- `max_depth` (`int`): Maximum depth. Defaults to ``3``.

**Returns**

- `tuple[list[Path], list[Path]]`: (SQLite database files, JSON state files) that *obj* (a
  module) uses, found by walking its attributes: open ``sqlite3.Connection`` objects and
  path attributes ending in ``.json`` / ``.db``.

## _tables

```python
_tables(conn: sqlite3.Connection) -> list[str]
```

List the tables whose changes can be undone.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.

**Returns**

- `list[str]`: The tables whose changes can be undone.

## snapshot_db

```python
snapshot_db(path: Path, tails: Optional[dict]=None, adding: bool=False) -> dict[str, dict]
```

{table: {"cols": [...], "rows": {rowid: tuple}}} for every ordinary table. Read-only.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `tails` (`Optional[dict]`): The earlier snapshot, whose long tables are read from the same row on. Optional.
- `adding` (`bool`): Whether to read only the newest rows of long tables and to skip logs. Defaults to ``False``.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

## diff_db

```python
diff_db(before: dict, after: dict, include_added: bool=False) -> dict[str, dict]
```

Per table: rows that disappeared ("deleted": {rowid: row}) and rows that changed ("changed": {rowid:
[old, new]}). Rows that were added are only recorded ("added": {rowid: row}) when *include_added* is set:
an ordinary undo puts things back and does not delete, but undoing a whole plan also removes what it created.

**Arguments**

- `before` (`dict`): Snapshot taken before the action.
- `after` (`dict`): Snapshot taken after the action.
- `include_added` (`bool`): If True, also record rows the action added. Defaults to ``False``.

**Returns**

- `dict[str, dict]`: The changes per table.

## diff_json

```python
diff_json(before: Any, after: Any, path: tuple=(), include_added: bool=False) -> list[tuple[tuple, Any, Any]]
```

[(key path, old value, new value)] for keys removed (new = _MISSING) or values changed, recursing into
dicts so that removing one habit is one entry, not "the whole file changed".

**Arguments**

- `before` (`Any`): The data before the change.
- `after` (`Any`): The data after the change.
- `path` (`tuple`): Filesystem path to work on. Defaults to ``()``.
- `include_added` (`bool`): Whether to record new keys too (old = _MISSING). Defaults to ``False``.

**Returns**

- `list[tuple[tuple, Any, Any]]`: The entries, each a ``tuple``.

## _get

```python
_get(obj: Any, path: tuple) -> Any
```

Read a value deep inside nested data.

**Arguments**

- `obj` (`Any`): The object to look into.
- `path` (`tuple`): Filesystem path to work on.

**Returns**

- `Any`: A value deep inside nested data.

## _set

```python
_set(obj: Any, path: tuple, value: Any) -> bool
```

Set a value deep inside nested data.

**Arguments**

- `obj` (`Any`): The object to look into.
- `path` (`tuple`): Filesystem path to work on.
- `value` (`Any`): The value to work on.

**Returns**

- `bool`: True if that was done, otherwise False.

## UndoEntry

```python
class UndoEntry
```

Undo entry record.

### UndoEntry.empty

```python
empty() -> bool
```

Whether the action changed nothing.

**Returns**

- `bool`: True if the action changed nothing, otherwise False.

### UndoEntry.summary

```python
summary() -> str
```

Say what an undo would bring back.

**Returns**

- `str`: The finished text.

## _Pending

```python
class _Pending
```

Pending record.

## UndoJournal

```python
class UndoJournal
```

Undo journal.

### UndoJournal.__init__

```python
__init__(window_minutes: float=30, max_entries: int=20, enabled: bool=True, clock: Callable[[], float]=time.time) -> None
```

Initialise the ``UndoJournal``.

**Arguments**

- `window_minutes` (`float`): How many minutes a change can be undone. Defaults to ``30``.
- `max_entries` (`int`): Maximum entries. Defaults to ``20``.
- `enabled` (`bool`): Whether this is switched on. Defaults to ``True``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### UndoJournal.configure

```python
configure(window_minutes: Optional[float]=None, max_entries: Optional[int]=None, enabled: Optional[bool]=None) -> None
```

Set how long and how many actions can be undone.

**Arguments**

- `window_minutes` (`Optional[float]`): How many minutes a change can be undone. Optional.
- `max_entries` (`Optional[int]`): Maximum entries. Optional.
- `enabled` (`Optional[bool]`): Whether undoing is on; None leaves it as it is.

### UndoJournal.begin

```python
begin(module_name: str, module: Any, intent: str, label: str='', group: Optional[str]=None, track_added: bool=False, words: str='') -> Optional[_Pending]
```

Snapshot *module*'s data before a destructive call. Never raises; None means nothing to journal.

**Arguments**

- `module_name` (`str`): The name of the module.
- `module` (`Any`): The module object whose databases and JSON files are snapshotted.
- `intent` (`str`): Intent name.
- `label` (`str`): Label text. Defaults to ``''``.
- `group` (`Optional[str]`): Undo group (a plan id); entries of one group are undone together. Optional.
- `track_added` (`bool`): If True, rows the action adds are removed again on undo. Defaults to ``False``.
- `words` (`str`): The request in full. Defaults to ``''``.

**Returns**

- `Optional[_Pending]`: The state before the change. None when there is nothing to give.

### UndoJournal.commit

```python
commit(pending: Optional[_Pending]) -> Optional[UndoEntry]
```

Compare with the state after the call and keep the difference. Never raises.

**Arguments**

- `pending` (`Optional[_Pending]`): The state before the change.

**Returns**

- `Optional[UndoEntry]`: The comparison. None when there is nothing to give.

### UndoJournal.available

```python
available() -> list[UndoEntry]
```

The actions that can still be undone, the latest first.

**Returns**

- `list[UndoEntry]`: The actions that can still be undone, the latest first.

### UndoJournal.barrier

```python
barrier(module: str, intent: str, label: str, inside: bool=False) -> None
```

Note that something was done which can't be put back from here.

**Arguments**

- `module` (`str`): Who did it.
- `intent` (`str`): What.
- `label` (`str`): Your words for it.
- `inside` (`bool`): Whether it was no act on the outside, but one of which nothing was recorded that could be put back. Defaults to ``False``.

### UndoJournal.undo_last

```python
undo_last(module: Optional[str]=None) -> dict
```

Undo the newest undoable entry (of *module*, if given). Returns {"ok", "text", "restored", "skipped"}.

**Arguments**

- `module` (`Optional[str]`): The name of the module. Optional.

**Returns**

- `dict`: A dictionary with the details.

### UndoJournal.undo

```python
undo(entry: UndoEntry) -> dict
```

Undo a change, except where something was changed again since.

**Arguments**

- `entry` (`UndoEntry`): The change to undo.

**Returns**

- `dict`: A dictionary with ``ok``, ``text``, ``restored``, ``skipped`` and ``module``.

### UndoJournal.undo_group

```python
undo_group(group: str) -> dict
```

Undo every entry of one group (a plan), newest first.

**Arguments**

- `group` (`str`): The group id.

**Returns**

- `dict`: ``ok``, ``text``, ``restored``, ``skipped`` and ``steps`` (entries undone).

## correction

```python
correction(text: str, entries: list[UndoEntry], within: float=600.0, now: Optional[float]=None) -> Optional[tuple[UndoEntry, str]]
```

Whether a sentence corrects the last thing that was logged: "no, it was 300", "delete my last expense".

**Arguments**

- `text` (`str`): The request.
- `entries` (`list[UndoEntry]`): What can be undone, the latest first.
- `within` (`float`): How many seconds ago the entry may have been made. Defaults to ``600``.
- `now` (`Optional[float]`): The time. Defaults to the clock.

**Returns**

- `Optional[tuple[UndoEntry, str]]`: The entry to undo and the request to make again ("" for none).
