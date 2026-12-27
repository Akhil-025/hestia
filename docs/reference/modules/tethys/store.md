# modules/tethys/store.py

[Source](../../../../modules/tethys/store.py) · [Index](../../README.md)

What Tethys did and saw: every change with its state before and after, snapshots of the laptop, and your saved
scripts and routines. Lives at ``data/tethys/tethys.db`` and never leaves the laptop.

## TethysStore

```python
class TethysStore
```

SQLite store for changes, snapshots, scripts and routines.

### TethysStore.__init__

```python
__init__(path: str=':memory:') -> None
```

Open or create the store.

A change still marked as running belongs to a Hestia that has since closed, so its result is unknown.

**Arguments**

- `path` (`str`): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.

### TethysStore._change

```python
_change(row: Any) -> dict
```

Turn a row into a change.

**Arguments**

- `row` (`Any`): The row of the table.

**Returns**

- `dict`: The change, with its JSON columns read.

### TethysStore.begin

```python
begin(plan: str, op: str, title: str, params: dict, request: str, script: str, admin: bool) -> int
```

Record that a change is starting, before it runs.

**Arguments**

- `plan` (`str`): Groups the steps of one request.
- `op` (`str`): Operation id.
- `title` (`str`): What it does.
- `params` (`dict`): Its values.
- `request` (`str`): What you said.
- `script` (`str`): The PowerShell as shown to you.
- `admin` (`bool`): Whether it needs administrator rights.

**Returns**

- `int`: The change's number.

### TethysStore.finish

```python
finish(change: int, state: str, result: Optional[dict]=None, error: str='') -> None
```

Record how a change ended.

**Arguments**

- `change` (`int`): Its number.
- `state` (`str`): ``done``, ``failed`` or ``unknown``.
- `result` (`Optional[dict]`): What the runner returned. Optional.
- `error` (`str`): What went wrong. Defaults to ``''``.

### TethysStore.mark_undone

```python
mark_undone(change: int) -> None
```

Record that a change was undone.

**Arguments**

- `change` (`int`): Its number.

### TethysStore.change

```python
change(number: int) -> Optional[dict]
```

One change.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `Optional[dict]`: The change, or None.

### TethysStore.changes

```python
changes(since: float=0.0, limit: int=20) -> list[dict]
```

Recent changes.

**Arguments**

- `since` (`float`): Only those started after this time. Defaults to ``0.0``.
- `limit` (`int`): How many. Defaults to ``20``.

**Returns**

- `list[dict]`: The changes, newest first.

### TethysStore.last_plan

```python
last_plan() -> list[dict]
```

The changes of the newest request that can still be undone.

**Returns**

- `list[dict]`: Its finished changes, newest first.

### TethysStore.save_snapshot

```python
save_snapshot(name: str, data: dict) -> None
```

Keep a snapshot. A name can be used once.

**Arguments**

- `name` (`str`): Its name.
- `data` (`dict`): Section -> item -> value.

**Raises**

- `ValueError`: If the name is taken.

### TethysStore.note_space

```python
note_space(rows: list[tuple[str, int, int]]) -> None
```

Keep how full the drives are, unless that was noted in the last six hours.

**Arguments**

- `rows` (`list[tuple[str, int, int]]`): Drive, free and total bytes.

### TethysStore.space

```python
space(drive: str) -> list[tuple[float, int]]
```

Free space on a drive over time.

**Arguments**

- `drive` (`str`): The letter of the drive.

**Returns**

- `list[tuple[float, int]]`: Time and free bytes, oldest first.

### TethysStore.snapshots

```python
snapshots() -> list[dict]
```

The snapshots, without their contents.

**Returns**

- `list[dict]`: ``name`` and ``taken_at``, newest first.

### TethysStore.snapshot

```python
snapshot(name: str='') -> Optional[dict]
```

One snapshot.

**Arguments**

- `name` (`str`): Its name; the newest when empty. Defaults to ``''``.

**Returns**

- `Optional[dict]`: ``name``, ``taken_at`` and ``data``, or None.

### TethysStore.delete_snapshot

```python
delete_snapshot(name: str) -> bool
```

Delete a snapshot.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `bool`: True if there was one.

### TethysStore.save_script

```python
save_script(kind: str, name: str, body: str) -> bool
```

Save a script or routine.

**Arguments**

- `kind` (`str`): ``script`` or ``routine``.
- `name` (`str`): Its name; an existing one is replaced.
- `body` (`str`): Its text.

**Returns**

- `bool`: True if it replaced an older one.

### TethysStore.script

```python
script(kind: str, name: str) -> Optional[str]
```

A saved script's or routine's text.

**Arguments**

- `kind` (`str`): ``script`` or ``routine``.
- `name` (`str`): Its name.

**Returns**

- `Optional[str]`: The text, or None.

### TethysStore.scripts

```python
scripts(kind: str) -> list[str]
```

The names of saved scripts or routines.

**Arguments**

- `kind` (`str`): ``script`` or ``routine``.

**Returns**

- `list[str]`: The names, in order.

### TethysStore.delete_script

```python
delete_script(kind: str, name: str) -> bool
```

Delete a script or routine.

**Arguments**

- `kind` (`str`): ``script`` or ``routine``.
- `name` (`str`): Its name.

**Returns**

- `bool`: True if there was one.
