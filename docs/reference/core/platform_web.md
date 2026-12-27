# core/platform_web.py

[Source](../../../core/platform_web.py) · [Index](../README.md)

The pages and addresses for what runs underneath: background jobs and workflows (``/work``), a list that also works offline
(``/board``), live captions and the camera (``/live``), the emergency stop, measurements for a monitoring program, files that
arrive in pieces, and the shared clipboard.

## Shelf

```python
class Shelf
```

The hub's copy of the shared list, in one file.

### Shelf.__init__

```python
__init__(path: Path) -> None
```

Open it.

**Arguments**

- `path` (`Path`): The file.

### Shelf.sync

```python
sync(rows: list, seen: dict) -> dict
```

Take in a device's changes and give it the others.

**Arguments**

- `rows` (`list`): Its changes.
- `seen` (`dict`): Its version vector.

**Returns**

- `dict`: ``rows`` it lacks and ``seen``, the hub's version vector.

**Raises**

- `ValueError`: For something that isn't a change.

## Pieces

```python
class Pieces
```

Large files that arrive in pieces.

### Pieces.__init__

```python
__init__(folder: Path) -> None
```

Remember where.

**Arguments**

- `folder` (`Path`): The folder for unfinished files.

### Pieces.path

```python
path(device: str, name: str, size: int, mark: str) -> Path
```

Where one unfinished file is kept.

**Arguments**

- `device` (`str`): The sending device.
- `name` (`str`): The file's name.
- `size` (`int`): Its whole size.
- `mark` (`str`): Its version.

**Returns**

- `Path`: The place.

### Pieces.add

```python
add(p: Path, at: int, data: bytes, size: int) -> int
```

Put in a piece.

**Arguments**

- `p` (`Path`): The unfinished file.
- `at` (`int`): Where the piece belongs.
- `data` (`bytes`): The piece.
- `size` (`int`): The whole size.

**Returns**

- `int`: How much is there now.

## register

```python
register(ui: Any) -> None
```

Add the pages.

**Arguments**

- `ui` (`Any`): The web UI. ``ui.platform`` and ``ui.iris`` may be set later.

## helpers

```python
helpers(hub: Any, wanted: Optional[list]) -> list[tuple[str, int]]
```

Your other computers that may lend their language models. Nobody is asked unless you name them in ``devices.compute``.

**Arguments**

- `hub` (`Any`): The device hub.
- `wanted` (`Optional[list]`): Names of devices.

**Returns**

- `list[tuple[str, int]]`: Address and port of each one that is on and has models.

## registry

```python
registry(hub: Any, here: dict) -> list[dict]
```

What each of your computers and phones can do.

**Arguments**

- `hub` (`Any`): The device hub.
- `here` (`dict`): What this computer measures of itself.

**Returns**

- `list[dict]`: ``name``, ``kind``, ``online`` and what is known: ``cores``, ``ram_gb``, ``gpu``, ``models``, ``temperature``,
- ``latency_ms``, ``network``, ``disk_free_gb``, ``actions``.
