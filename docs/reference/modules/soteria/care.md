# modules/soteria/care.py

[Source](../../../../modules/soteria/care.py) · [Index](../../README.md)

Small tools a security suite brings along: virus scans, a clean browser for banking, a sealed room for a file you don't trust,
shredding a file, and programs with an update waiting.

## scan

```python
scan(kind: str='quick', path: str='', run: Optional[Callable[..., dict]]=None, system: str='') -> dict
```

Let the antivirus of this computer look for malware: Defender on Windows, ClamAV elsewhere.

**Arguments**

- `kind` (`str`): "quick", "full" or "path". Defaults to ``'quick'``.
- `path` (`str`): What to look at. Defaults to ``''``.
- `run` (`Optional[Callable[..., dict]]`): Runs PowerShell; for tests. Optional.
- `system` (`str`): ``windows`` or another; found out when empty. Defaults to ``''``.

**Returns**

- `dict`: ``found``, what it found.

**Raises**

- `ValueError`: When there is no antivirus or it failed.

## sticks

```python
sticks() -> dict[str, str]
```

Removable drives that are plugged in.

**Returns**

- `dict[str, str]`: Where each is mounted, to a mark that tells one stick from another.

## browser

```python
browser() -> tuple[str, str]
```

A browser that is installed here.

**Returns**

- `tuple[str, str]`: Its name and program; both empty when there is none.

## safe_browser

```python
safe_browser(address: str='about:blank', start: Optional[Callable[[list[str]], Any]]=None) -> str
```

Open a browser that knows nothing: no add-ons, no history, no other sites signed in. All it learns is deleted when it closes.

**Arguments**

- `address` (`str`): Where it goes first. Defaults to an empty page.
- `start` (`Optional[Callable[[list[str]], Any]]`): Starts a program; for tests. Optional.

**Returns**

- `str`: The browser's name.

**Raises**

- `ValueError`: When no browser is installed, or the address isn't one.

## sealed_room

```python
sealed_room(file: Path, start: Optional[Callable[[str], Any]]=None) -> Path
```

Open a file in Windows Sandbox: a second Windows without network that is gone when you close it. It gets a copy that it can only read.

**Arguments**

- `file` (`Path`): The file.
- `start` (`Optional[Callable[[str], Any]]`): Opens the room; for tests. Optional.

**Returns**

- `Path`: The file that describes the room.

**Raises**

- `ValueError`: When Windows Sandbox isn't there.

## shred

```python
shred(path: Path) -> int
```

Overwrite a file and delete it.

**Arguments**

- `path` (`Path`): It.

**Returns**

- `int`: Its size.

**Raises**

- `ValueError`: When it isn't a file of yours.

## behind

```python
behind(run: Optional[Callable[[list[str]], str]]=None) -> list[dict]
```

Programs with an update waiting.

**Arguments**

- `run` (`Optional[Callable[[list[str]], str]]`): Runs a program and gives its output; for tests. Optional.

**Returns**

- `list[dict]`: ``name``, ``id``, ``have`` and ``new``.

**Raises**

- `ValueError`: When there is nothing here that knows.
