# modules/soteria/safebox.py

[Source](../../../../modules/soteria/safebox.py) · [Index](../../README.md)

Copies of your documents that ransomware can't use against you: encrypted, in versions, on a disk or in a cloud folder of your
choice. Only what changed is copied. When many files suddenly turn into noise, no old copy is thrown away and you hear of it.

## SafeBox

```python
class SafeBox
```

A folder with encrypted copies.

### SafeBox.__init__

```python
__init__(folder: Any, words: str, clock: Callable[[], float]=time.time) -> None
```

Open it, or make it.

**Arguments**

- `folder` (`Any`): The disk or folder that you chose; the copies go into ``hestia-safebox`` there.
- `words` (`str`): The recovery phrase.
- `clock` (`Callable[[], float]`): The time; for tests. Defaults to ``time.time``.

**Raises**

- `ValueError`: When the folder isn't there, or the phrase is another one.

### SafeBox._keys

```python
_keys(words: str, salt: bytes) -> None
```

Make the keys from the phrase.

**Arguments**

- `words` (`str`): It.
- `salt` (`bytes`): The box's own salt.

### SafeBox._check

```python
_check() -> str
```

Tells whether the phrase is right without giving it away.

Say, for example: "check the security of my laptop".

**Returns**

- `str`: A mark.

### SafeBox._put

```python
_put(data: bytes) -> str
```

Keep a piece, once.

**Arguments**

- `data` (`bytes`): It.

**Returns**

- `str`: Its name.

### SafeBox._get

```python
_get(name: str) -> bytes
```

Read a piece.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `bytes`: It.

**Raises**

- `ValueError`: When it is damaged or missing.

### SafeBox.days

```python
days() -> list[str]
```

The copies there are.

**Returns**

- `list[str]`: Their names, "2026-12-27 183000", the oldest first.

### SafeBox.day

```python
day(name: str) -> dict
```

What one copy holds.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `dict`: ``files``: path to ``size``, ``at``, ``pieces`` and ``noise``; ``alarm`` and ``lost``.

**Raises**

- `ValueError`: When it can't be read.

### SafeBox._files

```python
_files(folders: Iterable[Path], most: int) -> Iterator[tuple[Path, os.stat_result]]
```

The files to copy.

**Arguments**

- `folders` (`Iterable[Path]`): Where.
- `most` (`int`): The largest file in bytes.

**Yields**

- `tuple[Path, os.stat_result]`: Each with its size and time.

### SafeBox.copy

```python
copy(folders: Iterable[Path], keep: int=30, most: int=2 << 30, alive: Callable[[], None]=lambda: None) -> dict
```

Make a copy of what changed.

**Arguments**

- `folders` (`Iterable[Path]`): Your folders.
- `keep` (`int`): How many copies stay. Defaults to ``30``.
- `most` (`int`): The largest file. Defaults to 2 GB.
- `alive` (`Callable[[], None]`): Called now and then; stops the work by raising. Optional.

**Returns**

- `dict`: ``name``, ``files``, ``new``, ``mb``, ``skipped``, ``noise`` and ``alarm`` (many files turned into noise).

**Raises**

- `ValueError`: When none of the folders is there.

### SafeBox.thin

```python
thin(keep: int=30) -> int
```

Throw away the oldest copies and the pieces that no copy needs. Nothing goes for 45 days after an alarm.

**Arguments**

- `keep` (`int`): How many stay. Defaults to ``30``.

**Returns**

- `int`: How many copies went.

### SafeBox.find

```python
find(words: str, day: str='') -> tuple[str, list[str]]
```

Files in a copy by their name.

**Arguments**

- `words` (`str`): Part of the name; "" for all.
- `day` (`str`): The copy; the newest without an alarm when empty. Defaults to ``''``.

**Returns**

- `tuple[str, list[str]]`: The copy and the paths.

**Raises**

- `ValueError`: When there is no copy.

### SafeBox.back

```python
back(day: str, paths: Iterable[str], to: Path) -> tuple[int, list[str]]
```

Take files out into a new folder; nothing is overwritten.

**Arguments**

- `day` (`str`): The copy.
- `paths` (`Iterable[str]`): As they are named there.
- `to` (`Path`): The folder.

**Returns**

- `tuple[int, list[str]]`: How many came back, and those that couldn't.

### SafeBox.prove

```python
prove(some: int=20) -> int
```

Open files of the newest copy at random and compare them with their marks.

**Arguments**

- `some` (`int`): How many. Defaults to ``20``.

**Returns**

- `int`: How many are whole.

**Raises**

- `ValueError`: When one isn't.

## _noisy

```python
_noisy(ending: str, first: bytes) -> bool
```

Whether a file looks encrypted.

**Arguments**

- `ending` (`str`): Its ending.
- `first` (`bytes`): How it begins.

**Returns**

- `bool`: True if so.

## places

```python
places() -> list[tuple[str, str]]
```

Where a safe box could go on this computer: other disks, and folders that a cloud keeps in step.

**Returns**

- `list[tuple[str, str]]`: What it is and its path.
