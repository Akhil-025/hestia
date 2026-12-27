# core/local_files.py

[Source](../../../core/local_files.py) · [Index](../README.md)

Finds the file you mean ("results.csv", "D:/data/run 3.xlsx", "the latest pdf in downloads") and gives new files a place.

## homes

```python
homes() -> list[Path]
```

Folders where your files usually are.

**Returns**

- `list[Path]`: Those that exist.

## pick

```python
pick(text: str, endings: Iterable[str], *, folders: bool=False) -> Optional[Path]
```

The file or folder that a sentence names.

**Arguments**

- `text` (`str`): The sentence.
- `endings` (`Iterable[str]`): Endings that fit, such as ``.csv``.
- `folders` (`bool`): Whether a folder is meant. Defaults to ``False``.

**Returns**

- `Optional[Path]`: The file, or None.

## need

```python
need(text: str, endings: Iterable[str], what: str='file') -> Path
```

As ``pick``, but say so when there is none.

**Arguments**

- `text` (`str`): The sentence.
- `endings` (`Iterable[str]`): Endings that fit.
- `what` (`str`): What it is called in the message. Defaults to ``'file'``.

**Returns**

- `Path`: The file.

**Raises**

- `ValueError`: When it can't be found.

## new

```python
new(module: str, name: str) -> Path
```

A free place for a file that Hestia makes.

**Arguments**

- `module` (`str`): The name of the module.
- `name` (`str`): The wanted name.

**Returns**

- `Path`: ``data/<module>/made/<name>``, with a number if that exists.
