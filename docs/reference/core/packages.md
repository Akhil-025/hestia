# core/packages.py

[Source](../../../core/packages.py) · [Index](../README.md)

Tells which packages from ``requirements.txt`` aren't installed.

An update of Hestia can bring new ones. Without them single abilities fail one by one, each with its own message, which
looks as if Hestia were broken. This is checked once at the start and in the self-check, and names the one command that
puts it right.

## _applies

```python
_applies(marker: str) -> bool
```

Whether a requirement is meant for this system.

**Arguments**

- `marker` (`str`): What stands after the semicolon, such as ``sys_platform == "win32"``.

**Returns**

- `bool`: True if so, and when the marker can't be read.

## missing

```python
missing(path: Optional[Path]=None, installed: Optional[Callable[[str], bool]]=None) -> list[str]
```

The packages that aren't installed.

**Arguments**

- `path` (`Optional[Path]`): The requirements file. Optional.
- `installed` (`Optional[Callable[[str], bool]]`): Tells whether a package is there; for tests. Optional.

**Returns**

- `list[str]`: Their names, in the order of the file; empty when the file can't be read.

## sentence

```python
sentence(names: list[str]) -> str
```

What is missing and how to put it right.

**Arguments**

- `names` (`list[str]`): From ``missing``.

**Returns**

- `str`: The sentence, or "" when nothing is missing.
