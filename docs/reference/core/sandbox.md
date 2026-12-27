# core/sandbox.py

[Source](../../../core/sandbox.py) · [Index](../README.md)

Runs generated Python away from your files.

With Docker the program gets its own container: no network, a read-only system, no privileges, limited memory and
processors. On Linux without Docker it gets namespaces without a network plus hard limits. Anywhere else it only runs in an
empty folder with a time limit, which keeps out accidents but not malice, so that is refused unless you say it is fine.

## Ran

```python
class Ran
```

What came of a program.

## level

```python
level() -> str
```

How well programs can be shut in on this computer.

**Returns**

- `str`: ``container``, ``namespace`` or ``folder``.

## run

```python
run(code: str, *, files: dict[str, bytes] | None=None, seconds: int=20, memory: int=1024, allow_weak: bool=False, image: str='python:3.12-slim') -> Ran
```

Run a Python program.

**Arguments**

- `code` (`str`): The program.
- `files` (`dict[str, bytes] | None`): Files it may read, by name. Optional.
- `seconds` (`int`): Longest run. Defaults to ``20``.
- `memory` (`int`): Most memory in MB. Defaults to ``1024``.
- `allow_weak` (`bool`): Run it even where it can only be put in a folder. Defaults to ``False``.
- `image` (`str`): The container image. Defaults to ``'python:3.12-slim'``.

**Returns**

- `Ran`: Its output and the files it wrote.

## _private

```python
_private() -> list[str]
```

Folders a program has no business in.

**Returns**

- `list[str]`: Home folders and Hestia's own, those that exist and don't hold Python itself.
