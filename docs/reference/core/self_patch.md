# core/self_patch.py

[Source](../../../core/self_patch.py) · [Index](../README.md)

Lets Hestia propose a repair for a fault in her own code. She never changes the running program: the change is made in a
copy, the tests run there in a separate process, and only a repair that passes is shown to you. It is put in place after your
yes, with the old files kept, and takes effect after a restart.

## faults

```python
faults(log: Path, most: int=5) -> list[dict]
```

The errors that occurred most often, from the log.

**Arguments**

- `log` (`Path`): Hestia's log file.
- `most` (`int`): How many. Defaults to ``5``.

**Returns**

- `list[dict]`: ``error``, ``file``, ``line``, ``count`` and ``trace``.

## propose

```python
propose(root: Path, fault: dict, think: Callable[[str], Optional[str]], *, tests: Optional[list[str]]=None, seconds: int=900, store: str='data/hecate/repairs') -> dict
```

Ask for a repair and test it in a copy.

**Arguments**

- `root` (`Path`): Hestia's folder.
- `fault` (`dict`): From ``faults``.
- `think` (`Callable[[str], Optional[str]]`): Asks the language model for JSON.
- `tests` (`Optional[list[str]]`): What to run; the whole suite when omitted. Optional.
- `seconds` (`int`): Longest test run. Defaults to ``900``.
- `store` (`str`): Where repairs are kept, below the root. Defaults to ``'data/hecate/repairs'``.

**Returns**

- `dict`: ``ok``, ``why``, and for a good one ``id``, ``file``, ``old`` and ``new``.

## apply

```python
apply(root: Path, number: str, store: str='data/hecate/repairs') -> str
```

Put a tested repair in place.

**Arguments**

- `root` (`Path`): Hestia's folder.
- `number` (`str`): Its id.
- `store` (`str`): Where repairs are kept. Defaults to ``'data/hecate/repairs'``.

**Returns**

- `str`: The file.

**Raises**

- `ValueError`: When it doesn't exist or the file has changed since.
