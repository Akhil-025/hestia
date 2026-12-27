# core/prompts.py

[Source](../../../core/prompts.py) · [Index](../README.md)

Keeps every version of the texts that steer Hestia's language model, so that a change can be compared and taken back.

A version is saved when Hestia starts and a file differs from the last saved one. A benchmark result can be attached to a
version (``scripts/benchmark.py`` does that), and going back saves the current text first.

## Prompts

```python
class Prompts
```

The versions.

### Prompts.__init__

```python
__init__(root: str='.', store: str='data/hecate/prompts') -> None
```

Open the history.

**Arguments**

- `root` (`str`): Hestia's folder. Defaults to ``'.'``.
- `store` (`str`): Where versions are kept, below it. Defaults to ``'data/hecate/prompts'``.

### Prompts.versions

```python
versions() -> list[dict]
```

Every version, oldest first.

**Returns**

- `list[dict]`: ``n``, ``at``, ``note``, ``files`` (name to hash) and ``score``.

### Prompts._now

```python
_now() -> dict[str, str]
```

The files as they are.

**Returns**

- `dict[str, str]`: Name to text.

### Prompts.save

```python
save(note: str='') -> Optional[int]
```

Save the files if they changed.

**Arguments**

- `note` (`str`): Why. Defaults to ``''``.

**Returns**

- `Optional[int]`: The new version, or None when nothing changed.

### Prompts._get

```python
_get(n: int) -> dict
```

One version.

**Arguments**

- `n` (`int`): Its number.

**Returns**

- `dict`: The version.

**Raises**

- `ValueError`: When it doesn't exist.

### Prompts.difference

```python
difference(a: int, b: Optional[int]=None) -> str
```

What changed between two versions.

**Arguments**

- `a` (`int`): The older one.
- `b` (`Optional[int]`): The newer one; the files as they are when omitted. Optional.

**Returns**

- `str`: A unified diff.

### Prompts.back

```python
back(n: int) -> list[str]
```

Put an old version back; the current one is saved first.

**Arguments**

- `n` (`int`): The version.

**Returns**

- `list[str]`: The files that changed.

### Prompts.score

```python
score(n: int, value: dict) -> None
```

Attach a benchmark result to a version.

**Arguments**

- `n` (`int`): The version.
- `value` (`dict`): The value.
