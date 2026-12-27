# core/ledger.py

[Source](../../../core/ledger.py) · [Index](../README.md)

A record of everything Hestia did that had consequences: when, what, who asked, how it was allowed and how it ended.

Every line carries the hash of the line before it. Changing, removing or reordering an old line breaks the chain from there
on, and ``check`` says where. The newest hash is also kept in a second file, so cutting off the end shows too. This makes
tampering visible; it can't stop somebody who controls the computer and rewrites both files.

## Ledger

```python
class Ledger
```

The log.

### Ledger.__init__

```python
__init__(folder: str='data/ledger') -> None
```

Open the log.

**Arguments**

- `folder` (`str`): Where it is kept. Defaults to ``'data/ledger'``.

### Ledger._end

```python
_end() -> tuple[int, str]
```

Where the log stops.

**Returns**

- `tuple[int, str]`: How many lines it has and the last hash.

### Ledger._hash

```python
_hash(d: dict) -> str
```

The hash of a line.

**Arguments**

- `d` (`dict`): The line without its hash.

**Returns**

- `str`: Keyed SHA-256.

### Ledger.write

```python
write(action: str, *, who: str='', allowed: str='', outcome: str='', details: Optional[dict]=None) -> int
```

Add a line.

**Arguments**

- `action` (`str`): What was done, such as an intent.
- `who` (`str`): Where the request came from. Defaults to ``''``.
- `allowed` (`str`): Why it was allowed. Defaults to ``''``.
- `outcome` (`str`): How it ended. Defaults to ``''``.
- `details` (`Optional[dict]`): Its parameters. Contents and secrets are left out. Optional.

**Returns**

- `int`: The line's number.

### Ledger.lines

```python
lines(most: int=50, find: str='') -> list[dict]
```

The newest lines.

**Arguments**

- `most` (`int`): How many. Defaults to ``50``.
- `find` (`str`): Only lines with this text. Defaults to ``''``.

**Returns**

- `list[dict]`: Newest first.

### Ledger.check

```python
check() -> dict
```

Follow the chain from the first line.

**Returns**

- `dict`: ``ok``, ``lines`` and, when it is broken, ``at`` and ``why``.
