# core/safe_backup.py

[Source](../../../core/safe_backup.py) · [Index](../README.md)

Encrypted copies of everything Hestia knows, made to be kept somewhere else: a USB disk, a synchronised folder, another
computer. Each copy is opened and checked before it counts, and old ones are thinned out.

The key comes from a recovery phrase. Hestia keeps the phrase in the vault; **write it down as well**, because without it
nobody can open a copy, Hestia included. ``python scripts/backup.py restore FILE`` works on an empty computer.

## phrase

```python
phrase() -> str
```

A new recovery phrase.

**Returns**

- `str`: Ten words, about seventy bits, which is far more than can be guessed against a slow key.

## _key

```python
_key(words: str, salt: bytes) -> bytes
```

The key made from a phrase.

**Arguments**

- `words` (`str`): The phrase.
- `salt` (`bytes`): Random bytes that make each key different.

**Returns**

- `bytes`: 32 bytes.

## seal

```python
seal(source: Path, target: Path, words: str) -> None
```

Encrypt a file.

**Arguments**

- `source` (`Path`): The file.
- `target` (`Path`): The encrypted copy.
- `words` (`str`): The recovery phrase.

## unseal

```python
unseal(source: Path, target: Path, words: str) -> None
```

Decrypt a copy.

**Arguments**

- `source` (`Path`): The encrypted copy.
- `target` (`Path`): Where the archive goes.
- `words` (`str`): The recovery phrase.

**Raises**

- `ValueError`: When the phrase is wrong or the file is damaged.

## make

```python
make(root: Path, folder: Path, words: str, keep: int=8) -> dict
```

Make a copy, open it again to prove that it can be restored, and thin out old ones.

**Arguments**

- `root` (`Path`): Hestia's folder.
- `folder` (`Path`): Where copies are kept.
- `words` (`str`): The recovery phrase.
- `keep` (`int`): How many to keep. Defaults to ``8``.

**Returns**

- `dict`: ``file``, ``mb`` and ``seconds``.

**Raises**

- `RuntimeError`: When the check fails; the bad copy is deleted.

## restore

```python
restore(file: Path, root: Path, words: str) -> Optional[object]
```

Bring everything back from a copy. What is there now is kept aside by ``core.data_export``.

**Arguments**

- `file` (`Path`): The copy.
- `root` (`Path`): Hestia's folder.
- `words` (`str`): The recovery phrase.

**Returns**

- `Optional[object]`: What ``data_export.restore`` says.
