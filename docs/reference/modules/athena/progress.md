# modules/athena/progress.py

[Source](../../../../modules/athena/progress.py) · [Index](../../README.md)

Live progress for a document ingestion run.

``IngestionProgress`` is a small, thread-safe record the ingest loop updates
after every file, so a web request can ask "how far along is it?" while the
work runs on another thread. It holds numbers and short strings only, never
document text.

## IngestionProgress

```python
class IngestionProgress
```

Ingestion progress.

### IngestionProgress.__init__

```python
__init__() -> None
```

Initialise the ``IngestionProgress``.

### IngestionProgress._reset_locked

```python
_reset_locked() -> None
```

Set the counters back to the beginning.

### IngestionProgress.start

```python
start(total: int) -> None
```

Note that reading has begun.

**Arguments**

- `total` (`int`): How many steps there are.

### IngestionProgress.begin_file

```python
begin_file(name: str) -> None
```

Say which file is being read.

**Arguments**

- `name` (`str`): Name to use.

### IngestionProgress.file_done

```python
file_done(name: str, status: str) -> None
```

Count a file as read or failed.

**Arguments**

- `name` (`str`): Name to use.
- `status` (`str`): The state to look for or to set.

### IngestionProgress.finish

```python
finish(result: Optional[dict]=None, error: Optional[str]=None) -> None
```

Note that reading has ended.

**Arguments**

- `result` (`Optional[dict]`): Result to inspect. Optional.
- `error` (`Optional[str]`): What went wrong; None when all went well.

### IngestionProgress.snapshot

```python
snapshot() -> dict[str, Any]
```

A consistent copy, safe to JSON-encode.

**Returns**

- `dict[str, Any]`: A dictionary with ``running``, ``total``, ``done``, ``percent``,
  ``current``, ``failed``, ``elapsed_seconds``, ``eta_seconds``, ``error`` and
  ``result``.
