# modules/mnemosyne/export.py

[Source](../../../../modules/mnemosyne/export.py) · [Index](../../README.md)

One export builder shared by the engine (export_memory intent), the web API
(/api/mnemosyne/export) and scripts/export_memory.py. Pages through the
fact table, so there is no 1,000-row ceiling on a backup.

## _all_facts

```python
_all_facts(db) -> list[dict]
```

Read every fact, page by page.

**Arguments**

- `db`: Database handle.

**Returns**

- `list[dict]`: Every fact.

## collect

```python
collect(db) -> dict
```

Collect everything that is remembered.

**Arguments**

- `db`: Database handle.

**Returns**

- `dict`: What was collected.

## render

```python
render(payload: dict, fmt: str='json') -> str
```

Write the memory as Markdown or JSON.

**Arguments**

- `payload` (`dict`): Request or event payload.
- `fmt` (`str`): The kind of file. Defaults to ``'json'``.

**Returns**

- `str`: The memory as Markdown or JSON.

## build_export

```python
build_export(db, fmt: str='json') -> str
```

Collect the memory and write it as text.

**Arguments**

- `db`: Database handle.
- `fmt` (`str`): The kind of file. Defaults to ``'json'``.

**Returns**

- `str`: The memory as text.

## write_export

```python
write_export(db, directory: str, fmt: str='json') -> dict
```

Save the memory as a file.

**Arguments**

- `db`: Database handle.
- `directory` (`str`): Directory to work in.
- `fmt` (`str`): The kind of file. Defaults to ``'json'``.

**Returns**

- `dict`: A dictionary with ``path``, ``format``, ``facts``, ``summaries`` and ``goals``.
