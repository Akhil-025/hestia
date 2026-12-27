# core/book.py

[Source](../../../core/book.py) · [Index](../README.md)

A small store for records that belong to one module: experiments, lab results, syllabi, workspaces. Each record has a kind
and named fields, kept as JSON. Its layout is versioned (``core/migrations.py``), and fields can be encrypted at rest.

## Book

```python
class Book
```

Records of one module.

### Book.__init__

```python
__init__(path: str, private: Iterable[str]=()) -> None
```

Open or make the store.

**Arguments**

- `path` (`str`): The file.
- `private` (`Iterable[str]`): Kinds whose content is encrypted when encryption at rest is on. Optional.

### Book._out

```python
_out(r: tuple) -> dict
```

A row as a record.

**Arguments**

- `r` (`tuple`): The row.

**Returns**

- `dict`: Its fields with ``id``, ``name``, ``made`` and ``changed``.

### Book._pack

```python
_pack(kind: str, data: dict) -> str
```

Fields as they are stored.

**Arguments**

- `kind` (`str`): Which kind it is.
- `data` (`dict`): The fields.

**Returns**

- `str`: JSON, encrypted for a private kind.

### Book.add

```python
add(kind: str, name: str='', **data: Any) -> int
```

Store a record.

**Arguments**

- `kind` (`str`): Which kind it is.
- `name` (`str`): What it is called. Defaults to ``''``.
- `**data` (`Any`): Its fields.

**Returns**

- `int`: Its number.

### Book.all

```python
all(kind: str, name: Optional[str]=None, **where: Any) -> list[dict]
```

Records of a kind, oldest first.

**Arguments**

- `kind` (`str`): Which kind it is.
- `name` (`Optional[str]`): Only with this name, whatever its capitals. Optional.
- `**where` (`Any`): Only where these fields have these values.

**Returns**

- `list[dict]`: The records.

### Book.one

```python
one(kind: str, name: str) -> Optional[dict]
```

The newest record with a name, or with a name that contains it.

**Arguments**

- `kind` (`str`): Which kind it is.
- `name` (`str`): The name.

**Returns**

- `Optional[dict]`: The record.

### Book.change

```python
change(number: int, **data: Any) -> bool
```

Change some fields of a record.

**Arguments**

- `number` (`int`): The record.
- `**data` (`Any`): The new values; ``name`` renames it.

**Returns**

- `bool`: Whether it exists.

### Book.put

```python
put(kind: str, name: str, **data: Any) -> int
```

Change the record with this name, or add it.

**Arguments**

- `kind` (`str`): Which kind it is.
- `name` (`str`): The name.
- `**data` (`Any`): Its fields.

**Returns**

- `int`: Its number.

### Book.drop

```python
drop(number: int) -> bool
```

Delete a record.

**Arguments**

- `number` (`int`): The record.

**Returns**

- `bool`: Whether it existed.

## book

```python
book(module: str, private: Iterable[str]=()) -> Book
```

The store of a module, opened once.

**Arguments**

- `module` (`str`): The module, such as ``athena``.
- `private` (`Iterable[str]`): Kinds to encrypt. Optional.

**Returns**

- `Book`: The store at ``data/<module>/book.db``.
