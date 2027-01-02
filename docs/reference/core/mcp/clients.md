# core/mcp/clients.py

[Source](../../../../core/mcp/clients.py) · [Index](../../README.md)

The apps that may connect, each with a key of its own. Only a hash of the key is kept here; the key itself stands in the settings of the app.

## _hash

```python
_hash(key: str) -> str
```

The hash of a key. The key is random and long, so a plain hash is enough.

**Arguments**

- `key` (`str`): The key.

**Returns**

- `str`: SHA-256.

## every

```python
every() -> dict[str, dict]
```

The connected apps.

**Returns**

- `dict[str, dict]`: Name to ``hash`` and ``since``. A file that can't be read means none.

## _write

```python
_write(apps: dict) -> None
```

Keep the list.

**Arguments**

- `apps` (`dict`): The list.

## add

```python
add(name: str) -> str
```

Let an app in. An app of the same name gets a new key, and its old one ends.

**Arguments**

- `name` (`str`): What to call it.

**Returns**

- `str`: Its key, which is shown only now.

**Raises**

- `ValueError`: When the name can't be used.

## remove

```python
remove(name: str) -> bool
```

Shut an app out.

**Arguments**

- `name` (`str`): Its name, in any case.

**Returns**

- `bool`: Whether there was one.

## whose

```python
whose(key: str) -> Optional[str]
```

The app that a key belongs to.

**Arguments**

- `key` (`str`): The key.

**Returns**

- `Optional[str]`: Its name, or None.
