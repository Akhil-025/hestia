# core/vault.py

[Source](../../../core/vault.py) · [Index](../README.md)

Keeps passwords, keys and tokens encrypted. The key that opens them is in the system's own keychain (Windows Credential
Manager, macOS Keychain, Secret Service) when the ``keyring`` package is there, and otherwise in a file only you can read.

Hestia never says a stored value aloud and never puts one in a chat reply; ``scripts/vault.py`` shows it in your terminal.
A config value written as ``vault:NAME`` is replaced when Hestia starts.

## Vault

```python
class Vault
```

The encrypted store.

### Vault.__init__

```python
__init__(folder: str='data/vault', keychain: bool=True) -> None
```

Open the vault.

**Arguments**

- `folder` (`str`): Where it is kept. Defaults to ``'data/vault'``.
- `keychain` (`bool`): Use the system's keychain if possible. Defaults to ``True``.

### Vault._key

```python
_key(keychain: bool) -> bytes
```

The key, made on first use.

**Arguments**

- `keychain` (`bool`): Whether to use the system's keychain.

**Returns**

- `bytes`: The key, made on first use.

### Vault._all

```python
_all() -> dict
```

Everything stored, still encrypted.

**Returns**

- `dict`: Name to ``value``, ``note`` and ``changed``.

### Vault._write

```python
_write(doc: dict) -> None
```

Replace the file in one move.

**Arguments**

- `doc` (`dict`): The content.

### Vault.put

```python
put(name: str, value: str, note: str='') -> None
```

Store a secret.

**Arguments**

- `name` (`str`): Its name.
- `value` (`str`): The secret.
- `note` (`str`): What it is for. Defaults to ``''``.

### Vault.get

```python
get(name: str) -> Optional[str]
```

Read a secret.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `Optional[str]`: The secret, or None.

**Raises**

- `RuntimeError`: When the key doesn't fit.

### Vault.names

```python
names() -> list[dict]
```

What is stored, without the secrets.

**Returns**

- `list[dict]`: ``name``, ``note`` and ``changed``.

### Vault.drop

```python
drop(name: str) -> bool
```

Delete a secret.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `bool`: Whether it existed.

### Vault.fill

```python
fill(config: Any) -> Any
```

Replace every ``vault:NAME`` in a config.

**Arguments**

- `config` (`Any`): The config or a part of it.

**Returns**

- `Any`: The same with the secrets in place; an unknown name becomes empty.
