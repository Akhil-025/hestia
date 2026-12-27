# core/crypto_store.py

[Source](../../../core/crypto_store.py) · [Index](../README.md)

Field-level encryption at rest for the most sensitive free text.

What is covered, and what is not
--------------------------------
Covered when ``security.encrypt_at_rest: true`` and a key is available:

* Apollo (health): the ``notes`` text on workouts, sleep, mood, weight, meals
  and pain logs.
* Pluto (finance): the expense ``description``.

Not covered, deliberately: numbers (amounts, durations, weights), dates,
categories and names, because SQL sorts, sums and filters on them; Mnemosyne's
interaction log and facts (search, the vector index and summaries all read the
plain text, so encrypting only the SQLite copy would give a false sense of
safety); Athena and Iris indexes. A stolen disk still shows *that* you logged
a workout and *how much* you spent, just not what you wrote about it. This is
field-level encryption, not a whole-database one (SQLCipher would need a
different SQLite build).

Format and behaviour
--------------------
A stored value is ``enc:v1:<Fernet token>``. Anything without that prefix is
plain text and is returned unchanged, so turning encryption on never breaks
existing rows; ``encrypt_existing`` (or ``scripts/rotate_secrets.py reencrypt``)
converts them. Turning it off later still reads encrypted rows as long as the
key is set. Writes are plain when encryption is off.

Keys: ``HESTIA_DATA_KEY`` (one Fernet key, or ``new,old,...`` comma-separated:
the first encrypts, all decrypt, which is how rotation works) or
``HESTIA_DATA_KEY_FILE`` / ``security.key_file`` pointing at a file with the
same content. Make one with ``python scripts/rotate_secrets.py make-data-key``.

Failure modes are quiet and safe: an encrypted value with no key, or the wrong
key, reads back as ``UNREADABLE`` (a short bracketed notice), never raises and
never returns ciphertext as if it were text. Enabling encryption with no usable
key raises at startup rather than silently storing plain text.

## CryptoConfigError

```python
class CryptoConfigError(RuntimeError)
```

Encryption was requested but cannot be done safely.

## _State

```python
class _State
```

The one shared key of this process, and whether encryption is on.

## _parse_keys

```python
_parse_keys(material: str) -> List[bytes]
```

Read one or more encryption keys, separated by commas or lines, and check each.

**Arguments**

- `material` (`str`): The key or keys as they were given.

**Returns**

- `List[bytes]`: The parsed keys.

**Raises**

- `CryptoConfigError`: When the wrapped operation fails.

## load_key_material

```python
load_key_material(env: Optional[dict]=None, key_file: Optional[str]=None) -> str
```

Key text from HESTIA_DATA_KEY, else the key file, else ''.

**Arguments**

- `env` (`Optional[dict]`): The environment variables; the real ones when left out.
- `key_file` (`Optional[str]`): Path of the key. Optional.

**Returns**

- `str`: Key text from HESTIA_DATA_KEY, else the key file, else ''.

**Raises**

- `CryptoConfigError`: When the wrapped operation fails.

## configure

```python
configure(*, enabled: bool, key_material: str='') -> None
```

Set up (or reset) the process-wide state. Raises if enabled with no key.

**Arguments**

- `enabled` (`bool`): Whether this is switched on.
- `key_material` (`str`): The key for encrypting. Defaults to ``''``.

**Raises**

- `CryptoConfigError`: If ``enabled and (not keys)``.

## configure_from_config

```python
configure_from_config(cfg: Optional[dict], env: Optional[dict]=None) -> bool
```

Called once at startup. Returns whether new writes will be encrypted.

A key is loaded even when encryption is off, so rows written earlier stay readable.

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.
- `env` (`Optional[dict]`): The environment variables; the real ones when left out.

**Returns**

- `bool`: True for yes, False for no.

## reset

```python
reset() -> None
```

Forget the loaded key, so that it is read again; for tests.

## is_enabled

```python
is_enabled() -> bool
```

Return whether enabled.

**Returns**

- `bool`: True if enabled, otherwise False.

## is_encrypted

```python
is_encrypted(value) -> bool
```

Return whether encrypted.

**Arguments**

- `value`: The value to work on.

**Returns**

- `bool`: True if encrypted, otherwise False.

## encrypt_text

```python
encrypt_text(value)
```

Ciphertext for new writes when enabled; otherwise ``value`` unchanged.

``None``, empty strings and already-encrypted values pass through, so calling
it twice is harmless.

**Arguments**

- `value`: The value.

**Returns**

- Ciphertext for new writes when enabled; otherwise ``value`` unchanged.

## decrypt_text

```python
decrypt_text(value)
```

Plain text for ``value``. Plain input is returned as is; never raises.

**Arguments**

- `value`: Plain text for ``value``.

**Returns**

- Plain text for ``value``.

## _warn_once

```python
_warn_once(msg: str) -> None
```

Log a warning about encryption, but only the first time.

**Arguments**

- `msg` (`str`): Message text.

## needs_rewrite

```python
needs_rewrite(value) -> bool
```

True if ``value`` should be rewritten: plain text while encryption is on,
or encrypted under a non-primary (older) key that still decrypts.

**Arguments**

- `value`: The value.

**Returns**

- `bool`: True if ``value`` should be rewritten, otherwise False.

## _primary_decrypts

```python
_primary_decrypts(value: str) -> bool
```

Cryptography >= 44 removed MultiFernet's private ``_fernets``; keep our own reference to the
primary key.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `bool`: True for yes, False for no.

## DecryptingRow

```python
class DecryptingRow(sqlite3.Row)
```

``sqlite3.Row`` that decrypts string values as they are read.

Use as ``conn.row_factory = DecryptingRow``. ``row["notes"]``, ``row[2]``,
``dict(row)`` and iteration all see plain text; unencrypted values cost one
``startswith`` check.

### DecryptingRow.__getitem__

```python
__getitem__(key)
```

Read a value by column, decrypted.

**Arguments**

- `key`: Lookup key.

**Returns**

- A value by column.

### DecryptingRow.__iter__

```python
__iter__()
```

Go through the values, decrypted.

**Returns**

- The value of ``(decrypt_text(v) for v in super().__iter__())``.

## encrypt_existing

```python
encrypt_existing(conn: sqlite3.Connection, table: str, columns: Sequence[str], key_column: str='id') -> int
```

Encrypt (or re-encrypt under the primary key) the given text columns in place.

Returns the number of values rewritten. Safe to run repeatedly. Table and
column names come from code, never from user input.

**Arguments**

- `conn` (`sqlite3.Connection`): Open database connection.
- `table` (`str`): The name of the table.
- `columns` (`Sequence[str]`): The columns to encrypt.
- `key_column` (`str`): The column that names each row. Defaults to ``'id'``.

**Returns**

- `int`: The number of values rewritten.

**Raises**

- `CryptoConfigError`: If ``not _State.enabled``.
