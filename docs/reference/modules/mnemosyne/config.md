# modules/mnemosyne/config.py

[Source](../../../../modules/mnemosyne/config.py) · [Index](../../README.md)

Self-contained config for Mnemosyne when running inside Hestia.
No external config.json required — all defaults are sensible.
Override any value by passing kwargs to MnemosyneConfig().

## MnemosyneConfig

```python
class MnemosyneConfig
```

Mnemosyne config record.

### MnemosyneConfig.__post_init__

```python
__post_init__()
```

Ensure the parent directory for db_path exists.

## get_config

```python
get_config() -> MnemosyneConfig
```

Mnemosyne's settings.

**Returns**

- `MnemosyneConfig`: The ``MnemosyneConfig``.

## set_config

```python
set_config(config: MnemosyneConfig) -> None
```

Replace the settings; for tests.

**Arguments**

- `config` (`MnemosyneConfig`): Configuration mapping.
