# modules/iris/config.py

[Source](../../../../modules/iris/config.py) · [Index](../../README.md)

Config loader for Iris (media module).
Reads from global Hestia YAML config.
Falls back to safe defaults if missing.

## IrisConfig

```python
class IrisConfig
```

Iris config record.

### IrisConfig.__post_init__

```python
__post_init__()
```

Validate and normalise fields after dataclass initialisation.

## get_config

```python
get_config(path: str='config/laptop_config.yaml') -> IrisConfig
```

Read Iris's settings; only the first call opens the file.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'config/laptop_config.yaml'``.

**Returns**

- `IrisConfig`: The ``IrisConfig``.

## set_config

```python
set_config(config: IrisConfig) -> None
```

Replace the settings; for tests.

**Arguments**

- `config` (`IrisConfig`): Configuration mapping.
