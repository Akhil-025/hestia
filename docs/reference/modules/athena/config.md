# modules/athena/config.py

[Source](../../../../modules/athena/config.py) · [Index](../../README.md)

Self-contained config for Athena when running inside Hestia.
No external config.json required — all defaults are sensible.
Override any value by passing kwargs to AthenaConfig().

## AthenaConfig

```python
class AthenaConfig
```

── Storage ────────────────────────────────────────────────────────────── ChromaDB lives inside
Hestia's data folder, not Athena's old location.

### AthenaConfig.__post_init__

```python
__post_init__() -> None
```

Ensure all directories exist at startup.

## _Paths

```python
class _Paths
```

The folders that Athena uses.

### _Paths.__init__

```python
__init__(cfg: AthenaConfig) -> None
```

Initialise the ``_Paths``.

**Arguments**

- `cfg` (`AthenaConfig`): Configuration mapping.

### _Paths.CACHE_DIR

```python
CACHE_DIR() -> Path
```

The folder for remembered answers.

**Returns**

- `Path`: The folder for remembered answers.

## get_config

```python
get_config() -> AthenaConfig
```

Return the module-level AthenaConfig singleton.

**Returns**

- `AthenaConfig`: The module-level AthenaConfig singleton.

## set_config

```python
set_config(cfg: AthenaConfig) -> None
```

Replace the singleton (useful for testing or custom paths).

**Arguments**

- `cfg` (`AthenaConfig`): Configuration mapping.
