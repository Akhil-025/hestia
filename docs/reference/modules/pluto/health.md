# modules/pluto/health.py

[Source](../../../../modules/pluto/health.py) · [Index](../../README.md)

Health checks for all dependencies.

## HealthStatus

```python
class HealthStatus(str, Enum)
```

Possible health status values.

## HealthChecker

```python
class HealthChecker
```

Health checker.

### HealthChecker.__init__

```python
__init__(config: PlutoConfig, db_manager: DatabaseManager)
```

Initialise the ``HealthChecker``.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.
- `db_manager` (`DatabaseManager`): The money database.

### HealthChecker.get_uptime

```python
get_uptime() -> float
```

The seconds since the start.

**Returns**

- `float`: The seconds since the start.

### HealthChecker.check_all

```python
check_all() -> Dict[str, Any]
```

Check all dependencies and return overall health.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status``, ``timestamp``, ``uptime_seconds`` and
  ``checks``.

### HealthChecker._check_postgres

```python
_check_postgres() -> Dict[str, Any]
```

Whether Postgres answers.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status`` and ``error``.

### HealthChecker._check_redis

```python
_check_redis() -> Dict[str, Any]
```

Whether Redis answers.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status`` and ``error``.

### HealthChecker._check_qdrant

```python
_check_qdrant() -> Dict[str, Any]
```

Whether Qdrant answers.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status`` and ``error``.

### HealthChecker._check_ollama

```python
_check_ollama() -> Dict[str, Any]
```

Whether Ollama answers.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status`` and ``error``.

### HealthChecker._check_kimi

```python
_check_kimi() -> Dict[str, Any]
```

Kimi check could be a simple ping if API supports it For now, assume if API key exists, it's
healthy.

**Returns**

- `Dict[str, Any]`: A dictionary with ``status``.
