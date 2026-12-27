# modules/pluto/logging_config.py

[Source](../../../../modules/pluto/logging_config.py) · [Index](../../README.md)

Structured JSON logging with correlation IDs.

## StructuredJsonFormatter

```python
class StructuredJsonFormatter(logging.Formatter)
```

Structured json formatter.

### StructuredJsonFormatter.format

```python
format(record: logging.LogRecord) -> str
```

Write a log line as JSON.

**Arguments**

- `record` (`logging.LogRecord`): The record to work on.

**Returns**

- `str`: The formatted text.

## configure_logging

```python
configure_logging(level: str='INFO') -> None
```

Configure root logger with structured JSON output.

**Arguments**

- `level` (`str`): Level to use. Defaults to ``'INFO'``.

## get_logger

```python
get_logger(name: str) -> logging.Logger
```

Get a logger with the given name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `logging.Logger`: A logger with the given name.
