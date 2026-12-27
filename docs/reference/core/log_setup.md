# core/log_setup.py

[Source](../../../core/log_setup.py) · [Index](../README.md)

core/log_setup.py - JSON logs, an optional log file and log retention

Everything is opt-in through environment variables (logging is configured before the YAML config is read), so the
default console output is unchanged:

    HESTIA_LOG_FORMAT=json            one JSON object per line instead of the human-readable format
    HESTIA_LOG_FILE=logs/hestia.log   also write to this file, rotated at HESTIA_LOG_MAX_MB (default 10)
                                      keeping HESTIA_LOG_BACKUPS old files (default 5)

``prune_logs`` deletes old files from the logs folder (the heartbeat runs it once a day; config
``logging.retention_days``, default 30), always keeping the newest few of each kind so a quiet month never leaves
you with no logs at all.

    python -m core.log_setup prune --days 30 [--dry-run]

## JsonFormatter

```python
class JsonFormatter(logging.Formatter)
```

One JSON object per record: time (UTC, ISO 8601), level, logger, request id, message, plus any ``extra=``
fields and the formatted exception. Never raises on odd values (they are stringified).

### JsonFormatter.format

```python
format(record: logging.LogRecord) -> str
```

Write a log line as JSON.

**Arguments**

- `record` (`logging.LogRecord`): The record to work on.

**Returns**

- `str`: The formatted text.

## formatter_from_env

```python
formatter_from_env(env: Optional[dict]=None) -> logging.Formatter
```

Choose readable or JSON log lines by the ``HESTIA_LOG_FORMAT`` setting.

**Arguments**

- `env` (`Optional[dict]`): The environment variables; the real ones when left out.

**Returns**

- `logging.Formatter`: The writer for log lines.

## file_handler_from_env

```python
file_handler_from_env(env: Optional[dict]=None, root: Optional[Path]=None) -> Optional[logging.Handler]
```

A rotating file handler when HESTIA_LOG_FILE is set, else None. A relative path is under the project root.

**Arguments**

- `env` (`Optional[dict]`): The environment variables; the real ones when left out.
- `root` (`Optional[Path]`): Root directory to start from. Optional.

**Returns**

- `Optional[logging.Handler]`: A rotating file handler when HESTIA_LOG_FILE is set, else None.

## apply

```python
apply(env: Optional[dict]=None, root: Optional[Path]=None, filters: tuple=()) -> None
```

Give the root logger's handlers the configured format and add the file handler if one is configured.
Safe to call again (the file handler is not added twice).

**Arguments**

- `env` (`Optional[dict]`): The environment variables; the real ones when left out.
- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `filters` (`tuple`): What is done with each line before it is written. Defaults to ``()``.

## _family

```python
_family(name: str) -> str
```

Files that rotate together: 'hestia.log.3' and 'hestia.log' are one family; 'test_run_2026...' another.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: Files that rotate together: 'hestia.log.3' and 'hestia.log' are one family;
  'test_run_2026...' another.

## prune_logs

```python
prune_logs(logs_dir: Path, keep_days: int=30, keep_min: int=3, dry_run: bool=False, now: Optional[float]=None) -> list[Path]
```

Delete regular files in *logs_dir* (not subfolders) older than *keep_days*, but keep the newest *keep_min*
of each family. Returns what was (or would be) deleted. Missing folder: nothing to do.

**Arguments**

- `logs_dir` (`Path`): The folder with the logs.
- `keep_days` (`int`): How many days to keep. Defaults to ``30``.
- `keep_min` (`int`): How many files to keep in any case. Defaults to ``3``.
- `dry_run` (`bool`): Report what would happen without changing anything. Defaults to ``False``.
- `now` (`Optional[float]`): Current time (injectable for tests). Optional.

**Returns**

- `list[Path]`: The entries, each a ``Path``.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Tidy up old log files from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The tidied value.
