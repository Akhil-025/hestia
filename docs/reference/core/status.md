# core/status.py

[Source](../../../core/status.py) · [Index](../README.md)

core/status.py  (step 11: "hestia status")

The slow-burn problems that per-module health probes can't see, in one place:

    backups      a verified backup in the last day or two (core/db_backup.py)
    databases    every data/**/*.db opens and is SQLite; --deep runs a full integrity check
    libraries    which optional libraries are missing, and so which features are degraded
    ollama       the local model server answers (skipped with --no-network)
    google token Gmail/Calendar sign-in present and refreshable
    disk         free space where data/ lives
    tax figures  config/india_rules.yaml is not past its review date
    nlu prompt   legacy mode would not send an oversized prompt on every call
    config       config/laptop_config.yaml exists
    performance  per-module error rates and latency since start-up (core/metrics.py)
    python       a supported Python version (3.10+)
    secrets      .env and the Google credential/token files are not readable by other users (POSIX)
    dependencies the installed libraries still match requirements.lock (scripts/freeze_lock.py)
    data size    how much space data/ and its backups take

Each check returns OK, INFO (worth knowing, nothing broken), WARN (do something) or ERROR, with a one-line detail and, for
WARN/ERROR, a fix. A check that cannot run reports itself as WARN rather than raising.

    python -m core.status                 # every check, with a quick Ollama probe
    python -m core.status --no-network    # skip the probe
    python -m core.status --deep          # also PRAGMA integrity_check on every database
    python -m core.status --json

Also behind the `system_health` intent ("run a system health check") and `GET /health/status`, which use ``public_view``:
states and short details only, never paths, database names or secrets.

## Check

```python
class Check
```

Check record.

## _safe

```python
_safe(name: str, fn: Callable[[], Check]) -> Check
```

Run a check; one that fails itself becomes a warning.

**Arguments**

- `name` (`str`): Name to use.
- `fn` (`Callable[[], Check]`): Function to call.

**Returns**

- `Check`: The ``Check``.

## _load_config

```python
_load_config(root: Path) -> dict
```

Read the config; empty when it can't be read.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `dict`: The config.

## check_config

```python
check_config(root: Path) -> Check
```

Check that the config file is there.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `Check`: What was found.

## check_databases

```python
check_databases(root: Path, deep: bool=False) -> list[Check]
```

Check that every database can be opened, and with ``deep`` that it is whole.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `deep` (`bool`): Whether to look into the databases too, which takes longer. Defaults to
  ``False``.

**Returns**

- `list[Check]`: What was found.

## check_backups

```python
check_backups(root: Path, now: Optional[datetime]=None, config: Optional[dict]=None) -> Check
```

Check that backups are on and recent.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.
- `config` (`Optional[dict]`): Configuration mapping. Optional.

**Returns**

- `Check`: What was found.

## check_libraries

```python
check_libraries(find_spec: Callable=importlib.util.find_spec) -> list[Check]
```

Check that the packages for voice, documents and pictures are installed.

**Arguments**

- `find_spec` (`Callable`): Looks for a package; for tests. Defaults to
  ``importlib.util.find_spec``.

**Returns**

- `list[Check]`: What was found.

## check_ollama

```python
check_ollama(config: dict, probe: bool=True, timeout: float=2.0) -> Check
```

Check that Ollama runs and has a model.

**Arguments**

- `config` (`dict`): Configuration mapping.
- `probe` (`bool`): Whether to ask Ollama itself. Defaults to ``True``.
- `timeout` (`float`): Timeout in seconds. Defaults to ``2.0``.

**Returns**

- `Check`: What was found.

## check_google_token

```python
check_google_token(root: Path) -> Check
```

Check that the Google sign-in is still valid.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `Check`: What was found.

## check_disk

```python
check_disk(root: Path, usage: Callable=shutil.disk_usage) -> Check
```

Check that there is room on the disk.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `usage` (`Callable`): Says how full a drive is; for tests. Defaults to ``shutil.disk_usage``.

**Returns**

- `Check`: What was found.

## check_tax_rules

```python
check_tax_rules(today: Optional[date]=None) -> Check
```

Check that the tax figures are those of this year.

**Arguments**

- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Check`: What was found.

## check_nlu_prompt

```python
check_nlu_prompt(root: Path, config: dict) -> Check
```

Check the size of the prompt that reads your requests.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `config` (`dict`): Configuration mapping.

**Returns**

- `Check`: What was found.

## check_performance

```python
check_performance() -> Check
```

Report how many requests were answered and how many failed.

**Returns**

- `Check`: The ``Check``.

## check_python

```python
check_python(version: tuple=tuple(sys.version_info[:3])) -> Check
```

Check that this version of Python is supported.

**Arguments**

- `version` (`tuple`): The version of Python. Defaults to ``tuple(sys.version_info[:3])``.

**Returns**

- `Check`: What was found.

## check_secrets

```python
check_secrets(root: Path, posix: bool=sys.platform != 'win32') -> Check
```

Check that files with passwords can only be read by you.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `posix` (`bool`): Whether the system has file rights as on Linux; found out when left out.
  Defaults to ``sys.platform != 'win32'``.

**Returns**

- `Check`: What was found.

## check_dependencies

```python
check_dependencies(root: Path) -> Check
```

Check that the installed packages are the tested versions.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `Check`: What was found.

## check_packages

```python
check_packages() -> Check
```

Whether everything in requirements.txt is installed.

**Returns**

- `Check`: The ``Check``.

## _tree_size

```python
_tree_size(path: Path) -> int
```

Add up the files in a folder.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `int`: The files in a folder.

## check_data_size

```python
check_data_size(root: Path) -> Check
```

Report how much room data and backups take.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `Check`: The ``Check``.

## collect

```python
collect(root: Optional[Path]=None, probe_network: bool=True, deep: bool=False, now: Optional[datetime]=None) -> list[Check]
```

Run every check for the status page.

**Arguments**

- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `probe_network` (`bool`): Whether to try services over the network. Defaults to ``True``.
- `deep` (`bool`): Whether to look into the databases too, which takes longer. Defaults to
  ``False``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[Check]`: What was collected.

## overall

```python
overall(checks: list[Check]) -> str
```

Sum up all checks as ok, degraded or error.

**Arguments**

- `checks` (`list[Check]`): The results of the checks.

**Returns**

- `str`: The finished text.

## public_view

```python
public_view(checks: list[Check]) -> dict
```

What an unauthenticated endpoint or a spoken reply may show: no paths, database names or fixes.

**Arguments**

- `checks` (`list[Check]`): The results of the checks.

**Returns**

- `dict`: A dictionary with ``status`` and ``checks``.

## spoken_summary

```python
spoken_summary(checks: list[Check]) -> str
```

Say in a sentence what isn't in order.

**Arguments**

- `checks` (`list[Check]`): The results of the checks.

**Returns**

- `str`: The finished text.

## format_report

```python
format_report(checks: list[Check]) -> str
```

Write the results of the checks, with how to repair what is wrong.

**Arguments**

- `checks` (`list[Check]`): The results of the checks.

**Returns**

- `str`: The formatted report.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Show the status from the command line; the exit code tells how bad it is.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The status from the command line.
