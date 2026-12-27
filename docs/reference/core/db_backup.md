# core/db_backup.py

[Source](../../../core/db_backup.py) · [Index](../README.md)

core/db_backup.py  (step 10: nightly SQLite backups with a restore test)

Hestia is local-first, so the SQLite files under data/ are the only copy of your expenses, goals, bills, memories and
habits. This takes a verified snapshot of each of them once a day and proves that a restore works.

Safety properties (each is tested in tests/test_db_backup.py):

* Snapshots use SQLite's online-backup API, so they are consistent even while Hestia is writing. The source is only read.
* A snapshot is written to ``*.partial``, integrity-checked, and only then renamed into place; a bad copy is deleted.
* A busy/locked database is reported as "retry", and the day is not marked done, so the next heartbeat tick tries again.
* Old snapshots are pruned only after a successful snapshot of that database. Retention is tiered: the newest ``keep``
  snapshots, plus the newest one of each of the last ``keep_weekly`` weeks and ``keep_monthly`` months, so a mistake
  noticed weeks later can still be undone without keeping every day forever.
* With ``mirror_dir`` (best: another disk or a synced folder), each verified snapshot is also copied there, verified
  again and pruned by the same rules. A failed mirror never fails the backup itself, but it is reported.
* Free disk space is checked first.
* A restore verifies the backup first, keeps a safety copy of the file it replaces, and removes stale -wal/-shm files.
* ``selftest`` backs up and restores every database into a temporary folder and compares them table by table, without
  touching the real files or the real backup folder.

Command line (stop Hestia before a restore):

    python -m core.db_backup run
    python -m core.db_backup list
    python -m core.db_backup verify data/backups/<db>/<file>.db.bak
    python -m core.db_backup selftest
    python -m core.db_backup restore <backup> <target.db> --yes

## BackupError

```python
class BackupError(RuntimeError)
```

A restore or verify that must not go ahead.

## is_sqlite

```python
is_sqlite(path: Path) -> bool
```

Return whether sqlite.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `bool`: True if sqlite, otherwise False.

## snapshot

```python
snapshot(source: Path, dest: Path, timeout: float=30.0) -> None
```

Consistent copy of *source* into *dest* with the SQLite online-backup API. Reads the source only.

**Arguments**

- `source` (`Path`): The file to copy.
- `dest` (`Path`): Where the copy goes.
- `timeout` (`float`): Timeout in seconds. Defaults to ``30.0``.

## integrity

```python
integrity(path: Path) -> tuple[bool, str]
```

(ok, detail) from PRAGMA integrity_check, read-only. Never raises.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `tuple[bool, str]`: (ok, detail) from PRAGMA integrity_check, read-only.

## table_counts

```python
table_counts(path: Path) -> dict[str, int]
```

Row count of every user table, read-only.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `dict[str, int]`: Row count of every user table, read-only.

## _unique

```python
_unique(path: Path) -> Path
```

*path*, or the same name with -1, -2 ... before the suffix if it is taken.

**Arguments**

- `path` (`Path`): Where the file is.

**Returns**

- `Path`: The ``Path``.

## _remove_sidecars

```python
_remove_sidecars(db: Path) -> None
```

Delete the helper files that SQLite leaves next to a database.

**Arguments**

- `db` (`Path`): Database handle.

## _free_space

```python
_free_space(target_dir: Path) -> int
```

Read the free space on the disk that holds a folder.

**Arguments**

- `target_dir` (`Path`): Path of the target folder.

**Returns**

- `int`: The free space on the disk that holds a folder.

## restore_backup

```python
restore_backup(backup: Path, target: Path, now: Optional[datetime]=None) -> Optional[Path]
```

Replace *target* with *backup*. Returns the safety copy of the old target (None if there was no old target).

The backup is integrity-checked first; a bad or missing backup raises BackupError and nothing is changed.
STOP HESTIA FIRST: a running module holding the database open would keep using the old file.

**Arguments**

- `backup` (`Path`): Replace *target* with *backup*.
- `target` (`Path`): Replace *target* with *backup*.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[Path]`: The safety copy of the old target.

**Raises**

- `BackupError`: If ``not ok``.

## BackupResult

```python
class BackupResult
```

Backup result record.

## BackupReport

```python
class BackupReport
```

Backup report record.

### BackupReport.ok

```python
ok() -> bool
```

Whether every database was backed up.

**Returns**

- `bool`: True if every database was backed up, otherwise False.

### BackupReport.needs_retry

```python
needs_retry() -> bool
```

Whether a database was locked and should be tried again soon.

**Returns**

- `bool`: True if a database was locked and should be tried again soon, otherwise False.

### BackupReport.summary

```python
summary() -> str
```

Say in a sentence how the backup went.

**Returns**

- `str`: The finished text.

## DBBackup

```python
class DBBackup
```

DB backup.

### DBBackup.__init__

```python
__init__(root: Optional[Path]=None, *, backup_dir: Optional[Path]=None, keep: int=7, paths: Optional[Iterable[str | Path]]=None, start_hour: int=2, state_path: Optional[Path]=None, keep_weekly: int=0, keep_monthly: int=0, mirror_dir: Optional[Path]=None) -> None
```

Initialise the ``DBBackup``.

**Arguments**

- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `backup_dir` (`Optional[Path]`): Path of the backup folder. Optional.
- `keep` (`int`): Whether to keep. Defaults to ``7``.
- `paths` (`Optional[Iterable[str | Path]]`): The files. Optional.
- `start_hour` (`int`): The hour from which copies are made. Defaults to ``2``.
- `state_path` (`Optional[Path]`): The file that remembers the last run. Optional.
- `keep_weekly` (`int`): Whether to keep weekly. Defaults to ``0``.
- `keep_monthly` (`int`): Whether to keep monthly. Defaults to ``0``.
- `mirror_dir` (`Optional[Path]`): Path of the mirror folder. Optional.

### DBBackup.databases

```python
databases() -> list[Path]
```

Find every SQLite database of Hestia, except the backups themselves.

**Returns**

- `list[Path]`: Every SQLite database of Hestia.

### DBBackup.key_for

```python
key_for(db: Path) -> str
```

Name the backup folder of a database after its place below ``data``.

**Arguments**

- `db` (`Path`): Database handle.

**Returns**

- `str`: The backup folder of a database after its place below ``data``.

### DBBackup.backups_for

```python
backups_for(key: str, base: Optional[Path]=None) -> list[Path]
```

List the backups of a database, the oldest first.

**Arguments**

- `key` (`str`): Lookup key.
- `base` (`Optional[Path]`): The file whose copies are wanted. Optional.

**Returns**

- `list[Path]`: The backups of a database.

### DBBackup._load_state

```python
_load_state() -> dict
```

Read when the last backup ran and how it went.

**Returns**

- `dict`: When the last backup ran and how it went.

### DBBackup._save_state

```python
_save_state(state: dict) -> None
```

Save when the last backup ran, without ever leaving half a file.

**Arguments**

- `state` (`dict`): Current state.

### DBBackup.last_run

```python
last_run() -> Optional[date]
```

Date of the last run that completed (no database left to retry).

**Returns**

- `Optional[date]`: Date of the last run that completed (no database left to retry). None if
  ``(TypeError, ValueError)`` is caught.

### DBBackup.due

```python
due(now: datetime) -> bool
```

Whether it is time for today's backup.

**Arguments**

- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `bool`: True if it is time for today's backup, otherwise False.

### DBBackup._backup_one

```python
_backup_one(db: Path, now: datetime) -> BackupResult
```

Copy one database while it is in use, check the copy, and only then keep it.

**Arguments**

- `db` (`Path`): Database handle.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `BackupResult`: The ``BackupResult``.

### DBBackup.keep_set

```python
keep_set(files: list[Path]) -> set[Path]
```

Which snapshots the tiered retention keeps (files ordered oldest -> newest).

**Arguments**

- `files` (`list[Path]`): The copies there are.

**Returns**

- `set[Path]`: Which snapshots the tiered retention keeps (files ordered oldest -> newest).

### DBBackup._prune

```python
_prune(key: str, base: Optional[Path]=None) -> list[Path]
```

Delete copies that are no longer needed.

**Arguments**

- `key` (`str`): Lookup key.
- `base` (`Optional[Path]`): The folder to begin with. Optional.

**Returns**

- `list[Path]`: The entries, each a ``Path``.

### DBBackup.run

```python
run(now: Optional[datetime]=None) -> BackupReport
```

Copy every database, check the copies and delete old ones.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `BackupReport`: The ``BackupReport``.

### DBBackup._mirror

```python
_mirror(backup: Path, key: str) -> Optional[str]
```

Copy one verified snapshot to the mirror folder, verify it there. Returns an error text, or None.

**Arguments**

- `backup` (`Path`): The copy to repeat in the second folder.
- `key` (`str`): Lookup key.

**Returns**

- `Optional[str]`: An error text, or None. None when there is nothing to give.

### DBBackup.prune_all

```python
prune_all() -> list[Path]
```

Apply the retention rules now to every database's snapshots (and the mirror's).

**Returns**

- `list[Path]`: The entries, each a ``Path``.

### DBBackup.restore_latest

```python
restore_latest(db: Path, now: Optional[datetime]=None) -> Optional[Path]
```

Bring a database back from its newest backup.

**Arguments**

- `db` (`Path`): Database handle.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[Path]`: The ``Path``.

**Raises**

- `BackupError`: If ``not files``.

### DBBackup.selftest

```python
selftest() -> list[dict]
```

Back up and restore every database inside a temporary folder and compare table row counts. Touches nothing real.

**Returns**

- `list[dict]`: Back up and restore every database inside a temporary folder and compare
  table row counts.

### DBBackup.status

```python
status(now: Optional[datetime]=None) -> dict
```

Report the last run, the databases and any errors, for the status page.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary with ``databases``, ``backups``, ``databases_without_backup``,
  ``last_complete_run``, ``days_since_complete_run``, ``last_run_ok``, ``stale``,
  ``backup_dir``, ``mirror_dir``, ``mirror_ok``, ``mirror_backups`` and
  ``last_mirror_errors``.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Make, check, list or restore database backups from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
