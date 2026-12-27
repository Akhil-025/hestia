# core/data_export.py

[Source](../../../core/data_export.py) · [Index](../README.md)

core/data_export.py - export everything, checkpoints, verify and restore

One portable archive of everything Hestia knows: every SQLite database (copied with SQLite's online-backup API, so
each is consistent even while Hestia runs), the ChromaDB vector stores and every other file under ``data/``. Each
archive carries a ``MANIFEST.json`` with a SHA-256 for every file, so a silently corrupted archive is caught by
``verify`` long before you need it, and ``restore`` refuses to unpack one that fails.

    python -m core.data_export export                      # data/exports/hestia_export_<time>.zip
    python -m core.data_export checkpoint "before trying the new budget rules"
    python -m core.data_export list
    python -m core.data_export verify <archive.zip>
    python -m core.data_export restore <archive.zip> --yes # stop Hestia first; your current data/ is archived first
    python -m core.data_export prune --keep 5

What is left out, on purpose: ``data/backups`` and ``data/exports`` themselves (the archive would grow without
bound), SQLite ``-wal``/``-shm`` side files (the snapshot already contains their contents), and secrets. ``.env``,
``config/google_credentials.json``, Google tokens and ``config/laptop_config.yaml`` are never included unless you
pass ``--include-config`` (and even then ``.env`` and credentials are not). ChromaDB's index files are copied as
they are, so for a guaranteed-consistent vector store stop Hestia before exporting; the SQLite parts are always
consistent.

## ExportError

```python
class ExportError(RuntimeError)
```

An export, verify or restore that cannot go ahead.

## VerifyResult

```python
class VerifyResult
```

Verify result record.

### VerifyResult.summary

```python
summary() -> str
```

Say in one line whether an archive is whole.

**Returns**

- `str`: The finished text.

## sha256_file

```python
sha256_file(path: Path) -> str
```

Fingerprint a file, to notice any change to it.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `str`: Fingerprint a file, to notice any change to it.

## _registry_version

```python
_registry_version(root: Path) -> Optional[str]
```

Read the version of the intent registry without importing it.

**Arguments**

- `root` (`Path`): Root directory to start from.

**Returns**

- `Optional[str]`: The version of the intent registry without importing it. None when there is
  nothing to give.

## _files_to_export

```python
_files_to_export(root: Path, include_config: bool) -> list[tuple[Path, str]]
```

(source path, name inside the archive) for everything that belongs in an export.

**Arguments**

- `root` (`Path`): Root directory to start from.
- `include_config` (`bool`): Whether to add the settings.

**Returns**

- `list[tuple[Path, str]]`: The entries, each a ``tuple``.

## export

```python
export(root: Optional[Path]=None, out_dir: Optional[Path]=None, label: str='', include_config: bool=False, now: Optional[datetime]=None) -> Path
```

Write one archive and return its path. The archive is verified before this returns; a bad one is deleted.

**Arguments**

- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.
- `label` (`str`): Label text. Defaults to ``''``.
- `include_config` (`bool`): Whether to add the settings. Defaults to ``False``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Path`: Where the archive is.

**Raises**

- `ExportError`: If ``not result.ok``.

## checkpoint

```python
checkpoint(label: str, root: Optional[Path]=None, out_dir: Optional[Path]=None, now: Optional[datetime]=None) -> Path
```

A labelled export, for "snapshot everything before I try something risky".

**Arguments**

- `label` (`str`): Label text.
- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Path`: A labelled export, for "snapshot everything before I try something risky".

## verify

```python
verify(archive: Path, deep: bool=True) -> VerifyResult
```

Check every file against the manifest's SHA-256; with *deep*, also run SQLite's integrity check on each
database. Never raises for a bad archive: problems are reported in the result.

**Arguments**

- `archive` (`Path`): The file with the exported data.
- `deep` (`bool`): Whether to open the databases too, which takes longer. Defaults to ``True``.

**Returns**

- `VerifyResult`: What was found.

## _safe_member

```python
_safe_member(name: str) -> bool
```

Whether a file in an archive may be unpacked: only below ``data`` and ``config``, and never
outside.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if a file in an archive may be unpacked, otherwise False.

## restore

```python
restore(archive: Path, root: Optional[Path]=None, yes: bool=False, now: Optional[datetime]=None) -> dict
```

Replace ``data/`` with the archive's contents. Refuses without *yes*, refuses an archive that fails
verification, and first saves the current ``data/`` (minus exports and backups) as a safety export.
Stop Hestia first: a running process holds the databases open.

**Arguments**

- `archive` (`Path`): The file with the exported data.
- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `yes` (`bool`): Refuses without *yes*, refuses an archive that fails verification, and first saves the
  current ``data/`` (minus exports and backups) as a safety export. Defaults to ``False``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary with ``restored``, ``safety_copy`` and ``archive``.

**Raises**

- `ExportError`: If ``not yes``.

## list_archives

```python
list_archives(root: Optional[Path]=None, out_dir: Optional[Path]=None) -> list[dict]
```

List the exports with their date, size and label.

**Arguments**

- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.

**Returns**

- `list[dict]`: The exports with their date.

## prune

```python
prune(keep: int=5, root: Optional[Path]=None, out_dir: Optional[Path]=None) -> list[Path]
```

Delete all but the newest *keep* plain exports. Labelled checkpoints are kept until you delete them.

**Arguments**

- `keep` (`int`): How many to keep. Defaults to ``5``.
- `root` (`Optional[Path]`): Root directory to start from. Optional.
- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.

**Returns**

- `list[Path]`: The entries, each a ``Path``.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Make, check, list or restore exports from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
