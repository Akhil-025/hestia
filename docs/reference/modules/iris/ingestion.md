# modules/iris/ingestion.py

[Source](../../../../modules/iris/ingestion.py) · [Index](../../README.md)

Iris ingestion and deduplication using IrisDB (sqlite3, no ORM).

## get_file_type

```python
get_file_type(path: Path) -> str
```

Sort a file into photo, video, audio or other.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `str`: The group it belongs to.

## FileInfo

```python
class FileInfo
```

File info record.

## DuplicateDetector

```python
class DuplicateDetector
```

Duplicate detector.

### DuplicateDetector.__init__

```python
__init__(db: IrisDB, perceptual_hash_threshold: int=12)
```

Initialise the ``DuplicateDetector``.

**Arguments**

- `db` (`IrisDB`): Database handle.
- `perceptual_hash_threshold` (`int`): How different two fingerprints of the same picture may
  be. Defaults to ``12``.

### DuplicateDetector.compute_file_hash

```python
async compute_file_hash(file_path: Path) -> str
```

Fingerprint a file, to find exact copies.

**Arguments**

- `file_path` (`Path`): Path of the file to work on.

**Returns**

- `str`: The computed file hash.

### DuplicateDetector.compute_perceptual_hash

```python
async compute_perceptual_hash(file_path: Path) -> Optional[str]
```

Perceptual hashes are for stills. A video (or audio file) isn't an image PIL can open, so skip
it quietly rather than log an error per file; videos are still caught by the exact-hash check.

**Arguments**

- `file_path` (`Path`): Path of the file to work on.

**Returns**

- `Optional[str]`: The computed perceptual hash.

### DuplicateDetector._hash_distance

```python
_hash_distance(hash_a: str, hash_b: str) -> Optional[int]
```

Combined Hamming distance between two 'ahash:phash' strings, as
produced by compute_perceptual_hash. Returns None if either string
isn't in that format or imagehash isn't installed (perceptual
matching is then skipped rather than raising — matches the "degrade
gracefully" behaviour compute_perceptual_hash already uses).

**Arguments**

- `hash_a` (`str`): The first picture's fingerprint.
- `hash_b` (`str`): The second picture's fingerprint.

**Returns**

- `Optional[int]`: Combined Hamming distance between two 'ahash:phash' strings, as produced
  by compute_perceptual_hash. None if ``ImportError`` is caught or ``(ValueError,
  TypeError)`` is caught.

### DuplicateDetector.find_all_duplicate_groups

```python
find_all_duplicate_groups() -> list[dict]
```

Scan the ENTIRE already-ingested library for duplicate/near-
duplicate groups — a cleanup tool, distinct from the at-ingest
check above (which only ever compares one incoming file against
what's already in the DB).

This also catches a real gap the at-ingest path has: two near-
identical files ingested in the SAME batch are processed
concurrently (see FileIngestor._process_batch's asyncio.gather),
so neither has been written to the DB yet when the other's
find_duplicates() runs — both get inserted as if unique. A full-
library scan afterward is the only way to catch that pair.

Returns a list of {"kind": "exact"|"near", "files": [...],
"similarity": float} groups, largest groups first. "exact" groups
share a file_hash; "near" groups are within
perceptual_hash_threshold of each other. A file can appear in at
most one group (the first/strongest one found) — this reports
duplicate CLUSTERS for cleanup, not every pairwise relationship.

**Returns**

- `list[dict]`: A list of {"kind".

### DuplicateDetector.find_duplicates

```python
async find_duplicates(file_path: Path, file_hash: str, perceptual_hash: Optional[str]=None) -> List[Tuple[int, str, float]]
```

Already-stored files that *file_path* duplicates, as ``[(id, path, similarity)]`` (empty if it is new).

Checked in order: the same path, the same content hash (similarity 1.0), then the closest perceptual hash
within ``perceptual_hash_threshold``. (This method's ``def`` line had been lost, leaving its body unreachable
after ``find_all_duplicate_groups``; every ingest then failed with AttributeError.)

**Arguments**

- `file_path` (`Path`): Where the file is.
- `file_hash` (`str`): The fingerprint of the file's content.
- `perceptual_hash` (`Optional[str]`): The picture's fingerprint, by which similar pictures
  are found. Optional.

**Returns**

- `List[Tuple[int, str, float]]`: The entries, each a ``Tuple``.

## FileIngestor

```python
class FileIngestor
```

File ingestor.

### FileIngestor.__init__

```python
__init__(config: IrisConfig, db: IrisDB)
```

Initialise the ``FileIngestor``.

**Arguments**

- `config` (`IrisConfig`): Configuration mapping.
- `db` (`IrisDB`): Database handle.

### FileIngestor.process_directory

```python
async process_directory(directory: Path, recursive: bool=True) -> Dict
```

Take in the media of a folder.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `recursive` (`bool`): Whether to look into folders inside the folder. Defaults to ``True``.

**Returns**

- `Dict`: The ``Dict``.

### FileIngestor._find_media_files

```python
_find_media_files(directory: Path, recursive: bool) -> List[Path]
```

Find the media in a folder, the newest first.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `recursive` (`bool`): Whether to look into folders inside the folder.

**Returns**

- `List[Path]`: The media in a folder.

### FileIngestor._process_batch

```python
async _process_batch(file_paths: List[Path])
```

Take in several files at once.

**Arguments**

- `file_paths` (`List[Path]`): Where the files are.

### FileIngestor.retry_failed_files

```python
async retry_failed_files()
```

Try again the files that failed.

### FileIngestor._process_single_file

```python
async _process_single_file(file_path: Path) -> Optional[FileInfo]
```

Take in one file, unless it is known.

**Arguments**

- `file_path` (`Path`): Path of the file to work on.

**Returns**

- `Optional[FileInfo]`: The ``FileInfo``.

### FileIngestor._ingest_file

```python
async _ingest_file(file_info: FileInfo)
```

Save a new file and queue it for a description.

**Arguments**

- `file_info` (`FileInfo`): What is known about the file.

### FileIngestor._guess_mime_type

```python
_guess_mime_type(file_path: Path) -> str
```

The media type of a file.

**Arguments**

- `file_path` (`Path`): Path of the file to work on.

**Returns**

- `str`: The media type of a file.

### FileIngestor._update_stats

```python
_update_stats(file_info: FileInfo)
```

Count a file as new, known or failed.

**Arguments**

- `file_info` (`FileInfo`): What is known about the file.
