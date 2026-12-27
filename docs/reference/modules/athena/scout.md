# modules/athena/scout.py

[Source](../../../../modules/athena/scout.py) · [Index](../../README.md)

Athena Scout: index every document on the laptop and on any connected drive, so Hestia can answer from files you
have forgotten you have.

How it stays cheap:

* Two passes. A fast walk records names, sizes and dates of every file (os.scandir, cached stat, one database query
  per folder, unchanged folders cost almost nothing). Then text is read from document files in priority order
  (recent, in Documents/Desktop/Downloads, small, PDF/Word first) with a sleep between files, a time budget per run,
  and a pause while the CPU is busy or the laptop is on battery.
* Only what changed is re-read (size + modification time). Identical copies are read once.
* Text goes into a SQLite FTS5 index (BM25 ranking, porter stemming): searching hundreds of thousands of files takes
  milliseconds and needs no embedding model. Only the passages that answer a question are sent to the language model.
* A drive that isn't plugged in keeps its entries (shown as "not connected"); its files are checked again next time.

What it never does: read system folders, program folders, other users' folders, browser profiles, mail stores, key
stores or hidden folders; read files that look like secrets (.env, keys, certificates, password vaults, anything
named credential/secret/password/token); keep text that contains private keys or API tokens; download cloud-only
OneDrive/Dropbox placeholders. Everything stays in data/athena/laptop_index.db on this machine.

## ScoutConfig

```python
class ScoutConfig
```

Scout config record.

### ScoutConfig.load

```python
load(path: str='config/laptop_config.yaml') -> 'ScoutConfig'
```

Read the settings for the search over your files.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'config/laptop_config.yaml'``.

**Returns**

- `'ScoutConfig'`: What was read.

## _windows_drives

```python
_windows_drives(include_network: bool) -> list[tuple[str, str]]
```

List the drives of a Windows computer.

**Arguments**

- `include_network` (`bool`): Whether to add network drives.

**Returns**

- `list[tuple[str, str]]`: The drives of a Windows computer.

## discover_roots

```python
discover_roots(cfg: ScoutConfig | None=None) -> list[tuple[str, str]]
```

(path, kind) for the home folder and every connected drive. Kinds: home, fixed, removable, network, volume.

**Arguments**

- `cfg` (`ScoutConfig | None`): Configuration mapping. Optional.

**Returns**

- `list[tuple[str, str]]`: The entries, each a ``tuple``.

## is_secret_name

```python
is_secret_name(name: str) -> bool
```

Return whether secret name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if secret name, otherwise False.

## looks_secret

```python
looks_secret(text: str) -> bool
```

Whether a text seems to hold a password or key.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if a text seems to hold a password or key, otherwise False.

## kind_of

```python
kind_of(ext: str, include_code: bool=True) -> str
```

Sort a file by its ending: document, code, drawing or other.

**Arguments**

- `ext` (`str`): The ending of the file, such as ``.pdf``.
- `include_code` (`bool`): Whether source code counts as a document. Defaults to ``True``.

**Returns**

- `str`: The group it belongs to.

## priority

```python
priority(path: str, size: int, mtime: float, ext: str, now: float | None=None) -> float
```

Higher = read sooner: recent, in a documents-like folder, PDF/Word, not huge.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `size` (`int`): The size of the file in bytes.
- `mtime` (`float`): When the file was last changed.
- `ext` (`str`): The ending of the file, such as ``.pdf``.
- `now` (`float | None`): Current time (injectable for tests). Optional.

**Returns**

- `float`: Higher = read sooner: recent, in a documents-like folder, PDF/Word, not huge.

## _zip_xml_text

```python
_zip_xml_text(path: str, members: Callable[[list[str]], list[str]], limit: int) -> str
```

Read the text of an Office file.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `members` (`Callable[[list[str]], list[str]]`): Chooses the parts of the file that hold text.
- `limit` (`int`): How many characters to read.

**Returns**

- `str`: The text of an Office file.

## _pdf_text

```python
_pdf_text(path: str, max_pages: int, limit: int) -> tuple[str, int]
```

Read the text of a PDF, up to a limit.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `max_pages` (`int`): Maximum pages.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `tuple[str, int]`: The text of a PDF.

## _read_text_file

```python
_read_text_file(path: str, limit: int) -> str
```

Read a text file in whichever encoding fits; empty for anything else.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `limit` (`int`): How many bytes to read.

**Returns**

- `str`: A text file in whichever encoding fits.

## _html_text

```python
_html_text(s: str) -> str
```

Take the text out of a page.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `str`: The text.

## _step_header

```python
_step_header(text: str) -> str
```

Read what a STEP file says about itself.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: What a STEP file says about itself.

## extract_text

```python
extract_text(path: str, ext: str, cfg: ScoutConfig) -> tuple[str, int]
```

(text, pages). Empty text means nothing readable (scanned PDF, encrypted, binary).

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `ext` (`str`): The ending of the file, such as ``.pdf``.
- `cfg` (`ScoutConfig`): Configuration mapping.

**Returns**

- `tuple[str, int]`: The parsed text.

## _clean

```python
_clean(text: str, limit: int) -> str
```

Tidy a text and cut it to length.

**Arguments**

- `text` (`str`): The text to work on.
- `limit` (`int`): How many characters to keep.

**Returns**

- `str`: The cleaned value.

## fingerprint

```python
fingerprint(path: str, size: int) -> str
```

Fingerprint a file by its size and first megabyte, to notice copies.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `size` (`int`): The size of the file in bytes.

**Returns**

- `str`: Fingerprint a file by its size and first megabyte, to notice copies.

## Hit

```python
class Hit
```

Hit record.

### Hit.where

```python
where() -> str
```

Where the file lies, and whether its drive is connected.

**Returns**

- `str`: Where the file lies, and whether its drive is connected.

## Scout

```python
class Scout
```

Searches every document on the laptop, quietly and without copying any.

### Scout.__init__

```python
__init__(cfg: ScoutConfig | None=None, *, roots_fn: Callable[[ScoutConfig], list] | None=None, clock: Callable[[], float]=time.time, sleep: Callable[[float], None]=time.sleep) -> None
```

Initialise the ``Scout``.

**Arguments**

- `cfg` (`ScoutConfig | None`): Configuration mapping. Optional.
- `roots_fn` (`Callable[[ScoutConfig], list] | None`): Gives the folders to search. Optional.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.
- `sleep` (`Callable[[float], None]`): Waits; for tests. Defaults to ``time.sleep``.

### Scout._meta

```python
_meta(k: str, v: str | None=None) -> str | None
```

Read or set a note of the search, such as when it last ran.

**Arguments**

- `k` (`str`): The name of the note.
- `v` (`str | None`): The value to save; left out for reading.

**Returns**

- `str | None`: The text.

### Scout.has_index

```python
has_index() -> bool
```

Whether it has index.

**Returns**

- `bool`: True if it has index, otherwise False.

### Scout._skip_dir

```python
_skip_dir(entry_name: str, full: str, home: str) -> bool
```

Whether a folder is left out: system folders, caches and the like.

**Arguments**

- `entry_name` (`str`): The name of the folder.
- `full` (`str`): Where the folder is.
- `home` (`str`): Your own folder.

**Returns**

- `bool`: True if a folder is left out, otherwise False.

### Scout._skip_file

```python
_skip_file(entry: os.DirEntry, st: os.stat_result) -> str | None
```

Why a file is left out, such as one with passwords; None when it is read.

**Arguments**

- `entry` (`os.DirEntry`): The file found on the disk.
- `st` (`os.stat_result`): Size and date of the file.

**Returns**

- `str | None`: Why a file is left out, such as one with passwords; None when it is read.

### Scout.walk

```python
walk(roots: Iterable[tuple[str, str]] | None=None) -> dict
```

Record every file under *roots*. Returns counts. Cheap on a second run (only changed folders write).

**Arguments**

- `roots` (`Iterable[tuple[str, str]] | None`): The folders to go through. Optional.

**Returns**

- `dict`: A dictionary with ``files``, ``new``, ``changed``, ``removed`` and ``roots``.

### Scout._remove

```python
_remove(fid: int) -> None
```

Remove a file from the index.

**Arguments**

- `fid` (`int`): The number of the file.

### Scout._should_pause

```python
_should_pause() -> float
```

How long to rest now, because the computer is busy or on battery.

**Returns**

- `float`: How long to rest now, because the computer is busy or on battery.

### Scout.read_pending

```python
read_pending(budget_s: float=0.0, max_files: int=0) -> dict
```

Read the text of waiting documents, most useful first. Returns counts.

**Arguments**

- `budget_s` (`float`): How many seconds this may take. Defaults to ``0.0``.
- `max_files` (`int`): Maximum files. Defaults to ``0``.

**Returns**

- `dict`: A dictionary with ``read``, ``empty``, ``secret``, ``dup`` and ``error``.

### Scout._read_one

```python
_read_one(row: sqlite3.Row) -> str
```

Read one file into the index and note how that went.

**Arguments**

- `row` (`sqlite3.Row`): Database row.

**Returns**

- `str`: How it went.

### Scout.scan

```python
scan(roots: Iterable[tuple[str, str]] | None=None, budget_s: float=0.0) -> dict
```

Look for new, changed and deleted files, and read them.

**Arguments**

- `roots` (`Iterable[tuple[str, str]] | None`): The folders to go through. Optional.
- `budget_s` (`float`): How many seconds this may take. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``walk`` and ``read``.

### Scout.start

```python
start(roots: Iterable[tuple[str, str]] | None=None) -> bool
```

Scan in the background. False when a scan is already running.

**Arguments**

- `roots` (`Iterable[tuple[str, str]] | None`): The folders to go through. Optional.

**Returns**

- `bool`: True for yes, False for no.

### Scout._run_safe

```python
_run_safe(roots) -> None
```

Scan, and note an error instead of raising it.

**Arguments**

- `roots`: The folders to go through.

### Scout.running

```python
running() -> bool
```

Whether a scan runs.

**Returns**

- `bool`: True if a scan runs, otherwise False.

### Scout.stop

```python
stop() -> bool
```

End the search for files.

**Returns**

- `bool`: True for yes, False for no.

### Scout.start_auto

```python
start_auto() -> bool
```

Rescan every auto_rescan_hours, but only once you have asked for a first scan.

**Returns**

- `bool`: True for yes, False for no.

### Scout.status

```python
status() -> dict
```

Say how many files are known and how far the search is.

Say, for example: "how many documents have I indexed".

**Returns**

- `dict`: A dictionary with ``files``, ``by_status``, ``roots``, ``chars``, ``running``,
  ``progress`` and ``last_scan``.

### Scout._safe_roots

```python
_safe_roots() -> list
```

The folders to search.

**Returns**

- `list`: The folders to search.

### Scout.search

```python
search(query: str, limit: int=20, names_only: bool=False, kinds: tuple[str, ...]=()) -> list[Hit]
```

Find passages in your files.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.
- `names_only` (`bool`): Whether to look at file names only. Defaults to ``False``.
- `kinds` (`tuple[str, ...]`): Which kinds to include. Defaults to ``()``.

**Returns**

- `list[Hit]`: The entries, each a ``Hit``.

### Scout.text_of

```python
text_of(fid: int) -> str
```

The text of a file.

**Arguments**

- `fid` (`int`): The number of the file.

**Returns**

- `str`: The text of a file.

### Scout.passages

```python
passages(hit: Hit, query: str, k: int=2, size: int=900)
```

The *k* passages of a found file that best match *query*, as Athena SourceDocuments (with PDF pages).

**Arguments**

- `hit` (`Hit`): The file that was found.
- `query` (`str`): The words to look for.
- `k` (`int`): How many to give. Defaults to ``2``.
- `size` (`int`): The size of the file in bytes. Defaults to ``900``.

**Returns**

- The *k* passages of a found file that best match *query*, as Athena SourceDocuments
  (with PDF pages).

### Scout.close

```python
close() -> None
```

End the work and close the index.

## _name_words

```python
_name_words(name: str) -> str
```

'Gearbox_Assembly-v3.SLDASM' -> 'Gearbox Assembly v3 SLDASM Gearbox_Assembly-v3.SLDASM'.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The text.

## fts_query

```python
fts_query(query: str) -> str
```

Safe FTS5 expression: quoted phrases stay phrases, other words are OR-ed (BM25 ranks files with more of them
first), short words get prefix matching ("gear" finds "gearbox").

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `str`: The text.

## get_scout

```python
get_scout() -> Scout
```

The one search of this process.

**Returns**

- `Scout`: The one search of this process.

## set_scout

```python
set_scout(scout: Optional[Scout]) -> None
```

Replace the search; for tests.

**Arguments**

- `scout` (`Optional[Scout]`): The search over your files.
