# modules/mnemosyne/obsidian.py

[Source](../../../../modules/mnemosyne/obsidian.py) · [Index](../../README.md)

Obsidian vault sync: watch a configured vault folder, ingest
its markdown notes with wikilink-aware chunking, and write structured notes
Hestia generates back into the vault.

Safety model — this touches a folder of the user's own writing, so the
rules are strict and enforced in code, not by convention:

* **Off by default.** Nothing here runs unless a vault path is configured
  *and* ``enabled`` is true (see ``MnemosyneEngine.configure_obsidian``).
* **Read-only on existing notes.** Ingest only ever reads. Write-back goes
  exclusively into one dedicated subfolder (default ``Hestia/``) and only
  ever creates *new* files — a name collision gets a numeric suffix, it
  never overwrites, appends to, or edits anything. The subfolder is also
  excluded from ingest so Hestia never re-reads its own output.
* **No escaping the vault.** Generated filenames are sanitised and the
  final path is resolved and checked to lie inside the write-back folder;
  symlinks that point outside the vault are skipped on read.

Ingest is incremental: each note's content hash is stored, so a sync only
re-embeds notes that changed, and notes deleted from the vault have their
chunks and graph entries removed.

The parsing/chunking functions are pure (text in, data out) so they can be
tested without a vault on disk.

## parse_note

```python
parse_note(text: str) -> tuple[dict, str]
```

Split a note into ``(frontmatter, body)``.

Handles the YAML subset Obsidian actually writes — ``key: value``,
``key: [a, b]`` and ``key:`` followed by ``- item`` lines. Anything
fancier is left as a raw string rather than guessed at; a malformed
block is treated as body text, never an error.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[dict, str]`: The parsed note.

## _unquote

```python
_unquote(value: str) -> str
```

Remove quotes around a value.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `str`: The finished text.

## _outside_code

```python
_outside_code(body: str) -> str
```

*body* with fenced code blocks and inline code blanked out.

**Arguments**

- `body` (`str`): The text of the note.

**Returns**

- `str`: The text.

## extract_wikilinks

```python
extract_wikilinks(body: str) -> list[str]
```

Link targets in document order, de-duplicated case-insensitively.
``[[Note|alias]]``, ``[[Note#Heading]]`` and ``![[Note]]`` embeds all
resolve to ``Note``; links inside code are ignored.

**Arguments**

- `body` (`str`): Body text.

**Returns**

- `list[str]`: The parsed wikilinks.

## extract_tags

```python
extract_tags(frontmatter: dict, body: str) -> list[str]
```

Find a note's tags, in its head and its text.

**Arguments**

- `frontmatter` (`dict`): The data at the head of the note.
- `body` (`str`): Body text.

**Returns**

- `list[str]`: The parsed tags.

## plain_text

```python
plain_text(text: str) -> str
```

Wikilinks rendered as the words a reader sees: ``[[A|b]]`` -> ``b``.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: Wikilinks rendered as the words a reader sees: ``[[A|b]]`` -> ``b``.

## _in_wikilink

```python
_in_wikilink(text: str, pos: int) -> bool
```

Whether a position lies inside a link to another note.

**Arguments**

- `text` (`str`): The text to work on.
- `pos` (`int`): The place in the text.

**Returns**

- `bool`: True if a position lies inside a link to another note, otherwise False.

## _split_long

```python
_split_long(text: str, max_chars: int) -> list[str]
```

Split one over-long paragraph at sentence ends, never inside a wikilink.

**Arguments**

- `text` (`str`): The text to work on.
- `max_chars` (`int`): How many characters at most.

**Returns**

- `list[str]`: The parts.

## _sections

```python
_sections(body: str) -> list[tuple[list[str], list[str]]]
```

``[(heading_path, paragraphs)]``; fenced code is kept as one paragraph.

**Arguments**

- `body` (`str`): Body text.

**Returns**

- `list[tuple[list[str], list[str]]]`: The entries, each a ``tuple``.

## chunk_note

```python
chunk_note(title: str, body: str, max_chars: int=_DEFAULT_CHUNK_CHARS) -> list[dict]
```

Wikilink-aware chunks for one note body (frontmatter already removed).

* Chunks follow the heading structure — a section is never merged with
  its neighbour, so a chunk answers for one topic.
* Paragraphs are packed up to *max_chars*; a fenced code block stays in
  one piece; a long paragraph splits at sentence ends, and never inside
  a ``[[wikilink]]``.
* Each chunk's embedded ``text`` is prefixed ``Title › Heading › Sub``
  (context the chunk alone would lack) and has wikilinks rendered as
  plain words; its ``links`` are the real link targets found *in that
  chunk*, so graph/back-link data survives the plain-text rendering.

**Arguments**

- `title` (`str`): Title text.
- `body` (`str`): Body text.
- `max_chars` (`int`): How many characters at most. Defaults to ``_DEFAULT_CHUNK_CHARS``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## _make_chunk

```python
_make_chunk(context: str, heading_path: list[str], units: list[str], index: int) -> dict
```

Build a chunk.

**Arguments**

- `context` (`str`): Conversation context (recent turns, user details and similar).
- `heading_path` (`list[str]`): The headings above this part of the note.
- `units` (`list[str]`): The paragraphs.
- `index` (`int`): Its number in the list.

**Returns**

- `dict`: A dictionary with ``index``, ``heading``, ``text`` and ``links``.

## safe_filename

```python
safe_filename(title: str, max_len: int=80) -> str
```

A cross-platform, Obsidian-safe note filename stem (never empty).

**Arguments**

- `title` (`str`): Title text.
- `max_len` (`int`): How many characters at most. Defaults to ``80``.

**Returns**

- `str`: A cross-platform, Obsidian-safe note filename stem (never empty).

## _chunk_id

```python
_chunk_id(rel_path: str, index: int) -> str
```

Name a part of a note.

**Arguments**

- `rel_path` (`str`): The note's place in the folder.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: A part of a note.

## ObsidianVault

```python
class ObsidianVault
```

A configured vault plus its sync state. ``db_path`` is Mnemosyne's
SQLite file (the sync state lives in its own table there).

### ObsidianVault.__init__

```python
__init__(vault_path: str, db_path: str, subfolder: str=DEFAULT_SUBFOLDER, chunk_chars: int=_DEFAULT_CHUNK_CHARS) -> None
```

Initialise the ``ObsidianVault``.

**Arguments**

- `vault_path` (`str`): The folder with your notes in Obsidian.
- `db_path` (`str`): ``db_path`` is Mnemosyne's SQLite file (the sync state lives in its own table
  there).
- `subfolder` (`str`): The folder for Hestia's own notes. Defaults to ``DEFAULT_SUBFOLDER``.
- `chunk_chars` (`int`): How long a passage may be, in characters. Defaults to
  ``_DEFAULT_CHUNK_CHARS``.

### ObsidianVault.exists

```python
exists() -> bool
```

Whether the folder with your notes is there.

**Returns**

- `bool`: True if the folder with your notes is there, otherwise False.

### ObsidianVault.writeback_dir

```python
writeback_dir() -> Path
```

The folder into which Hestia may write.

**Returns**

- `Path`: The folder into which Hestia may write.

### ObsidianVault.scan

```python
scan() -> list[Path]
```

Every ingestible ``.md`` file, sorted. Skips hidden/tool folders,
the write-back subfolder, oversized files, and symlinks that resolve
outside the vault.

**Returns**

- `list[Path]`: Every ingestible ``.md`` file, sorted.

### ObsidianVault._rel

```python
_rel(path: Path) -> str
```

Write a path relative to the folder with your notes.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `str`: A path relative to the folder with your notes.

### ObsidianVault.sync

```python
sync(add_chunks: Optional[Callable[[list[dict]], None]]=None, delete_chunks: Optional[Callable[[list[str]], None]]=None, graph: Any=None) -> dict
```

Bring the index in line with the vault. Returns
``{"added","updated","removed","unchanged","chunks","errors"}``.

*add_chunks* receives dicts ``{id, text, metadata}`` per note;
*delete_chunks* receives chunk ids to drop; *graph* is a
``KnowledgeGraph`` (optional). One unreadable note is logged and
counted in ``errors`` — it never aborts the rest of the sync.

**Arguments**

- `add_chunks` (`Optional[Callable[[list[dict]], None]]`): *add_chunks* receives dicts ``{id, text,
  metadata}`` per note; *delete_chunks* receives chunk ids to drop; *graph* is a
  ``KnowledgeGraph`` (optional).
- `delete_chunks` (`Optional[Callable[[list[str]], None]]`): *add_chunks* receives dicts ``{id, text,
  metadata}`` per note; *delete_chunks* receives chunk ids to drop; *graph* is a
  ``KnowledgeGraph`` (optional).
- `graph` (`Any`): *add_chunks* receives dicts ``{id, text, metadata}`` per note; *delete_chunks*
  receives chunk ids to drop; *graph* is a ``KnowledgeGraph`` (optional).

**Returns**

- `dict`: A dictionary with ``added``, ``updated``, ``removed``, ``unchanged``, ``chunks``
  and ``errors``.

### ObsidianVault._update_graph

```python
_update_graph(graph: Any, rel: str, title: str, links: list[str], tags: list[str], stems: set[str]) -> None
```

Add a note with its links and tags to the graph.

**Arguments**

- `graph` (`Any`): The graph to work on.
- `rel` (`str`): How the two are connected.
- `title` (`str`): Title text.
- `links` (`list[str]`): The notes that belong to it.
- `tags` (`list[str]`): Tags to attach.
- `stems` (`set[str]`): The names of all notes.

### ObsidianVault.write_note

```python
write_note(title: str, body: str, tags: Optional[Iterable[str]]=None, links: Optional[Iterable[str]]=None) -> Path
```

Create a NEW note in the write-back subfolder and return its path.

Never overwrites: if the filename is taken, ``" 2"``, ``" 3"`` … is
appended. Raises ``FileNotFoundError`` if the vault itself doesn't
exist (Hestia won't create someone's vault for them) and
``ValueError`` if the resolved path would leave the write-back
folder.

**Arguments**

- `title` (`str`): Title text.
- `body` (`str`): Body text.
- `tags` (`Optional[Iterable[str]]`): Tags to attach. Optional.
- `links` (`Optional[Iterable[str]]`): The notes that belong to it. Optional.

**Returns**

- `Path`: Where the new note is.

**Raises**

- `ValueError`: If ``candidate.resolve().parent != folder_resolved``.
- `FileNotFoundError`: If ``not self.exists``.

### ObsidianVault.stats

```python
stats() -> dict
```

Count the notes that were read.

**Returns**

- `dict`: A dictionary with ``notes``, ``chunks``, ``vault`` and ``exists``.
