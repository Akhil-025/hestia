# core/text_export.py

[Source](../../../core/text_export.py) · [Index](../README.md)

Small, dependency-free helpers for exporting a piece of writing to a plain
text or Markdown file.

Shared by Orpheus (`export_creation`) and Metis (`export_session`) so the
two modules agree on filename rules, formats and, most importantly, on
*where they are allowed to write*.

Safety rules
------------
- Files are only ever written inside the export directory the caller
  supplies. A user-provided ``filename`` is reduced to its basename and
  slugified, so ``../../etc/passwd`` or ``C:\Windows\x`` can never escape it.
- An existing file is never overwritten: a numeric suffix is added instead
  (``poem.md`` -> ``poem-2.md``). Exports are cheap; losing one is not.
- Only ``txt`` and ``md`` are supported. Unknown formats fall back to
  Markdown rather than raising, since the caller is usually a voice/chat
  intent where "export it as a doc" should still produce *something*.

## normalise_format

```python
normalise_format(value: object) -> str
```

Map a free-form format word ("Markdown", ".txt") to ``md``/``txt``.

**Arguments**

- `value` (`object`): The value to work on.

**Returns**

- `str`: The cleaned format.

## slugify

```python
slugify(value: str, fallback: str='export') -> str
```

Reduce *value* to a filesystem-safe lowercase slug.

Keeps ASCII letters, digits, ``-`` and ``_``; everything else becomes a
single hyphen. Never returns an empty string and never returns a name
that is only dots (``.``/``..``).

**Arguments**

- `value` (`str`): The value.
- `fallback` (`str`): The name to use when nothing is left. Defaults to ``'export'``.

**Returns**

- `str`: The name; never empty and never only dots.

## safe_stem

```python
safe_stem(filename: str, fallback: str) -> str
```

Turn a user-supplied filename into a safe stem.

Directory components (either slash style) and any extension are
dropped, so the result can only ever name a file inside the export
directory.

**Arguments**

- `filename` (`str`): Name of the file.
- `fallback` (`str`): The name to use when nothing is left.

**Returns**

- `str`: The finished text.

## unique_path

```python
unique_path(directory: Path, stem: str, ext: str) -> Path
```

Return a path in *directory* that does not exist yet.

**Arguments**

- `directory` (`Path`): The folder.
- `stem` (`str`): The name without its ending.
- `ext` (`str`): The ending of the file, such as ``.pdf``.

**Returns**

- `Path`: A path in *directory* that does not exist yet.

**Raises**

- `FileExistsError`: If ``n > _MAX_UNIQUE_ATTEMPTS``.

## render_document

```python
render_document(title: str, body: str, fmt: str=DEFAULT_FORMAT, meta: list[tuple[str, str]] | None=None, sections: list[tuple[str, str]] | None=None, preserve_lines: bool=False) -> str
```

Render a titled document as Markdown or plain text.

**Arguments**

- `title`: Document heading.
- `body`: Main text.
- `meta`: Ordered ``(label, value)`` pairs shown under the title (type, date, version...). Pairs with an
  empty value are skipped.
- `sections`: Extra ``(heading, text)`` blocks appended after the body (e.g. a writing session's critique
  or a creation's version history).
- `preserve_lines`: Keep single line breaks in Markdown (poems, lyrics). Implemented as a trailing
  double-space "hard break" so the file still reads naturally as plain text.
- `fmt` (`str`): The kind of file. Defaults to ``DEFAULT_FORMAT``.

**Returns**

- `str`: A titled document as Markdown or plain text.

## _hard_breaks

```python
_hard_breaks(text: str) -> str
```

Add Markdown hard breaks to every non-blank line but the last of a stanza.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

## write_export

```python
write_export(directory: Path | str | None, stem: str, fmt: str, text: str) -> Path
```

Write *text* to a new file in *directory* and return its path.

Creates the directory if needed. Raises ``OSError`` on I/O failure —
callers are expected to turn that into a friendly ``_err`` response.

**Arguments**

- `directory` (`Path | str | None`): The folder.
- `stem` (`str`): The name without its ending.
- `fmt` (`str`): The kind of file.
- `text` (`str`): The text.

**Returns**

- `Path`: The ``Path``.
