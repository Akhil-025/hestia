# modules/athena/services/citation_service.py

[Source](../../../../../modules/athena/services/citation_service.py) · [Index](../../../README.md)

Citation management: auto-generate a bibliography from the
sources a search or synthesis actually drew on.

Scope, honestly stated
-------------------------
Athena doesn't extract academic metadata (author, publication year,
journal) from ingested PDFs — only file_name/subject/module/page are
tracked per chunk. So these citations are FILE-based, not full academic
citations: "notes.pdf" stands in for a title, there is no author or year
unless the file name happens to contain one. This is stated plainly in
every formatted citation's docstring below rather than pretending to a
precision the underlying data doesn't have. Extracting real bibliographic
metadata from PDF content (title pages, headers, reference lists) would
be a substantially larger feature — worth doing, but a different one from
"track which files a claim's sources came from and format a reference
list", which is what's implemented here.

## Citation

```python
class Citation
```

Citation record.

### Citation.title_guess

```python
title_guess() -> str
```

The file name without its extension, used as a title stand-in.

**Returns**

- `str`: The file name without its extension, used as a title stand-in.

### Citation.to_bibtex

```python
to_bibtex(key: str) -> str
```

A minimal BibTeX @misc entry. Real author/year/journal fields are
omitted rather than fabricated — an empty field a person can fill
in is honest; a plausible-looking guess is not.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `str`: The BibTeX text.

### Citation.to_apa_style

```python
to_apa_style() -> str
```

An APA-SHAPED reference, not a verified APA citation — no author
or year is available from what Athena tracks, so those fields are
simply absent rather than invented.

**Returns**

- `str`: The value as apa style.

## CitationRegistry

```python
class CitationRegistry
```

Accumulates citations from one or more search/synthesis results, then
formats them as a bibliography. Built fresh per "which sources did
this answer use" request rather than persisted — the citation set is
a property of one specific answer, not standing state.

### CitationRegistry.__init__

```python
__init__() -> None
```

Initialise the ``CitationRegistry``.

### CitationRegistry.add_source

```python
add_source(source: dict[str, Any]) -> None
```

Register one source — accepts the same dict shape
`SourceDocument.to_dict()` already produces (file_name, subject,
page), so a search response's `data["sources"]` can be fed here
directly with no reshaping.

**Arguments**

- `source` (`dict[str, Any]`): Where the data came from.

### CitationRegistry.add_sources

```python
add_sources(sources: list[dict[str, Any]]) -> None
```

Add several sources.

**Arguments**

- `sources` (`list[dict[str, Any]]`): The sources.

### CitationRegistry.citations

```python
citations() -> list[Citation]
```

The citations, by file name.

**Returns**

- `list[Citation]`: The citations, by file name.

### CitationRegistry.to_bibtex

```python
to_bibtex() -> str
```

Write the sources as BibTeX entries.

**Returns**

- `str`: The BibTeX text.

### CitationRegistry.to_apa_style

```python
to_apa_style() -> str
```

Convert to apa style.

**Returns**

- `str`: The value as apa style.

### CitationRegistry.__len__

```python
__len__() -> int
```

Return the number of items.

**Returns**

- `int`: The item count.
