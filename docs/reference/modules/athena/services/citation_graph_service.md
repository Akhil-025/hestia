# modules/athena/services/citation_graph_service.py

[Source](../../../../../modules/athena/services/citation_graph_service.py) · [Index](../../../README.md)

Cross-document citation graph: which of YOUR indexed papers cite
which of your other indexed papers.

How it works
------------
1. ``rag.list_document_sources`` says which files are indexed and where they live.
2. Each file is read again from disk (not from the chunk index, which has had its
   URLs/DOIs and line breaks removed) to get its own identity (title, arXiv id,
   DOI, year) and its reference list. See ``modules/athena/bibliography.py``.
3. ``bibliography.match_references`` links a reference to a library document only
   on evidence (DOI, arXiv id, or the document's title inside the entry).
4. The result is a plain dict that ``citation_graph_view`` draws.

Parsing a PDF is the slow part, so each file's parse is cached (keyed by path,
mtime, size and ``PARSER_VERSION``) and a second request only re-reads changed files.

Limits, stated plainly
----------------------
* A paper whose reference list cannot be found (scanned PDF, no "References"
  heading) can be cited but cannot itself cite anything; its node says why.
* Only citations between documents in the library are drawn. Everything else is
  listed as "cited by several of your papers but not in your library" when two or
  more papers share it.
* A graph limited to one subject cannot show citations to other subjects.

## _page_lines

```python
_page_lines(page) -> list[tuple[str, float]]
```

Read a page's lines with their size, to recognise headings.

**Arguments**

- `page`: Page to work on.

**Returns**

- `list[tuple[str, float]]`: A page's lines with their size.

## _read_pdf

```python
_read_pdf(path: str, file_name: str) -> tuple[bib.Identity, list[bib.Reference], str]
```

Find the reference list in a PDF.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `file_name` (`str`): The name of the file.

**Returns**

- `tuple[bib.Identity, list[bib.Reference], str]`: The reference list in a PDF.

**Raises**

- `RuntimeError`: If ``_pdf is None``.

## _read_other

```python
_read_other(path: str, file_name: str) -> tuple[bib.Identity, list[bib.Reference], str]
```

Find the reference list in a Word or text file.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `file_name` (`str`): The name of the file.

**Returns**

- `tuple[bib.Identity, list[bib.Reference], str]`: The reference list in a Word or text file.

## read_document

```python
read_document(path: str, file_name: str) -> dict[str, Any]
```

Parse one file: {"identity", "references", "status"}. Never raises.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `file_name` (`str`): The name of the file.

**Returns**

- `dict[str, Any]`: A dictionary with ``identity``, ``references`` and ``status``.

## _ParseCache

```python
class _ParseCache
```

Parse cache.

### _ParseCache.__init__

```python
__init__(path: Optional[str]) -> None
```

Initialise the ``_ParseCache``.

**Arguments**

- `path` (`Optional[str]`): Filesystem path to work on.

### _ParseCache.signature

```python
signature(path: str) -> str
```

A mark that changes when the file or the way of reading it changes.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `str`: A mark that changes when the file or the way of reading it changes.

### _ParseCache.get

```python
get(path: str)
```

What was read from a file before, unless it changed since.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- A dictionary with ``identity``, ``references`` and ``status``. None if ``not sig or not
  entry or entry.get('sig') != sig``.

### _ParseCache.put

```python
put(path: str, parsed: dict) -> None
```

Keep the references that were read from a document.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `parsed` (`dict`): The references that were read.

### _ParseCache.save

```python
save() -> None
```

Save the references for the next time.

## CitationGraphService

```python
class CitationGraphService
```

Citation graph service.

### CitationGraphService.__init__

```python
__init__(rag, cache_path: Optional[str]=None) -> None
```

Initialise the ``CitationGraphService``.

**Arguments**

- `rag`: Retrieval index.
- `cache_path` (`Optional[str]`): Where the graph is stored. Optional.

### CitationGraphService.identity_for

```python
identity_for(source: str) -> Optional[dict[str, Any]]
```

Find the library document a free-text source names, and what it says about itself.

Matches on an exact DOI or arXiv id in *source*, then on the document's
own title or file name appearing in *source* (or the other way round).
Only documents already parsed or cheap to parse are read; nothing is
guessed, and an ambiguous match returns None.

**Arguments**

- `source` (`str`): What the user wants to cite ("Attention Is All You Need", a DOI, a file name).

**Returns**

- `Optional[dict[str, Any]]`: ``file_name``, ``subject`` and the identity fields (title, authors, year,
  doi, arxiv_id), or None when no single document matches.

### CitationGraphService.build

```python
build(subject: Optional[str]=None) -> dict[str, Any]
```

Find out which of your documents cite each other.

**Arguments**

- `subject` (`Optional[str]`): Subject line. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``subject``, ``nodes``, ``links``, ``stats``,
  ``missing_but_cited`` and ``notes``.

## find_node

```python
find_node(graph: dict, query: str) -> tuple[Optional[dict], list[dict]]
```

(the one matching node, []) or (None, candidates) when zero or several match.

**Arguments**

- `graph` (`dict`): The graph to work on.
- `query` (`str`): The user's query.

**Returns**

- `tuple[Optional[dict], list[dict]]`: (the one matching node, []) or (None, candidates) when
  zero or several match.

## describe

```python
describe(graph: dict, focus: Optional[dict]=None) -> str
```

A reply that reads well aloud.

**Arguments**

- `graph` (`dict`): The graph to work on.
- `focus` (`Optional[dict]`): What to put in the middle. Optional.

**Returns**

- `str`: The text.

## parse_graph_request

```python
parse_graph_request(raw: str) -> tuple[str, str]
```

(subject, focus) from phrasings like "who cites attention is all you need" or "citation graph for physics".

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `tuple[str, str]`: The parsed graph request.
