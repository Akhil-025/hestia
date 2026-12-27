# modules/athena/library.py

[Source](../../../../modules/athena/library.py) · [Index](../../README.md)

Working with individual documents in your library (on top of the existing index, nothing re-ingested):

* ``documents``        what's indexed, optionally filtered by words in the name or subject
* ``resolve``          which document a request means ("the Nafion paper", "fuel_cell_review.pdf", "doc 3")
* ``chunks_of``        a document's passages in reading order
* ``search_in``        ranked passages inside one document (semantic + keyword)
* ``summarise``        a structured, cited summary of one document
* ``extract_values``   every reported number near the words you asked about, with unit, page and context, as a table
* ``remove``           take a document out of the index

## _src

```python
_src(text: str, md: dict, score: float=0.0) -> SourceDocument
```

Wrap a stored passage as a source.

**Arguments**

- `text` (`str`): The text to work on.
- `md` (`dict`): What is known about the passage.
- `score` (`float`): How well it fits. Defaults to ``0.0``.

**Returns**

- `SourceDocument`: The ``SourceDocument``.

## documents

```python
documents(rag, filter_text: str='') -> list[dict]
```

List the documents, perhaps only those that fit some words.

**Arguments**

- `rag`: Retrieval index.
- `filter_text` (`str`): Words that the document's name or title must hold. Defaults to ``''``.

**Returns**

- `list[dict]`: The documents.

## resolve

```python
resolve(rag, text: str, docs: Optional[list[dict]]=None) -> tuple[Optional[dict], list[dict]]
```

(best document, alternatives). Matches a file name, words of it, or 'document N' from the last listing.

**Arguments**

- `rag`: Retrieval index.
- `text` (`str`): The text to work on.
- `docs` (`Optional[list[dict]]`): Documents to work on. Optional.

**Returns**

- `tuple[Optional[dict], list[dict]]`: (best document, alternatives).

## chunks_of

```python
chunks_of(rag, doc: dict, limit: int=2000) -> list[SourceDocument]
```

Read all passages of a document, in order.

**Arguments**

- `rag`: Retrieval index.
- `doc` (`dict`): The document to work on.
- `limit` (`int`): Maximum number of items to return. Defaults to ``2000``.

**Returns**

- `list[SourceDocument]`: All passages of a document.

## search_in

```python
search_in(rag, query: str, doc: dict, n: int=8) -> list[SourceDocument]
```

Search within one document.

**Arguments**

- `rag`: Retrieval index.
- `query` (`str`): The user's query.
- `doc` (`dict`): The document to work on.
- `n` (`int`): How many items to return. Defaults to ``8``.

**Returns**

- `list[SourceDocument]`: The entries, each a ``SourceDocument``.

## summary_passages

```python
summary_passages(chunks: list[SourceDocument], budget: int=10000) -> list[SourceDocument]
```

The opening, the conclusions/results/methods sections, then an even spread of the rest.

**Arguments**

- `chunks` (`list[SourceDocument]`): Text chunks.
- `budget` (`int`): How many characters may be used. Defaults to ``10000``.

**Returns**

- `list[SourceDocument]`: The opening, the conclusions/results/methods sections, then an even
  spread of the rest.

## summarise

```python
summarise(answerer, doc: dict, chunks: list[SourceDocument])
```

Summarise a document from its most telling passages.

**Arguments**

- `answerer`: Asks the language model to write from the passages.
- `doc` (`dict`): The document to work on.
- `chunks` (`list[SourceDocument]`): Text chunks.

**Returns**

- The text.

## extract_values

```python
extract_values(chunks: list[SourceDocument], query: str, limit: int=40, fallback_all: bool=False) -> tuple[list[dict], dict]
```

Numbers with units reported near the query's words. Returns (rows, stats per unit). With *fallback_all*, when
nothing is near the query's words every value with a unit is returned (used when one document is named).

**Arguments**

- `chunks` (`list[SourceDocument]`): Text chunks.
- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``40``.
- `fallback_all` (`bool`): With *fallback_all*, when nothing is near the query's words every value with a
  unit is returned (used when one document is named). Defaults to ``False``.

**Returns**

- `tuple[list[dict], dict]`: The parsed values.

## _extract

```python
_extract(chunks: list[SourceDocument], query: str) -> list[dict]
```

Find values with units near the words of a question.

**Arguments**

- `chunks` (`list[SourceDocument]`): Text chunks.
- `query` (`str`): The user's query.

**Returns**

- `list[dict]`: The parsed value.

## _finish

```python
_finish(rows: list[dict], limit: int) -> tuple[list[dict], dict]
```

Sort the values, drop repeats and work out their range and median.

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `tuple[list[dict], dict]`: In this order: ``uniq`` and ``stats``.

## remove

```python
remove(rag, doc: dict) -> int
```

Remove a document from the library.

**Arguments**

- `rag`: Retrieval index.
- `doc` (`dict`): The document to work on.

**Returns**

- `int`: The number.
