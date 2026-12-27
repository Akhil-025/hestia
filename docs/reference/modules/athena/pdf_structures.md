# modules/athena/pdf_structures.py

[Source](../../../../modules/athena/pdf_structures.py) · [Index](../../README.md)

Tables and figure captions from PDFs, indexed as their own chunks.

Why separate chunks
-------------------
Plain-text extraction flattens a table into a stream of cell values
("ResNet 92.1 25M VGG 90.4 138M") that no question can be matched against,
and buries a figure caption mid-paragraph. Here:

* each **table** becomes chunks of *labelled rows* ("Model: ResNet;
  Accuracy: 92.1; Params: 25M"), so "what accuracy did ResNet get" matches
  a row that actually carries its column names. Large tables split by rows
  with the header repeated, so every chunk is self-describing.
* each **figure caption** ("Figure 3: Training loss over epochs") becomes
  its own small chunk with its page number, so "find the graph that shows
  training loss" can return the right figure and page.

Chunks carry ``content_type`` ("table" / "figure") in their metadata and use
non-overlapping chunk numbers (tables from 1000, figures from 2000), so
their ids never collide with the ordinary text chunks of the same page.

Limits, stated plainly
----------------------
* Detection uses ``pdfplumber``'s ruled-line table finder and a caption
  regex. Tables drawn without ruling lines, and captions not starting with
  "Figure/Fig./Table N" plus a separator, are missed rather than guessed at.
* Scanned (image-only) pages have no text layer, so nothing is found there.
* The figure *image* is not extracted — only its caption and page.
* Only the first ``max_pages`` pages are scanned, to bound ingest time.

Everything here fails soft: an unreadable PDF, a pdfplumber error or a
missing pdfplumber yields no extra chunks and never affects text ingestion.

## clean_cell

```python
clean_cell(cell: Any) -> str
```

One table cell as single-spaced text; None becomes empty.

**Arguments**

- `cell` (`Any`): The content of a table cell.

**Returns**

- `str`: The cleaned cell.

## normalise_table

```python
normalise_table(rows: Any) -> Optional[list[list[str]]]
```

Clean a raw pdfplumber table. Drops empty rows and empty columns, pads
ragged rows, and returns None for anything too small to be a real table
(a one-column "table" is almost always a layout artefact).

**Arguments**

- `rows` (`Any`): Database rows.

**Returns**

- `Optional[list[list[str]]]`: The cleaned table.

## table_to_texts

```python
table_to_texts(rows: list[list[str]], page: int, label: Optional[str]=None, caption: Optional[str]=None, max_chars: int=_MAX_TABLE_CHUNK_CHARS) -> list[str]
```

Render a normalised table as one or more chunk texts. The first row is
the header; each following row becomes ``Header: value; Header: value``.
Every chunk repeats the title and column line so it stands alone.

**Arguments**

- `rows` (`list[list[str]]`): Database rows.
- `page` (`int`): Page to work on.
- `label` (`Optional[str]`): Label text. Optional.
- `caption` (`Optional[str]`): The text beside the picture or table. Optional.
- `max_chars` (`int`): How many characters at most. Defaults to ``_MAX_TABLE_CHUNK_CHARS``.

**Returns**

- `list[str]`: A normalised table as one or more chunk texts.

## extract_page_captions

```python
extract_page_captions(text: str) -> list[dict[str, str]]
```

Captions found in one page's text, in reading order. Each is
``{"kind": "figure"|"table", "label": "Figure 3", "number": "3", "text": ...}``.

A caption may wrap onto following lines. Heuristic: if the first line
already ends a sentence it is taken alone; otherwise up to two further
lines are joined, stopping early at a sentence end or at another caption.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[dict[str, str]]`: The parsed page captions.

## figure_text

```python
figure_text(label: str, page: int, caption: str) -> str
```

Write a figure as a sentence that can be searched.

**Arguments**

- `label` (`str`): Label text.
- `page` (`int`): Page to work on.
- `caption` (`str`): The text beside the picture or table.

**Returns**

- `str`: A figure as a sentence that can be searched.

## extract_structures

```python
extract_structures(file_path: str, extract_tables: bool=True, index_figures: bool=True, max_pages: int=300) -> list[dict[str, Any]]
```

Table and figure chunk dicts for one PDF (same shape as the text chunks
produced by PDFProcessor.process_pdf, plus ``content_type``). Returns
[] on any problem.

**Arguments**

- `file_path` (`str`): Path of the file to work on.
- `extract_tables` (`bool`): Whether to read tables. Defaults to ``True``.
- `index_figures` (`bool`): Whether to read the texts beside figures. Defaults to ``True``.
- `max_pages` (`int`): Maximum pages. Defaults to ``300``.

**Returns**

- `list[dict[str, Any]]`: The parsed structures.

## _chunk

```python
_chunk(text: str, file_path: str, file_name: str, page: int, total_pages: int, chunk_number: int, content_type: str) -> dict[str, Any]
```

Build a passage with where it comes from.

**Arguments**

- `text` (`str`): The text to work on.
- `file_path` (`str`): Path of the file to work on.
- `file_name` (`str`): The name of the file.
- `page` (`int`): Page to work on.
- `total_pages` (`int`): How many pages there are.
- `chunk_number` (`int`): The number of the passage.
- `content_type` (`str`): The kind of content, such as ``table`` or ``figure``.

**Returns**

- `dict[str, Any]`: A dictionary with ``text``, ``file_name``, ``file_path``, ``page_number``,
  ``chunk_number``, ``total_pages`` and ``content_type``.

## infer_content_type

```python
infer_content_type(query: str) -> Optional[str]
```

"find the graph that shows X" -> "figure"; "which table lists Y" -> "table";
anything else -> None. Deliberately narrow: it only fires when the query
OPENS as a find/show/which request naming a figure or table, so an
ordinary question that merely mentions a graph ("explain graph theory")
is never hijacked into a caption search.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `Optional[str]`: The text.

## lexical_overlap

```python
lexical_overlap(query: str, text: str) -> float
```

Fraction of the query's content words that appear in *text* (0..1).

**Arguments**

- `query` (`str`): The user's query.
- `text` (`str`): The text.

**Returns**

- `float`: Fraction of the query's content words that appear in *text* (0..1).
