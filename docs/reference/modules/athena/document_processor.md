# modules/athena/document_processor.py

[Source](../../../../modules/athena/document_processor.py) · [Index](../../README.md)

Document Processor — text extraction for non-PDF file formats.
Supports: .docx, .pptx, .txt, .md, .epub

## _make_page

```python
_make_page(text: str, page_number: int, file_path: str, total_pages: int) -> PageData
```

Single source of truth for the page-data schema.

**Arguments**

- `text` (`str`): The text to work on.
- `page_number` (`int`): The number of the page.
- `file_path` (`str`): Path of the file to work on.
- `total_pages` (`int`): How many pages there are.

**Returns**

- `PageData`: A dictionary with ``text``, ``page_number``, ``file_name``, ``file_path`` and
  ``total_pages``.

## extract_text_from_file

```python
extract_text_from_file(file_path: str) -> List[PageData]
```

Extract text from a supported non-PDF file.

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- List of page dicts.  Empty list for unsupported / empty / corrupt files.

## _from_docx

```python
_from_docx(file_path: str) -> List[PageData]
```

Extract text from a .docx (treated as a single logical page).

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[PageData]`: The entries, each a ``PageData``.

## _from_pptx

```python
_from_pptx(file_path: str) -> List[PageData]
```

Extract text from a .pptx (one page per slide).

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[PageData]`: The entries, each a ``PageData``.

## _from_text

```python
_from_text(file_path: str) -> List[PageData]
```

Extract text from a plain-text or markdown file.

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[PageData]`: The entries, each a ``PageData``.

## _HTMLTextExtractor

```python
class _HTMLTextExtractor(HTMLParser)
```

Minimal HTML→text converter that inserts whitespace around block tags.

### _HTMLTextExtractor.__init__

```python
__init__() -> None
```

Initialise the ``_HTMLTextExtractor``.

### _HTMLTextExtractor.handle_starttag

```python
handle_starttag(tag: str, attrs: Any) -> None
```

Begin a new line where a block of the page begins.

**Arguments**

- `tag` (`str`): The name of the tag.
- `attrs` (`Any`): The attributes of the tag.

### _HTMLTextExtractor.handle_data

```python
handle_data(data: str) -> None
```

Collect the text between the tags.

**Arguments**

- `data` (`str`): Input data.

### _HTMLTextExtractor.get_text

```python
get_text() -> str
```

The page's text in one piece.

**Returns**

- `str`: The page's text in one piece.

## _from_epub

```python
_from_epub(file_path: str) -> List[PageData]
```

Extract text from an .epub (one page per document item).

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[PageData]`: The entries, each a ``PageData``.
