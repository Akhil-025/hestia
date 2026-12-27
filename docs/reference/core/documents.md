# core/documents.py

[Source](../../../core/documents.py) · [Index](../README.md)

Text documents in every usual form: a text in simple Markdown becomes Word, PDF, slides, a web page, an e-book, LaTeX, RTF or
OpenDocument, and those can be read back into Markdown. Everything is done on this computer.

## parse

```python
parse(text: str) -> list[tuple[str, Any]]
```

Simple markdown as blocks.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[tuple[str, Any]]`: ``h1``/``h2``/``h3``, ``p``, ``li``, ``num``, ``q``, ``code`` and ``table`` with their content.

## word

```python
word(blocks: list[tuple[str, Any]], title: str, path: Path) -> None
```

Write a Word document with real headings, lists and tables.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.
- `path` (`Path`): Where to.

## slides

```python
slides(blocks: list[tuple[str, Any]], title: str, path: Path) -> int
```

Write slides: a title slide, then one for each heading, split when it would be too full.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.
- `path` (`Path`): Where to.

**Returns**

- `int`: How many slides.

## inline

```python
inline(s: str) -> str
```

Bold, italic, code and links of a line as HTML.

**Arguments**

- `s` (`str`): Markdown.

**Returns**

- `str`: HTML; everything else is escaped.

## as_html

```python
as_html(blocks: list[tuple[str, Any]]) -> str
```

The blocks as the inside of a web page.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.

**Returns**

- `str`: The blocks as the inside of a web page.

## _headed

```python
_headed(blocks: list[tuple[str, Any]], title: str) -> list[tuple[str, Any]]
```

The blocks with the title on top, once.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.

**Returns**

- `list[tuple[str, Any]]`: Them.

## page

```python
page(blocks: list[tuple[str, Any]], title: str) -> str
```

A whole web page that also prints well and follows the dark mode.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.

**Returns**

- `str`: HTML.

## pdf

```python
pdf(blocks: list[tuple[str, Any]], title: str, path: Path, wide: bool=False) -> int
```

A PDF on A4 with page numbers. Letters of all the usual scripts are there.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.
- `path` (`Path`): Where to.
- `wide` (`bool`): Whether the pages lie on their side. Defaults to ``False``.

**Returns**

- `int`: How many pages.

## _tex

```python
_tex(s: str) -> str
```

A line for LaTeX; formulas between dollar signs stay as they are.

**Arguments**

- `s` (`str`): Markdown.

**Returns**

- `str`: LaTeX.

## latex

```python
latex(blocks: list[tuple[str, Any]], title: str) -> str
```

An article for LaTeX.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.

**Returns**

- `str`: The source.

## _plain

```python
_plain(s: str) -> str
```

A line without Markdown's signs.

**Arguments**

- `s` (`str`): Markdown.

**Returns**

- `str`: The words.

## plain

```python
plain(blocks: list[tuple[str, Any]], title: str='') -> str
```

The text without any form.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title. Defaults to ``''``.

**Returns**

- `str`: Text.

## markdown

```python
markdown(blocks: list[tuple[str, Any]], title: str='') -> str
```

The blocks as Markdown again.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title. Defaults to ``''``.

**Returns**

- `str`: The blocks as Markdown again.

## _rtf

```python
_rtf(blocks: list[tuple[str, Any]], title: str) -> str
```

Rich text.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.

**Returns**

- `str`: The text.

## _odt

```python
_odt(blocks: list[tuple[str, Any]], title: str, path: Path) -> None
```

An OpenDocument text.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.
- `path` (`Path`): Where to.

## _epub

```python
_epub(blocks: list[tuple[str, Any]], title: str, path: Path) -> None
```

An e-book with a chapter for each main heading.

**Arguments**

- `blocks` (`list[tuple[str, Any]]`): From ``parse``.
- `title` (`str`): The title.
- `path` (`Path`): Where to.

## write

```python
write(text: str, title: str, path: Path) -> str
```

Write a text in the form that the ending of the file asks for.

**Arguments**

- `text` (`str`): Simple Markdown.
- `title` (`str`): The title.
- `path` (`Path`): Where to; its ending is one of ``KINDS``.

**Returns**

- `str`: Its extent, such as "4 pages"; "" when that says nothing.

**Raises**

- `ValueError`: For another ending, and without any text.

## _Reader

```python
class _Reader(HTMLParser)
```

Turns HTML into Markdown.

### _Reader.__init__

```python
__init__() -> None
```

Begin with nothing.

### _Reader._end

```python
_end() -> None
```

Finish a line.

### _Reader.handle_starttag

```python
handle_starttag(tag: str, attrs: list) -> None
```

A tag opens.

**Arguments**

- `tag` (`str`): Its name.
- `attrs` (`list`): Unused.

### _Reader.handle_endtag

```python
handle_endtag(tag: str) -> None
```

A tag closes.

**Arguments**

- `tag` (`str`): Its name.

### _Reader.handle_data

```python
handle_data(data: str) -> None
```

Words.

**Arguments**

- `data` (`str`): Them.

## from_html

```python
from_html(source: str) -> str
```

The text of a web page as Markdown.

**Arguments**

- `source` (`str`): HTML.

**Returns**

- `str`: Markdown.

## _read_docx

```python
_read_docx(p: Path) -> str
```

A Word document as Markdown.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `str`: Markdown.

## _read_pdf

```python
_read_pdf(p: Path) -> str
```

The words of a PDF; larger lines become headings.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `str`: Markdown.

**Raises**

- `ValueError`: When it is locked, or only pictures.

## read

```python
read(p: Path) -> str
```

The text of a document as Markdown.

**Arguments**

- `p` (`Path`): The file; its ending is one of ``READS``.

**Returns**

- `str`: Markdown.

**Raises**

- `ValueError`: When it can't be read or holds no text.
