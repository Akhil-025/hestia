# core/odf_report.py

[Source](../../../core/odf_report.py) · [Index](../README.md)

Writer reports and Impress slides with headings, real tables and pictures, made with odfpy. Everything in them is data, never a macro or formula.

## _size

```python
_size(picture: Path, width: float, height: float) -> tuple[str, str]
```

The size of a picture that fits a space and keeps its shape.

**Arguments**

- `picture` (`Path`): The picture.
- `width` (`float`): The space in cm.
- `height` (`float`): The space in cm.

**Returns**

- `tuple[str, str]`: Width and height for the document.

## _style

```python
_style(doc: Any, name: str, family: str, text: dict | None=None, para: dict | None=None, own: bool=False, **kw: Any) -> Any
```

Add a named style.

**Arguments**

- `doc` (`Any`): The document.
- `name` (`str`): Its name.
- `family` (`str`): Such as ``paragraph``.
- `text` (`Optional[dict]`): Text properties. Optional.
- `para` (`Optional[dict]`): Paragraph properties. Optional.
- `own` (`bool`): Keep it out of the list of styles; Impress uses only such ones. Defaults to ``False``.
- `**kw` (`Any`): Other attributes of the style.

**Returns**

- `Any`: The style.

## _table

```python
_table(doc: Any, name: str, rows: list, widths: list, plain: Any, bold: Any, again: bool=True) -> Any
```

A table whose first row is repeated on every page.

**Arguments**

- `doc` (`Any`): The document.
- `name` (`str`): The table's name.
- `rows` (`list`): The cells, with the header first.
- `widths` (`list`): Column widths in cm.
- `plain` (`Any`): Paragraph style of the cells.
- `bold` (`Any`): Paragraph style of the header.
- `again` (`bool`): Repeat the header on every page; Impress doesn't know that and would leave it out. Defaults to ``True``.

**Returns**

- `Any`: The table.

## document

```python
document(title: str, blocks: list, path: Path) -> None
```

Write a Writer document.

**Arguments**

- `title` (`str`): The title.
- `blocks` (`list`): In order: ``("h", text)``, ``("p", text)``, ``("list", [texts])``, ``("table", rows, widths, caption)`` and
  ``("figure", picture, caption)``.
- `path` (`Path`): Where to save it.

## deck

```python
deck(slides: list, path: Path) -> None
```

Write Impress slides, 16:9.

**Arguments**

- `slides` (`list`): Each a dict with ``title`` and any of ``lines`` (texts), ``figure`` (a picture) and ``table`` (rows, widths).
- `path` (`Path`): Where to save it.

## pages

```python
pages(pdf: Path) -> dict
```

Look at a finished PDF for empty pages and text that runs off a page.

**Arguments**

- `pdf` (`Path`): The file.

**Returns**

- `dict`: ``pages`` and ``issues`` (sentences with the page number).
