# core/odf_tools.py

[Source](../../../core/odf_tools.py) · [Index](../README.md)

Local editable documents. Inputs are data, never macros, paths or formulas.

## office_format

```python
office_format(words)
```

The OpenDocument type that some words ask for.

**Arguments**

- `words` (`str`): Such as "make a presentation".

**Returns**

- `str`: ``ods``, ``odp``, ``odg`` or ``odt``; ``odt`` when none is named.

## _value

```python
_value(raw)
```

The number a cell holds, if it plainly is one. "0012" and "=A1" stay text.

**Arguments**

- `raw` (`str`): The cell as written.

**Returns**

- `Optional[float]`: The number, or None.

## csv_rows

```python
csv_rows(body)
```

Read a small CSV whose rows are equally long.

**Arguments**

- `body` (`str`): The text of the file.

**Returns**

- `list[list[str]]`: The rows with the header first.

**Raises**

- `ValueError`: When it is too large, uneven or empty.

## _sheet

```python
_sheet(doc, name, rows)
```

Add one sheet of static values to a workbook.

**Arguments**

- `doc` (`Any`): The open odfpy workbook.
- `name` (`str`): The sheet's name.
- `rows` (`list`): The cells, with the header first.

## _pages

```python
_pages(doc, title, body, kind)
```

Add slides or drawing pages with a heading and text, going on to a new page when one is full.

**Arguments**

- `doc` (`Any`): The open odfpy document.
- `title` (`str`): The heading for text before the first ``##``.
- `body` (`str`): The text with ``##`` headings.
- `kind` (`str`): ``odp`` or ``odg``.

## _publish

```python
_publish(source, title, kind)
```

Give a finished file its name without ever replacing another. Needs a drive with hard links, such as NTFS.

**Arguments**

- `source` (`Path`): The finished temporary file.
- `title` (`str`): What to call it.
- `kind` (`str`): The extension.

**Returns**

- `dict`: The receipt: file, SHA-256, size and format.

**Raises**

- `ValueError`: When eight names in a row are taken.

## make

```python
make(kind, title, body, *, sheets=None)
```

Make an OpenDocument file, open it again to check it, and publish it.

**Arguments**

- `kind` (`str`): ``odt``, ``ods``, ``odp`` or ``odg``.
- `title` (`str`): The title, also the file's name.
- `body` (`str`): The text, or CSV for a workbook.
- `sheets` (`Optional[dict]`): Sheet name to rows, instead of ``body``. Optional.

**Returns**

- `dict`: The receipt.

**Raises**

- `ValueError`: When something is missing, too large or didn't reopen.

## soffice

```python
soffice()
```

Find the LibreOffice program.

**Returns**

- `Optional[str]`: Its path, or None when it isn't installed.

## export_pdf

```python
export_pdf(receipt)
```

Convert a freshly created local artifact only.
