# core/convert.py

[Source](../../../core/convert.py) · [Index](../README.md)

Turns files into other kinds of file, on this computer: documents, tables, data, pictures, sound, film, 3D models and subtitles. Also
joins and splits PDFs, makes files smaller, and packs and unpacks zip files. The original is never changed.

## ways

```python
ways(kind: str) -> tuple[str, ...]
```

What a kind of file can become.

**Arguments**

- `kind` (`str`): Its ending without the dot.

**Returns**

- `tuple[str, ...]`: The endings; none when it can't be opened.

## ffmpeg

```python
ffmpeg(args: list[str]) -> None
```

Run ffmpeg.

**Arguments**

- `args` (`list[str]`): Its arguments, without the program.

**Raises**

- `ValueError`: When it isn't installed or fails.

## value

```python
value(x: Any) -> Any
```

A cell as a number where it is one. Codes with a leading zero, and long numbers, stay as they are.

**Arguments**

- `x` (`Any`): The cell.

**Returns**

- `Any`: A number, or the cell.

## rows_of

```python
rows_of(d: Any) -> list[list[Any]]
```

Data as a table.

**Arguments**

- `d` (`Any`): A list of objects or lists, or an object.

**Returns**

- `list[list[Any]]`: The headings and the rows.

## _load

```python
_load(p: Path) -> Any
```

Open JSON, YAML, TOML or XML.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `Any`: What it holds.

**Raises**

- `ValueError`: When it isn't valid.

## _from_xml

```python
_from_xml(text: str) -> Any
```

XML as plain data.

**Arguments**

- `text` (`str`): The source.

**Returns**

- `Any`: Objects, lists and words.

**Raises**

- `ValueError`: When it declares entities, which can blow up, or isn't valid.

## _xml

```python
_xml(d: Any, name: str='data') -> str
```

Data as XML.

**Arguments**

- `d` (`Any`): It.
- `name` (`str`): The element. Defaults to ``'data'``.

**Returns**

- `str`: The source.

## _toml

```python
_toml(d: Any, at: str='') -> str
```

Data as TOML.

**Arguments**

- `d` (`Any`): An object.
- `at` (`str`): The table it stands in. Defaults to ``''``.

**Returns**

- `str`: The source.

**Raises**

- `ValueError`: When it has no names on top.

## dump

```python
dump(d: Any, kind: str) -> str
```

Data as text.

**Arguments**

- `d` (`Any`): It.
- `kind` (`str`): "json", "yaml", "xml" or "toml".

**Returns**

- `str`: The source.

## table

```python
table(p: Path) -> list[list[Any]]
```

Read a table.

**Arguments**

- `p` (`Path`): CSV, TSV, a workbook, a SQLite file, or data.

**Returns**

- `list[list[Any]]`: The headings and the rows.

**Raises**

- `ValueError`: When there is none in it.

## _names

```python
_names(head: list[Any]) -> list[str]
```

Headings as names of columns, each once.

**Arguments**

- `head` (`list[Any]`): The headings.

**Returns**

- `list[str]`: Headings as names of columns, each once.

## write_table

```python
write_table(rows: list[list[Any]], path: Path, title: str='', total: tuple[int, ...]=()) -> Path
```

Write rows into a table file, with a line of totals if wanted.

**Arguments**

- `rows` (`list[list[Any]]`): The headings and the rows.
- `path` (`Path`): Where to; the ending says how.
- `title` (`str`): Its title. Defaults to ``''``.
- `total` (`tuple[int, ...]`): Columns to add up in a workbook. Defaults to none.

**Returns**

- `Path`: The file.

**Raises**

- `ValueError`: For another ending.

## open_picture

```python
open_picture(p: Path) -> Any
```

Open a picture the right way up, also a HEIC of an iPhone and an SVG.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `Any`: A Pillow image.

**Raises**

- `ValueError`: When it can't be opened.

## _flat

```python
_flat(svg: str) -> str
```

An SVG with its gradients as single colours, because the renderer here has none.

**Arguments**

- `svg` (`str`): The source.

**Returns**

- `str`: The source.

## svg_picture

```python
svg_picture(svg: str, dots: int=1600) -> Any
```

An SVG as a picture.

**Arguments**

- `svg` (`str`): The source.
- `dots` (`int`): The longer side in pixels. Defaults to ``1600``.

**Returns**

- `Any`: A Pillow image with a clear ground.

**Raises**

- `ValueError`: When it can't be drawn.

## save_picture

```python
save_picture(im: Any, path: Path, quality: int=90) -> Path
```

Save a picture in the format of its ending, and keep its colour profile.

**Arguments**

- `im` (`Any`): A Pillow image.
- `path` (`Path`): Where to; the ending says how.
- `quality` (`int`): Of JPG and WebP. Defaults to ``90``.

**Returns**

- `Path`: The file.

## solid

```python
solid(p: Path) -> Any
```

The triangles of a 3D file.

**Arguments**

- `p` (`Path`): STL, OBJ or 3MF.

**Returns**

- `Any`: An array of triangles, three corners each.

**Raises**

- `ValueError`: When there are none.

## _office

```python
_office(p: Path, to: Path) -> bool
```

Let LibreOffice make a PDF, which keeps the layout.

**Arguments**

- `p` (`Path`): The document.
- `to` (`Path`): The PDF.

**Returns**

- `bool`: Whether it is there and did.

## convert

```python
convert(p: Path, to: Path) -> tuple[list[Path], str]
```

Turn a file into another kind.

**Arguments**

- `p` (`Path`): The file.
- `to` (`Path`): Where to; its ending is the wanted kind.

**Returns**

- `tuple[list[Path], str]`: The new files, and what to know about them.

**Raises**

- `ValueError`: When there is no way.

## join_pdfs

```python
join_pdfs(files: list[Path], to: Path) -> int
```

Join PDFs, and pictures too, in this order.

**Arguments**

- `files` (`list[Path]`): The PDF files, in the order in which to join them.
- `to` (`Path`): The new PDF.

**Returns**

- `int`: Its pages.

**Raises**

- `ValueError`: When one can't be opened.

## pages_of

```python
pages_of(words: str, last: int) -> list[int]
```

The pages that some words name.

**Arguments**

- `words` (`str`): "3, 5-8", "2 to 4" or "the last page".
- `last` (`int`): How many there are.

**Returns**

- `list[int]`: Their numbers, from 1.

## cut_pdf

```python
cut_pdf(p: Path, pages: list[int], to: Path) -> None
```

Take pages out of a PDF into a new one.

**Arguments**

- `p` (`Path`): The PDF.
- `pages` (`list[int]`): Their numbers, from 1.
- `to` (`Path`): The new PDF.

**Raises**

- `ValueError`: When none of them exist.

## smaller

```python
smaller(p: Path, to: Path) -> Path
```

A smaller version of a picture, PDF, film or sound.

**Arguments**

- `p` (`Path`): The file.
- `to` (`Path`): Where to; its ending may be changed.

**Returns**

- `Path`: The new file.

**Raises**

- `ValueError`: When it can't be made smaller.

## pack

```python
pack(source: Path, to: Path) -> tuple[int, int]
```

Pack a file or folder into a zip file; files with keys and passwords stay out.

**Arguments**

- `source` (`Path`): It.
- `to` (`Path`): The zip file.

**Returns**

- `tuple[int, int]`: How many files are in it, and how many were left out.

**Raises**

- `ValueError`: When there is nothing, or far too much.

## unpack

```python
unpack(p: Path, to: Path) -> int
```

Unpack a zip file into a new folder; nothing can land outside it.

**Arguments**

- `p` (`Path`): The zip file.
- `to` (`Path`): The folder.

**Returns**

- `int`: How many files.

**Raises**

- `ValueError`: When it is broken, locked, or grows beyond reason.

## kind_there

```python
kind_there(words: str) -> Optional[str]
```

The ending that a name of a format stands for.

**Arguments**

- `words` (`str`): Such as "word", "a PDF" or "excel".

**Returns**

- `Optional[str]`: The ending; None when it isn't a format.
