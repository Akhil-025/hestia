# core/sheet.py

[Source](../../../core/sheet.py) · [Index](../README.md)

A sheet to draw on with boxes, lines, pictures and words, saved as SVG, PDF, PNG or JPG. Words are measured, wrapped and made smaller
until they fit their box, so nothing runs over an edge.

## tint

```python
tint(colour: str, share: float=0.14) -> str
```

A light version of a colour, for areas behind dark words.

**Arguments**

- `colour` (`str`): Such as "#257de0".
- `share` (`float`): How much of it is left; the rest is white. Defaults to ``0.14``.

**Returns**

- `str`: The colour.

## width

```python
width(text: str, size: float, bold: bool=False) -> float
```

How wide a line is.

**Arguments**

- `text` (`str`): The line.
- `size` (`float`): The size of its letters.
- `bold` (`bool`): Whether it is heavy. Defaults to ``False``.

**Returns**

- `float`: In the units of the sheet.

## lines_of

```python
lines_of(text: str, size: float, most: float, bold: bool=False) -> list[str]
```

A text in lines that aren't wider than a box.

**Arguments**

- `text` (`str`): The text; its own line breaks stay.
- `size` (`float`): The size of its letters.
- `most` (`float`): The width.
- `bold` (`bool`): Whether it is heavy. Defaults to ``False``.

**Returns**

- `list[str]`: A text in lines that aren't wider than a box.

## Sheet

```python
class Sheet
```

A drawing that is kept as a list of things and can be saved in several forms.

### Sheet.__init__

```python
__init__(w: float, h: float, ground: str='#ffffff', title: str='') -> None
```

Take a sheet.

**Arguments**

- `w` (`float`): Its width, in points.
- `h` (`float`): Its height.
- `ground` (`str`): Its colour; "" for a clear one. Defaults to white.
- `title` (`str`): What it shows. Defaults to ``''``.

### Sheet.box

```python
box(x: float, y: float, w: float, h: float, fill: str='', line: str='', thick: float=1.2, round_: float=0) -> None
```

A rectangle.

**Arguments**

- `x` (`float`): Its left side.
- `y` (`float`): Its top.
- `w` (`float`): Its width.
- `h` (`float`): Its height.
- `fill` (`str`): The colour inside. Defaults to none.
- `line` (`str`): The colour of its edge. Defaults to none.
- `thick` (`float`): The width of the edge. Defaults to ``1.2``.
- `round_` (`float`): The radius of its corners. Defaults to ``0``.

### Sheet.oval

```python
oval(x: float, y: float, rx: float, ry: float, fill: str='', line: str='', thick: float=1.2) -> None
```

An ellipse.

**Arguments**

- `x` (`float`): Its middle.
- `y` (`float`): Its middle.
- `rx` (`float`): Half its width.
- `ry` (`float`): Half its height.
- `fill` (`str`): The colour inside. Defaults to none.
- `line` (`str`): The colour of its edge. Defaults to none.
- `thick` (`float`): The width of the edge. Defaults to ``1.2``.

### Sheet.shape

```python
shape(points: Sequence[tuple[float, float]], fill: str='', line: str='', thick: float=1.2) -> None
```

A closed shape with corners.

**Arguments**

- `points` (`Sequence[tuple[float, float]]`): The corners.
- `fill` (`str`): The colour inside. Defaults to none.
- `line` (`str`): The colour of its edge. Defaults to none.
- `thick` (`float`): The width of the edge. Defaults to ``1.2``.

### Sheet.line

```python
line(points: Sequence[tuple[float, float]], colour: str=INK, thick: float=1.2, arrow: bool=False, dash: bool=False) -> None
```

A line through points.

**Arguments**

- `points` (`Sequence[tuple[float, float]]`): They.
- `colour` (`str`): Its colour. Optional.
- `thick` (`float`): Its width. Defaults to ``1.2``.
- `arrow` (`bool`): Whether it ends in an arrow. Defaults to ``False``.
- `dash` (`bool`): Whether it is broken. Defaults to ``False``.

### Sheet.picture

```python
picture(x: float, y: float, w: float, h: float, file: Path) -> None
```

A picture; it fills the box and what stands over is cut off.

**Arguments**

- `x` (`float`): The left side.
- `y` (`float`): The top.
- `w` (`float`): The width.
- `h` (`float`): The height.
- `file` (`Path`): A JPG or PNG.

### Sheet.words

```python
words(x: float, y: float, w: float, h: float, text: str, size: float=12, colour: str=INK, bold: bool=False, at: str='middle', top: bool=False, least: float=5) -> float
```

Words inside a box, made smaller until they fit.

**Arguments**

- `x` (`float`): The left side of the box.
- `y` (`float`): Its top.
- `w` (`float`): Its width.
- `h` (`float`): Its height.
- `text` (`str`): The words.
- `size` (`float`): The largest size of the letters. Defaults to ``12``.
- `colour` (`str`): Their colour. Optional.
- `bold` (`bool`): Whether they are heavy. Defaults to ``False``.
- `at` (`str`): "start", "middle" or "end". Defaults to ``'middle'``.
- `top` (`bool`): Whether they begin at the top instead of the middle. Defaults to ``False``.
- `least` (`float`): The smallest size. Defaults to ``5``.

**Returns**

- `float`: Where the last line ends.

### Sheet.svg

```python
svg() -> str
```

The sheet as SVG.

**Returns**

- `str`: The source.

### Sheet.onto

```python
onto(page: Any) -> None
```

Draw it on a page of a PDF.

**Arguments**

- `page` (`Any`): A page of PyMuPDF.

### Sheet.save

```python
save(path: Path, dots: Optional[int]=None) -> Path
```

Save it.

**Arguments**

- `path` (`Path`): Where to: ``.svg``, ``.pdf``, ``.png``, ``.jpg`` or ``.webp``.
- `dots` (`Optional[int]`): The longer side of a picture in pixels. Optional.

**Returns**

- `Path`: The file.

## save

```python
save(sheets: Sequence[Sheet], path: Path, dots: Optional[int]=None) -> Path
```

Save sheets: all of them in a PDF, the first in any other form.

**Arguments**

- `sheets` (`Sequence[Sheet]`): They.
- `path` (`Path`): Where to; the ending says how.
- `dots` (`Optional[int]`): The longer side of a picture in pixels. Optional.

**Returns**

- `Path`: The file.
