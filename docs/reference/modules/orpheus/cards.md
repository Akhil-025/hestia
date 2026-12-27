# modules/orpheus/cards.py

[Source](../../../../modules/orpheus/cards.py) · [Index](../../README.md)

Printed matter with real words on it: certificates, business cards, invitations, flyers, posters, menus, banners, infographics, name
tags, bar codes, calendars, charts; and puzzles on paper: sudoku, crossword, word search and maze.

## theme

```python
theme(words: str) -> tuple[str, str, str]
```

Colours for a piece: a dark one, a bright one and the paper.

**Arguments**

- `words` (`str`): What it is about; the same words give the same colours.

**Returns**

- `tuple[str, str, str]`: They.

## certificate

```python
certificate(d: dict) -> Sheet
```

A certificate on A4.

**Arguments**

- `d` (`dict`): ``title``, ``name``, ``text``, ``by`` and ``date``.

**Returns**

- `Sheet`: It.

## person

```python
person(text: str) -> dict
```

Name, title and ways to reach somebody, from a line of words.

**Arguments**

- `text` (`str`): Such as "Asha Rao, design engineer, Voltix, asha@voltix.in, 98765 43210, voltix.in, Pune".

**Returns**

- `dict`: ``name``, ``role``, ``firm``, ``mail``, ``phone``, ``web`` and ``place``; those that were found.

## business_card

```python
business_card(d: dict) -> list[Sheet]
```

A business card of 90 by 54 mm, front and back.

**Arguments**

- `d` (`dict`): As from ``person``.

**Returns**

- `list[Sheet]`: Both sides.

## flyer

```python
flyer(d: dict, picture: Optional[Path]=None, size: tuple[float, float]=A4) -> Sheet
```

A flyer or poster: a picture above, the words below.

**Arguments**

- `d` (`dict`): ``title``, ``sub``, ``facts`` (when, where, price ...), ``lines`` and ``foot``.
- `picture` (`Optional[Path]`): What stands above. Optional.
- `size` (`tuple[float, float]`): Width and height. Defaults to A4.

**Returns**

- `Sheet`: It.

## invitation

```python
invitation(d: dict) -> Sheet
```

An invitation card of 5 by 7 inches.

**Arguments**

- `d` (`dict`): As for a flyer.

**Returns**

- `Sheet`: It.

## menu

```python
menu(d: dict) -> Sheet
```

A menu or price list.

**Arguments**

- `d` (`dict`): ``title``, ``sub`` and ``parts``: each a ``name`` and ``rows`` of ``what``, ``price`` and ``note``.

**Returns**

- `Sheet`: It.

## banner

```python
banner(d: dict, size: tuple[int, int], picture: Optional[Path]=None) -> Sheet
```

A banner for a profile, or a thumbnail.

**Arguments**

- `d` (`dict`): ``title`` and ``sub``.
- `size` (`tuple[int, int]`): Width and height in pixels.
- `picture` (`Optional[Path]`): What stands at the right. Optional.

**Returns**

- `Sheet`: It.

## infographic

```python
infographic(d: dict) -> Sheet
```

An infographic: large figures and short points under each other.

**Arguments**

- `d` (`dict`): ``title``, ``sub``, ``parts`` (each ``figure``, ``head`` and ``text``) and ``foot``.

**Returns**

- `Sheet`: It.

## tags

```python
tags(names: list[str], head: str='') -> list[Sheet]
```

Name tags or labels, ten to a page, with lines for cutting.

**Arguments**

- `names` (`list[str]`): What stands on them; a line break makes the second line smaller.
- `head` (`str`): What stands above each name. Defaults to ``''``.

**Returns**

- `list[Sheet]`: The pages.

## month_pages

```python
month_pages(first: date, months: int, marks: Optional[dict[str, str]]=None) -> list[Sheet]
```

A calendar with a page for each month.

**Arguments**

- `first` (`date`): A day in the first month.
- `months` (`int`): How many.
- `marks` (`Optional[dict[str, str]]`): Days (ISO) and what is on them. Optional.

**Returns**

- `list[Sheet]`: A calendar with a page for each month.

## figures

```python
figures(text: str) -> list[tuple[str, list[tuple[str, float]]]]
```

Names and numbers of a chart, from words.

**Arguments**

- `text` (`str`): "jan 10, feb 20" or "sales: jan 10, feb 20; costs: jan 4, feb 6".

**Returns**

- `list[tuple[str, list[tuple[str, float]]]]`: Each series with its points.

## chart

```python
chart(kind: str, title: str, data: list[tuple[str, list[tuple[str, float]]]], path: Path, unit: str='') -> None
```

Draw a chart.

**Arguments**

- `kind` (`str`): "bar", "line", "pie", "scatter" or "area".
- `title` (`str`): Its title.
- `data` (`list[tuple[str, list[tuple[str, float]]]]`): From ``figures``.
- `path` (`Path`): A PNG, SVG or PDF.
- `unit` (`str`): What the numbers are. Defaults to ``''``.

## _solve

```python
_solve(g: list[int], most: int=2) -> int
```

How many solutions a sudoku has; the grid holds one afterwards when the search stops at it.

**Arguments**

- `g` (`list[int]`): 81 numbers, 0 for empty.
- `most` (`int`): Where to stop. Defaults to ``2``.

**Returns**

- `int`: The count.

## sudoku

```python
sudoku(level: str, rnd: random.Random) -> tuple[list[int], list[int]]
```

A sudoku with exactly one solution.

**Arguments**

- `level` (`str`): "easy", "medium" or "hard".
- `rnd` (`random.Random`): Chance.

**Returns**

- `tuple[list[int], list[int]]`: The puzzle and its solution, 81 numbers each.

## sudoku_page

```python
sudoku_page(puzzle: list[int], title: str, given: Optional[list[int]]=None) -> Sheet
```

A sudoku on paper.

**Arguments**

- `puzzle` (`list[int]`): 81 numbers.
- `title` (`str`): The title.
- `given` (`Optional[list[int]]`): For a solution: the numbers that were there from the start. Optional.

**Returns**

- `Sheet`: A sudoku on paper.

## maze

```python
maze(cols: int, rows: int, rnd: random.Random, title: str='Maze') -> list[Sheet]
```

A maze with one way through, and its solution.

**Arguments**

- `cols` (`int`): Its width in cells.
- `rows` (`int`): Its height in cells.
- `rnd` (`random.Random`): Chance.
- `title` (`str`): The title. Defaults to ``'Maze'``.

**Returns**

- `list[Sheet]`: Two pages.

## word_search

```python
word_search(words: list[str], rnd: random.Random, title: str) -> list[Sheet]
```

A square of letters with words hidden in it, and its solution.

**Arguments**

- `words` (`list[str]`): The words.
- `rnd` (`random.Random`): Chance.
- `title` (`str`): The title.

**Returns**

- `list[Sheet]`: Two pages.

## crossword

```python
crossword(rows: list[tuple[str, str]], rnd: random.Random, title: str) -> tuple[list[Sheet], int]
```

A crossword and its solution.

**Arguments**

- `rows` (`list[tuple[str, str]]`): Answers and clues.
- `rnd` (`random.Random`): Chance.
- `title` (`str`): The title.

**Returns**

- `tuple[list[Sheet], int]`: The pages, and how many words found a place.

**Raises**

- `ValueError`: When the words don't cross.

## barcode

```python
barcode(text: str) -> Sheet
```

A bar code of the kind Code 128, which holds any English letters and digits.

**Arguments**

- `text` (`str`): What it says.

**Returns**

- `Sheet`: It.

**Raises**

- `ValueError`: For other letters, or too many.

## good_flyer

```python
good_flyer(d: Any) -> bool
```

Whether the words of a flyer can be used.

**Arguments**

- `d` (`Any`): They.

**Returns**

- `bool`: True if so.
