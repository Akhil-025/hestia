# modules/orpheus/forge.py

[Source](../../../../modules/orpheus/forge.py) · [Index](../../README.md)

"Make me anything": finds out what kind of thing a wish means and in which formats, has its content written, and builds the file.
Every kind stands once in ``KINDS``. What a language model writes is only ever a plan, a text or a source file; it is checked before it
is saved, and nothing of it is run here.

## Order

```python
class Order
```

A wish that is being made.

### Order.topic

```python
topic() -> str
```

The wish without the name of the thing and its formats.

**Returns**

- `str`: Such as "how a login works".

### Order.file

```python
file(ending: str, more: str='') -> Path
```

A name for a file.

**Arguments**

- `ending` (`str`): Its ending.
- `more` (`str`): Added to the name. Defaults to ``''``.

**Returns**

- `Path`: Where to write it.

### Order.source

```python
source() -> str
```

The wish, and the text it goes by, for a prompt.

**Returns**

- `str`: Both.

### Order.plan

```python
plan(task: str, good: Callable[[Any], bool], most: int=3500) -> Any
```

Have a plan written.

**Arguments**

- `task` (`str`): What to write, with its form.
- `good` (`Callable[[Any], bool]`): Whether it can be used.
- `most` (`int`): Tokens of the answer. Defaults to ``3500``.

**Returns**

- `Any`: The plan.

### Order.text

```python
text(task: str, most: int=3000) -> str
```

Have a text written.

**Arguments**

- `task` (`str`): What to write.
- `most` (`int`): Tokens of the answer. Defaults to ``3000``.

**Returns**

- `str`: The text.

## topic

```python
topic(wish: str) -> str
```

What a wish is about.

**Arguments**

- `wish` (`str`): Such as "a flowchart of how a login works as pdf".

**Returns**

- `str`: Such as "how a login works".

## formats

```python
formats(wish: str) -> tuple[str, ...]
```

The formats that a wish names.

**Arguments**

- `wish` (`str`): It; only its first line is looked at.

**Returns**

- `tuple[str, ...]`: Their endings, in the order in which they are named.

## language

```python
language(wish: str) -> str
```

The programming language that a wish names.

**Arguments**

- `wish` (`str`): It.

**Returns**

- `str`: Its ending; "" when none is named.

## _document

```python
_document(o: Order) -> list[Path]
```

A document, from a page to a small book: long ones are planned first and written part by part.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _bare

```python
_bare(t: str) -> str
```

A text without the fence and the greeting that models put round it.

**Arguments**

- `t` (`str`): The answer.

**Returns**

- `str`: The text.

## _cap

```python
_cap(s: str) -> str
```

A text with a capital in front.

**Arguments**

- `s` (`str`): It.

**Returns**

- `str`: The text.

## _table

```python
_table(o: Order) -> list[Path]
```

A table: a workbook, CSV, data or a database.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _flash

```python
_flash(o: Order) -> list[Path]
```

Cards to learn from: for Anki, on paper and as a page.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _quiz

```python
_quiz(o: Order) -> list[Path]
```

A quiz or question paper: a page that marks itself, and one on paper with the key on its last page.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _drawn

```python
_drawn(o: Order, sheets: list[sheet.Sheet], dots: Optional[int]=None) -> list[Path]
```

Save sheets in the wanted formats.

**Arguments**

- `o` (`Order`): The wish.
- `sheets` (`list[sheet.Sheet]`): They.
- `dots` (`Optional[int]`): The longer side of a picture. Optional.

**Returns**

- `list[Path]`: The files.

## _diagram

```python
_diagram(o: Order) -> list[Path]
```

Make a diagram, also as a file that can be edited.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _text

```python
_text(p: Path, t: str) -> Path
```

Write a text file.

**Arguments**

- `p` (`Path`): Where to.
- `t` (`str`): The text.

**Returns**

- `Path`: The file.

## _chart

```python
_chart(o: Order) -> list[Path]
```

A chart of numbers that are given; none are invented.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without numbers.

## _paint

```python
_paint(o: Order, what: str, shape: str='wide') -> Optional[Path]
```

Have a picture painted that goes with printed words.

**Arguments**

- `o` (`Order`): The wish.
- `what` (`str`): What it shows.
- `shape` (`str`): Of ``pictures.SHAPES``. Defaults to ``'wide'``.

**Returns**

- `Optional[Path]`: The picture; None when no service answers.

## _print

```python
_print(o: Order) -> list[Path]
```

A flyer, poster, invitation or banner.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _infographic

```python
_infographic(o: Order) -> list[Path]
```

Make an infographic.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _menu

```python
_menu(o: Order) -> list[Path]
```

A menu or price list.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _certificate

```python
_certificate(o: Order) -> list[Path]
```

Certificates of taking part, thanks or winning; one for each name.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _business

```python
_business(o: Order) -> list[Path]
```

A business card.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without a name.

## _tags

```python
_tags(o: Order) -> list[Path]
```

Name tags or labels.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without names.

## _calendar

```python
_calendar(o: Order) -> list[Path]
```

A calendar for the wall.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _barcode

```python
_barcode(o: Order) -> list[Path]
```

A bar code.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without its content.

## _puzzle

```python
_puzzle(o: Order) -> list[Path]
```

A sudoku, maze, word search or crossword with its solution.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## clean_svg

```python
clean_svg(t: str) -> str
```

The SVG in an answer, without anything that could run or load.

**Arguments**

- `t` (`str`): The answer.

**Returns**

- `str`: The source.

**Raises**

- `ValueError`: When there is none that can be drawn.

## _icon

```python
_icon(o: Order) -> list[Path]
```

An icon, logo or simple vector picture.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: When two tries give none that can be drawn.

## _image

```python
_image(o: Order) -> list[Path]
```

A picture in a certain format, a colouring page, a sticker or a meme.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: When a meme has no words, or nobody paints.

## _motion

```python
_motion(o: Order) -> list[Path]
```

A small animation of shapes and words.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _solid

```python
_solid(o: Order) -> list[Path]
```

A 3D model out of simple bodies.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _drafting

```python
_drafting(o: Order) -> list[Path]
```

A 2D drawing.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _score

```python
_score(o: Order) -> list[Path]
```

Music as notes.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _effect

```python
_effect(o: Order) -> list[Path]
```

A short sound effect.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## score_word

```python
score_word(t: str) -> bool
```

Whether some words name a sound effect.

**Arguments**

- `t` (`str`): They.

**Returns**

- `bool`: True if so.

## _speech

```python
_speech(o: Order) -> list[Path]
```

Words as a sound file.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without words.

## fault

```python
fault(ending: str, text: str) -> str
```

What is wrong with a source file, as far as it can be seen without running it.

**Arguments**

- `ending` (`str`): Its ending.
- `text` (`str`): The source.

**Returns**

- `str`: The fault; "" when none was found; "?" when nothing here can check this language.

## fenced

```python
fenced(t: str) -> str
```

The source in an answer.

**Arguments**

- `t` (`str`): The answer, perhaps with words round a fence.

**Returns**

- `str`: The longest fenced part, or all of it.

## _source

```python
_source(o: Order, task: str, ending: str, most: int=5000) -> str
```

Have a source file written, checked, and mended once.

**Arguments**

- `o` (`Order`): The wish.
- `task` (`str`): What to write.
- `ending` (`str`): Its ending.
- `most` (`int`): Tokens of the answer. Defaults to ``5000``.

**Returns**

- `str`: The text.

**Raises**

- `ValueError`: When it is still broken.

## _code

```python
_code(o: Order) -> list[Path]
```

A program in any language.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The file.

## _web

```python
_web(o: Order) -> list[Path]
```

A website, game or small app in one HTML file.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The file.

## _project

```python
_project(o: Order) -> list[Path]
```

A project of several files, as a zip file.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The zip file.

## _notebook

```python
_notebook(o: Order) -> list[Path]
```

A Jupyter notebook.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The file.

**Raises**

- `ValueError`: When its code is broken.

## _plain

```python
_plain(o: Order) -> list[Path]
```

Any other file that is text: settings, data, markup.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

## _contact

```python
_contact(o: Order) -> list[Path]
```

Contacts for a phone.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The file.

**Raises**

- `ValueError`: Without a name and a way to reach somebody.

## _events

```python
_events(o: Order) -> list[Path]
```

A calendar file that any calendar app can import.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The file.

## _map

```python
_map(o: Order) -> list[Path]
```

Places on a map: for Google Earth and Maps, GPS devices, and as a page.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: When no place was found.

## _subtitles

```python
_subtitles(o: Order) -> list[Path]
```

Subtitles for a text, timed by how long one reads.

**Arguments**

- `o` (`Order`): The wish.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: Without a text.

## _js

```python
_js(d: Any) -> str
```

Data for a script in a page.

**Arguments**

- `d` (`Any`): It.

**Returns**

- `str`: JSON that can't end the script.

## _page

```python
_page(title: str, body: str) -> str
```

A page round a small program.

**Arguments**

- `title` (`str`): Its title.
- `body` (`str`): What stands in it.

**Returns**

- `str`: HTML.

## kind_of

```python
kind_of(wish: str) -> Optional[str]
```

What a wish asks for.

**Arguments**

- `wish` (`str`): Without "make me a".

**Returns**

- `Optional[str]`: Of ``KINDS``; None when it isn't something I know.

## cannot

```python
cannot(wish: str) -> str
```

Why a wish can't be a file from me.

**Arguments**

- `wish` (`str`): It.

**Returns**

- `str`: The reason and another way; "" when it can.

## order

```python
order(wish: str, at: Path, own: str='', kind: str='', picture: Optional[Path]=None, seed: int=0, private: bool=False) -> Order
```

Read a wish.

**Arguments**

- `wish` (`str`): What to make, without "make me a".
- `at` (`Path`): Where its files go.
- `own` (`str`): A text of yours that it goes by. Defaults to ``''``.
- `kind` (`str`): Of ``KINDS``. Defaults to what the wish says.
- `picture` (`Optional[Path]`): A picture of yours that it uses. Optional.
- `seed` (`int`): Chance. Defaults to ``0``.
- `private` (`bool`): Whether the text stays on this computer. Defaults to ``False``.

**Returns**

- `Order`: What will be made.

**Raises**

- `ValueError`: When it can't be made, or it isn't clear what it is.

## make

```python
make(o: Order) -> list[Path]
```

Make it, and see that every file is there.

**Arguments**

- `o` (`Order`): What to make.

**Returns**

- `list[Path]`: The files.

**Raises**

- `ValueError`: When nothing came of it.

## listing

```python
listing() -> str
```

Everything that can be made, in words.

**Returns**

- `str`: A line for each kind.
