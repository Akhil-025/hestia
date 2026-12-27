# modules/prometheus/reader_skills.py

[Source](../../../../modules/prometheus/reader_skills.py) · [Index](../../README.md)

Taking things out of the web and keeping them: articles to read later (also as an e-book), tables and lists as spreadsheets,
the files a page offers, and the right minute of a video.

## article

```python
article(url: str) -> Page
```

The readable part of an address.

**Arguments**

- `url` (`str`): The address.

**Returns**

- `Page`: Title and text.

**Raises**

- `ValueError`: When there is nothing to read.

## _minutes

```python
_minutes(text: str) -> int
```

How long it takes to read.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `int`: Minutes, at least 1.

## read_later

```python
read_later(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep an article with its text, so that it can be read without the internet and after the page is gone.

Say, for example: "save https://example.com/article for later".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: What was kept.

## saved_pages

```python
saved_pages(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What waits to be read, or what fits into some minutes.

Say, for example: "show my saved pages".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is a word, ``n`` the minutes.

**Returns**

- `tuple[str, dict]`: The list.

## saved_read

```python
saved_read(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Read a kept article, or tick it off.

Say, for example: "read saved page 3".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` is its number.

**Returns**

- `tuple[str, dict]`: Its text.

**Raises**

- `ValueError`: When there is none with that number.

## epub

```python
epub(title: str, chapters: list[dict]) -> Path
```

Write an e-book that phones, tablets and readers open.

**Arguments**

- `title` (`str`): Its title.
- `chapters` (`list[dict]`): ``name``, ``text`` and ``url`` each.

**Returns**

- `Path`: The file.

## make_ebook

```python
make_ebook(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

An e-book from saved pages or from addresses.

Say, for example: "make an e-book of my saved pages".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` says from what.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: When there is nothing to put in.

## grid

```python
grid(table: Any) -> list[list[str]]
```

An HTML table as rows, with joined cells filled in.

**Arguments**

- `table` (`Any`): The element.

**Returns**

- `list[list[str]]`: The cells.

## value

```python
value(t: str) -> Any
```

A cell as a number when it is one.

**Arguments**

- `t` (`str`): Its text.

**Returns**

- `Any`: A number or the text.

## workbook

```python
workbook(name: str, sheets: list[tuple[str, list[list[Any]]]]) -> Path
```

Write tables to a spreadsheet.

**Arguments**

- `name` (`str`): The file's name without its ending.
- `sheets` (`list[tuple[str, list[list[Any]]]]`): Names and rows; the first row holds the headings.

**Returns**

- `Path`: The file.

## table_grab

```python
table_grab(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The tables of a page as a spreadsheet, numbers as numbers.

Say, for example: "get the tables from https://en.wikipedia.org/wiki/List_of_bridges".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: The file and what is in it.

**Raises**

- `ValueError`: When the page has none.

## repeated

```python
repeated(doc: Any) -> list[dict]
```

The things a page lists: the group of look-alike blocks that says the most.

**Arguments**

- `doc` (`Any`): The page.

**Returns**

- `list[dict]`: ``title``, ``link``, ``price`` and ``about`` of each, as far as they are there.

## collect

```python
collect(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Any page that lists things, as a spreadsheet; follows "next" up to five pages.

Say, for example: "collect the products from https://shop.example.com/drills".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: The file and the first rows.

**Raises**

- `ValueError`: When the page lists nothing.

## page_files

```python
page_files(engine: Any, text: str, m: dict) -> Any
```

List the files a page offers and, after a yes, fetch them.

Say, for example: "download all pdfs from https://example.com/papers".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is the kind, ``u`` the address.

**Returns**

- `Any`: The list with a question, or where the files are.

**Raises**

- `ValueError`: When there are none.

## _video

```python
_video(text: str) -> str
```

The video that is meant.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: Its YouTube id.

**Raises**

- `ValueError`: When there is none.

## video_moment

```python
video_moment(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The minute in a video where something is said.

Say, for example: "when does https://youtu.be/dQw4w9WgXcQ talk about bearings".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is what, ``u`` the video.

**Returns**

- `tuple[str, dict]`: The moments with links that start there.

**Raises**

- `ValueError`: When it isn't said, or the video has no captions.

## video_worth

```python
video_worth(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What others thought of a video, and how much of it is advertising.

Say, for example: "is https://youtu.be/dQw4w9WgXcQ worth watching".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the video.

**Returns**

- `tuple[str, dict]`: Likes, estimated dislikes, and paid parts.

**Raises**

- `ValueError`: When nothing is known about it.
