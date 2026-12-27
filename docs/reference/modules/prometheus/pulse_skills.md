# modules/prometheus/pulse_skills.py

[Source](../../../../modules/prometheus/pulse_skills.py) · [Index](../../README.md)

What the internet is busy with, what people really think of something, the best price among several shops, a good small site
nobody told you about, and pages of your own.

## _plain

```python
_plain(t: str) -> str
```

Text without marks.

**Arguments**

- `t` (`str`): HTML.

**Returns**

- `str`: One line.

## trends

```python
trends(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Searches, talk and reading of the last day from four places at once.

Say, for example: "what is the internet talking about".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: Each place's top.

**Raises**

- `ValueError`: When none answers.

## opinions

```python
opinions(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What people write about something in forums, not in adverts.

Say, for example: "what do people think about framework laptops".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the thing.

**Returns**

- `tuple[str, dict]`: The mood, what is praised and what is criticised.

**Raises**

- `ValueError`: When too few speak about it.

## best_price

```python
best_price(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

One thing in several shops, cheapest first, from the shops' own data.

Say, for example: "find the best price for a Bosch GSB 550".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the thing.

**Returns**

- `tuple[str, dict]`: Prices with links.

**Raises**

- `ValueError`: When no shop shows a price.

## small_web

```python
small_web(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Hand-made sites that big search engines bury.

Say, for example: "surprise me with a website".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is a subject.

**Returns**

- `tuple[str, dict]`: A few of them.

**Raises**

- `ValueError`: When there is none.

## qr_code

```python
qr_code(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A QR code of a link or text, made here, without a detour over someone's server.

Say, for example: "make a qr code for https://example.com".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is what it holds.

**Returns**

- `tuple[str, dict]`: The picture.

**Raises**

- `ValueError`: When there is nothing to put in, or too much.

## page

```python
page(md: str) -> tuple[str, str]
```

Turn Markdown into HTML: headings, lists, tables, code, quotes, links, pictures, emphasis.

Say, for example: "summarise this page".

**Arguments**

- `md` (`str`): The text.

**Returns**

- `tuple[str, str]`: Its first heading and the HTML.

## make_website

```python
make_website(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A finished little website from a Markdown file or a folder of them: works on phones, light and dark, without scripts.

Say, for example: "make a website from notes.md".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` names the file or folder.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When there is nothing to make it from.
