# modules/prometheus/nav/extract.py

[Source](../../../../../modules/prometheus/nav/extract.py) · [Index](../../../README.md)

Readable content from web pages (lxml only): the main text without menus, ads and footers, plus title, description,
author, publish date, canonical URL, language, structured product/article data (JSON-LD, Open Graph, microdata
prices), spec tables, and links.

## Page

```python
class Page
```

Page record.

### Page.domain

```python
domain() -> str
```

The site of the page.

**Returns**

- `str`: The site of the page.

## _meta

```python
_meta(doc, *names) -> str
```

Read a page's own description of itself, by one of several names.

**Arguments**

- `doc`: The document to work on.
- `*names`: The names to try, in this order.

**Returns**

- `str`: A page's own description of itself.

## _clean_ws

```python
_clean_ws(t: str) -> str
```

Remove needless spaces and empty lines.

**Arguments**

- `t` (`str`): The text.

**Returns**

- `str`: The cleaned ws.

## _text_of

```python
_text_of(el) -> str
```

Take the readable text out of a part of a page.

**Arguments**

- `el`: The element of the page.

**Returns**

- `str`: The readable text out of a part of a page.

## _link_density

```python
_link_density(el) -> float
```

The share of links in the text of a part; menus are mostly links.

**Arguments**

- `el`: The element of the page.

**Returns**

- `float`: The share of links in the text of a part; menus are mostly links.

## _json_ld

```python
_json_ld(doc) -> list[dict]
```

Read the data that a page holds for search engines.

**Arguments**

- `doc`: The document to work on.

**Returns**

- `list[dict]`: The data that a page holds for search engines.

## _types

```python
_types(d: dict) -> set
```

The kinds that such data name.

**Arguments**

- `d` (`dict`): The data of the page.

**Returns**

- `set`: The kinds that such data name.

## _product

```python
_product(doc, ld: list[dict]) -> dict
```

Read name, price and rating of a product.

**Arguments**

- `doc`: The document to work on.
- `ld` (`list[dict]`): The data that the page holds for search engines.

**Returns**

- `dict`: A dictionary with the details.

## _specs

```python
_specs(doc) -> dict
```

Read the tables with a product's data.

**Arguments**

- `doc`: The document to work on.

**Returns**

- `dict`: The tables with a product's data.

## parse_html

```python
parse_html(raw: str, url: str='') -> Page
```

Turn a page into title, text, date and product.

**Arguments**

- `raw` (`str`): The page as it was sent.
- `url` (`str`): URL to fetch or open. Defaults to ``''``.

**Returns**

- `Page`: The parsed html.

## parse_pdf

```python
parse_pdf(data: bytes, url: str='') -> Page
```

Turn a PDF into title and text.

**Arguments**

- `data` (`bytes`): Input data.
- `url` (`str`): URL to fetch or open. Defaults to ``''``.

**Returns**

- `Page`: The parsed pdf.
