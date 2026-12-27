# modules/prometheus/nav/compare.py

[Source](../../../../../modules/prometheus/nav/compare.py) · [Index](../../../README.md)

Compare products or pages side by side: price (structured data first, then the visible price), rating, reviews,
availability and the spec rows the pages share, as a table; cheapest and best-rated called out; the model (if running)
adds a verdict for what you said you need.

## price_of

```python
price_of(p: Page) -> tuple[Optional[float], str]
```

The price on a page.

**Arguments**

- `p` (`Page`): The page.

**Returns**

- `tuple[Optional[float], str]`: The price on a page.

## _name

```python
_name(p: Page) -> str
```

A short name for the product of a page.

**Arguments**

- `p` (`Page`): The page.

**Returns**

- `str`: A short name for the product of a page.

## table

```python
table(pages: list[Page], max_specs: int=8) -> tuple[str, dict]
```

Set products side by side by price, rating and data.

**Arguments**

- `pages` (`list[Page]`): The pages.
- `max_specs` (`int`): Maximum specs. Defaults to ``8``.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.
