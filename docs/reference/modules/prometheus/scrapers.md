# modules/prometheus/scrapers.py

[Source](../../../../modules/prometheus/scrapers.py) · [Index](../../README.md)

Pluggable site-specific scrapers for Hephaestus.

Generic page scraping returns the first 500 characters of a page's visible
text, which is useless for a results table or a job board. A scraper knows one
site (or kind of site) and returns just the part that matters.

Two ways to add one, neither needing a change to engine.py:

1. Config only — a CSS selector per site, in ``hephaestus.scrapers``::

       hephaestus:
         scrapers:
           - name: gate-results
             url_contains: "gate.example.org/results"   # or url_regex: "..."
             selector: "table.results tr"
             max_items: 20

2. A Python file in ``hephaestus.scraper_dir`` that defines ``SCRAPERS``
   (a list of ``SiteScraper`` instances) or a ``get_scrapers()`` function.
   That directory is executed as code, exactly like ``skills/`` — only point
   it at a folder you control.

A scraper returns ``None`` when the page couldn't be read, and the engine then
falls back to generic scraping rather than failing outright.

## SiteScraper

```python
class SiteScraper
```

Base class. Subclass and override ``matches`` and ``scrape``.

### SiteScraper.matches

```python
matches(url: str) -> bool
```

Whether this reader is for an address; the general one is for none.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `bool`: True if this reader is for an address, otherwise False.

### SiteScraper.scrape

```python
scrape(url: str, browser: Any) -> Optional[str]
```

Read a page in the way that fits its site; the general reader leaves that to others.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `browser` (`Any`): Browser to use.

## SelectorScraper

```python
class SelectorScraper(SiteScraper)
```

Config-driven scraper: every element matching *selector*, one per line.

### SelectorScraper.__init__

```python
__init__(name: str, selector: str, *, url_contains: str='', url_regex: str='', max_items: int=20) -> None
```

Initialise the ``SelectorScraper``.

**Arguments**

- `name` (`str`): Name to use.
- `selector` (`str`): Config-driven scraper: every element matching *selector*, one per line.
- `url_contains` (`str`): A part of the addresses that this reader is for. Defaults to ``''``.
- `url_regex` (`str`): A pattern for the addresses that this reader is for. Defaults to
  ``''``.
- `max_items` (`int`): How many to give at most. Defaults to ``20``.

### SelectorScraper.matches

```python
matches(url: str) -> bool
```

Whether this reader is for an address.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `bool`: True if this reader is for an address, otherwise False.

### SelectorScraper.scrape

```python
scrape(url: str, browser: Any) -> Optional[str]
```

Read the wanted parts of a page.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `browser` (`Any`): Browser to use.

**Returns**

- `Optional[str]`: The wanted parts of a page. None when there is nothing to give.

## ScraperRegistry

```python
class ScraperRegistry
```

Ordered collection; the first scraper whose ``matches`` is true wins.

### ScraperRegistry.__init__

```python
__init__() -> None
```

Initialise the ``ScraperRegistry``.

### ScraperRegistry.register

```python
register(scraper: SiteScraper) -> None
```

Add a reader; names must differ.

**Arguments**

- `scraper` (`SiteScraper`): The reader to add.

**Raises**

- `ValueError`: If ``any((s.name == scraper.name for s in self._scrapers))``.

### ScraperRegistry.names

```python
names() -> list[str]
```

The names of the readers.

**Returns**

- `list[str]`: The names of the readers.

### ScraperRegistry.get

```python
get(name: str) -> Optional[SiteScraper]
```

Find a reader by its name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[SiteScraper]`: A reader by its name.

### ScraperRegistry.find

```python
find(url: str) -> Optional[SiteScraper]
```

Find the reader for an address.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `Optional[SiteScraper]`: The reader for an address. None when there is nothing to give.

### ScraperRegistry.load_config

```python
load_config(entries: Any) -> None
```

Register selector scrapers from the ``hephaestus.scrapers`` list.
A bad entry is logged and skipped so it can't stop Hestia booting.

**Arguments**

- `entries` (`Any`): The readers from the settings.

### ScraperRegistry.load_plugins

```python
load_plugins(directory: Any) -> int
```

Import every ``*.py`` in *directory* and register what it exports.
Returns how many scrapers were added. Failures are logged and skipped.

**Arguments**

- `directory` (`Any`): The folder.

**Returns**

- `int`: How many scrapers were added.
