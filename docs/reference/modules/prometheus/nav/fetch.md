# modules/prometheus/nav/fetch.py

[Source](../../../../../modules/prometheus/nav/fetch.py) · [Index](../../../README.md)

Fetching pages: plain HTTP first (fast, no JavaScript), the headless browser for pages that need JavaScript, PDFs
read directly. Tracking parameters are stripped, responses are capped, results are cached for an hour, and every page
read is kept in a local full-text store (``data/web_pages.db``) so "that article you read me last week" is findable.

## load_blocklist

```python
load_blocklist(path: Optional[str]) -> set
```

Read the list of sites that are never asked.

**Arguments**

- `path` (`Optional[str]`): Filesystem path to work on.

**Returns**

- `set`: The list of sites that are never asked.

## is_blocked

```python
is_blocked(url: str, hosts: set) -> bool
```

Return whether blocked.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `hosts` (`set`): The blocked sites.

**Returns**

- `bool`: True if blocked, otherwise False.

## clean_url

```python
clean_url(url: str) -> str
```

Tidy an address and remove marks that only serve to follow you.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: The cleaned url.

## PageStore

```python
class PageStore
```

Every page Hestia read, full-text searchable (SQLite FTS5).

### PageStore.__init__

```python
__init__(path='data/web_pages.db')
```

Initialise the ``PageStore``.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'data/web_pages.db'``.

### PageStore._conn

```python
_conn()
```

Open the store of pages.

**Returns**

- The store of pages.

### PageStore.add

```python
add(page: Page) -> None
```

Keep a page.

**Arguments**

- `page` (`Page`): Page to work on.

### PageStore.search

```python
search(query: str, limit: int=8, since: Optional[float]=None) -> list[dict]
```

Find pages that were read before.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.
- `since` (`Optional[float]`): Only from this time on. Optional.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## Fetcher

```python
class Fetcher
```

Reads web pages, politely and only once.

### Fetcher.__init__

```python
__init__(session=None, browser_text: Optional[Callable[[str], Optional[str]]]=None, store: Optional[PageStore]=None, timeout: float=12.0, blocklist: Optional[set]=None, cache_ttl: float=3600.0)
```

Initialise the ``Fetcher``.

**Arguments**

- `session`: Session object to use. Optional.
- `browser_text` (`Optional[Callable[[str], Optional[str]]]`): Reads a page in a browser when
  it stays empty otherwise. Optional.
- `store` (`Optional[PageStore]`): Storage backend. Optional.
- `timeout` (`float`): Timeout in seconds. Defaults to ``12.0``.
- `blocklist` (`Optional[set]`): Sites that are never opened. Optional.
- `cache_ttl` (`float`): How many seconds a result is kept. Defaults to ``3600.0``.

### Fetcher.get

```python
get(url: str, use_browser: bool=True) -> Optional[Page]
```

Read a page: from the store, over the web, or in a browser when it needs one.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `use_browser` (`bool`): Whether to read the page in a browser. Defaults to ``True``.

**Returns**

- `Optional[Page]`: A page. None if ``is_blocked(url, self.blocklist)``.

### Fetcher._reader

```python
_reader(url: str, page: Page) -> Page
```

Ask Jina Reader for a page that is built by JavaScript, when your key says you want that. It gets the address, so never one of your own
network or one with a key in it. A page that refused is left alone.

**Arguments**

- `url` (`str`): The address.
- `page` (`Page`): What there is so far.

**Returns**

- `Page`: The page with its text, or what there was.

### Fetcher._http

```python
_http(url: str) -> Optional[Page]
```

Fetch a page over the web.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `Optional[Page]`: A page over the web. None if ``Exception`` is caught or ``r.status_code
  >= 400``.

## digest

```python
digest(text: str) -> str
```

Name a text by its content.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text by its content.
