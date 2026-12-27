# modules/prometheus/nav/search.py

[Source](../../../../../modules/prometheus/nav/search.py) · [Index](../../../README.md)

Search across providers, in order of preference, merging and de-duplicating results:

* SearXNG (your own metasearch instance; most private) when ``search.searxng_url`` is set
* Tavily, TinyFish and Exa when they have a (free) key
* DuckDuckGo via ``ddgs`` (no key needed)
* Hestia's headless browser as the last resort

Focus modes: web, news (dated, recent), academic (arXiv + Semantic Scholar, with citation counts), discussions
(Reddit, Hacker News, Stack Exchange, forums), video (YouTube), code (GitHub, Stack Overflow, docs), and site: filters.
Time filters: day / week / month / year.

## Hit

```python
class Hit
```

Hit record.

### Hit.domain

```python
domain() -> str
```

The site of the result.

**Returns**

- `str`: The site of the result.

## detect_focus

```python
detect_focus(text: str) -> tuple[str, Optional[str]]
```

(focus, timelimit d/w/m/y or None) from the request wording.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, Optional[str]]`: In this order: ``focus`` and ``tl``.

## Searcher

```python
class Searcher
```

Asks several search services at once and joins what they find.

### Searcher.__init__

```python
__init__(searxng_url: Optional[str]=None, browser_search: Optional[Callable]=None, http_get: Optional[Callable]=None, ddgs_factory: Optional[Callable]=None, region: str='in-en')
```

Initialise the ``Searcher``.

**Arguments**

- `searxng_url` (`Optional[str]`): The address of your own search service. Optional.
- `browser_search` (`Optional[Callable]`): Searches with the browser when nothing else
  answers. Optional.
- `http_get` (`Optional[Callable]`): Fetches an address; for tests. Optional.
- `ddgs_factory` (`Optional[Callable]`): Makes the DuckDuckGo search; for tests. Optional.
- `region` (`str`): The region for the search, such as ``in-en``. Defaults to ``'in-en'``.

### Searcher._ddgs

```python
_ddgs(query, n, timelimit, news)
```

Search with DuckDuckGo.

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.
- `timelimit`: How old results may be: ``d``, ``w``, ``m`` or ``y``.
- `news`: Whether to search the news only.

**Returns**

- The results.

### Searcher._searxng

```python
_searxng(query, n, timelimit, news)
```

Search with your own SearXNG, if you have one.

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.
- `timelimit`: How old results may be: ``d``, ``w``, ``m`` or ``y``.
- `news`: Whether to search the news only.

**Returns**

- The results.

### Searcher._api

```python
_api(query, n)
```

Search with services that need a key, if one is set.

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.

**Returns**

- The results.

### Searcher._hub

```python
_hub(query, n)
```

TinyFish and Exa, when they have a key (core/api_hub.py).

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.

**Returns**

- What the first of them finds.

### Searcher._arxiv

```python
_arxiv(query, n)
```

Search arXiv for papers.

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.

**Returns**

- The results.

### Searcher._semantic_scholar

```python
_semantic_scholar(query, n)
```

Search Semantic Scholar for papers.

**Arguments**

- `query`: The user's query.
- `n`: How many items to return.

**Returns**

- The results.

### Searcher.search

```python
search(query: str, n: int=8, focus: str='web', timelimit: Optional[str]=None, sites: Optional[list]=None) -> list[Hit]
```

Search the web, papers or news, and put the best results first.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``8``.
- `focus` (`str`): What the answer should pay attention to. Defaults to ``'web'``.
- `timelimit` (`Optional[str]`): How old results may be: ``d``, ``w``, ``m`` or ``y``.
  Optional.
- `sites` (`Optional[list]`): Only these sites. Optional.

**Returns**

- `list[Hit]`: The entries, each a ``Hit``.

## _interleave

```python
_interleave(lists: list[list[Hit]]) -> list[Hit]
```

Take turns between several lists.

**Arguments**

- `lists` (`list[list[Hit]]`): The results of each service.

**Returns**

- `list[Hit]`: The entries, each a ``Hit``.

## _norm

```python
_norm(url: str) -> str
```

Write an address so that spellings can be compared.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: An address so that spellings can be compared.

## _dedupe

```python
_dedupe(hits: list[Hit]) -> list[Hit]
```

Leave out results with the same address.

**Arguments**

- `hits` (`list[Hit]`): The results.

**Returns**

- `list[Hit]`: The entries, each a ``Hit``.
