# modules/athena/ieee_source.py

[Source](../../../../modules/athena/ieee_source.py) · [Index](../../README.md)

IEEE Xplore as a paper source for ``PaperMonitor`` (the IEEE half).

STATUS: written from IEEE's documented "Metadata Search" response shape and
tested against hand-written fixtures. It has NOT been run against the live API
(the build environment has no network and no key). Run ``python
scripts/check_ieee.py`` once with your key; it reports which of the fields this
parser relies on are really present and can save the raw response as a fixture.

The key
-------
Read from the ``IEEE_API_KEY`` environment variable (``.env`` works), never from
the YAML config. The API takes it as a URL parameter, so it ends up in request
URLs and in the text of ``requests`` exceptions; ``IeeeSource.redact`` strips
it, and the monitor logs only redacted text.

Limits
------
The key you registered allows 10 calls/second and 200 calls/day. ``min_gap``
keeps well under the first. ``daily_limit`` (default 100, hard-capped at 200) is
a self-imposed ceiling that the monitor counts in its database and stops at, so
a bug or a long interest list cannot spend the allowance. HTTP 403/429 is treated
as "quota used" for the rest of the day. Each check costs one call per saved
topic.

Dates
-----
Xplore usually gives a month ("March 2024", "Mar.-Apr. 2024") or only a year,
not a day. ``Paper.date_precision`` records that and the recency filter
compares months/years accordingly, so a paper from this month is not dropped for
being "older than 14 days". "Seen before" is what actually prevents repeats.

Interests
---------
Free text goes to ``querytext``. ``ti:`` / ``abs:`` / ``au:`` map to
``article_title`` / ``abstract`` / ``author``; ``all:`` is stripped. ``cat:``,
``co:``, ``jr:``, ``rn:`` are arXiv-only and are skipped for IEEE.

## _month_of

```python
_month_of(word: str) -> int
```

1-12 if *word* is a month name or abbreviation ("Mar", "Sept", "March"), else 0.
A prefix of at least three letters of the full name; "Marketing" is not March.

**Arguments**

- `word` (`str`): The word.

**Returns**

- `int`: The number.

## parse_ieee_date

```python
parse_ieee_date(text: str, year: Any=None) -> tuple[str, str]
```

``(iso_date, precision)`` from an Xplore date string.

"12 March 2024" -> ("2024-03-12", "day"); "March 2024" and the range
"Mar.-Apr. 2024" (the LAST month wins) -> ("2024-04-01", "month"); only a
year -> ("<year>-12-31", "year"); nothing usable -> ("", "day").

**Arguments**

- `text` (`str`): The text to work on.
- `year` (`Any`): The year. Optional.

**Returns**

- `tuple[str, str]`: The parsed ieee date.

## _authors

```python
_authors(raw: Any) -> list[str]
```

Authors arrive as {"authors": [{"full_name": ...}]}; accept a bare list too.

**Arguments**

- `raw` (`Any`): The authors as the service sends them.

**Returns**

- `list[str]`: Authors arrive as {"authors": [{"full_name": ...}]}; accept a bare list too.

## _terms

```python
_terms(article: dict) -> list[str]
```

Take the keywords out of an IEEE record.

**Arguments**

- `article` (`dict`): One result as the service sends it.

**Returns**

- `list[str]`: The keywords out of an IEEE record.

## parse_ieee_response

```python
parse_ieee_response(text: str) -> list[Paper]
```

Parse a Metadata Search JSON response. Malformed JSON, an error payload or
an unexpected shape yields ``[]``; an article without a number or title is
skipped. One bad article never discards the rest.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Paper]`: The parsed ieee response.

## IeeeSource

```python
class IeeeSource(PaperSource)
```

Ieee source.

### IeeeSource.__init__

```python
__init__(api_key: str, daily_limit: int=DEFAULT_DAILY_LIMIT) -> None
```

Initialise the ``IeeeSource``.

**Arguments**

- `api_key` (`str`): The key for the service.
- `daily_limit` (`int`): How many requests a day are allowed. Defaults to
  ``DEFAULT_DAILY_LIMIT``.

### IeeeSource.supports

```python
supports(query: str) -> bool
```

Whether IEEE can handle this search; it doesn't know all of arXiv's search words.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `bool`: True if IEEE can handle this search, otherwise False.

### IeeeSource.build_url

```python
build_url(query: str, max_results: int) -> str
```

Build the address of an IEEE search.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): Maximum number of results to return.

**Returns**

- `str`: The address of an IEEE search.

### IeeeSource.parse

```python
parse(text: str) -> list[Paper]
```

Read the papers from what IEEE sent.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Paper]`: The parsed value.

### IeeeSource.recent

```python
recent(paper: Paper, cutoff: datetime) -> bool
```

Whether a paper is new enough.

**Arguments**

- `paper` (`Paper`): The paper.
- `cutoff` (`datetime`): Only what is newer than this.

**Returns**

- `bool`: True if a paper is new enough, otherwise False.

### IeeeSource.redact

```python
redact(text: str) -> str
```

Hide the key in a text that will be logged or shown.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

### IeeeSource.__repr__

```python
__repr__() -> str
```

Return a developer-friendly representation.

**Returns**

- `str`: The representation.
