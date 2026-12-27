# modules/athena/papers.py

[Source](../../../../modules/athena/papers.py) · [Index](../../README.md)

Research-paper monitoring: on a schedule, fetch new papers
matching saved interest queries, summarise them with the local model, and
queue them in Athena so they become searchable with the rest of your
documents.

Sources
-------
Each source is a small adapter (``PaperSource``: ``name``, ``supports``,
``build_url``, ``parse``, ``recent``, ``min_gap``, optional ``daily_limit``).

**arXiv** (``ArxivSource``): public Atom API, no key.
**IEEE Xplore** (``ieee_source.IeeeSource``): needs your own API key, written
from the documented response shape and NOT yet verified against the live
API; ``scripts/check_ieee.py`` is the one-time check. See that module.

The interest / seen / queue machinery is shared. A paper found by two sources
(an arXiv preprint and its IEEE version) is queued once: matched by DOI, or by
an exact normalised title of 20+ characters. A source with a ``daily_limit``
has its calls counted in the database and stops for the day at the limit.

How a paper is "queued in Athena"
---------------------------------
Athena ingests a documents folder and already skips unchanged files,
so the monitor writes one small markdown file per paper
into ``<athena documents>/arxiv/``. The next Athena ingest embeds and
indexes it like any other document — no private Athena API is touched.

Politeness: arXiv asks clients to make at most one request every three
seconds; ``check`` sleeps between interests (injectable, so tests don't).

## Paper

```python
class Paper
```

Paper record.

### Paper.paper_id

```python
paper_id() -> str
```

Key used for de-duplication: the bare arXiv id (unchanged, so existing
rows stay valid), or ``<source>:<id>`` for other sources.

**Returns**

- `str`: Key used for de-duplication: the bare arXiv id (unchanged, so existing rows stay
  valid), or ``<source>:<id>`` for other sources.

## build_arxiv_url

```python
build_arxiv_url(query: str, max_results: int=10) -> str
```

API URL for the newest papers matching *query*. Plain text is searched
across all fields as a phrase; a query already using arXiv field syntax
(``cat:cs.LG``, ``au:Hinton``) is passed through untouched.

**Arguments**

- `query` (`str`): The words to look for.
- `max_results` (`int`): Maximum number of results to return. Defaults to ``10``.

**Returns**

- `str`: API URL for the newest papers matching *query*.

## _clean

```python
_clean(text: Optional[str]) -> str
```

Remove needless spaces.

**Arguments**

- `text` (`Optional[str]`): The text to work on.

**Returns**

- `str`: The cleaned value.

## normalise_arxiv_id

```python
normalise_arxiv_id(raw: str) -> str
```

``http://arxiv.org/abs/2401.01234v2`` -> ``2401.01234`` (old-style ids keep their category).

**Arguments**

- `raw` (`str`): The arXiv number as it was found.

**Returns**

- `str`: The cleaned arxiv id.

## parse_arxiv_feed

```python
parse_arxiv_feed(xml_text: str) -> list[Paper]
```

Parse an arXiv Atom response. A malformed document yields ``[]`` and an
entry missing an id or title is skipped — one bad entry never discards
the rest of the feed.

**Arguments**

- `xml_text` (`str`): What arXiv sent.

**Returns**

- `list[Paper]`: The parsed arxiv feed.

## paper_markdown

```python
paper_markdown(paper: Paper) -> str
```

The document Athena will ingest for one paper.

**Arguments**

- `paper` (`Paper`): The paper.

**Returns**

- `str`: The document Athena will ingest for one paper.

## fallback_digest

```python
fallback_digest(abstract: str, sentences: int=2) -> str
```

No model available: the first sentences of the abstract are a fair digest.

**Arguments**

- `abstract` (`str`): The paper's abstract.
- `sentences` (`int`): How many sentences to give. Defaults to ``2``.

**Returns**

- `str`: No model available: the first sentences of the abstract are a fair digest.

## normalise_title

```python
normalise_title(title: str) -> str
```

Lower-case letters and digits only, for cross-source title matching.

**Arguments**

- `title` (`str`): Title text.

**Returns**

- `str`: The cleaned title.

## PaperSource

```python
class PaperSource
```

Interface every source implements (duck-typed; subclassing is optional).

### PaperSource.supports

```python
supports(query: str) -> bool
```

Whether this source can handle this search.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `bool`: True if this source can handle this search, otherwise False.

### PaperSource.build_url

```python
build_url(query: str, max_results: int) -> str
```

Build the address of a search; each source has its own.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): Maximum number of results to return.

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.

### PaperSource.parse

```python
parse(text: str) -> list['Paper']
```

Read the papers from what the source sent; each source does this its own way.

**Arguments**

- `text` (`str`): The text to work on.

**Raises**

- `NotImplementedError`: Always; subclasses provide the implementation.

### PaperSource.recent

```python
recent(paper: 'Paper', cutoff: datetime) -> bool
```

Whether a paper is new enough; the source has already seen to that.

**Arguments**

- `paper` (`'Paper'`): The paper.
- `cutoff` (`datetime`): Only what is newer than this.

**Returns**

- `bool`: True if a paper is new enough, otherwise False.

### PaperSource.redact

```python
redact(text: str) -> str
```

Remove secrets (an API key) from text before it is logged.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

## ArxivSource

```python
class ArxivSource(PaperSource)
```

Arxiv source.

### ArxivSource.build_url

```python
build_url(query: str, max_results: int) -> str
```

Build the address of an arXiv search.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): Maximum number of results to return.

**Returns**

- `str`: The address of an arXiv search.

### ArxivSource.parse

```python
parse(text: str) -> list['Paper']
```

Read the papers from what arXiv sent.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list['Paper']`: The parsed value.

### ArxivSource.recent

```python
recent(paper: 'Paper', cutoff: datetime) -> bool
```

Whether a paper is new enough.

**Arguments**

- `paper` (`'Paper'`): The paper.
- `cutoff` (`datetime`): Only what is newer than this.

**Returns**

- `bool`: True if a paper is new enough, otherwise False.

## _default_fetch

```python
_default_fetch(url: str) -> str
```

Fetch a web address as text.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: The text of the page.

## PaperMonitor

```python
class PaperMonitor
```

Paper monitor.

### PaperMonitor.__init__

```python
__init__(db_path: str, docs_dir: str, llm: Any=None, fetch_fn: Optional[Callable[[str], str]]=None, sleep_fn: Callable[[float], None]=time.sleep, max_new_per_query: int=5, lookback_days: int=14, sources: Optional[list]=None) -> None
```

Initialise the ``PaperMonitor``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.
- `docs_dir` (`str`): Path of the docs folder.
- `llm` (`Any`): Language-model client. Optional.
- `fetch_fn` (`Optional[Callable[[str], str]]`): Reads a page. Optional.
- `sleep_fn` (`Callable[[float], None]`): Waits; for tests. Defaults to ``time.sleep``.
- `max_new_per_query` (`int`): Maximum new per query. Defaults to ``5``.
- `lookback_days` (`int`): How many days to look back at the first search. Defaults to ``14``.
- `sources` (`Optional[list]`): The sources. Optional.

### PaperMonitor._migrate

```python
_migrate() -> None
```

Add columns introduced after the first release, and backfill the
title key for rows written before it existed. Idempotent.

### PaperMonitor._day

```python
_day(now: datetime) -> str
```

The day in UTC, by which requests are counted.

**Arguments**

- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `str`: The day in UTC, by which requests are counted.

### PaperMonitor.usage_today

```python
usage_today(source: str, now: Optional[datetime]=None) -> int
```

How many requests went to a source today.

**Arguments**

- `source` (`str`): Where the data came from.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `int`: How many requests went to a source today.

### PaperMonitor._bump_usage

```python
_bump_usage(source: str, now: datetime, to: Optional[int]=None) -> None
```

Count a request to a source.

**Arguments**

- `source` (`str`): Where the data came from.
- `now` (`datetime`): Current time (injectable for tests).
- `to` (`Optional[int]`): The number to set. Optional.

### PaperMonitor.add_interest

```python
add_interest(query: str) -> bool
```

Returns False if the interest already exists.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `bool`: True if there was something to change, otherwise False.

**Raises**

- `ValueError`: If ``not query``.

### PaperMonitor.remove_interest

```python
remove_interest(query: str) -> bool
```

Stop watching for a subject.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### PaperMonitor.list_interests

```python
list_interests() -> list[dict]
```

The subjects that are watched.

**Returns**

- `list[dict]`: The subjects that are watched.

### PaperMonitor.seen_count

```python
seen_count() -> int
```

How many papers have been seen.

**Returns**

- `int`: How many papers have been seen.

### PaperMonitor.recent_papers

```python
recent_papers(limit: int=10) -> list[dict]
```

The papers that were found last.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The papers that were found last.

### PaperMonitor._is_seen

```python
_is_seen(arxiv_id: str) -> bool
```

Return whether seen.

**Arguments**

- `arxiv_id` (`str`): Identifier of the arxiv.

**Returns**

- `bool`: True if seen, otherwise False.

### PaperMonitor._is_cross_source_duplicate

```python
_is_cross_source_duplicate(paper: Paper, pending: list) -> bool
```

True if the same work is already stored or queued from another source:
same DOI, or the same normalised title (only when it is long enough that
a collision between different papers is implausible).

**Arguments**

- `paper` (`Paper`): The paper.
- `pending` (`list`): The papers found in this run.

**Returns**

- `bool`: True if the same work is already stored or queued from another source, otherwise
  False.

### PaperMonitor.check

```python
check(now: Optional[datetime]=None) -> dict
```

Fetch every interest from every source, process unseen recent papers,
return ``{"new": [Paper...], "errors": n, "interests": n,
"by_source": {name: n_new}, "quota_skipped": [names]}``.

Failure isolation: a failure for one (interest, source) is logged and
counted, and the rest still run. A paper is marked seen only AFTER its
file is written, so a crash mid-run retries it next time instead of
silently dropping it. A source with a daily limit stops for the day
when the limit is reached, or when the service reports it was exceeded.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary with ``new``, ``errors``, ``interests``, ``by_source`` and
  ``quota_skipped``.

### PaperMonitor._on_fetch_error

```python
_on_fetch_error(src, query: str, exc: Exception, halted: set, now: datetime, result: dict) -> None
```

Log a failed fetch (secrets removed) and react to quota/auth errors.

**Arguments**

- `src`: Source path or text.
- `query` (`str`): The user's query.
- `exc` (`Exception`): The exception that was raised.
- `halted` (`set`): The sources that are left alone for this run.
- `now` (`datetime`): Current time (injectable for tests).
- `result` (`dict`): Result to inspect.

### PaperMonitor._recent_enough

```python
_recent_enough(paper: Paper, cutoff: datetime) -> bool
```

Whether a paper is newer than a date; one without a date counts as new.

**Arguments**

- `paper` (`Paper`): The paper.
- `cutoff` (`datetime`): Only what is newer than this.

**Returns**

- `bool`: True if a paper is newer than a date, otherwise False.

### PaperMonitor._digest

```python
_digest(paper: Paper) -> str
```

Sum up a paper in a few sentences.

**Arguments**

- `paper` (`Paper`): The paper.

**Returns**

- `str`: The finished text.

### PaperMonitor._write_paper

```python
_write_paper(paper: Paper) -> Path
```

Save a paper as a text file, so that the library can read it.

**Arguments**

- `paper` (`Paper`): The paper.

**Returns**

- `Path`: The ``Path``.

### PaperMonitor._mark_seen

```python
_mark_seen(paper: Paper, now: datetime) -> None
```

Remember a paper, so that it isn't reported twice.

**Arguments**

- `paper` (`Paper`): The paper.
- `now` (`datetime`): Current time (injectable for tests).

## digest_markdown

```python
digest_markdown(papers: list[Paper], when: Optional[datetime]=None) -> str
```

Body of the vault note summarising one check's new papers.

**Arguments**

- `papers` (`list[Paper]`): The papers.
- `when` (`Optional[datetime]`): When it should happen. Optional.

**Returns**

- `str`: Body of the vault note summarising one check's new papers.

## migrate_from

```python
migrate_from(old_db: str, new_db: str) -> int
```

Copy followed topics, seen papers and API usage from an older database, once.

Paper discovery used to keep its tables in Mnemosyne's database. Rows are
copied only when the new database has no followed topics yet, so running
this on every start is safe. The old tables are left as they are.

**Arguments**

- `old_db` (`str`): Database that may hold the old tables.
- `new_db` (`str`): Athena's paper database.

**Returns**

- `int`: Number of rows copied.
