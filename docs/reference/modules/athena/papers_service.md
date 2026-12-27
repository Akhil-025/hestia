# modules/athena/papers_service.py

[Source](../../../../modules/athena/papers_service.py) · [Index](../../README.md)

Paper discovery for Athena: watching arXiv (and IEEE, when a key is set) for
the topics you follow, downloading new papers into the library, indexing them
and announcing them with a ``paper.discovered`` event. Mnemosyne listens to that
event to keep the digest in your notes and to remember what you follow.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _text

```python
_text(entities: dict, *names: str) -> str
```

Read the first detail that holds text.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*names` (`str`): The names to try, in this order.

**Returns**

- `str`: The first detail that holds text.

## _arg_from_raw

```python
_arg_from_raw(kind: str, raw: str, group: str='t') -> str
```

Pull the topic out of a request such as "watch arXiv for transformers".

**Arguments**

- `kind` (`str`): Kind of argument; only ``papers`` is used here.
- `raw` (`str`): The user's text.
- `group` (`str`): Regex group to return. Defaults to ``'t'``.

**Returns**

- `str`: The topic, or an empty string.

## PaperDiscovery

```python
class PaperDiscovery
```

Watch research sources for followed topics and bring new papers into the library.

### PaperDiscovery.__init__

```python
__init__(cfg: dict, db_path: str, llm: Any=None, ingest: Callable[[Optional[str]], Any]=lambda d: None, publish: Callable[[str, dict], Any]=lambda e, p: None) -> None
```

Set up discovery; the monitor itself starts only when ``cfg["enabled"]`` is true.

**Arguments**

- `cfg` (`dict`): The ``athena.papers`` settings.
- `db_path` (`str`): SQLite file for followed topics and papers already seen.
- `llm` (`Any`): Language model used to score relevance. Optional.
- `ingest` (`Callable[[Optional[str]], Any]`): Athena's ingest, called on the papers folder after a check.
  Defaults to a function that does nothing.
- `publish` (`Callable[[str, dict], Any]`): Athena's event publisher. Defaults to a function that does nothing.

### PaperDiscovery.handle

```python
handle(entities: dict, raw: str) -> dict
```

Answer a ``watch_papers`` request.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): The user's text.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PaperDiscovery.run_background_jobs

```python
run_background_jobs(now: Optional[float]=None) -> dict
```

Check for new papers once a day per topic.

**Arguments**

- `now` (`Optional[float]`): Current time as a Unix timestamp. Optional.

**Returns**

- `dict`: ``{"papers": n}`` when a check ran, otherwise ``{}``.

### PaperDiscovery._configure_papers

```python
_configure_papers() -> None
```

Prepare the watch for new papers from the settings.

### PaperDiscovery._paper_sources

```python
_paper_sources(pc: dict, arxiv_cls) -> list
```

Sources named in ``papers.sources`` (default arXiv only).

IEEE is added only when asked for AND ``IEEE_API_KEY`` is set; a missing
key is a warning, not an error, so arXiv monitoring keeps working. An
unknown source name is ignored with a warning.

**Arguments**

- `pc` (`dict`): The settings for papers.
- `arxiv_cls`: The class that asks arXiv, passed in for tests.

**Returns**

- `list`: Sources named in ``papers.sources`` (default arXiv only).

### PaperDiscovery._paper_source_label

```python
_paper_source_label() -> str
```

"arXiv", or "arXiv and IEEE" - how the intent names what it watches.

**Returns**

- `str`: The text.

### PaperDiscovery._papers_dir

```python
_papers_dir() -> str
```

The folder in which found papers are saved.

**Returns**

- `str`: The folder in which found papers are saved.

### PaperDiscovery._papers_intent

```python
_papers_intent(entities: dict, raw: str) -> dict
```

Answer requests about watched papers: add, stop, list and look now.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PaperDiscovery.check_papers

```python
check_papers() -> dict
```

Fetch new papers, index them into the library and announce them. Never raises.

**Returns**

- `dict`: New papers.

### PaperDiscovery._papers_due

```python
_papers_due(now_ts: float) -> bool
```

Whether a day has passed since the last look.

**Arguments**

- `now_ts` (`float`): The present time in seconds.

**Returns**

- `bool`: True if a day has passed since the last look, otherwise False.
