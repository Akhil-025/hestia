# modules/athena/engine.py

[Source](../../../../modules/athena/engine.py) · [Index](../../README.md)

AthenaEngine — the single public entry point Hestia calls.

## _format_score_breakdown

```python
_format_score_breakdown(sources: list, metrics) -> str
```

Spoken/typed form of the per-source semantic + BM25 scores.

**Arguments**

- `sources` (`list`): The sources.
- `metrics`: The figures that were measured.

**Returns**

- `str`: The formatted score breakdown.

## AthenaEngine

```python
class AthenaEngine(BaseModule)
```

Athena engine.

### AthenaEngine.__init__

```python
__init__(hestia_llm) -> None
```

Initialise the ``AthenaEngine``.

**Arguments**

- `hestia_llm`: Hestia's language model.

### AthenaEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### AthenaEngine.query_evidence_bundle

```python
query_evidence_bundle(params: dict) -> dict
```

Passages on a topic with their document and page.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### AthenaEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Normalise: accept both the "athena_"-prefixed intent (as emitted by the NLU / used by Hecate's
Tier-1.5 direct routing) and the stripped form HestiaOrchestrator._strip_module_prefix()
actually passes to handle() for every normal dispatch. Branching on the prefixed form only would
mean the ordinary dispatch path never matches anything here, even though can_handle() already
reported True for that exact intent.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._scout

```python
_scout()
```

The search over the whole laptop, opened on first use.

**Returns**

- The search over the whole laptop, opened on first use.

### AthenaEngine.start_background_tasks

```python
start_background_tasks() -> None
```

Keeps the laptop index fresh, but only after you have asked for a first scan.

### AthenaEngine._laptop_hint

```python
_laptop_hint(query: str, answer: str, sources: list) -> dict | None
```

When the library has no good answer, say where else on the laptop the words appear (milliseconds).

**Arguments**

- `query` (`str`): The user's query.
- `answer` (`str`): The text of the answer.
- `sources` (`list`): The sources.

**Returns**

- `dict | None`: A dictionary with ``text`` and ``hits``. None when there is nothing to
  give.

### AthenaEngine._age

```python
_age(ts: float) -> str
```

Say how long ago a file was changed.

**Arguments**

- `ts` (`float`): The time.

**Returns**

- `str`: The finished text.

### AthenaEngine._handle_laptop

```python
_handle_laptop(op: str, entities: dict, context: dict) -> dict
```

Answer requests about files anywhere on the laptop: scan, find, open, ask.

**Arguments**

- `op` (`str`): What should be done.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._answerer

```python
_answerer()
```

The part that answers only from sources.

**Returns**

- The part that answers only from sources.

### AthenaEngine._handle_document

```python
_handle_document(op: str, entities: dict, context: dict) -> dict
```

Answer requests about one document: summarise, ask, extract values, remove.

**Arguments**

- `op` (`str`): What should be done.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_search

```python
_handle_search(entities: dict, context: dict) -> dict
```

Search your documents and answer from what is found, with sources.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_structured_search

```python
_handle_structured_search(query: str, content_type: str, debug: bool) -> dict | None
```

Figure/table lookup. Returns None to fall back to a normal search when
the request can't be served this way (an error occurred).

**Arguments**

- `query` (`str`): The user's query.
- `content_type` (`str`): The kind of content, such as ``table`` or ``figure``.
- `debug` (`bool`): Whether to add how the results were rated.

**Returns**

- `dict | None`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_ingest

```python
_handle_ingest(entities: dict, context: dict) -> dict
```

Read the documents of a folder into the library.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._remember_sources

```python
_remember_sources(sources) -> None
```

Remember the sources of the last answer, for a citation or your feedback.

**Arguments**

- `sources`: The sources.

### AthenaEngine._resolve_feedback_source

```python
_resolve_feedback_source(entities: dict)
```

The chunk a feedback request means: a complete metadata dict if the caller
supplied one (a web UI holding a source dict), else one of the last
search's sources picked by 1-based `index`, an ordinal word in the
request ("the second source"), or a file name. Returns (metadata, None),
or (None, question) when it can't tell which source was meant.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- The chunk a feedback request means: a complete metadata dict if the caller supplied one
  (a web UI holding a source dict), else one of the last search's sources picked by
  1-based `index`, an ordinal word in the request ("the second source"), or a file
  name.

### AthenaEngine._feedback_polarity

```python
_feedback_polarity(entities: dict) -> bool
```

Read whether you called a source useful; None when it isn't clear.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `bool`: True for yes, False for no.

### AthenaEngine._handle_mark_feedback

```python
_handle_mark_feedback(entities: dict) -> dict
```

Mark a previously-returned source as relevant or not. Works
from a complete metadata dict, or - the path a person actually has -
from the sources of the last search: "the second source wasn't relevant".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_literature_review

```python
_handle_literature_review(entities: dict) -> dict
```

Write an overview of what your papers say on a subject.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_research_gaps

```python
_handle_research_gaps(entities: dict) -> dict
```

Name questions that your papers on a subject leave open.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_compare_documents

```python
_handle_compare_documents(entities: dict, context: dict) -> dict
```

Compare documents on a question.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_get_citations

```python
_handle_get_citations(entities: dict) -> dict
```

A bibliography for the sources of the MOST RECENT search this
engine ran, or an explicit list passed in `entities["sources"]`
(the shape a caller already holding a prior search response's
`data["sources"]` can pass directly). File-based citations only —
see modules/athena/services/citation_service.py's module
docstring for why real academic metadata isn't available.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._export_dir

```python
_export_dir() -> str
```

The folder where reports are saved.

**Returns**

- `str`: The folder where reports are saved.

### AthenaEngine._handle_generate_report

```python
_handle_generate_report(entities: dict, context: dict) -> dict
```

Write a report with sources and save it as Word, PDF or LaTeX.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_methodology

```python
_handle_methodology(entities: dict, context: dict) -> dict
```

Draft how a question could be studied, and save it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._citation_service

```python
_citation_service()
```

The part that finds out which of your papers cite each other, opened on first use.

**Returns**

- The part that finds out which of your papers cite each other, opened on first use.

### AthenaEngine.citation_graph

```python
citation_graph(subject: str | None=None) -> dict
```

The citation graph as a dict (nodes, links, stats) - what the web API serves.

**Arguments**

- `subject` (`str | None`): Subject line. Optional.

**Returns**

- `dict`: The citation graph as a dict (nodes, links, stats) - what the web API serves.

### AthenaEngine.citation_graph_html

```python
citation_graph_html(subject: str | None=None, focus: str | None=None) -> str
```

The citation graph as a page.

**Arguments**

- `subject` (`str | None`): Subject line. Optional.
- `focus` (`str | None`): What to put in the middle. Optional.

**Returns**

- `str`: The citation graph as a page.

### AthenaEngine._handle_citation_graph

```python
_handle_citation_graph(entities: dict, context: dict) -> dict
```

Say which of your papers cite each other.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._reading_store

```python
_reading_store()
```

Return the reading-state store, opening it on first use.

**Returns**

- The reading-state store.

### AthenaEngine._library_files

```python
_library_files() -> list[str]
```

Return the file names in the library.

**Returns**

- `list[str]`: File names.

### AthenaEngine._handle_reading_update

```python
_handle_reading_update(entities: dict, context: dict) -> dict
```

Record where you are in a document ("I'm on page 40 of the PEM review", "mark X as read").

**Arguments**

- `entities` (`dict`): ``file_name`` (or ``title``), and ``page``, ``percent`` or ``state``.
- `context` (`dict`): Conversation context.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_reading_list

```python
_handle_reading_list(entities: dict) -> dict
```

What you are reading, what you finished, and what in the library you haven't opened.

**Arguments**

- `entities` (`dict`): ``state`` to list one kind only. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_find_disagreements

```python
_handle_find_disagreements(entities: dict, context: dict) -> dict
```

Where documents in your library disagree about a topic, with the passages that clash.

**Arguments**

- `entities` (`dict`): ``topic`` (or ``query``).
- `context` (`dict`): Conversation context.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_translate_document

```python
_handle_translate_document(entities: dict) -> dict
```

Translate a document of the library.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_check_updates

```python
_handle_check_updates(entities: dict) -> dict
```

"What's new since I last checked" — a dry preview,
no ingestion performed.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine._handle_status

```python
_handle_status() -> dict
```

Say how many documents and passages the library holds.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### AthenaEngine.configure_papers

```python
configure_papers(cfg: dict, db_path: str, llm: Any=None) -> None
```

Turn on paper discovery for the topics you follow.

**Arguments**

- `cfg` (`dict`): The ``athena.papers`` settings (``enabled``, ``sources``, ``docs_dir`` and limits).
- `db_path` (`str`): SQLite file for followed topics and papers already seen.
- `llm` (`Any`): Language model used to score relevance. Optional.

### AthenaEngine.run_background_jobs

```python
run_background_jobs(now: Optional[float]=None) -> dict
```

Run Athena's scheduled work (the daily paper check).

**Arguments**

- `now` (`Optional[float]`): Current time as a Unix timestamp. Optional.

**Returns**

- `dict`: What ran, such as ``{"papers": 2}``.

### AthenaEngine.query_passages

```python
query_passages(params: dict) -> list[str]
```

Library passages about a topic, for other modules through the Query Port (quizzes, reviews).

**Arguments**

- `params` (`dict`): ``query`` (the topic) and optional ``n`` (default 6).

**Returns**

- `list[str]`: Passage texts, best first.

### AthenaEngine.query_find_file

```python
query_find_file(params: dict) -> Optional[str]
```

Find a file on the laptop by exact name, using the laptop-wide index.

**Arguments**

- `params` (`dict`): ``name``, the file name to look for.

**Returns**

- `Optional[str]`: The full path, or None when the index has no such file.

### AthenaEngine.query_library_documents

```python
query_library_documents(params: dict) -> list[dict]
```

Documents in the library, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): May hold ``subject`` to list one subject only.

**Returns**

- `list[dict]`: ``file_name``, ``subject``, ``module`` and ``chunk_count`` of each document.

### AthenaEngine.query_reference_for

```python
query_reference_for(params: dict) -> Optional[dict]
```

What the library knows about a source someone wants to cite, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``source``: free text naming the work (a title, DOI, arXiv id or file name).

**Returns**

- `Optional[dict]`: The matching document's ``file_name``, ``subject``, ``title``, ``authors``, ``year``,
  ``doi`` and ``arxiv_id``, or None when no single document matches.

### AthenaEngine.get_context

```python
get_context() -> dict
```

Tell the other modules how full the library is.

**Returns**

- `dict`: A dictionary with ``athena_chunks``, ``athena_subjects``, ``athena_modules`` and
  ``athena_ready``.

### AthenaEngine._query

```python
_query(q: str) -> str
```

Run the full RAG pipeline and return the answer string.

**Arguments**

- `q` (`str`): The search query.

**Returns**

- `str`: The text.

### AthenaEngine._ingest

```python
_ingest(data_dir: str | None=None) -> dict
```

Ingest all documents under data_dir (or the configured default).

**Arguments**

- `data_dir` (`str | None`): Path of the data folder. Optional.

**Returns**

- `dict`: A dictionary with the details.

### AthenaEngine.ingest_status

```python
ingest_status() -> dict
```

Live progress of the current (or most recent) ingestion.

**Returns**

- `dict`: A dictionary with the details.

### AthenaEngine.start_ingest_background

```python
start_ingest_background(data_dir: str | None=None) -> bool
```

Run an ingestion on a worker thread so the web UI isn't blocked for
minutes. Returns False, starting nothing, if one is already running.
Progress is read via ingest_status().

**Arguments**

- `data_dir` (`str | None`): Path of the data folder. Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### AthenaEngine.search_sources

```python
search_sources(query: str, n: int=8) -> list[dict]
```

Matching document passages, with no answer written.

``handle("search ...")`` retrieves and then asks the language model to
write an answer. The web UI's cross-module search only wants the
passages themselves, quickly, so this stops after retrieval.

**Arguments**

- `query` (`str`): The user's query.
- `n` (`int`): How many items to return. Defaults to ``8``.

**Returns**

- `list[dict]`: Matching document passages, with no answer written.

### AthenaEngine.stats

```python
stats() -> dict
```

Return ChromaDB collection stats.

**Returns**

- `dict`: ChromaDB collection stats.
