# modules/athena/local_rag.py

[Source](../../../../modules/athena/local_rag.py) · [Index](../../README.md)

Hybrid retrieval engine: dense embeddings (ChromaDB) + sparse BM25.

Design notes
------------
- ChromaDB and SentenceTransformers are initialised once at construction;
  failures raise immediately rather than silently degrading.
- BM25 index is rebuilt lazily and protected by a dedicated lock so that
  concurrent ingestion and search do not race.
- Every public method is fully typed, documented, and never raises;
  errors are logged and surfaced as empty/False returns.
- Distance → score conversion uses the numerically stable cosine formula
  (requires L2-normalised embeddings) rather than min-max normalisation.
- Ingestion is idempotent: files already present in the collection are
  skipped without touching the database.

## RAGError

```python
class RAGError(Exception)
```

Base exception for MergedLocalRAG failures.

## ChromaInitError

```python
class ChromaInitError(RAGError)
```

Raised when ChromaDB cannot be initialised.

## EmbedderInitError

```python
class EmbedderInitError(RAGError)
```

Raised when the SentenceTransformer model cannot be loaded.

## SearchResult

```python
class SearchResult
```

A single ranked retrieval result.

### SearchResult.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## SearchResponse

```python
class SearchResponse
```

Structured response returned by every search method.

Callers that previously consumed raw dicts can call ``to_dict()``.

### SearchResponse.documents

```python
documents() -> list[str]
```

The texts that were found.

**Returns**

- `list[str]`: The texts that were found.

### SearchResponse.metadatas

```python
metadatas() -> list[dict[str, Any]]
```

What is known about each text that was found.

**Returns**

- `list[dict[str, Any]]`: What is known about each text that was found.

### SearchResponse.scores

```python
scores() -> list[float]
```

The scores of the texts.

**Returns**

- `list[float]`: The scores of the texts.

### SearchResponse.semantic_scores

```python
semantic_scores() -> list[float]
```

How well each text fits by meaning.

**Returns**

- `list[float]`: How well each text fits by meaning.

### SearchResponse.bm25_scores

```python
bm25_scores() -> list[float]
```

How well each text fits by words.

**Returns**

- `list[float]`: How well each text fits by words.

### SearchResponse.total_results

```python
total_results() -> int
```

How many texts were found.

**Returns**

- `int`: How many texts were found.

### SearchResponse.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## IngestionStats

```python
class IngestionStats
```

Ingestion stats record.

### IngestionStats.record

```python
record(file_info: dict[str, str], chunks: int, status: str='new') -> None
```

Count one file that was read.

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.
- `chunks` (`int`): Text chunks.
- `status` (`str`): The state to look for or to set. Defaults to ``'new'``.

### IngestionStats.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## _BM25State

```python
class _BM25State
```

BM25 state record.

### _BM25State.clear

```python
clear() -> None
```

Forget the search by words, so that it is built anew.

### _BM25State.ready

```python
ready() -> bool
```

Whether the word search is ready.

**Returns**

- `bool`: True if the word search is ready, otherwise False.

## MergedLocalRAG

```python
class MergedLocalRAG
```

Hybrid retrieval engine combining dense (ChromaDB) and sparse (BM25) search.

Parameters
----------
persist_directory:
    Path where ChromaDB stores its data.  Defaults to config value.
model_name:
    HuggingFace model name for SentenceTransformer.
embed_batch_size:
    Number of texts encoded per GPU/CPU call.
enable_bm25:
    When ``True`` hybrid scoring is used; otherwise pure semantic search.

Thread-safety
-------------
- The BM25 index is protected by ``_bm25_lock`` (RLock).
- ChromaDB's PersistentClient is internally thread-safe for reads;
  mutating operations (``add``, ``delete``) are serialised via
  ``_chroma_write_lock``.
- The SentenceTransformer embedder is loaded once and then read-only.

### MergedLocalRAG.__init__

```python
__init__(persist_directory: Optional[str]=None, model_name: Optional[str]=None, embed_batch_size: Optional[int]=None, enable_bm25: Optional[bool]=None) -> None
```

Initialise the ``MergedLocalRAG``.

**Arguments**

- `persist_directory` (`Optional[str]`): Path where ChromaDB stores its data.  Defaults to config value.
- `model_name` (`Optional[str]`): HuggingFace model name for SentenceTransformer. Optional.
- `embed_batch_size` (`Optional[int]`): Number of texts encoded per GPU/CPU call. Optional.
- `enable_bm25` (`Optional[bool]`): When ``True`` hybrid scoring is used; otherwise pure semantic
  search. Optional.

### MergedLocalRAG._init_chroma

```python
_init_chroma() -> tuple[ClientAPI, Collection]
```

Open the store for the search by meaning.

**Returns**

- In this order: ``client`` and ``collection``.

**Raises**

- `ChromaInitError`: When the wrapped operation fails.

### MergedLocalRAG._init_embedder

```python
_init_embedder() -> Any
```

Load the model that turns text into numbers.

**Returns**

- `Any`: The model that turns text into numbers.

**Raises**

- `EmbedderInitError`: When the wrapped operation fails.

### MergedLocalRAG._embedder

```python
_embedder() -> Any
```

The embedding model, loaded lazily and shared process-wide.

**Returns**

- `Any`: The embedding model, loaded lazily and shared process-wide.

### MergedLocalRAG._embedder

```python
_embedder(value: Any) -> None
```

Lets tests / callers inject a stand-in embedder.

**Arguments**

- `value` (`Any`): The value to work on.

### MergedLocalRAG._embed

```python
_embed(texts: list[str]) -> list[list[float]]
```

Encode *texts* in batches and return L2-normalised embeddings.

**Arguments**

- `texts` (`list[str]`): The texts.

**Returns**

- `list[list[float]]`: The entries, each a ``list``.

**Raises**

- `RAGError`: If encoding fails for any reason.

### MergedLocalRAG.ingest_file

```python
ingest_file(file_info: dict[str, str], rebuild_bm25: bool=True) -> tuple[int, str]
```

Ingest a single file into ChromaDB.

The operation is idempotent AND change-aware: a file
that hasn't changed since it was last ingested is skipped without
touching the database, same as before. A file whose content HAS
changed (detected via a cheap mtime+size signature — see
`_file_signature` — not a full content hash, which would mean
reading every large PDF/document on every ingestion run just to
check whether it changed) has its OLD chunks deleted first, then
is re-ingested fresh. Before this, a modified file with the same
name/subject was silently treated as already-ingested forever —
an update to a document was invisible to the index with no error
or warning anywhere.

**Arguments**

- `file_info`: Dict with at minimum ``full_path``, ``file_name``, ``subject``, and ``module`` keys.
- `rebuild_bm25`: Rebuild the BM25 index after ingestion.  Pass ``False`` when bulk-ingesting to avoid
  rebuilding after every file.

**Returns**

- `tuple[int, str]`: (chunks added, status) where status is one of "new", "updated", "unchanged", or
  "failed" — see IngestionStats, which this return value exists to feed.

### MergedLocalRAG.ingest_directory

```python
ingest_directory(data_dir: Optional[str]=None, rebuild_bm25: bool=True) -> dict[str, Any]
```

Ingest all supported files under *data_dir*.

**Arguments**

- `data_dir` (`Optional[str]`): The folder with the files. Optional.
- `rebuild_bm25` (`bool`): Whether to renew the search by words afterwards. Defaults to
  ``True``.

**Returns**

- `dict`: Aggregated ingestion statistics, including the new/updated/ unchanged/failed breakdown.

### MergedLocalRAG._ingest_directory_locked

```python
_ingest_directory_locked(resolved: str, rebuild_bm25: bool) -> dict[str, Any]
```

Read a folder's documents while no other reading runs.

**Arguments**

- `resolved` (`str`): The folder, as its full path.
- `rebuild_bm25` (`bool`): Whether to renew the search by words afterwards.

**Returns**

- `dict[str, Any]`: A folder's documents while no other reading runs.

### MergedLocalRAG.list_files

```python
list_files(subject: Optional[str]=None) -> list[dict[str, Any]]
```

Distinct ingested files (file_name, subject, module, chunk_count),
optionally scoped to one subject. Used by the multi-document
features below to know what documents exist
to synthesize across, before running any search.

**Arguments**

- `subject` (`Optional[str]`): Subject line. Optional.

**Returns**

- `list[dict[str, Any]]`: Distinct ingested files (file_name, subject, module, chunk_count),
  optionally scoped to one subject.

### MergedLocalRAG.list_document_sources

```python
list_document_sources(subject: Optional[str]=None) -> list[dict[str, Any]]
```

Distinct ingested documents WITH their path on disk (file_name,
file_path, subject, module), optionally scoped to one subject.

``list_files`` keys on (file_name, subject) and does not say where the
file lives. The citation graph has to re-read each source file,
because the indexed chunks have lost line breaks and URLs, so it needs
the path. Keyed by path, so two files that share a name in different
folders stay two documents.

**Arguments**

- `subject` (`Optional[str]`): Subject line. Optional.

**Returns**

- `list[dict[str, Any]]`: Distinct ingested documents WITH their path on disk (file_name,
  file_path, subject, module), optionally scoped to one subject.

### MergedLocalRAG.get_chunks_for_file

```python
get_chunks_for_file(file_name: str, subject: Optional[str]=None, limit: int=30, *, strict: bool=False) -> list[str]
```

Raw chunk texts for one specific file, in original chunk order —
NOT relevance-ranked, since "gather this document's content" and
"find content relevant to a query" are different needs. Used for
literature review / research-gap / document-comparison synthesis,
where the point is representative coverage of a document, not a
ranked subset for one query.

**Arguments**

- `file_name` (`str`): The name of the file.
- `subject` (`Optional[str]`): Subject line. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``30``.
- `strict` (`bool`): Raise when the library can't be read, instead of giving nothing. Defaults to ``False``.

**Returns**

- `list[str]`: The entries, each a ``str``.

### MergedLocalRAG.get_changes_since_last_check

```python
get_changes_since_last_check(data_dir: Optional[str]=None) -> dict[str, Any]
```

A dry preview of what `ingest_directory` WOULD do, without
actually ingesting anything ("what's new since I
last checked"). Compares each file's current signature against
what's already indexed; nothing is written to the database or the
BM25 index either way.

**Arguments**

- `data_dir` (`Optional[str]`): Path of the data folder. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``new_files``, ``updated_files``, ``unchanged_count``
  and ``total_files_scanned``.

### MergedLocalRAG.search

```python
search(query: str, n_results: Optional[int]=None, subject_filter: Optional[str]=None, module_filter: Optional[str]=None) -> SearchResponse
```

Search the knowledge base, using hybrid mode when BM25 is enabled.

**Arguments**

- `query`: Natural-language search string.
- `n_results`: Maximum results to return (capped at ``_MAX_SEARCH_RESULTS``).
- `subject_filter`: Restrict results to a specific subject.
- `module_filter`: Restrict results to a specific module within the subject.

**Returns**

- `SearchResponse`: Always returns a valid object; empty on error.

### MergedLocalRAG.search_by_content_type

```python
search_by_content_type(query: str, content_type: str, n_results: int=5) -> SearchResponse
```

Search only table or figure chunks, for requests
like "find the graph that shows X". Semantic match inside the
filtered set, blended with how many of the query's content words the
chunk literally contains (captions are short, so exact words are a
strong signal the embedding alone can blur).

**Arguments**

- `query` (`str`): The user's query.
- `content_type` (`str`): The kind of content, such as ``table`` or ``figure``.
- `n_results` (`int`): Number of results. Defaults to ``5``.

**Returns**

- `SearchResponse`: The ``SearchResponse``.

### MergedLocalRAG.has_content_type

```python
has_content_type(content_type: str) -> bool
```

True if at least one chunk of that type is indexed.

**Arguments**

- `content_type` (`str`): The kind of content, such as ``table`` or ``figure``.

**Returns**

- `bool`: True if at least one chunk of that type is indexed, otherwise False.

### MergedLocalRAG.mark_feedback

```python
mark_feedback(chunk_metadata: dict[str, Any], relevant: bool) -> None
```

Record that a previously-returned chunk was (ir)relevant to the
query it was returned for. *chunk_metadata* is the
metadata dict already attached to a SearchResult/SourceDocument —
the caller doesn't need to know how chunk ids are constructed.

**Arguments**

- `chunk_metadata` (`dict[str, Any]`): *chunk_metadata* is the metadata dict already attached to a
  SearchResult/SourceDocument — the caller doesn't need to know how chunk ids are constructed.
- `relevant` (`bool`): Whether the passage helped.

### MergedLocalRAG._apply_feedback_weighting

```python
_apply_feedback_weighting(response: SearchResponse) -> SearchResponse
```

Down-weight (never zero out) results with a history of being
marked irrelevant, then re-sort by the adjusted score.

Never fully excludes a chunk regardless of how much negative
feedback it has — a chunk irrelevant to one question can still be
exactly right for a different one, so this is a demotion, not a
blacklist. Floors at 10% of the original score after enough
negative feedback rather than approaching zero, for the same
reason.

**Arguments**

- `response` (`SearchResponse`): Response to inspect.

**Returns**

- `SearchResponse`: The ``SearchResponse``.

### MergedLocalRAG._semantic_search

```python
_semantic_search(query: str, n_results: int, subject_filter: Optional[str], module_filter: Optional[str]) -> SearchResponse
```

Search by meaning.

**Arguments**

- `query` (`str`): The user's query.
- `n_results` (`int`): Number of results.
- `subject_filter` (`Optional[str]`): Only documents on this subject.
- `module_filter` (`Optional[str]`): Only documents of this module.

**Returns**

- `SearchResponse`: The ``SearchResponse``.

### MergedLocalRAG._hybrid_search

```python
_hybrid_search(query: str, n_results: int, subject_filter: Optional[str], module_filter: Optional[str], semantic_weight: Optional[float]=None) -> SearchResponse
```

Search by meaning and by words, and join both.

**Arguments**

- `query` (`str`): The user's query.
- `n_results` (`int`): Number of results.
- `subject_filter` (`Optional[str]`): Only documents on this subject.
- `module_filter` (`Optional[str]`): Only documents of this module.
- `semantic_weight` (`Optional[float]`): How much the meaning counts against the exact words.
  Optional.

**Returns**

- `SearchResponse`: The ``SearchResponse``.

### MergedLocalRAG._semantic_candidates

```python
_semantic_candidates(query: str, n_results: int, subject_filter: Optional[str], module_filter: Optional[str]) -> dict[str, dict[str, Any]]
```

Find candidates by meaning.

**Arguments**

- `query` (`str`): The user's query.
- `n_results` (`int`): Number of results.
- `subject_filter` (`Optional[str]`): Only documents on this subject.
- `module_filter` (`Optional[str]`): Only documents of this module.

**Returns**

- `dict[str, dict[str, Any]]`: What was collected, with ``str`` keys.

### MergedLocalRAG._merge_bm25

```python
_merge_bm25(combined: dict[str, dict[str, Any]], query: str, n_results: int, subject_filter: Optional[str], module_filter: Optional[str]) -> None
```

Add what the word search finds to the candidates.

**Arguments**

- `combined` (`dict[str, dict[str, Any]]`): The results of both searches so far.
- `query` (`str`): The user's query.
- `n_results` (`int`): Number of results.
- `subject_filter` (`Optional[str]`): Only documents on this subject.
- `module_filter` (`Optional[str]`): Only documents of this module.

### MergedLocalRAG._rebuild_bm25

```python
_rebuild_bm25() -> None
```

Build the word search again after documents came or went.

### MergedLocalRAG._rebuild_bm25_locked

```python
_rebuild_bm25_locked() -> None
```

Must be called with ``_bm25_lock`` held.

### MergedLocalRAG._get_ingested_signature

```python
_get_ingested_signature(file_info: dict[str, str]) -> Optional[str]
```

The `file_signature` stored in metadata for this file's chunks, if
any were previously ingested — None if the file has never been
ingested. Used by `ingest_file` to decide new vs. updated vs.
unchanged.

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.

**Returns**

- `Optional[str]`: The `file_signature` stored in metadata for this file's chunks, if any
  were previously ingested — None if the file has never been ingested.

### MergedLocalRAG._delete_file_chunks

```python
_delete_file_chunks(file_info: dict[str, str]) -> int
```

Delete every previously-ingested chunk for this file (by name+subject).

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.

**Returns**

- `int`: The number.

### MergedLocalRAG._resolve_chunk_config

```python
_resolve_chunk_config(ext: str) -> tuple[int, int]
```

(chunk_size, chunk_overlap) for *ext* — the single place that
looks up `AthenaConfig.chunk_config_by_type` and falls back to the
global chunk_size/chunk_overlap for an extension not listed there.

**Arguments**

- `ext` (`str`): The ending of the file, such as ``.pdf``.

**Returns**

- `tuple[int, int]`: (chunk_size, chunk_overlap) for *ext* — the single place that looks up
  `AthenaConfig.chunk_config_by_type` and falls back to the global
  chunk_size/chunk_overlap for an extension not listed there.

### MergedLocalRAG._extract_chunks

```python
_extract_chunks(file_info: dict[str, str], ext: str) -> list[dict[str, Any]]
```

Cut a document into overlapping passages.

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.
- `ext` (`str`): The ending of the file, such as ``.pdf``.

**Returns**

- `list[dict[str, Any]]`: The parsed chunks.

### MergedLocalRAG.get_collection_stats

```python
get_collection_stats() -> dict[str, Any]
```

Return aggregate counts and a list of known subjects / modules.

**Returns**

- `dict[str, Any]`: A dictionary with ``total_chunks``, ``subjects``, ``modules``,
  ``persist_directory`` and ``embedding_model``.

### MergedLocalRAG.get_organization_info

```python
get_organization_info() -> dict[str, Any]
```

Return collection stats combined with the on-disk file structure.

**Returns**

- `dict[str, Any]`: A dictionary with ``database_stats`` and ``file_structure``.

### MergedLocalRAG.clear_database

```python
clear_database() -> bool
```

Permanently delete all documents and rebuild an empty collection.

**Returns**

- `bool`: ``True`` on success.

## _unwrap

```python
_unwrap(data: Any) -> list
```

Flatten the first level of ChromaDB's nested-list responses.

**Arguments**

- `data` (`Any`): Input data.

**Returns**

- `list`: The entries, as a list.

## _build_where_filter

```python
_build_where_filter(subject: Optional[str]=None, module: Optional[str]=None) -> Optional[dict[str, Any]]
```

Build a ChromaDB ``where`` clause from optional filter values.

**Arguments**

- `subject` (`Optional[str]`): Subject line. Optional.
- `module` (`Optional[str]`): The module to work with. Optional.

**Returns**

- `Optional[dict[str, Any]]`: A ChromaDB ``where`` clause from optional filter values. None if
  ``not conditions``.

## _doc_key

```python
_doc_key(meta: dict[str, Any]) -> str
```

Stable deduplication key from chunk metadata.

**Arguments**

- `meta` (`dict[str, Any]`): What is known about the passage.

**Returns**

- `str`: Stable deduplication key from chunk metadata.

## _chunk_id_from_metadata

```python
_chunk_id_from_metadata(metadata: dict[str, Any]) -> str
```

Reconstruct the same id `_chunk_id` would have generated at ingestion
time, but from a SearchResult/SourceDocument's METADATA (subject,
module, file_name, page_number, chunk_number) rather than from
`file_info` + a fresh chunk dict — this is what `mark_feedback` and
`_apply_feedback_weighting` use to identify a chunk that was already
returned from a search, where only the metadata is available, not the
original file_info used to ingest it.

**Arguments**

- `metadata` (`dict[str, Any]`): What is known about the passage.

**Returns**

- `str`: The text.

## _chunk_id

```python
_chunk_id(file_info: dict[str, str], chunk: dict[str, Any]) -> str
```

Globally unique ID for a single chunk (used as the ChromaDB document id).

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.
- `chunk` (`dict[str, Any]`): One text chunk.

**Returns**

- `str`: The text.

## _file_signature

```python
_file_signature(file_path: str) -> str
```

Cheap change-detection signature: mtime + size, not a content hash.

A full hash would mean reading every file's entire content on every
ingestion run just to check whether it changed — for a folder of
large PDFs, that's most of the cost of re-ingesting them anyway. A
modified file almost always has a different mtime or size (and if
someone deliberately preserves both while changing content, that's a
genuinely rare edge case this trade-off accepts).

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `str`: Cheap change-detection signature: mtime + size, not a content hash.

## _prepare_batch

```python
_prepare_batch(file_info: dict[str, str], chunks: list[dict[str, Any]], file_path: str, file_signature: str='') -> tuple[list[str], list[str], list[dict[str, Any]]]
```

Convert extracted chunks into parallel id / document / metadata lists.

**Arguments**

- `file_info` (`dict[str, str]`): What is known about the file.
- `chunks` (`list[dict[str, Any]]`): Text chunks.
- `file_path` (`str`): Path of the file to work on.
- `file_signature` (`str`): Size and date of the file, to notice changes. Defaults to ``''``.

**Returns**

- `tuple[list[str], list[str], list[dict[str, Any]]]`: In this order: ``ids``, ``documents`` and
  ``metadatas``.

## _distances_to_scores

```python
_distances_to_scores(distances: list[float]) -> list[float]
```

Convert L2 distances from ChromaDB to [0, 1] similarity scores.

With L2-normalised embeddings, cosine distance ∈ [0, 2], so:
    similarity = 1 - distance / 2

This is numerically stable and does not artificially compress the
score range the way min-max normalisation does when results cluster.

**Arguments**

- `distances` (`list[float]`): How far each result is from the question.

**Returns**

- `list[float]`: The converted value.

## _empty_response

```python
_empty_response(query: str) -> SearchResponse
```

Build an empty search result.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `SearchResponse`: An empty search result.

## _clamp

```python
_clamp(value: int, lo: int, hi: int) -> int
```

Keep a whole number within limits.

**Arguments**

- `value` (`int`): The value to work on.
- `lo` (`int`): The least allowed value.
- `hi` (`int`): The greatest allowed value.

**Returns**

- `int`: The number.

## _clamp_f

```python
_clamp_f(value: float, lo: float, hi: float) -> float
```

Keep a number within limits.

**Arguments**

- `value` (`float`): The value to work on.
- `lo` (`float`): The least allowed value.
- `hi` (`float`): The greatest allowed value.

**Returns**

- `float`: The number.
