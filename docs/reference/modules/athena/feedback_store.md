# modules/athena/feedback_store.py

[Source](../../../../modules/athena/feedback_store.py) · [Index](../../README.md)

Per-chunk relevance feedback storage: "mark this source as
not helpful" should make that chunk less likely to surface again, without
ever fully excluding it (a chunk irrelevant to one question can still be
exactly right for a different one).

Kept as its own small SQLite store — mirrors modules/mnemosyne/quiz_store.py's
conventions (stdlib sqlite3, one purpose, no shared schema with anything
else) rather than bolting feedback columns onto Athena's ChromaDB
metadata, which isn't a great fit for frequently-updated counters.

## ChunkFeedbackStore

```python
class ChunkFeedbackStore
```

Chunk feedback store.

### ChunkFeedbackStore.__init__

```python
__init__(db_path: str) -> None
```

Initialise the ``ChunkFeedbackStore``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### ChunkFeedbackStore.record

```python
record(chunk_id: str, relevant: bool) -> None
```

Note whether a passage helped to answer a question.

**Arguments**

- `chunk_id` (`str`): Identifier of the chunk.
- `relevant` (`bool`): Whether the passage helped.

### ChunkFeedbackStore.get

```python
get(chunk_id: str) -> dict
```

How often a passage was called useful and how often not.

**Arguments**

- `chunk_id` (`str`): Identifier of the chunk.

**Returns**

- `dict`: A dictionary with ``relevant_count`` and ``irrelevant_count``.

### ChunkFeedbackStore.get_all

```python
get_all() -> dict[str, dict]
```

Every chunk with any recorded feedback, keyed by chunk_id — used to
batch-load counts once per search rather than one query per result.

**Returns**

- `dict[str, dict]`: Every chunk with any recorded feedback, keyed by chunk_id — used to
  batch-load counts once per search rather than one query per result.
