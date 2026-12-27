# modules/mnemosyne/episodes.py

[Source](../../../../modules/mnemosyne/episodes.py) · [Index](../../README.md)

Episodic memory clustering: group related interactions into
"episodes" ("everything about the GATE prep", "the Thursday flight booking")
so long-range recall can answer "what were we doing about X" rather than
returning isolated messages.

Algorithm
---------
Online, chronological clustering. Each interaction is compared with the
episodes that are still "open" (touched within ``max_age_hours``) and joins
the most similar one, or starts a new episode:

* similarity is cosine similarity between the interaction and the
  episode's running centroid;
* a message that follows the episode's last message within ``gap_minutes``
  only needs *half* the usual similarity — a follow-up like "and how much
  does that cost?" shares almost no words with its question but is plainly
  the same conversation;
* very short replies ("yes", "thanks") never start an episode: they join
  the episode they answer, or are ignored if there isn't one.

The vectors are pluggable. With an embedding function (sentence-transformers,
as used by the rest of Mnemosyne) similarity is semantic; without one it
falls back to bag-of-words, which still groups by shared vocabulary. A
centroid remembers which kind it is, so switching embedding availability
never compares incompatible vectors — it just starts new episodes.

``assign_interactions`` is a pure function (state in, state out, no clock,
no database). ``EpisodeStore`` persists the open episodes' centroids so each
run continues where the last one stopped instead of re-clustering history.

## tokenize

```python
tokenize(text: str) -> list[str]
```

Lower-cased content words, stop-words removed, plural 's' stripped.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The entries, each a ``str``.

## _interaction_text

```python
_interaction_text(item: dict) -> str
```

The user's words carry the topic; the response is context, so it gets one pass while the user
text is counted twice.

**Arguments**

- `item` (`dict`): The item to work on.

**Returns**

- `str`: The user's words carry the topic; the response is context, so it gets one pass while
  the user text is counted twice.

## sparse_vector

```python
sparse_vector(text: str) -> dict[str, float]
```

Count the words of a text, for comparing without a model.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, float]`: What was collected, with ``str`` keys.

## _cos_sparse

```python
_cos_sparse(a: dict, b: dict) -> float
```

Rate how alike two word counts are.

**Arguments**

- `a` (`dict`): The word counts of the first text.
- `b` (`dict`): The word counts of the second text.

**Returns**

- `float`: The rating.

## _cos_dense

```python
_cos_dense(a: Sequence[float], b: Sequence[float]) -> float
```

Rate how alike two vectors are.

**Arguments**

- `a` (`Sequence[float]`): The first list of numbers.
- `b` (`Sequence[float]`): The second list of numbers.

**Returns**

- `float`: The rating.

## cosine

```python
cosine(kind: str, a: Any, b: Any) -> float
```

Rate how alike two texts are, by words or by vectors.

**Arguments**

- `kind` (`str`): Kind of item.
- `a` (`Any`): The first list of numbers.
- `b` (`Any`): The second list of numbers.

**Returns**

- `float`: The rating.

## _add_into

```python
_add_into(kind: str, centroid: Any, vec: Any) -> Any
```

Return centroid + vec (running sum; cosine is scale-invariant).

**Arguments**

- `kind` (`str`): Kind of item.
- `centroid` (`Any`): The mean of the meanings so far.
- `vec` (`Any`): Embedding vector.

**Returns**

- `Any`: Centroid + vec (running sum; cosine is scale-invariant).

## ClusterConfig

```python
class ClusterConfig
```

Cluster config record.

## EpisodeState

```python
class EpisodeState
```

Episode state record.

### EpisodeState.label

```python
label(n: int=3) -> str
```

Name an episode by its most frequent words.

**Arguments**

- `n` (`int`): How many items to return. Defaults to ``3``.

**Returns**

- `str`: An episode by its most frequent words.

### EpisodeState.top_intent

```python
top_intent() -> Optional[str]
```

The request that was made most in an episode.

**Returns**

- `Optional[str]`: The request that was made most in an episode.

## parse_timestamp

```python
parse_timestamp(value: Any) -> datetime
```

SQLite CURRENT_TIMESTAMP ('YYYY-MM-DD HH:MM:SS') or ISO-8601, naive UTC.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `datetime`: The parsed timestamp.

## assign_interactions

```python
assign_interactions(episodes: list[EpisodeState], items: list[dict], vectors: Optional[Sequence[Sequence[float]]]=None, cfg: Optional[ClusterConfig]=None) -> dict[Any, EpisodeState]
```

Assign chronologically-ordered *items* to *episodes* (mutated in place;
new ones are appended). Each item needs ``id``, ``pushed_at`` and text
(``query``/``response``). ``vectors`` (same length as *items*) switches
to dense mode. Returns ``{item_id: EpisodeState}`` for every item that
joined or started an episode (ignored filler is absent).

**Arguments**

- `episodes` (`list[EpisodeState]`): The episodes so far.
- `items` (`list[dict]`): The entries.
- `vectors` (`Optional[Sequence[Sequence[float]]]`): ``vectors`` (same length as *items*) switches to dense
  mode. Optional.
- `cfg` (`Optional[ClusterConfig]`): Configuration mapping. Optional.

**Returns**

- `dict[Any, EpisodeState]`: What was collected, with ``Any`` keys.

## EpisodeStore

```python
class EpisodeStore
```

Persists episodes in the same SQLite file as Mnemosyne's interaction log
and reads new interactions straight from ``interaction_log`` (same
database, so no second copy of the conversation is kept).

### EpisodeStore.__init__

```python
__init__(db_path: str, cfg: Optional[ClusterConfig]=None) -> None
```

Initialise the ``EpisodeStore``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.
- `cfg` (`Optional[ClusterConfig]`): Configuration mapping. Optional.

### EpisodeStore._get_state

```python
_get_state(key: str, default: str='0') -> str
```

Read a note of the store.

**Arguments**

- `key` (`str`): Lookup key.
- `default` (`str`): Value to fall back to. Defaults to ``'0'``.

**Returns**

- `str`: A note of the store.

### EpisodeStore._set_state

```python
_set_state(key: str, value: str) -> None
```

Leave a note in the store.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

### EpisodeStore._load_open

```python
_load_open(since: datetime) -> list[EpisodeState]
```

Read the episodes that are recent enough to grow.

**Arguments**

- `since` (`datetime`): Only from this time on.

**Returns**

- `list[EpisodeState]`: The episodes that are recent enough to grow.

### EpisodeStore.cluster_new

```python
cluster_new(embed_fn: Optional[Callable[[list[str]], list[list[float]]]]=None, batch_limit: int=500) -> dict
```

Cluster interactions logged since the last run. Returns
``{"processed", "episodes_touched", "new_episodes"}``. Never raises
on an embedding failure — it falls back to bag-of-words for that
batch and logs it.

**Arguments**

- `embed_fn` (`Optional[Callable[[list[str]], list[list[float]]]]`): Turns texts into numbers
  that carry their meaning. Optional.
- `batch_limit` (`int`): How many conversations to work through at once. Defaults to ``500``.

**Returns**

- `dict`: A dictionary with ``processed``, ``episodes_touched`` and ``new_episodes``.

**Raises**

- `ValueError`: If ``len(vectors) != len(items)``.

### EpisodeStore._episode_params

```python
_episode_params(ep: EpisodeState) -> tuple
```

Turn an episode into the values of a table row.

**Arguments**

- `ep` (`EpisodeState`): The episode.

**Returns**

- `tuple`: The values, in a fixed order.

### EpisodeStore.list_episodes

```python
list_episodes(limit: int=10, min_size: int=1) -> list[dict]
```

The latest episodes of a certain size.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.
- `min_size` (`int`): Minimum size. Defaults to ``1``.

**Returns**

- `list[dict]`: The latest episodes of a certain size.

### EpisodeStore._row_to_summary

```python
_row_to_summary(r: sqlite3.Row) -> dict
```

Sum up an episode for a list.

**Arguments**

- `r` (`sqlite3.Row`): The row of the table.

**Returns**

- `dict`: A dictionary with ``id``, ``label``, ``start``, ``end``, ``size`` and
  ``top_intent``.

### EpisodeStore.find_episodes

```python
find_episodes(query: str, limit: int=3, min_size: int=2) -> list[dict]
```

Episodes best matching *query* by keyword overlap with each
episode's accumulated keywords (weighted by how often each appeared),
best first. Multi-message episodes only by default — a single
stray message isn't an "episode" worth recalling.

**Arguments**

- `query` (`str`): Episodes best matching *query* by keyword overlap with each episode's accumulated
  keywords (weighted by how often each appeared), best first.
- `limit` (`int`): Maximum number of items to return. Defaults to ``3``.
- `min_size` (`int`): Minimum size. Defaults to ``2``.

**Returns**

- `list[dict]`: Episodes best matching *query* by keyword overlap with each episode's
  accumulated keywords (weighted by how often each appeared), best first.

### EpisodeStore.get_members

```python
get_members(episode_id: int, limit: int=20) -> list[dict]
```

The exchanges of an episode.

**Arguments**

- `episode_id` (`int`): Identifier of the episode.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: The exchanges of an episode.

### EpisodeStore.stats

```python
stats() -> dict
```

Count the episodes and the exchanges in them.

**Returns**

- `dict`: A dictionary with ``episodes`` and ``clustered_interactions``.
