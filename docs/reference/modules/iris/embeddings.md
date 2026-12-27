# modules/iris/embeddings.py

[Source](../../../../modules/iris/embeddings.py) · [Index](../../README.md)

CLIP-based semantic image search for Iris: finds photos by what they show,
beside the search over captions and tags. It needs `sentence-transformers` and
`chromadb`, keeps its index in `iris.chroma_dir`, and stays off (with a reason)
when a library is missing or there is too little free memory.

Two pieces:
  - ClipEmbedder: wraps a sentence-transformers CLIP model
    ("clip-ViT-B-32") to embed both images and text queries into the
    same vector space, so "find photos of a dog on a beach" can be
    compared directly against image embeddings without needing a
    caption to have mentioned "dog" or "beach".
  - ImageVectorIndex: a thin wrapper around a persistent Chroma
    collection at `IrisConfig.chroma_dir`, storing one embedding per
    ingested image keyed by Iris's own file_id.

Both degrade to a clearly-flagged "unavailable" state (never raise
past their public methods) if `sentence-transformers`/`torch` or
`chromadb` aren't installed, or if the CLIP model can't be downloaded
(offline machine, first run with no cached weights, etc.) — Iris as a
whole must keep working on caption/tag search alone in that case.

## filter_hits

```python
filter_hits(hits: 'list[tuple[int, float]]', max_distance: Optional[float]=None, relative_margin: Optional[float]=None) -> 'list[tuple[int, float]]'
```

Drop poor semantic matches.

A nearest-neighbour search always returns *something*: ask for "submarine"
in a library with no submarines and you still get the ten photos least
unlike one. Two optional cut-offs, both on cosine distance (lower =
closer), both off unless set:

  max_distance     drop anything farther than this, absolutely;
  relative_margin  drop anything farther than (best hit + margin), so the
                   list keeps only the hits comparable to the best one.

*hits* must be ascending by distance, as ImageVectorIndex.query returns
them. Order is preserved.

**Arguments**

- `hits` (`'list[tuple[int, float]]'`): *hits* must be ascending by distance, as ImageVectorIndex.query
  returns them.
- `max_distance` (`Optional[float]`): Maximum distance. Optional.
- `relative_margin` (`Optional[float]`): How much worse than the best a result may be. Optional.

**Returns**

- `'list[tuple[int, float]]'`: The entries, each a ``tuple``.

## ClipEmbedder

```python
class ClipEmbedder
```

Lazily-loaded CLIP text/image encoder. The model is not loaded at
construction time (import + first-run weight download can take
several seconds to minutes) — only on first actual `embed_*` call,
so IrisEngine.__init__ stays fast and doesn't fail Iris entirely if
the model can't be loaded on a given machine.

### ClipEmbedder.__init__

```python
__init__(model_name: str=_CLIP_MODEL_NAME)
```

Initialise the ``ClipEmbedder``.

**Arguments**

- `model_name` (`str`): The name of the model. Defaults to ``_CLIP_MODEL_NAME``.

### ClipEmbedder.available

```python
available() -> bool
```

True once a working model is loaded; does not itself trigger a load.

**Returns**

- `bool`: True for yes, False for no.

### ClipEmbedder._ensure_loaded

```python
_ensure_loaded() -> bool
```

Load the model on first use; False when that fails.

**Returns**

- `bool`: True if that was done, otherwise False.

### ClipEmbedder.embed_image

```python
embed_image(path: 'str | Path') -> Optional[list[float]]
```

Turn a photo into a vector that can be compared with words.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Returns**

- `Optional[list[float]]`: The entries, each a ``float``. None if ``not
  self._ensure_loaded()`` or ``Exception`` is caught.

### ClipEmbedder.embed_text

```python
embed_text(text: str) -> Optional[list[float]]
```

Turn words into a vector that can be compared with photos.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[list[float]]`: The entries, each a ``float``. None when there is nothing to
  give.

## ImageVectorIndex

```python
class ImageVectorIndex
```

Persistent Chroma-backed store of one CLIP embedding per Iris file_id.

### ImageVectorIndex.__init__

```python
__init__(chroma_dir: 'str | Path')
```

Initialise the ``ImageVectorIndex``.

**Arguments**

- `chroma_dir` (`'str | Path'`): Path of the chroma folder.

### ImageVectorIndex.available

```python
available() -> bool
```

Whether photos can be searched by meaning.

**Returns**

- `bool`: True if photos can be searched by meaning, otherwise False.

### ImageVectorIndex._ensure_client

```python
_ensure_client() -> bool
```

Open the search by meaning on first use; False when that fails.

**Returns**

- `bool`: True if that was done, otherwise False.

### ImageVectorIndex.upsert

```python
upsert(file_id: int, embedding: list[float]) -> bool
```

Save the meaning of a picture.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `embedding` (`list[float]`): Embedding vector.

**Returns**

- `bool`: True if that was done, otherwise False.

### ImageVectorIndex.query

```python
query(embedding: list[float], top_k: int=10) -> list[tuple[int, float]]
```

Return [(file_id, distance), ...] nearest neighbours, ascending distance.

**Arguments**

- `embedding` (`list[float]`): Embedding vector.
- `top_k` (`int`): How many top-ranked items to return. Defaults to ``10``.

**Returns**

- `list[tuple[int, float]]`: [(file_id, distance), ...] nearest neighbours, ascending
  distance.

### ImageVectorIndex.get_all_embeddings

```python
get_all_embeddings() -> list[tuple[int, list[float]]]
```

Every (file_id, embedding) pair currently stored — used by album
auto-organization to cluster the whole library.
Chroma's collection.get() with no query returns everything, so
this is a full scan; fine for a personal photo library's size.

**Returns**

- `list[tuple[int, list[float]]]`: Every (file_id, embedding) pair currently stored — used
  by album auto-organization to cluster the whole library.

### ImageVectorIndex.indexed_ids

```python
indexed_ids() -> set
```

The file_ids that already have an embedding ( re-index).

**Returns**

- `set`: The file_ids that already have an embedding ( re-index).

### ImageVectorIndex.get_embedding

```python
get_embedding(file_id: int) -> Optional[list]
```

The stored embedding for one file, or None ( find-similar).

**Arguments**

- `file_id` (`int`): Identifier of the file.

**Returns**

- `Optional[list]`: The stored embedding for one file, or None ( find-similar).

### ImageVectorIndex.delete

```python
delete(file_id: int) -> None
```

Remove the meaning of a picture.

**Arguments**

- `file_id` (`int`): Identifier of the file.
