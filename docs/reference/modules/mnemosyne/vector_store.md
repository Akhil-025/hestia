# modules/mnemosyne/vector_store.py

[Source](../../../../modules/mnemosyne/vector_store.py) · [Index](../../README.md)

ChromaDB vector store for Mnemosyne, using SentenceTransformers for embeddings.

## MnemosyneVectorStore

```python
class MnemosyneVectorStore
```

Mnemosyne vector store.

### MnemosyneVectorStore.__init__

```python
__init__(chroma_dir: str, embedding_model: str)
```

Initialise the ``MnemosyneVectorStore``.

**Arguments**

- `chroma_dir` (`str`): Path of the chroma folder.
- `embedding_model` (`str`): The model that turns text into numbers.

### MnemosyneVectorStore._initialize_chroma

```python
_initialize_chroma()
```

Open the search by meaning.

### MnemosyneVectorStore._get_embedder

```python
_get_embedder() -> Any
```

Shared, process-wide instance (core/shared_models.py): Athena, the classifier and Pluto reuse
the same weights instead of each loading their own copy of the same model.

**Returns**

- `Any`: The value of ``self._embedder``.

### MnemosyneVectorStore._embed

```python
_embed(texts: List[str]) -> List[List[float]]
```

Turn texts into numbers that carry their meaning.

**Arguments**

- `texts` (`List[str]`): The texts.

**Returns**

- `List[List[float]]`: The entries, each a ``List``.

### MnemosyneVectorStore.add

```python
add(text: str, metadata: dict, doc_id: str, embed_text: Optional[str]=None) -> None
```

Store *text* as the document. *embed_text*, when given, is what gets
embedded instead (the stored/returned document stays *text*). Facts
use this so a question about the KEY ("my favourite color") can match
a fact whose stored value is just "teal".

**Arguments**

- `text` (`str`): Store *text* as the document.
- `metadata` (`dict`): More about the entry.
- `doc_id` (`str`): Identifier of the document.
- `embed_text` (`Optional[str]`): *embed_text*, when given, is what gets embedded instead (the
  stored/returned document stays *text*). Optional.

**Raises**

- `ValueError`: If ``'type' not in metadata or 'created_at' not in metadata``.

### MnemosyneVectorStore.search

```python
search(query: str, n_results: int=5, where: dict=None) -> List[dict]
```

Find entries by their meaning.

**Arguments**

- `query` (`str`): The user's query.
- `n_results` (`int`): Number of results. Defaults to ``5``.
- `where` (`dict`): Only entries with these properties. Optional.

**Returns**

- `List[dict]`: The entries, each a ``dict``.

### MnemosyneVectorStore.delete

```python
delete(doc_id: str) -> None
```

Remove an entry.

**Arguments**

- `doc_id` (`str`): Identifier of the document.

### MnemosyneVectorStore.similarity

```python
similarity(a: str, b: str) -> float
```

Absolute similarity between two texts on the same 1/(1+d) scale
search() reports (d = Chroma's squared-L2), so thresholds written
against search scores (e.g. the dedupe cut-off) stay valid.

**Arguments**

- `a` (`str`): The first text.
- `b` (`str`): The second text.

**Returns**

- `float`: The number.

### MnemosyneVectorStore.reembed_facts

```python
reembed_facts() -> int
```

Re-embed every stored fact as "<key words>: <value>" (documents and
metadata untouched). Facts written before key-aware embedding were
embedded from the bare value; run this once to upgrade them.

**Returns**

- `int`: The number.

### MnemosyneVectorStore._distances_to_scores

```python
_distances_to_scores(distances: List[float]) -> List[float]
```

NOTE: this used to min-max normalize *within the returned batch* (score = 1 - (d - min(batch)) /
(max(batch) - min(batch))). That guarantees the single closest result in any batch scores 1.0 no
matter how far away it actually is — so a caller trying to reject "nothing here is relevant" by
thresholding this score can never succeed, since the best-of-a-bad-batch always looks perfect.
This collection is created without an explicit hnsw:space (see _initialize_chroma), so Chroma
defaults to squared L2 distance, not cosine — there's no fixed [0, 2] range to rescale against.
Converted to an absolute, batch-independent similarity instead: 1/(1 + distance) is
monotonically decreasing, distance=0 -> 1.0, and it doesn't rescale based on what else happened
to be in this particular result set. Embedding magnitudes are roughly stable for a fixed
sentence-transformers model, so a fixed downstream threshold (see
MnemosyneEngine._MIN_RELEVANCE) is meaningful against this — tune it empirically against your
model's actual distance distribution for relevant vs. irrelevant pairs.

**Arguments**

- `distances` (`List[float]`): How far each result is from the question.

**Returns**

- `List[float]`: The entries, each a ``float``.
