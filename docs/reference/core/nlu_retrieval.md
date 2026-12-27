# core/nlu_retrieval.py

[Source](../../../core/nlu_retrieval.py) · [Index](../README.md)

Per-query example retrieval for the NLU prompt.

The legacy prompt prepends ~100k chars (392 examples) to every call. Here the
examples live in ``config/nlu_examples.yaml`` and only the most similar few are
placed in the prompt, along with the disambiguation notes of the groups they
came from and a candidate-intent shortlist used to narrow the schema enum.

Pure Python TF-IDF (no numpy / embeddings needed); loads in milliseconds.

## tokenize

```python
tokenize(text: str) -> List[str]
```

Split a text into words and pairs of neighbouring words.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `List[str]`: The parts.

## ExampleRetriever

```python
class ExampleRetriever
```

Example retriever.

### ExampleRetriever.__init__

```python
__init__(path: str | Path | None='config/nlu_examples.yaml', examples: Optional[List[dict]]=None, notes: Optional[Dict[str, str]]=None, valid_intents: Optional[Iterable[str]]=None)
```

Initialise the ``ExampleRetriever``.

**Arguments**

- `path` (`str | Path | None`): Filesystem path to work on. Defaults to ``'config/nlu_examples.yaml'``.
- `examples` (`Optional[List[dict]]`): Example sentences with the right intent. Optional.
- `notes` (`Optional[Dict[str, str]]`): Notes text. Optional.
- `valid_intents` (`Optional[Iterable[str]]`): The intents that exist. Optional.

### ExampleRetriever._load

```python
_load(path)
```

Read the example sentences from the file.

**Arguments**

- `path`: Filesystem path to work on.

**Returns**

- What was read.

### ExampleRetriever.__len__

```python
__len__() -> int
```

Return the number of items.

**Returns**

- `int`: The item count.

### ExampleRetriever._build

```python
_build() -> None
```

Work out for every example how much each word says about it.

### ExampleRetriever._vec

```python
_vec(counts: Counter) -> Dict[str, float]
```

Weigh the words of a text by how rare they are.

**Arguments**

- `counts` (`Counter`): How often each word occurs.

**Returns**

- `Dict[str, float]`: What was collected, with ``str`` keys.

### ExampleRetriever._scores

```python
_scores(text: str) -> List[tuple]
```

Rate how alike each example and a request are, the best first.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `List[tuple]`: The rating.

### ExampleRetriever.top

```python
top(text: str, k: int=8) -> List[dict]
```

The examples most like a request.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``8``.

**Returns**

- `List[dict]`: The examples most like a request.

### ExampleRetriever.candidate_intents

```python
candidate_intents(text: str, k: int=12, extra: Sequence[str]=()) -> List[str]
```

Top-k distinct intents by best example score; ``extra`` (e.g. the
classifier's guesses) are always included, as is ``chat``.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``12``.
- `extra` (`Sequence[str]`): More words to compare with. Defaults to ``()``.

**Returns**

- `List[str]`: The entries, each a ``str``.

### ExampleRetriever.notes_for

```python
notes_for(examples: Sequence[dict], max_chars: int=1200) -> str
```

Collect the notes that belong to some examples, up to a length.

**Arguments**

- `examples` (`Sequence[dict]`): Example sentences with the right intent.
- `max_chars` (`int`): How many characters at most. Defaults to ``1200``.

**Returns**

- `str`: The notes that belong to some examples.

### ExampleRetriever.format_examples

```python
format_examples(examples: Sequence[dict], with_response: bool) -> str
```

Write examples in the form in which the language model gets them.

**Arguments**

- `examples` (`Sequence[dict]`): Example sentences with the right intent.
- `with_response` (`bool`): Whether to include the answer in each example.

**Returns**

- `str`: The formatted examples.
