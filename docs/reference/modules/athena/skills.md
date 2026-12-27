# modules/athena/skills.py

[Source](../../../../modules/athena/skills.py) · [Index](../../README.md)

Athena's deeper abilities: checking a claim against your own documents sentence by sentence, and mapping what your
library is about. Both work without a language model, and everything they say can be looked up on the named page.

## _stem

```python
_stem(w: str) -> str
```

Cut a word to a rough stem.

**Arguments**

- `w` (`str`): The word.

**Returns**

- `str`: The finished text.

## _terms

```python
_terms(text: str) -> list[str]
```

Content words, stemmed.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: The stems.

## _values

```python
_values(text: str) -> list[tuple[float, str]]
```

Numbers with their units.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[tuple[float, str]]`: Value and unit; citations such as [12] and bare years are left out.

## judge

```python
judge(claim: str, sentence: str, weight: dict[str, float]) -> tuple[str, float]
```

Whether a sentence supports a claim, contradicts it, or is only about the same thing.

**Arguments**

- `claim` (`str`): The statement to check.
- `sentence` (`str`): A sentence from a document.
- `weight` (`dict[str, float]`): How telling each word is.

**Returns**

- `tuple[str, float]`: ``supports``, ``contradicts``, ``related`` or ``other``, and how closely they match (0 to 1).

## _sentences

```python
_sentences(text: str) -> list[str]
```

Split a passage into sentences.

**Arguments**

- `text` (`str`): The passage.

**Returns**

- `list[str]`: The parts.

## verify

```python
verify(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Look for sentences in your documents that support or contradict a claim.

Say, for example: "check this claim against my papers: higher platinum loading raises power
density".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``claim``.

**Returns**

- `tuple[str, dict]`: The verdict with quotes and pages.

## factorise

```python
factorise(x: np.ndarray, k: int, rounds: int=250, seed: int=0) -> tuple[np.ndarray, np.ndarray]
```

Non-negative matrix factorisation: documents as mixtures of topics, topics as mixtures of words.

**Arguments**

- `x` (`np.ndarray`): Documents by words.
- `k` (`int`): Topics.
- `rounds` (`int`): Iterations. Defaults to ``250``.
- `seed` (`int`): Random seed. Defaults to ``0``.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Documents by topics and topics by words.

## topics

```python
topics(texts: dict[str, str], k: Optional[int]=None) -> list[dict]
```

What a set of documents is about.

**Arguments**

- `texts` (`dict[str, str]`): Name -> text.
- `k` (`Optional[int]`): How many topics; about the square root of the number of documents when omitted. Optional.

**Returns**

- `list[dict]`: ``words`` and ``documents`` of each topic, largest first.

## topic_map

```python
topic_map(at: Any, text: str, m: dict) -> tuple[str, dict]
```

The topics of your library and which documents belong to each.

Say, for example: "what are my papers mostly about".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The topics of your library and which documents belong to each.
