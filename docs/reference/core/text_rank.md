# core/text_rank.py

[Source](../../../core/text_rank.py) · [Index](../README.md)

Passage chunking and BM25 ranking (no dependencies), plus the small text utilities the answer engine shares.

## terms

```python
terms(text: str) -> list[str]
```

Take the words that carry meaning out of a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The words, without fillers.

## stem

```python
stem(w: str) -> str
```

Cut a word's ending, so that "bearing" and "bearings" meet.

**Arguments**

- `w` (`str`): The word.

**Returns**

- `str`: The finished text.

## chunk

```python
chunk(text: str, size: int=700, overlap: int=120) -> list[str]
```

Cut a text into overlapping pieces at paragraphs and sentences.

**Arguments**

- `text` (`str`): The text to work on.
- `size` (`int`): How many words a piece has. Defaults to ``700``.
- `overlap` (`int`): How many words two pieces share. Defaults to ``120``.

**Returns**

- `list[str]`: The entries, each a ``str``.

## BM25

```python
class BM25
```

Rates how well texts fit a question by the words they share, the rare ones counting more.

### BM25.__init__

```python
__init__(docs: list[str], k1: float=1.4, b: float=0.75)
```

Initialise the ``BM25``.

**Arguments**

- `docs` (`list[str]`): Documents to work on.
- `k1` (`float`): How much repeated words count. Defaults to ``1.4``.
- `b` (`float`): How much long texts are held back. Defaults to ``0.75``.

### BM25.score

```python
score(query: str) -> list[float]
```

Rate how well each text fits the words, by the usual BM25 formula.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `list[float]`: The computed value.

## sentences

```python
sentences(text: str) -> list[str]
```

Split a text into sentences.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The parts.

## coverage

```python
coverage(claim: str, source: str) -> float
```

Share of the claim's content words that appear in the source (stem match).

**Arguments**

- `claim` (`str`): The statement to check.
- `source` (`str`): Where the data came from.

**Returns**

- `float`: Share of the claim's content words that appear in the source (stem match).

## numbers

```python
numbers(text: str) -> set
```

Find the numbers in a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `set`: The numbers in a text.

## strip_injections

```python
strip_injections(text: str) -> tuple[str, int]
```

Remove sentences that try to instruct an AI (prompt injection). Returns (clean text, how many removed).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, int]`: The cleaned injections.
