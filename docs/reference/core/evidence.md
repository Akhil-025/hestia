# core/evidence.py

[Source](../../../core/evidence.py) · [Index](../README.md)

Checks an answer against what it was made from, sentence by sentence, without asking a language model: do the words, the
numbers and the "not"s of a claim occur together in one of the sources? The result is a label for each claim and one for the
whole. It finds claims with nothing behind them; it can't tell whether a source itself is right.

## Claim

```python
class Claim
```

One sentence and how well it is backed.

## _stem

```python
_stem(w: str) -> str
```

A word without its usual endings.

**Arguments**

- `w` (`str`): The word.

**Returns**

- `str`: Its stem.

## words

```python
words(text: str) -> set[str]
```

The words of a text that carry meaning.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `set[str]`: Their stems.

## numbers

```python
numbers(text: str) -> set[float]
```

The numbers in a text.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `set[float]`: The numbers in a text.

## sentences

```python
sentences(text: str) -> list[str]
```

A text in sentences.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: A text in sentences.

## support

```python
support(claim: str, source: str) -> tuple[float, str]
```

How well a source backs a claim.

**Arguments**

- `claim` (`str`): The statement to check.
- `source` (`str`): The text that should prove it.

**Returns**

- `tuple[float, str]`: 0 to 1, and the passage that backs it best.

## check

```python
check(answer: str, sources: list[str]) -> dict
```

Check an answer.

**Arguments**

- `answer` (`str`): The answer to check.
- `sources` (`list[str]`): What it was made from.

**Returns**

- `dict`: ``claims``, ``confidence`` (0 to 1), ``label`` (well supported, partly supported or unsupported) and ``weak`` claims.
