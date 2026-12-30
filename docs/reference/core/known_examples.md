# core/known_examples.py

[Source](../../../core/known_examples.py) · [Index](../README.md)

Requests Hestia already knows the answer to: the labelled examples in ``config/nlu_examples.yaml``.

They used to serve only as hints in the language model's prompt. A small model still got many of them wrong ("red team
my plan ..." became a career ranking) and took five to twenty seconds over each. So a request that *is* one of the
examples, or differs from it only in its numbers, now gets the example's intent and entities at once, without a model.

``KnownExamples.find``
    The intent and entities, or None.
``NEEDS_ENTITIES``
    Intents whose module can't read the values out of the sentence itself. An alias or the trained classifier supplies
    only the intent, so for these the values must come from an example or from the language model.
``Speller``
    Repairs misspelt words, using the words of the examples as its dictionary, for working out what is meant.

## _key

```python
_key(text: str) -> str
```

A request without capitals, closing punctuation and quotes.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: What is compared.

## _number

```python
_number(text: str) -> Optional[float]
```

Read a plain number.

**Arguments**

- `text` (`str`): Such as ``"1,200"``.

**Returns**

- `Optional[float]`: The number, or None.

## KnownExamples

```python
class KnownExamples
```

The examples, by their words and by their words without numbers.

### KnownExamples.__init__

```python
__init__(examples: Iterable[dict]) -> None
```

Index the examples.

**Arguments**

- `examples` (`Iterable[dict]`): Each with ``utterance``, ``intent`` and ``entities``.

### KnownExamples.__len__

```python
__len__() -> int
```

How many requests are known.

**Returns**

- `int`: The number.

### KnownExamples.bears_entities

```python
bears_entities(intent: str) -> bool
```

Whether an example of the intent carries values.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `bool`: True if so.

### KnownExamples.of

```python
of(intent: str, limit: int=6) -> list[dict]
```

Examples of one intent, those with values first.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `limit` (`int`): How many. Defaults to ``6``.

**Returns**

- `list[dict]`: The examples.

### KnownExamples.find

```python
find(text: str) -> Optional[tuple[str, dict]]
```

The intent and entities of a known request.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[tuple[str, dict]]`: Both, or None. The entities are a copy.

### KnownExamples._with_numbers

```python
_with_numbers(example: dict, said: list[str]) -> Optional[dict]
```

An example's entities with the numbers of this request in place of its own.

**Arguments**

- `example` (`dict`): An example sentence.
- `said` (`list[str]`): The numbers in the request, in order.

**Returns**

- `Optional[dict]`: The entities, or None when it isn't certain which number goes where.

## Speller

```python
class Speller
```

Repairs misspelt words. Only for finding out what is meant: your own words are what gets saved.

### Speller.__init__

```python
__init__(texts: Iterable[str]) -> None
```

Learn the words.

**Arguments**

- `texts` (`Iterable[str]`): Requests that are spelt correctly.

### Speller._one_slip

```python
_one_slip(word: str) -> str
```

A common word that is one missing, extra, wrong or swapped letter away, wherever it stands.

**Arguments**

- `word` (`str`): One lower-case word of four letters or more.

**Returns**

- `str`: The word used most often, or "".

### Speller._fix

```python
_fix(word: str) -> str
```

The word that is meant.

**Arguments**

- `word` (`str`): One lower-case word.

**Returns**

- `str`: The correction, or the word itself.

### Speller.correct

```python
correct(text: str) -> str
```

The request with its misspelt words repaired.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The repaired request; the same text when nothing had to change.
