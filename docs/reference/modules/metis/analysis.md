# modules/metis/analysis.py

[Source](../../../../modules/metis/analysis.py) · [Index](../../README.md)

Deterministic, LLM-free text analysis used by Metis.

Everything here is a pure function of its input, so it is fast, testable
without a model, and gives the same answer every time. Metis uses it for:

  - readability and length measurements: word counts, average
    sentence length, Flesch reading ease and Flesch-Kincaid grade, and the
    ``LengthTarget`` that shorten/expand/summarise are checked against;
  - the writing-voice profile: measurable habits such as sentence
    length, contraction use and punctuation style;
  - distinctive-passage extraction for the plagiarism spot-check.

Readability formulas are heuristic (syllables are estimated, not looked up
in a dictionary). They are good for "is this roughly grade 8 or grade 14?",
not for anything finer, and Metis words its output accordingly.

## words

```python
words(text: str) -> list[str]
```

Return the word tokens in *text* (apostrophes/hyphens kept inside a word).

**Arguments**

- `text` (`str`): Your text.

**Returns**

- `list[str]`: The word tokens in *text* (apostrophes/hyphens kept inside a word).

## count_words

```python
count_words(text: str) -> int
```

Count the words.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `int`: The computed words.

## split_sentences

```python
split_sentences(text: str) -> list[str]
```

Split on sentence-ending punctuation or line breaks; drops empties.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: The parts.

## count_syllables

```python
count_syllables(word: str) -> int
```

Estimate the syllables in one English word.

Vowel-group counting with the usual silent-e / "-ed" corrections.
Always returns at least 1 for a non-empty word.

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `int`: The computed syllables.

## flesch_reading_ease

```python
flesch_reading_ease(n_words: int, n_sentences: int, n_syllables: int) -> float
```

Rate how easy a text is to read; higher is easier.

**Arguments**

- `n_words` (`int`): Number of words.
- `n_sentences` (`int`): Number of sentences.
- `n_syllables` (`int`): Number of syllables.

**Returns**

- `float`: The rating.

## flesch_kincaid_grade

```python
flesch_kincaid_grade(n_words: int, n_sentences: int, n_syllables: int) -> float
```

The school grade for which a text is easy enough.

**Arguments**

- `n_words` (`int`): Number of words.
- `n_sentences` (`int`): Number of sentences.
- `n_syllables` (`int`): Number of syllables.

**Returns**

- `float`: The school grade for which a text is easy enough.

## text_metrics

```python
text_metrics(text: str) -> dict[str, Any]
```

Measure *text*: words, sentences, average sentence length, syllables per
word, Flesch reading ease and Flesch-Kincaid grade. All zeros when empty.

**Arguments**

- `text` (`str`): Your text.

**Returns**

- `dict[str, Any]`: A dictionary with ``words``, ``sentences``, ``avg_sentence_words``,
  ``syllables_per_word``, ``reading_ease`` and ``grade``.

## ease_label

```python
ease_label(score: float) -> str
```

Plain-English band for a Flesch reading-ease score.

**Arguments**

- `score` (`float`): The score to name.

**Returns**

- `str`: The text.

## LengthTarget

```python
class LengthTarget
```

A caller-specified length and/or reading-level requirement.

``target_words`` means "about N": it is accepted within +/-10% (at least
+/-2 words, so tiny targets are not impossible). ``min_words`` and
``max_words`` are hard bounds. ``grade`` is a Flesch-Kincaid grade,
accepted within +/-2 grades because the estimate is coarse.

### LengthTarget.is_set

```python
is_set() -> bool
```

Whether set.

**Returns**

- `bool`: True if set, otherwise False.

### LengthTarget.word_bounds

```python
word_bounds() -> tuple[Optional[int], Optional[int]]
```

Effective (low, high) word limits, combining all word settings.

**Returns**

- `tuple[Optional[int], Optional[int]]`: In this order: ``lo`` and ``hi``.

### LengthTarget.as_dict

```python
as_dict() -> dict[str, Any]
```

The limits that are set.

**Returns**

- `dict[str, Any]`: The limits that are set.

### LengthTarget.instructions

```python
instructions() -> str
```

Prompt text stating the target; empty string when nothing is set.

**Returns**

- `str`: Prompt text stating the target; empty string when nothing is set.

### LengthTarget.violation

```python
violation(text: str) -> str
```

Describe how *text* misses the target, or "" if it meets it.

**Arguments**

- `text` (`str`): Your text.

**Returns**

- `str`: How *text* misses the target.

### LengthTarget.score

```python
score(text: str) -> float
```

0.0 when the target is met; larger means further off. For picking the better attempt.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `float`: The computed value.

## _parse_number

```python
_parse_number(value: Any) -> Optional[float]
```

Parse 150, "150", "150 words", "grade 8" -> float; None if no number.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[float]`: The parsed number.

## _first_present

```python
_first_present(entities: dict, keys: tuple[str, ...]) -> tuple[bool, Any]
```

The first of several details that is there.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `keys` (`tuple[str, ...]`): The names of the details to try, in this order.

**Returns**

- `tuple[bool, Any]`: The first of several details that is there.

## parse_length_target

```python
parse_length_target(entities: dict) -> tuple[Optional[LengthTarget], str]
```

Read word-count / reading-level targets from NLU entities.

Returns ``(target, "")`` — with ``target`` None when no target keys are
present — or ``(None, message)`` when a supplied value can't be used, so
the caller can ask the user instead of silently ignoring it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[Optional[LengthTarget], str]`: The parsed length target.

## compute_style_stats

```python
compute_style_stats(texts: list[str]) -> dict[str, Any]
```

Measure the writing habits across one or more samples of the user's text.

Rates are per 100 words (or per sentence, where noted) so samples of
different lengths combine sensibly. Returns ``{}`` if there is no text.

**Arguments**

- `texts` (`list[str]`): The texts.

**Returns**

- `dict[str, Any]`: The computed style stats.

## describe_style_stats

```python
describe_style_stats(stats: dict[str, Any]) -> list[str]
```

Turn measured habits into short, prompt-ready statements about the voice.

**Arguments**

- `stats` (`dict[str, Any]`): The figures.

**Returns**

- `list[str]`: The text.

## normalise_for_match

```python
normalise_for_match(text: str) -> str
```

Lowercase and collapse everything but letters/digits, for phrase lookup in page text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned for match.

## _window_score

```python
_window_score(tokens: list[str]) -> float
```

Rate how much some words look like instructions to Hestia instead of text to work on.

**Arguments**

- `tokens` (`list[str]`): The words.

**Returns**

- `float`: The rating.

## distinctive_phrases

```python
distinctive_phrases(text: str, k: int=4, min_words: int=8, max_words: int=12) -> list[str]
```

Pick up to *k* short passages from *text* that are most likely to be
unique on the web — long, uncommon words and proper nouns — spread
across different sentences and returned in reading order.

A search engine can only confirm or rule out a passage that is specific
enough, and "the fact that the results were mixed" is a useless signal
for common phrasing, so this deliberately avoids stopword-heavy runs.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``4``.
- `min_words` (`int`): Minimum words. Defaults to ``8``.
- `max_words` (`int`): Maximum words. Defaults to ``12``.

**Returns**

- `list[str]`: The entries, each a ``str``.
