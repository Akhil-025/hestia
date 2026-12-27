# modules/dionysus/bank.py

[Source](../../../../modules/dionysus/bank.py) · [Index](../../README.md)

What Dionysus knows without the internet: quiz questions, words to draw and to guess, films for charades, dares, riddles and
party themes. Written for Hestia; everything is fit for a family evening, and nothing pushes anybody to drink.

## quiz

```python
quiz(subject: str='', n: int=10, rnd: Optional[random.Random]=None) -> list[dict]
```

Questions of the built-in quiz.

**Arguments**

- `subject` (`str`): One of ``SUBJECTS``; all when empty. Defaults to ``''``.
- `n` (`int`): How many. Defaults to ``10``.
- `rnd` (`Optional[random.Random]`): For repeatable tests. Optional.

**Returns**

- `list[dict]`: ``q``, ``options`` (shuffled) and ``right`` (its place).

## subject_of

```python
subject_of(words: str) -> str
```

The quiz subject some words mean.

**Arguments**

- `words` (`str`): Such as "cricket" or "movies".

**Returns**

- `str`: One of ``SUBJECTS``, or "".
