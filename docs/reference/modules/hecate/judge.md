# modules/hecate/judge.py

[Source](../../../../modules/hecate/judge.py) · [Index](../../README.md)

Hecate's judgement of what the modules bring back: whether a result is any use, whether two of them contradict each other, and what of
the goal is still uncovered. It works without a language model, so it never lets a result through because a model was in a good mood.

## grade

```python
grade(response: Optional[dict], topic: str='', about: bool=False, strength: str='') -> tuple[float, str]
```

How much use a result is.

**Arguments**

- `response` (`Optional[dict]`): What the module answered.
- `topic` (`str`): The subject. Defaults to ``''``.
- `about` (`bool`): Whether the answer has to be about the subject. Defaults to ``False``.
- `strength` (`str`): What was asked for. Defaults to ``''``.

**Returns**

- `tuple[float, str]`: 0 to 1, and why it isn't more.

## _short

```python
_short(text: str) -> str
```

The first sentence of an apology.

**Arguments**

- `text` (`str`): The answer.

**Returns**

- `str`: At most 120 characters.

## _figures

```python
_figures(text: str) -> list[tuple[float, str, set, str]]
```

The figures with units in a text, with the words around them.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[tuple[float, str, set, str]]`: Value, unit, words and sentence.

## clashes

```python
clashes(rows: list[tuple[str, str]]) -> list[dict]
```

Where two sources give different figures for the same thing.

**Arguments**

- `rows` (`list[tuple[str, str]]`): Who said it and the text.

**Returns**

- `list[dict]`: ``a`` and ``b`` (who), ``first`` and ``second`` (their sentences), ``about`` (the words they share).
