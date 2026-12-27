# modules/metis/api_skills.py

[Source](../../../../modules/metis/api_skills.py) · [Index](../../README.md)

Words and pictures from public services: what a word means, other words for it, a quick translation and photos that may be used.

## define

```python
define(me: Any, text: str, m: dict) -> tuple[str, dict]
```

What an English word means and how it is said.

Say, for example: "define torque".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is the word.

**Returns**

- `tuple[str, dict]`: Its meanings.

**Raises**

- `ValueError`: When it isn't in the dictionary.

## other_words

```python
other_words(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Words that mean the same or the opposite.

Say, for example: "synonyms for robust".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is which, ``w`` the word.

**Returns**

- `tuple[str, dict]`: Words that mean the same or the opposite.

**Raises**

- `ValueError`: When there is none.

## quick_translation

```python
quick_translation(me: Any, text: str, m: dict) -> tuple[str, dict]
```

A short sentence in another language, from an online translation memory.

Say, for example: "quick translation of good morning into Hindi".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the sentence, ``a`` and ``b`` the languages.

**Returns**

- `tuple[str, dict]`: A short sentence in another language, from an online translation memory.

**Raises**

- `ValueError`: When it is too long or fails.

## free_photo

```python
free_photo(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Photos you may use in a report or on a website, with who made them.

Say, for example: "find a free photo of a wind turbine".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is what should be on it.

**Returns**

- `tuple[str, dict]`: Photos with their licence.

**Raises**

- `ValueError`: When there is none.
