# core/food_safety.py

[Source](../../../core/food_safety.py) · [Index](../README.md)

Keeps food you're allergic to out of what Hestia suggests.

You tell Hestia about an allergy in passing ("I'm allergic to peanuts") or add it to your medical file. Dishes come
from a public recipe list or a language model, neither of which knows. So every food suggestion is checked against the
words here before you see it. A dish's name doesn't list everything in it: this removes what is certain, and the reply
still tells you to check the rest.

## allergens

```python
allergens(statements: Iterable[str]) -> set[str]
```

What you are allergic to, from what you told Hestia.

**Arguments**

- `statements` (`Iterable[str]`): Facts and notes, one each, such as ``"user_is_allergic_to_peanuts: yes"``.

**Returns**

- `set[str]`: Family names such as ``"peanut"``, or the word itself for anything without a family.

## contains

```python
contains(text: str, avoid: Iterable[str]) -> str
```

The first word in a dish or description that names something to avoid.

**Arguments**

- `text` (`str`): The dish.
- `avoid` (`Iterable[str]`): From ``allergens``.

**Returns**

- `str`: The word, or "" when none is there.

## yours

```python
yours(queries: Any) -> set[str]
```

Your allergies, asked of memory and of the medical file.

**Arguments**

- `queries` (`Any`): A module's query port.

**Returns**

- `set[str]`: From ``allergens``; empty when nothing is known.
