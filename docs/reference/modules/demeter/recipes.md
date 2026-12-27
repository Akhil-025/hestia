# modules/demeter/recipes.py

[Source](../../../../modules/demeter/recipes.py) · [Index](../../README.md)

Recipes: the built-in ones, your own, those of TheMealDB and those on a web page, all in one shape::

    {"title", "serves", "minutes", "tags", "items": ["200 g toor dal", ...], "steps": [...], "source", ...}

``source`` is ``basic``, ``mine``, ``mealdb`` or ``idea`` (made up by the language model and never cooked by anybody).

## _tidy

```python
_tidy(t: str) -> str
```

A title for comparing.

**Arguments**

- `t` (`str`): The title.

**Returns**

- `str`: Lower case, letters only.

## basics

```python
basics() -> tuple[dict, ...]
```

The built-in recipes.

**Returns**

- `tuple[dict, ...]`: They, in the order of the file.

## rows

```python
rows(r: dict, serves: Optional[float]=None) -> list[dict]
```

The ingredients, read and scaled.

**Arguments**

- `r` (`dict`): The recipe.
- `serves` (`Optional[float]`): For how many; as written when omitted. Optional.

**Returns**

- `list[dict]`: As ``foods.ingredient`` gives them, plus ``said``, the line for this many.

## from_text

```python
from_text(text: str) -> dict
```

Read a recipe that was pasted.

**Arguments**

- `text` (`str`): A title, ingredients and steps, one a line. Headings such as "Ingredients" and "Method" help but aren't needed.

**Returns**

- `dict`: The recipe.

**Raises**

- `ValueError`: When it has no ingredients or no steps.

## _meal

```python
_meal(d: dict) -> dict
```

A dish of TheMealDB in our shape.

**Arguments**

- `d` (`dict`): Its record.

**Returns**

- `dict`: The recipe.

## mealdb

```python
mealdb(words: str) -> list[dict]
```

Dishes of TheMealDB with a word in their name.

**Arguments**

- `words` (`str`): The words.

**Returns**

- `list[dict]`: Recipes.

## mealdb_with

```python
mealdb_with(ingredient: str) -> list[str]
```

Names of dishes of TheMealDB with an ingredient.

**Arguments**

- `ingredient` (`str`): One ingredient, in English.

**Returns**

- `list[str]`: The names.

## best

```python
best(words: str, among: Any) -> Optional[dict]
```

The recipe a name means.

**Arguments**

- `words` (`str`): Such as "dal tadka" or "daal tarka".
- `among` (`Any`): Recipes.

**Returns**

- `Optional[dict]`: The closest, or None.

## against

```python
against(r: dict, prefs: dict) -> str
```

The first ingredient that your way of eating rules out.

**Arguments**

- `r` (`dict`): The recipe.
- `prefs` (`dict`): ``diets`` and ``dislikes``.

**Returns**

- `str`: The ingredient, or "".

## fits

```python
fits(r: dict, prefs: dict, slot: str='') -> bool
```

Whether a recipe suits you and a time of day.

**Arguments**

- `r` (`dict`): The recipe.
- `prefs` (`dict`): Your preferences.
- `slot` (`str`): ``breakfast``, ``lunch`` or ``dinner``. Defaults to ``''``.

**Returns**

- `bool`: True if so.

## main_of

```python
main_of(r: dict) -> str
```

The ingredient that gives a dish its character.

**Arguments**

- `r` (`dict`): The recipe.

**Returns**

- `str`: The name of its heaviest ingredient that isn't water, onion, tomato or potato.

## minutes_of

```python
minutes_of(r: dict) -> int
```

How long a recipe takes.

**Arguments**

- `r` (`dict`): The recipe.

**Returns**

- `int`: Minutes; an estimate from the steps when it isn't written.

## times

```python
times(step: str) -> list[tuple[str, float]]
```

The times named in a step.

**Arguments**

- `step` (`str`): Its text.

**Returns**

- `list[tuple[str, float]]`: As written, and in seconds.
