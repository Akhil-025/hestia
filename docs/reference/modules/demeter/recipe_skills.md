# modules/demeter/recipe_skills.py

[Source](../../../../modules/demeter/recipe_skills.py) · [Index](../../README.md)

Finding, showing, saving and inventing recipes, and what can be cooked with what is there. Every suggestion has been to Apollo.

## people

```python
people(de: Any, m: dict) -> float
```

For how many.

**Arguments**

- `de` (`Any`): Demeter.
- `m` (`dict`): ``n``. Optional.

**Returns**

- `float`: The number, between 1 and 60.

## refuse

```python
refuse(de: Any, r: dict, a: Optional[dict]) -> None
```

Stop at a dish that holds something you're allergic to.

**Arguments**

- `de` (`Any`): Demeter.
- `r` (`dict`): The recipe.
- `a` (`Optional[dict]`): Apollo's findings.

**Raises**

- `ValueError`: When there is such a thing in it.

## _swap

```python
_swap(name: str, avoid: list[str], prefs: dict) -> str
```

A safe replacement.

**Arguments**

- `name` (`str`): The ingredient.
- `avoid` (`list[str]`): Allergies.
- `prefs` (`dict`): Your preferences.

**Returns**

- `str`: The first that fits, or "".

## show

```python
show(de: Any, r: dict, n: float, a: Optional[dict]) -> str
```

A whole recipe in words.

**Arguments**

- `de` (`Any`): Demeter.
- `r` (`dict`): The recipe.
- `n` (`float`): For how many.
- `a` (`Optional[dict]`): Apollo's findings.

**Returns**

- `str`: The text.

## _dish

```python
_dish(m: dict) -> bool
```

Whether a loose question is about a dish that is known here.

**Arguments**

- `m` (`dict`): ``d``.

**Returns**

- `bool`: True if so.

## recipe_show

```python
recipe_show(de: Any, text: str, m: dict) -> tuple[str, dict]
```

A recipe with amounts for your number of people, its nutrients, and what Apollo says.

Say, for example: "recipe for dal tadka for 4".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dish, ``n`` for how many.

**Returns**

- `tuple[str, dict]`: A recipe with amounts for your number of people, its nutrients, and what
  Apollo says.

**Raises**

- `ValueError`: When it can't be found.

## recipe_find

```python
recipe_find(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Recipes with an ingredient or of a kind, without anything you can't eat.

Say, for example: "find a recipe with spinach".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` ingredients or a dish, ``tag`` the kind.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: When nothing fits.

## recipe_save

```python
recipe_save(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a recipe: from a web page, from pasted text, or the one just shown.

Say, for example: "save the recipe from https://example.com/butter-chicken".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` an address, ``t`` the text.

**Returns**

- `tuple[str, dict]`: What was kept.

**Raises**

- `ValueError`: When there is no recipe in it.

## recipe_list

```python
recipe_list(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Your recipes and the built-in ones.

Say, for example: "show my recipes".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The names.

## recipe_rate

```python
recipe_rate(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Stars and a note for a recipe; meal plans prefer what you liked.

Say, for example: "rate dal tadka 5 stars: less salt".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dish, ``s`` stars, ``c`` a note.

**Returns**

- `tuple[str, dict]`: A confirmation.

## recipe_delete

```python
recipe_delete(de: Any, text: str, m: dict) -> Any
```

Delete one of your recipes, after a yes.

Say, for example: "delete my lemon pasta recipe".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dish.

**Returns**

- `Any`: A question, then what was deleted.

**Raises**

- `ValueError`: When you have none of that name.

## what_to_cook

```python
what_to_cook(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Dishes for what is there, what runs out first on top, checked by Apollo.

Say, for example: "what can I cook for dinner".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` ingredients, ``slot`` the meal, ``t`` the most minutes.

**Returns**

- `tuple[str, dict]`: The suggestions.

**Raises**

- `ValueError`: When nothing fits.

## recipe_invent

```python
recipe_invent(de: Any, text: str, m: dict) -> tuple[str, dict]
```

A new dish from what you have, made up by the local language model and checked before you see it.

Say, for example: "invent a dish with paneer and spinach".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the ingredients, ``style`` the kind.

**Returns**

- `tuple[str, dict]`: A new dish from what you have, made up by the local language model and
  checked before you see it.

**Raises**

- `ValueError`: Without a language model, without ingredients, or when what it makes up doesn't pass.

## _checked

```python
_checked(raw: str, n: int) -> Optional[dict]
```

Read what the language model made up, and refuse what can't be right.

**Arguments**

- `raw` (`str`): Its answer.
- `n` (`int`): For how many it was asked.

**Returns**

- `Optional[dict]`: The recipe, or None.
