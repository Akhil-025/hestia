# modules/demeter/pantry_skills.py

[Source](../../../../modules/demeter/pantry_skills.py) · [Index](../../README.md)

What is in the kitchen and what has to be bought: the pantry with dates, leftovers, and the shopping list by shelf.

## split

```python
split(text: str) -> list[str]
```

The things in a sentence.

**Arguments**

- `text` (`str`): Such as "2 kg rice, 12 eggs and milk".

**Returns**

- `list[str]`: One each.

## _edible

```python
_edible(m: dict) -> bool
```

Whether what was bought is food, so that "I bought a car" stays with the others.

**Arguments**

- `m` (`dict`): ``w``.

**Returns**

- `bool`: True when every part names a known food.

## said

```python
said(r: dict) -> str
```

A pantry record in words.

**Arguments**

- `r` (`dict`): The record.

**Returns**

- `str`: "2 kg rice".

## pantry_add

```python
pantry_add(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Put food into the pantry, with the date it should be eaten by.

Say, for example: "add 2 kg rice, 12 eggs and 1 litre milk to my pantry".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``any`` or ``w`` the things, ``d`` a date, ``b`` a barcode.

**Returns**

- `tuple[str, dict]`: What was noted.

**Raises**

- `ValueError`: When the date or the barcode can't be read.

## pantry_show

```python
pantry_show(de: Any, text: str, m: dict) -> tuple[str, dict]
```

What is in the pantry, or whether something is there.

Say, for example: "what's in my pantry".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` one food. Optional.

**Returns**

- `tuple[str, dict]`: The list.

## pantry_use

```python
pantry_use(de: Any, text: str, m: dict) -> Any
```

Take food out of the pantry; what is used up can go on the shopping list.

Say, for example: "we're out of milk".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): The things, ``part`` when only some was used, ``all`` to empty it.

**Returns**

- `Any`: What changed, or a question.

**Raises**

- `ValueError`: When none of it is there.

## expiring

```python
expiring(de: Any, text: str, m: dict) -> tuple[str, dict]
```

What should be eaten first, and what is past its date.

Say, for example: "what should I use up first".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## leftovers

```python
leftovers(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep cooked leftovers with a date, or turn them into something else.

Say, for example: "I have 2 portions of dal left over".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` what is left, ``n`` how many portions, ``q`` to ask for ideas.

**Returns**

- `tuple[str, dict]`: What was noted, or the ideas.

## _want

```python
_want(de: Any, line: str) -> Optional[int]
```

Put something on the shopping list, unless it is there.

**Arguments**

- `de` (`Any`): Demeter.
- `line` (`str`): Such as "2 l milk".

**Returns**

- `Optional[int]`: Its number, or None when it was there.

## shopping_add

```python
shopping_add(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Put things on the shopping list.

Say, for example: "add bread and curd to my shopping list".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` or ``f`` the things, or "what I need for" a dish.

**Returns**

- `tuple[str, dict]`: What is new on it.

**Raises**

- `ValueError`: When nothing is named.

## shopping_words

```python
shopping_words(rows: list[dict]) -> str
```

The list by shelf.

**Arguments**

- `rows` (`list[dict]`): Its records.

**Returns**

- `str`: One line a shelf.

## shopping_show

```python
shopping_show(de: Any, text: str, m: dict) -> tuple[str, dict]
```

The shopping list, ordered by shelf.

Say, for example: "show my shopping list".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## shopping_done

```python
shopping_done(de: Any, text: str, m: dict) -> Any
```

Tick things off: what was bought goes into the pantry.

Say, for example: "tick milk off my shopping list".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``all``, ``w`` or ``clear``.

**Returns**

- `Any`: What changed, or a question.

**Raises**

- `ValueError`: When it isn't on the list.

## buy

```python
buy(de: Any, rows: list[dict]) -> None
```

Move things from the list into the pantry.

**Arguments**

- `de` (`Any`): Demeter.
- `rows` (`list[dict]`): Records of the list.

## rows_for

```python
rows_for(de: Any, dishes: list[tuple[dict, float]]) -> list[str]
```

What has to be bought for several dishes together.

**Arguments**

- `de` (`Any`): Demeter.
- `dishes` (`list[tuple[dict, float]]`): Recipes, each with for how many.

**Returns**

- `list[str]`: Lines for the list, with what is at home taken off.
