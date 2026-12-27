# modules/demeter/kitchen_skills.py

[Source](../../../../modules/demeter/kitchen_skills.py) · [Index](../../README.md)

What a cook knows by heart: what to use instead, how much a cup weighs, how long it cooks, how long it keeps, whether it is
still safe, and how to save a dish that went wrong.

Temperatures and storage times follow the USDA (Safe Minimum Internal Temperature Chart, FoodKeeper); rice follows the UK Food
Standards Agency, which is stricter.

## swaps

```python
swaps(name: str, avoid: Iterable[str], prefs: dict) -> list[str]
```

What can stand in for an ingredient.

**Arguments**

- `name` (`str`): The ingredient.
- `avoid` (`Iterable[str]`): Allergies.
- `prefs` (`dict`): Your way of eating.

**Returns**

- `list[str]`: Those that suit you, best first.

## substitute

```python
substitute(de: Any, text: str, m: dict) -> tuple[str, dict]
```

What to use instead of an ingredient, without what you can't eat.

Say, for example: "substitute for eggs in a cake".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the ingredient.

**Returns**

- `tuple[str, dict]`: The choices with amounts.

**Raises**

- `ValueError`: When nothing is known.

## convert

```python
convert(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Cups to grams for one ingredient, oven temperatures for a fan oven or air fryer, and cake tins of another size.

Say, for example: "how many grams is 2 cups of flour".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): The parts of it.

**Returns**

- `tuple[str, dict]`: The figure.

**Raises**

- `ValueError`: When the ingredient has no known weight.

## food_safety

```python
food_safety(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether food is still safe, how long it keeps, and how hot it must get inside.

Say, for example: "is chicken left out for 3 hours safe".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): The parts of it.

**Returns**

- `tuple[str, dict]`: The answer with its reason.

**Raises**

- `ValueError`: When the food isn't in the tables.

## cooking_time

```python
cooking_time(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Whistles, minutes, soaking and water for rice, pulses, vegetables and meat, and minutes for eggs.

Say, for example: "how many whistles for rajma".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the food or ``egg``.

**Returns**

- `tuple[str, dict]`: The figures.

**Raises**

- `ValueError`: When the food isn't in the table.

## rescue

```python
rescue(de: Any, text: str, m: dict) -> tuple[str, dict]
```

How to save a dish that is too salty, too hot, burnt, thin, curdled and so on.

Say, for example: "my curry is too salty".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` what is wrong.

**Returns**

- `tuple[str, dict]`: What to do.

**Raises**

- `ValueError`: When the trouble isn't known.

## live_dish

```python
live_dish(m: dict) -> bool
```

Whether a complaint is about food, so that "my laptop is hot" stays with Tethys.

**Arguments**

- `m` (`dict`): ``d`` the subject.

**Returns**

- `bool`: True if so.

## dough

```python
dough(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Flour, water, salt, yeast and oil for a number of pizzas, loaves or rotis, by baker's percentages.

Say, for example: "dough for 4 pizzas at 65% hydration".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` the kind, ``n`` how many, ``h`` the water in percent of the flour.

**Returns**

- `tuple[str, dict]`: The weights.

**Raises**

- `ValueError`: When the kind isn't known or the water is out of range.

## in_season

```python
in_season(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Fruit and vegetables that are fresh and cheap in India in a month.

Say, for example: "what vegetables are in season".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``mo`` the month. Optional.

**Returns**

- `tuple[str, dict]`: The list.
