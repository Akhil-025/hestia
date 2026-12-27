# core/foods.py

[Source](../../../core/foods.py) · [Index](../README.md)

What the modules know about ingredients: names (English and Hindi), weights of a cup and a piece, how long they keep, what they
are (meat, dairy, grown underground ...), and their nutrients. Demeter cooks with it, Apollo judges with it.

Nutrients are for 100 g of the raw ingredient, rounded from USDA FoodData Central and IFCT 2017. They are good for comparing
dishes, not for treating an illness.

## Food

```python
class Food
```

One ingredient.

## food

```python
food(name: str) -> Optional[Food]
```

The ingredient behind some words.

**Arguments**

- `name` (`str`): Such as "2 finely chopped onions" or "haldi".

**Returns**

- `Optional[Food]`: It, or None when it isn't known.

## number

```python
number(t: str) -> Optional[float]
```

An amount as recipes write it.

**Arguments**

- `t` (`str`): "1 1/2", "½", "2", "a", "half a", "a dozen".

**Returns**

- `Optional[float]`: An amount as recipes write it.

## ingredient

```python
ingredient(line: str) -> dict
```

Read one line of a recipe or a shopping list.

**Arguments**

- `line` (`str`): Such as "1 1/2 cups rice, washed".

**Returns**

- `dict`: ``amount`` (or None), ``unit``, ``name`` as written, ``note``, ``food`` (the known name or "") and ``grams`` (or None).

## _read

```python
_read(line: str) -> dict
```

Read one line of a recipe or a shopping list.

**Arguments**

- `line` (`str`): Such as "1 1/2 cups rice, washed".

**Returns**

- `dict`: ``amount`` (or None), ``unit``, ``name`` as written, ``note``, ``food`` (the known name or "") and ``grams`` (or None).

## grams

```python
grams(amount: float, unit: str, f: Optional[Food]) -> Optional[float]
```

The weight of an amount.

**Arguments**

- `amount` (`float`): How much.
- `unit` (`str`): A unit, a word such as "pinch", or "" for pieces.
- `f` (`Optional[Food]`): The ingredient, for its density or the weight of a piece.

**Returns**

- `Optional[float]`: Grams, or None when it can't be told.

## nutrients

```python
nutrients(rows: list[dict]) -> dict
```

What some ingredients hold together.

**Arguments**

- `rows` (`list[dict]`): Each with ``food`` and ``grams``.

**Returns**

- `dict`: The ``NUTRIENTS``, and ``unknown``: names that couldn't be counted.

## is_name

```python
is_name(words: str) -> bool
```

Whether some words are the name of an ingredient and nothing more.

**Arguments**

- `words` (`str`): Such as "salt" or "chopped onions".

**Returns**

- `bool`: False for "water did we use this week".

## counted

```python
counted(name: str, amount: Optional[float]) -> str
```

A name in the singular or plural that goes with a count.

**Arguments**

- `name` (`str`): Such as "green chilli, slit".
- `amount` (`Optional[float]`): How many.

**Returns**

- `str`: "green chillies, slit" for 2.

## shown

```python
shown(amount: Optional[float], unit: str='') -> str
```

An amount as a cook reads it.

**Arguments**

- `amount` (`Optional[float]`): How much.
- `unit` (`str`): Its unit. Defaults to ``''``.

**Returns**

- `str`: "1½ cups", "750 g", "1.2 kg".
