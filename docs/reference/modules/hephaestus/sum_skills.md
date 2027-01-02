# modules/hephaestus/sum_skills.py

[Source](../../../../modules/hephaestus/sum_skills.py) · [Index](../../README.md)

Plain sums, spoken or typed: "add 55 plus 60", "what is 15 percent of 2400". They are calculated, never guessed by a language model.

## _number

```python
_number(text: str) -> float
```

A number in digits or words.

**Arguments**

- `text` (`str`): Such as "2,400" or "twenty five".

**Returns**

- `float`: The number.

**Raises**

- `ValueError`: When it is none.

## _value

```python
_value(node: ast.AST) -> float
```

Work out a sum that holds nothing but numbers and the four operations.

**Arguments**

- `node` (`ast.AST`): The sum.

**Returns**

- `float`: Its value.

**Raises**

- `ValueError`: When it holds something else, or a division by zero.

## _shown

```python
_shown(x: float) -> str
```

A result as people write it.

**Arguments**

- `x` (`float`): The number.

**Returns**

- `str`: Without needless decimals.

## add_up

```python
add_up(he: Any, text: str, m: dict) -> tuple[str, dict]
```

A plain sum or a percentage.

Say, for example: "what is 15 percent of 2400".

**Arguments**

- `he` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` and ``of`` for a percentage, ``verb``, ``a`` and ``b``, or ``sum``.

**Returns**

- `tuple[str, dict]`: The result.

## _plain

```python
_plain(said: str) -> Optional[str]
```

A spoken sum as signs and digits.

**Arguments**

- `said` (`str`): Such as "twelve times 3 minus 1".

**Returns**

- `Optional[str]`: Such as "12.0 * 3.0 - 1.0"; None for something that only looks like a sum, such as a date or "5 by 7".
