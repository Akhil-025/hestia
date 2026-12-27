# modules/ares/matrix.py

[Source](../../../../modules/ares/matrix.py) · [Index](../../README.md)

modules/ares/matrix.py - a weighted decision matrix with "what would change the answer"

You give the options, the criteria with weights and your own score for each option on each criterion; no language
model is involved, so every number in the answer is one you supplied or arithmetic on them. Beyond the ranking it
works out how robust the winner is: for each criterion, how much its weight would have to change for the
runner-up to win, and whether a single score could flip it.

Text it understands (one criterion per clause, separated by ";" or new lines or "."):

    salary: A 8, B 6 (weight 3); growth: A 5, B 9 (weight 2); commute: A 7, B 4
    cost x2: flat 6, house 8; space: flat 5, house 9

Scores are 0-10. A missing weight is 1.

## _num

```python
_num(x: float) -> str
```

Write a number without needless zeros.

**Arguments**

- `x` (`float`): The value.

**Returns**

- `str`: A number without needless zeros.

## MatrixInputError

```python
class MatrixInputError(ValueError)
```

The options, criteria or scores can't form a matrix (the message says what's missing).

## Matrix

```python
class Matrix
```

Matrix record.

### Matrix.validate

```python
validate() -> None
```

Refuse a table with too few options, missing scores or impossible ones.

**Raises**

- `MatrixInputError`: If ``not 0 <= v <= 10``.

### Matrix.total

```python
total(option: str, weights: Optional[dict[str, float]]=None) -> float
```

The weighted score of an option.

**Arguments**

- `option` (`str`): The name of the option.
- `weights` (`Optional[dict[str, float]]`): How much each part counts. Optional.

**Returns**

- `float`: The weighted score of an option.

## Flip

```python
class Flip
```

Flip record.

### Flip.describe

```python
describe(runner_up: str) -> str
```

Say how much a score must change to make another option win.

**Arguments**

- `runner_up` (`str`): The second-best option.

**Returns**

- `str`: The text.

## Result

```python
class Result
```

Result record.

### Result.winner

```python
winner() -> str
```

The best option.

**Returns**

- `str`: The best option.

### Result.runner_up

```python
runner_up() -> str
```

The second-best option.

**Returns**

- `str`: The second-best option.

### Result.summary

```python
summary() -> str
```

Say who wins, by how much, and whether that is a real difference.

**Returns**

- `str`: The finished text.

## analyse

```python
analyse(m: Matrix) -> Result
```

Rank the options, and find out how little would have to change for another winner.

**Arguments**

- `m` (`Matrix`): The table of options and criteria.

**Returns**

- `Result`: The ``Result``.

## parse_text

```python
parse_text(text: str, options_hint: Optional[list[str]]=None) -> Matrix
```

Build a Matrix from "criterion: option score, option score (weight N); ..." text.

**Arguments**

- `text` (`str`): The text to work on.
- `options_hint` (`Optional[list[str]]`): The options that were read already. Optional.

**Returns**

- `Matrix`: The parsed text.

## _match_option

```python
_match_option(name: str, known: list[str]) -> str
```

Match a name to one that was already used, also when it is shortened.

**Arguments**

- `name` (`str`): Name to use.
- `known` (`list[str]`): The options you named.

**Returns**

- `str`: The text.

## from_entities

```python
from_entities(entities: dict) -> Optional[Matrix]
```

{"options": [...], "criteria": {name: weight}, "scores": {option: {criterion: score}}} as the NLU may give it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[Matrix]`: The ``Matrix``. None if ``not isinstance(crit, dict) or not
  isinstance(scores, dict)``.

**Raises**

- `MatrixInputError`: When the wrapped operation fails.
