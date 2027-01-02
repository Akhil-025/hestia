# modules/ares/criteria_skills.py

[Source](../../../../modules/ares/criteria_skills.py) · [Index](../../README.md)

Comparing things on several criteria with weights by their real numbers, such as job offers or universities (the decision matrix in
``matrix.py`` takes marks from 0 to 10), in two ways at once: the weighted sum and TOPSIS,
which looks for the option nearest to the best and furthest from the worst of everything. Then it tries how firm the winner is.

## values

```python
values(text: str) -> dict[str, float]
```

Criteria with a number each.

**Arguments**

- `text` (`str`): "salary 12 lakh, commute 40 min, growth 8/10".

**Returns**

- `dict[str, float]`: By name, in lower case.

## read

```python
read(text: str) -> tuple[dict[str, dict[str, float]], dict[str, float], set[str], set[str]]
```

Options, weights and directions in a sentence.

**Arguments**

- `text` (`str`): "A: salary 12, commute 40; B: salary 15, commute 90; weights: salary 3, commute 1; less commute is better".

**Returns**

- `tuple[dict[str, dict[str, float]], dict[str, float], set[str], set[str]]`: Options with their values, weights, and the criteria of which you want less or more.

## topsis

```python
topsis(x: np.ndarray, w: np.ndarray, up: np.ndarray) -> np.ndarray
```

How near each option is to the best of everything, against the worst.

**Arguments**

- `x` (`np.ndarray`): Options in rows, criteria in columns.
- `w` (`np.ndarray`): Weights that add up to 1.
- `up` (`np.ndarray`): Whether more is better, for each criterion.

**Returns**

- `np.ndarray`: From 0 to 1 for each option.

## weighted

```python
weighted(x: np.ndarray, w: np.ndarray, up: np.ndarray) -> np.ndarray
```

The weighted sum, with each criterion stretched from its worst (0) to its best (1).

**Arguments**

- `x` (`np.ndarray`): Options in rows, criteria in columns.
- `w` (`np.ndarray`): Weights that add up to 1.
- `up` (`np.ndarray`): Whether more is better.

**Returns**

- `np.ndarray`: From 0 to 1 for each option.

## firm

```python
firm(x: np.ndarray, w: np.ndarray, up: np.ndarray, runs: int=4000) -> tuple[np.ndarray, list[Optional[float]]]
```

How often each option wins when the weights are only roughly right, and what it takes to turn the result.

**Arguments**

- `x` (`np.ndarray`): Options in rows, criteria in columns.
- `w` (`np.ndarray`): Weights that add up to 1.
- `up` (`np.ndarray`): Whether more is better.
- `runs` (`int`): How many sets of weights to try. Defaults to ``4000``.

**Returns**

- `tuple[np.ndarray, list[Optional[float]]]`: Share of wins for each option with weights up to half more or less, and for each criterion the nearest share of the weight at which another option wins (None when none does).

## compare

```python
compare(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Compare options on several criteria with weights, and say how firm the winner is.

Say, for example: "compare job offers: Pune: salary 12, commute 40; Chennai: salary 15, commute 90; weights: salary 3, commute 1".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): "compare job offers: Pune: salary 12, commute 40; Chennai: salary 15, commute 90; weights: salary 3, commute 1".
- `m` (`dict`): ``q`` holds the options.

**Returns**

- `tuple[str, dict]`: The ranking; or how to give the numbers when there are none yet.

**Raises**

- `ValueError`: When the options don't have the same criteria.
