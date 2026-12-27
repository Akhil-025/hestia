# modules/ares/skills.py

[Source](../../../../modules/ares/skills.py) · [Index](../../README.md)

Ares's decision mathematics: what an option is worth to someone who dislikes risk and what better information would be
worth, weights from comparisons in pairs, updating a belief on evidence, and choices that depend on someone else's.
Everything is worked out from your own numbers; no language model is involved.

## _money

```python
_money(x: float) -> str
```

An amount in short words.

**Arguments**

- `x` (`float`): The amount.

**Returns**

- `str`: With lakh and crore for large ones.

## parse_options

```python
parse_options(text: str) -> dict[str, list[tuple[float, float]]]
```

Read "launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait: gain 3 lakh".

**Arguments**

- `text` (`str`): Options separated by semicolons or lines.

**Returns**

- `dict[str, list[tuple[float, float]]]`: Option -> chance and value of each outcome.

**Raises**

- `ValueError`: If chances don't add up or an outcome has no value.

## equivalent

```python
equivalent(rows: list[tuple[float, float]], tolerance: float) -> float
```

The sure amount that is worth as much as a gamble to someone cautious (exponential utility).

**Arguments**

- `rows` (`list[tuple[float, float]]`): Chance and value.
- `tolerance` (`float`): Risk tolerance: about the amount you would stake on an even chance to win it or lose half of it.

**Returns**

- `float`: The sure amount.

## decision_value

```python
decision_value(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Expected value, worth after risk, and what knowing the outcome first would be worth.

Say, for example: "value these options: launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait:
gain 3 lakh".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the options.

**Returns**

- `tuple[str, dict]`: The comparison.

## _flip

```python
_flip(opts: dict[str, list[tuple[float, float]]], best: str, tol: float) -> str
```

How wrong a chance may be before the choice changes.

**Arguments**

- `opts` (`dict[str, list[tuple[float, float]]]`): The options.
- `best` (`str`): The preferred one.
- `tol` (`float`): Risk tolerance.

**Returns**

- `str`: A sentence, or empty.

## pairwise

```python
pairwise(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Weights from "price is 3 times as important as quality", with a check that the answers fit together.

Say, for example: "rank my priorities: salary is 3 times as important as location, location is
twice as important as title".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the comparisons.

**Returns**

- `tuple[str, dict]`: The weights and any contradiction.

## update_belief

```python
update_belief(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

How sure to be after evidence.

Say, for example: "update my belief: I was 1% sure it is cracked; if it is, the test shows it
90% of the time, if not, 9%".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``q``: how sure you were, and how likely the evidence is if you are right and if you are wrong.

**Returns**

- `tuple[str, dict]`: The new belief.

## equilibria

```python
equilibria(a: np.ndarray, b: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[np.ndarray, np.ndarray]]]
```

Stable outcomes of a two-sided choice.

**Arguments**

- `a` (`np.ndarray`): Your payoffs, your choices by theirs.
- `b` (`np.ndarray`): Their payoffs, the same way round.

**Returns**

- `tuple[list[tuple[int, int]], list[tuple[np.ndarray, np.ndarray]]]`: Pure ones, and mixed ones as chances for each side.

## game

```python
game(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

The stable outcomes when the result depends on both sides, written as "I cut, they cut: 2, 2".

Say, for example: "game theory: I cut, they cut: 2, 2; I cut, they hold: 5, 1; I hold, they cut:
1, 5; I hold, they hold: 4, 4".

**Arguments**

- `ar` (`Any`): Ares.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, the outcomes with my value and theirs.

**Returns**

- `tuple[str, dict]`: Advice and the reasoning.
