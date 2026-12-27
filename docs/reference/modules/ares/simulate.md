# modules/ares/simulate.py

[Source](../../../../modules/ares/simulate.py) · [Index](../../README.md)

Lightweight Monte Carlo for numeric decisions.

Deliberately LLM-free: every number in the output comes from numbers the
user supplied, so there is nothing for a small local model to invent.

Two ways to describe an option:

  scenarios   a list of {probability, value} pairs ("60% chance of 10 lakh,
              40% chance of losing 2 lakh"). Probabilities may be given as
              fractions (0.6) or percents (60).
  range       low / likely / high, sampled from a triangular distribution
              ("between 50k and 200k, most likely 100k").

An optional fixed `cost` is subtracted from every outcome.

## SimulationInputError

```python
class SimulationInputError(ValueError)
```

Bad or missing numbers; the message is safe to show the user.

## parse_amount

```python
parse_amount(value) -> float
```

'2 lakh', '₹1,50,000', '75k', '-3m', 1200 -> float. Raises SimulationInputError.

**Arguments**

- `value`: The value to work on.

**Returns**

- `float`: The parsed amount.

**Raises**

- `SimulationInputError`: If ``suffix not in _SUFFIX``.

## _prob

```python
_prob(value) -> float
```

Read a probability, in percent or as a fraction.

**Arguments**

- `value`: The value to work on.

**Returns**

- `float`: A probability.

**Raises**

- `SimulationInputError`: If ``p < 0``.

## parse_text

```python
parse_text(text: str) -> dict | None
```

Best-effort extraction of one option from free text. Returns an option dict
({"scenarios": [...]} or {"low":..,"likely":..,"high":..}) or None.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict | None`: The parsed text.

## _normalise

```python
_normalise(option: dict) -> dict
```

Validate one option and return {name, kind, scenarios|low/likely/high, cost, notes}.

**Arguments**

- `option` (`dict`): One option as it was read.

**Returns**

- `dict`: The cleaned value.

**Raises**

- `SimulationInputError`: If ``total <= 0`` or ``not isinstance(s, dict)`` or ``p is None or v
  is None``.

## _draw

```python
_draw(opt: dict, rng: random.Random, runs: int) -> list[float]
```

Draw random outcomes of an option.

**Arguments**

- `opt` (`dict`): One option with its possible results.
- `rng` (`random.Random`): Random number generator.
- `runs` (`int`): How often to repeat it.

**Returns**

- `list[float]`: The entries, each a ``float``.

## _expected

```python
_expected(opt: dict) -> float
```

The average outcome of an option.

**Arguments**

- `opt` (`dict`): One option with its possible results.

**Returns**

- `float`: The average outcome of an option.

## _pct

```python
_pct(sorted_vals: list[float], q: float) -> float
```

Read a percentile from sorted values.

**Arguments**

- `sorted_vals` (`list[float]`): The values, the smallest first.
- `q` (`float`): The search query.

**Returns**

- `float`: A percentile from sorted values.

## run

```python
run(options: list[dict], runs: int=DEFAULT_RUNS, seed: int | None=None) -> dict
```

Simulate every option. Raises SimulationInputError on bad input.

**Arguments**

- `options` (`list[dict]`): Settings.
- `runs` (`int`): How often to repeat it. Defaults to ``DEFAULT_RUNS``.
- `seed` (`int | None`): Random seed. Optional.

**Returns**

- `dict`: A dictionary with ``runs``, ``options`` and ``p_top_beats_next``.

**Raises**

- `SimulationInputError`: If ``not options``.

## _fmt

```python
_fmt(x: float) -> str
```

Write a number, with decimals only when it is small.

**Arguments**

- `x` (`float`): The value.

**Returns**

- `str`: The formatted text.

## format_result

```python
format_result(topic: str, result: dict) -> str
```

Write the results of the simulation as text.

**Arguments**

- `topic` (`str`): The subject.
- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted result.
