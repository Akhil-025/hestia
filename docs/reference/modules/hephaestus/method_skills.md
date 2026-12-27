# modules/hephaestus/method_skills.py

[Source](../../../../modules/hephaestus/method_skills.py) · [Index](../../README.md)

Methods around a design: plans for experiments and what they show, how long parts last, and what can fail.

## orthogonal

```python
orthogonal(p: int, k: int) -> np.ndarray
```

An orthogonal array with p levels (a prime) in p to the k runs: the arrays Taguchi made popular.

**Arguments**

- `p` (`int`): Levels.
- `k` (`int`): Its size: 2 for L4 and L9, 3 for L8 and L27.

**Returns**

- `np.ndarray`: Runs × columns, levels from 0.

## experiment_plan

```python
experiment_plan(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The fewest runs that still separate the effects of several factors, as a table to fill in.

Say, for example: "make a taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "make a taguchi plan for speed 100 200 300; feed 0.1 0.2 0.3; depth 1 2 3".
- `m` (`dict`): ``f`` lists the factors.

**Returns**

- `tuple[str, dict]`: The fewest runs that still separate the effects of several factors, as a
  table to fill in.

**Raises**

- `ValueError`: When the factors can't be read or need too many runs.

## experiment_result

```python
experiment_result(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Which factor matters, how much, and the best setting.

Say, for example: "evaluate the experiments in plan.xlsx, smaller is better".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "evaluate the experiments in plan.xlsx, smaller is better".
- `m` (`dict`): ``f`` names the table.

**Returns**

- `tuple[str, dict]`: Effects in the order of their weight.

**Raises**

- `ValueError`: When results are missing.

## reliability

```python
reliability(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

How long parts last, from the lives of some of them; those still running count too (written 400+).

Say, for example: "weibull of 120, 190, 230, 310, 400+ hours".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "weibull of 120, 190, 230, 310, 400+ hours".
- `m` (`dict`): ``d`` holds the lives.

**Returns**

- `tuple[str, dict]`: Shape, typical life, early failures and the picture.

**Raises**

- `ValueError`: When there are too few failures.

## fmea

```python
fmea(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A failure mode table with usual failures filled in and risk numbers that calculate themselves.

Say, for example: "make an fmea for a pump with bearing, seal and motor".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "make an fmea for a drone with fuel cell stack, battery, motor and propeller".
- `m` (`dict`): ``w`` names the thing and its parts.

**Returns**

- `tuple[str, dict]`: The table and the worst rows.

**Raises**

- `ValueError`: When I know none of the parts.

## _parts

```python
_parts(words: str) -> list[str]
```

The parts in some words for which failures are known.

**Arguments**

- `words` (`str`): Such as "a pump with bearing and seal".

**Returns**

- `list[str]`: Their names, each once.
