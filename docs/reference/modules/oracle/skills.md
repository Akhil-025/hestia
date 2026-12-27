# modules/oracle/skills.py

[Source](../../../../modules/oracle/skills.py) · [Index](../../README.md)

The Oracle's deeper foresight: what goes with your good days once weekends and trends are taken out, what has changed
in your life lately, and self-experiments that can tell cause from coincidence.

All three test against chance by shuffling your own data, and correct for looking at many things at once. Health and
spending are used only as far as the Oracle's settings allow.

## _series

```python
_series(orc: Any, days: int=150) -> dict[str, dict[date, float]]
```

Every daily measure the other modules share.

**Arguments**

- `orc` (`Any`): The Oracle.
- `days` (`int`): How far back. Defaults to ``150``.

**Returns**

- `dict[str, dict[date, float]]`: Name -> day -> value. Habits are named ``habit:...`` and are 0 or 1.

## _call

```python
_call(name: str) -> str
```

A measure's name in words.

**Arguments**

- `name` (`str`): The internal name.

**Returns**

- `str`: The name.

## _say

```python
_say(name: str, x: float) -> str
```

A value in words.

**Arguments**

- `name` (`str`): The measure.
- `x` (`float`): The value.

**Returns**

- `str`: Such as "7.2 h".

## _ranks

```python
_ranks(x: np.ndarray) -> np.ndarray
```

Ranks with ties shared.

**Arguments**

- `x` (`np.ndarray`): Values.

**Returns**

- `np.ndarray`: Their ranks.

## real

```python
real(ps: list[float], rate: float=0.05) -> list[bool]
```

Which findings survive when many things are tested at once (Benjamini and Hochberg).

**Arguments**

- `ps` (`list[float]`): P-values.
- `rate` (`float`): Share of false alarms to accept. Defaults to ``0.05``.

**Returns**

- `list[bool]`: One answer for each.

## associate

```python
associate(x: dict[date, float], y: dict[date, float], lag: int, rounds: int=1500, seed: int=3) -> Optional[dict]
```

How one measure goes with another once weekends and slow trends are taken out.

**Arguments**

- `x` (`dict[date, float]`): The possible influence.
- `y` (`dict[date, float]`): The outcome.
- `lag` (`int`): Days from influence to outcome.
- `rounds` (`int`): Shuffles. Defaults to ``1500``.
- `seed` (`int`): Random seed. Defaults to ``3``.

**Returns**

- `Optional[dict]`: ``r``, ``p``, ``n`` and the outcome's mean on ``high`` and ``low`` days; None with fewer than 20 days or no variation.

## _metric

```python
_metric(text: str) -> str
```

The measure some words mean.

**Arguments**

- `text` (`str`): The words.

**Returns**

- `str`: The name, or empty.

## drivers

```python
drivers(orc: Any, text: str, m: dict) -> tuple[str, dict]
```

What goes with a measure, the same day and the day after.

Say, for example: "what drives my mood".

**Arguments**

- `orc` (`Any`): The Oracle.
- `text` (`str`): The request.
- `m` (`dict`): ``y``, the measure.

**Returns**

- `tuple[str, dict]`: The findings, strongest first.

## split

```python
split(values: np.ndarray, rounds: int=1000, seed: int=3) -> Optional[tuple[int, float]]
```

Where a series changes level, if it does.

**Arguments**

- `values` (`np.ndarray`): The series.
- `rounds` (`int`): Shuffles. Defaults to ``1000``.
- `seed` (`int`): Random seed. Defaults to ``3``.

**Returns**

- `Optional[tuple[int, float]]`: The first index of the new level, and the p-value.

## changes

```python
changes(orc: Any, text: str, m: dict) -> tuple[str, dict]
```

Measures that moved to a new level in the last months, and since when.

Say, for example: "what has changed in my life lately".

**Arguments**

- `orc` (`Any`): The Oracle.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The changes, most recent first.

## schedule

```python
schedule(start: date, days: int, seed: int) -> dict[str, int]
```

Random on and off days, one of each in every pair, so that weekends and trends can't favour either.

**Arguments**

- `start` (`date`): The first day.
- `days` (`int`): How long; made even.
- `seed` (`int`): Random seed.

**Returns**

- `dict[str, int]`: ISO day -> 1 or 0.

## outcome

```python
outcome(plan: dict[str, int], skipped: list[str], y: dict[date, float], lag: int) -> Optional[dict]
```

The effect in a finished or running experiment.

**Arguments**

- `plan` (`dict[str, int]`): The schedule.
- `skipped` (`list[str]`): Days that didn't go to plan.
- `y` (`dict[date, float]`): The measure.
- `lag` (`int`): Days until the measure shows the day's effect.

**Returns**

- `Optional[dict]`: ``effect`` (on minus off), ``p``, ``pairs``, ``on``, ``off`` and a 90% range ``low`` to ``high``; None with fewer than four complete pairs.

## _running

```python
_running(orc: Any) -> Optional[dict]
```

The experiment under way, or the latest.

**Arguments**

- `orc` (`Any`): The Oracle.

**Returns**

- `Optional[dict]`: The experiment.

## experiment

```python
experiment(orc: Any, text: str, m: dict) -> tuple[str, dict]
```

Start a self-experiment, ask what today is, record a day that failed, or stop.

Say, for example: "start an experiment: no coffee after 2 pm, measure sleep, for 20 days".

**Arguments**

- `orc` (`Any`): The Oracle.
- `text` (`str`): The request.
- `m` (`dict`): ``what``, ``y``, ``n`` and ``u`` to start one.

**Returns**

- `tuple[str, dict]`: The reply.

## experiment_result

```python
experiment_result(orc: Any, text: str, m: dict) -> tuple[str, dict]
```

What a self-experiment shows.

Say, for example: "how is my experiment going".

**Arguments**

- `orc` (`Any`): The Oracle.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The result, with how sure it is.
