# modules/mnemosyne/skills.py

[Source](../../../../modules/mnemosyne/skills.py) · [Index](../../README.md)

Mnemosyne's deeper abilities: a study plan that aims at an exam day with a model of forgetting, and a map of what you
know with its centres, clusters and bridges.

## recall

```python
recall(stability: float, days: float) -> float
```

The chance of still knowing something.

**Arguments**

- `stability` (`float`): Days after which it is 90%.
- `days` (`float`): Days since the last review.

**Returns**

- `float`: From 0 to 1, on the power curve that fits human forgetting better than an exponential.

## strengthen

```python
strengthen(stability: float, days: float, ease: float) -> float
```

How long a memory lasts after another successful review.

**Arguments**

- `stability` (`float`): Before the review.
- `days` (`float`): Days since the last one.
- `ease` (`float`): The card's ease, 1.3 to about 3.

**Returns**

- `float`: The new stability. Reviewing something still fresh adds little; waiting until it fades adds most.

## exam_plan

```python
exam_plan(cards: list[dict], days: int, per_day: int) -> dict
```

Choose which cards to review on which day so that most are known on the exam day.

**Arguments**

- `cards` (`list[dict]`): ``key``, ``stability``, ``age`` (days since the last review) and ``ease``.
- `days` (`int`): Days until the exam.
- `per_day` (`int`): Most reviews a day.

**Returns**

- `dict`: ``days`` (lists of keys), ``before`` and ``after`` (mean recall on the day) and ``weak`` (keys still under 80%).

## plan_exam

```python
plan_exam(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

A day-by-day review plan towards an exam.

Say, for example: "prepare me for my thermodynamics exam on 20 January".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``subject`` and ``when``.

**Returns**

- `tuple[str, dict]`: A day-by-day review plan towards an exam.

## pagerank

```python
pagerank(nodes: list, links: list[tuple], rounds: int=60) -> dict
```

How central each node is.

**Arguments**

- `nodes` (`list`): The notes.
- `links` (`list[tuple]`): Pairs with a weight; direction is ignored.
- `rounds` (`int`): Iterations. Defaults to ``60``.

**Returns**

- `dict`: Node -> score; the scores add up to 1.

## clusters

```python
clusters(nodes: list, links: list[tuple]) -> list[list]
```

Groups of nodes that belong together: greedy modularity, merging the pair of groups that gains most.

**Arguments**

- `nodes` (`list`): The notes.
- `links` (`list[tuple]`): Pairs with a weight.

**Returns**

- `list[list]`: The groups, largest first.

## bridges

```python
bridges(nodes: list, links: list[tuple]) -> set
```

Nodes whose loss would cut the map apart.

**Arguments**

- `nodes` (`list`): The notes.
- `links` (`list[tuple]`): Pairs with a weight.

**Returns**

- `set`: The cut nodes.

## knowledge_map

```python
knowledge_map(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

The themes, centres and bridges of what Hestia knows.

Say, for example: "show me a map of what you know about me".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The overview.
