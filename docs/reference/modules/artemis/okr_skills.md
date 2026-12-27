# modules/artemis/okr_skills.py

[Source](../../../../modules/artemis/okr_skills.py) · [Index](../../README.md)

Objectives with measurable key results: set them, report numbers, and see at any time whether you are on course.

## share

```python
share(k: dict) -> float
```

How much of a key result is reached.

**Arguments**

- `k` (`dict`): ``start``, ``goal`` and ``now``.

**Returns**

- `float`: 0 to 1.

## okr_set

```python
okr_set(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Set an objective with key results such as "papers read from 5 to 30".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``o``, ``by`` and ``k``.

**Returns**

- `tuple[str, dict]`: The objective.

**Raises**

- `ValueError`: When a key result has no number to reach.

## _hit

```python
_hit(name: str) -> list[tuple[dict, dict]]
```

The key results a name fits.

**Arguments**

- `name` (`str`): What you called it.

**Returns**

- `list[tuple[dict, dict]]`: Objective and key result.

## okr_update

```python
okr_update(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Report the present value of a key result.

Say, for example: "papers read is now 20".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` and ``v``.

**Returns**

- `tuple[str, dict]`: How far you are.

**Raises**

- `ValueError`: When nothing or more than one fits.

## okr_show

```python
okr_show(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Your objectives against the time that has passed.

Say, for example: "show my okrs".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The review.

**Raises**

- `ValueError`: Without objectives.
