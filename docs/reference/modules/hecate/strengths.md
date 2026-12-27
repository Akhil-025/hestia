# modules/hecate/strengths.py

[Source](../../../../modules/hecate/strengths.py) · [Index](../../README.md)

What each module is good for, as Hecate sees it when several work together: a *strength* is something a task can need ("what is known
about the subject", "money that is free", "a drawing"), and its *ways* are the abilities that can deliver it, best first. When one way
fails, the next is tried, so another module steps in. tests/test_team.py checks that every way is a real ability.

## Way

```python
class Way
```

One ability that can deliver a strength.

### Way.module

```python
module() -> str
```

Whose ability it is.

**Returns**

- `str`: Whose ability it is.

### Way.entities

```python
entities(topic: str, place: str='') -> dict
```

The request as the module gets it.

**Arguments**

- `topic` (`str`): The subject.
- `place` (`str`): The place. Defaults to ``''``.

**Returns**

- `dict`: The entities with ``raw_query``.

## Strength

```python
class Strength
```

Something a task can need.

## called_for

```python
called_for(goal: str) -> list[str]
```

The strengths that the words of a goal call for.

**Arguments**

- `goal` (`str`): The goal.

**Returns**

- `list[str]`: Their names.

## is_private

```python
is_private(intent: str) -> bool
```

Whether what an ability answers is about you.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `bool`: True when it may be.

## others

```python
others(intent: str) -> list[tuple[Strength, Way]]
```

Who could step in for an ability.

**Arguments**

- `intent` (`str`): The ability that failed.

**Returns**

- `list[tuple[Strength, Way]]`: The other ways to the same strength.
