# modules/dionysus/group.py

[Source](../../../../modules/dionysus/group.py) · [Index](../../README.md)

Group / friends outing coordination.

Hestia is single-user, so there are no friend accounts. You tell it what your
friends said ("Asha is free sat evening, sun afternoon; likes thai, bowling;
hates loud places; budget 800"), it keeps that per group, and works out the
overlap. Everything here is pure (no database, no network) so it is easy to test.

Availability is read as (day, part-of-day) slots. "weekend", "weekdays",
"evenings" and "anytime" are understood; a clause with a day and no time of day
means all day. Commas and semicolons separate clauses, so "sat, sun evening"
is Saturday (all day) plus Sunday evening. Anything that can't be read yields an
empty set and the person is reported as "unreadable" rather than guessed at.

## parse_availability

```python
parse_availability(text: object) -> frozenset
```

Slots named in ``text`` as a frozenset of (day, part). Never raises.

**Arguments**

- `text` (`object`): The text.

**Returns**

- `frozenset`: The parsed availability.

## format_slot

```python
format_slot(slot: tuple) -> str
```

Write a time as weekday and part of the day.

**Arguments**

- `slot` (`tuple`): The time.

**Returns**

- `str`: The formatted slot.

## parse_list

```python
parse_list(text: object) -> list[str]
```

Comma / 'and' separated words, lower-cased, de-duplicated, order kept.

**Arguments**

- `text` (`object`): The text to work on.

**Returns**

- `list[str]`: The parsed list.

## overlap

```python
overlap(people: dict) -> dict
```

Work out slots, shared likes and things to avoid.

``people``: name -> {"slots": set, "likes": list, "dislikes": list, "budget": float|None}.

**Arguments**

- `people` (`dict`): ``people``: name -> {"slots": set, "likes": list, "dislikes": list, "budget":
  float|None}.

**Returns**

- `dict`: A dictionary with ``known``, ``unreadable``, ``everyone``, ``partial``, ``likes``,
  ``vetoed``, ``avoid`` and ``budget_cap``.

## render_plan

```python
render_plan(group: str, people: dict, result: dict, currency: str='₹') -> str
```

Write the plan for a group: when, where and who gets what they like.

**Arguments**

- `group` (`str`): The name of the group.
- `people` (`dict`): Who can come when.
- `result` (`dict`): Result to inspect.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.

**Returns**

- `str`: The plan for a group.
