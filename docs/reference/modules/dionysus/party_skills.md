# modules/dionysus/party_skills.py

[Source](../../../../modules/dionysus/party_skills.py) · [Index](../../README.md)

The party planner: when, who, how much of everything, what is left to do, the invitation, and who owes whom afterwards.

## _party

```python
_party(must: bool=True) -> Optional[dict]
```

The party being planned: the next one, or the last if none is ahead.

**Arguments**

- `must` (`bool`): Whether to complain when there is none. Defaults to ``True``.

**Returns**

- `Optional[dict]`: Its record.

**Raises**

- `ValueError`: When there is none.

## _day

```python
_day(text: str) -> Optional[date]
```

The day a sentence names.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `Optional[date]`: The day a sentence names.

## _clock

```python
_clock(text: str) -> str
```

The time a sentence names.

**Arguments**

- `text` (`str`): The sentence.

**Returns**

- `str`: ``HH:MM``, or "".

## nice

```python
nice(day: str) -> str
```

A day in words.

**Arguments**

- `day` (`str`): ISO.

**Returns**

- `str`: Such as "Sunday, 10 January".

## _guests

```python
_guests(p: dict) -> list[dict]
```

The guests of a party.

**Arguments**

- `p` (`dict`): The party.

**Returns**

- `list[dict]`: Their records.

## _heads

```python
_heads(p: dict) -> int
```

For how many to plan.

**Arguments**

- `p` (`dict`): The party.

**Returns**

- `int`: The number you gave, or the guests who haven't said no, and you.

## party_plan

```python
party_plan(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Begin to plan a party, or change its day, size or budget.

Say, for example: "plan a birthday party on 10 January for 20 people".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` what kind, ``rest`` the details; ``new`` for a change.

**Returns**

- `tuple[str, dict]`: The plan and what comes next.

**Raises**

- `ValueError`: When a change says nothing I understand.

## party_show

```python
party_show(di: Any, text: str, m: dict) -> Any
```

The party at a glance, or call it off.

Say, for example: "show the party plan".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``drop`` calls it off.

**Returns**

- `Any`: The state, or a question.

## party_guests

```python
party_guests(di: Any, text: str, m: dict) -> tuple[str, dict]
```

The guest list: who is asked, who comes, and what they can't eat.

Say, for example: "add Riya and Arjun to the party".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``add``, ``yes``, ``no``, ``out`` hold names; ``d`` and ``diet`` what somebody needs.

**Returns**

- `tuple[str, dict]`: The list, or what changed.

**Raises**

- `ValueError`: When a name isn't on the list.

## party_tasks

```python
party_tasks(di: Any, text: str, m: dict) -> tuple[str, dict]
```

What is left to do, with days.

Say, for example: "what is left to do for the party".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` done, ``a`` to add.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: When a task isn't there.

## amounts

```python
amounts(n: int, hours: float=4, kids: int=0, alcohol: bool=False, meal: bool=True) -> list[tuple[str, str]]
```

How much of everything.

**Arguments**

- `n` (`int`): People in all.
- `hours` (`float`): How long. Defaults to ``4``.
- `kids` (`int`): How many of them are children. Defaults to ``0``.
- `alcohol` (`bool`): Whether there is any. Defaults to ``False``.
- `meal` (`bool`): A full meal, or snacks only. Defaults to ``True``.

**Returns**

- `list[tuple[str, str]]`: What, and how much.

## party_quantities

```python
party_quantities(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Food, drinks, ice and plates for a number of people.

Say, for example: "how much food do we need for the party".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request; "with 5 kids", "for 6 hours", "only snacks" and "with beer" count.
- `m` (`dict`): ``n`` how many people.

**Returns**

- `tuple[str, dict]`: The list.

## party_timeline

```python
party_timeline(di: Any, text: str, m: dict) -> tuple[str, dict]
```

The evening hour by hour.

Say, for example: "make a timeline for the party".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The times.

## party_invite

```python
party_invite(di: Any, text: str, m: dict) -> tuple[str, dict]
```

The words to send, a card to open or print, and a calendar entry. I send nothing.

Say, for example: "write the party invitation".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``tone``, and ``place``.

**Returns**

- `tuple[str, dict]`: The text and the files.

## settle

```python
settle(paid: dict[str, float], people: list[str]) -> list[tuple[str, str, float]]
```

Who gives whom how much so that all have paid the same.

**Arguments**

- `paid` (`dict[str, float]`): What each has paid.
- `people` (`list[str]`): All who share.

**Returns**

- `list[tuple[str, str, float]]`: From, to and rupees; whole rupees, as few payments as this simple way finds.

## party_costs

```python
party_costs(di: Any, text: str, m: dict) -> tuple[str, dict]
```

What the party costs, and who owes whom.

Say, for example: "who owes whom for the party".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` paid ``n`` for ``what``.

**Returns**

- `tuple[str, dict]`: The sum, or the payments that settle it.

**Raises**

- `ValueError`: When nothing was paid yet.

## party_theme

```python
party_theme(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Themes with the look, the music, the food and a game.

Say, for example: "halloween party themes".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``o`` or ``f`` the occasion, ``h`` a festival.

**Returns**

- `tuple[str, dict]`: Up to three.

## gift_ideas

```python
gift_ideas(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Presents for somebody, by what they like and what you want to spend.

Say, for example: "gift ideas for Riya who likes cooking".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` for whom, ``l`` what they like, ``b`` the limit.

**Returns**

- `tuple[str, dict]`: Five ideas.

**Raises**

- `ValueError`: When nothing is that cheap.

## date_night

```python
date_night(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Two or three ideas for two.

Say, for example: "date night ideas".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``where``.

**Returns**

- `tuple[str, dict]`: The ideas.
