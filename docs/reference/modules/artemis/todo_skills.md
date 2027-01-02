# modules/artemis/todo_skills.py

[Source](../../../../modules/artemis/todo_skills.py) · [Index](../../README.md)

A plain to-do list that stays on this computer. Reminders have a time and belong to Chronos; Todoist, when connected, keeps its own list.

## _open

```python
_open() -> list[dict]
```

What is still to be done, oldest first.

**Returns**

- `list[dict]`: The records.

## _find

```python
_find(what: str) -> list[dict]
```

The open entry that some words or a number mean.

**Arguments**

- `what` (`str`): Such as "bolts", or "2" for the second in the list.

**Returns**

- `list[dict]`: One when it is clear, several when it could be any of them, or none.

## todo_add

```python
todo_add(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Put something on your to-do list.

Say, for example: "add buy bolts to my to do list".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is what is to be done.

**Returns**

- `tuple[str, dict]`: What was added.

## todo_show

```python
todo_show(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

What is on your to-do list.

Say, for example: "what's on my to do list".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list, numbered.

## todo_done

```python
todo_done(ar: Any, text: str, m: dict) -> tuple[str, dict]
```

Tick something off your to-do list, or take it away.

Say, for example: "remove buy bolts from my to do list".

**Arguments**

- `ar` (`Any`): Artemis.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is the entry or its number; ``drop`` takes it away.

**Returns**

- `tuple[str, dict]`: What is left.

**Raises**

- `ValueError`: When it isn't clear which one is meant.
