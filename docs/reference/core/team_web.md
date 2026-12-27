# core/team_web.py

[Source](../../../core/team_web.py) · [Index](../README.md)

The team page (``/team``): give Hecate a goal, watch which module works on what and what they hand to each other, and follow a lesson.
It does what the spoken commands do, through the same code (``modules/hecate/conductor.py``). Files are given out only when a task made them.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI; ``ui.team`` is Hecate's conductor and ``ui.teacher`` the lessons, set by main.

## _run

```python
_run(ui: Any, number: int) -> Optional[dict]
```

A run that was written down.

**Arguments**

- `ui` (`Any`): The web UI.
- `number` (`int`): Its number.

**Returns**

- `Optional[dict]`: The record.

## _shown

```python
_shown(r: dict, number: int) -> dict
```

A run for the page: names of files instead of paths.

**Arguments**

- `r` (`dict`): The run.
- `number` (`int`): Its number.

**Returns**

- `dict`: The run.

## _state

```python
_state(ui: Any) -> dict
```

What the page shows.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `dict`: ``run`` (the current or last one), ``past`` and ``lesson``.

## _do

```python
_do(ui: Any, b: dict) -> str
```

Do what a button says.

**Arguments**

- `ui` (`Any`): The web UI.
- `b` (`dict`): ``do`` and its details.

**Returns**

- `str`: What came of it.

**Raises**

- `ValueError`: When it can't be done.
