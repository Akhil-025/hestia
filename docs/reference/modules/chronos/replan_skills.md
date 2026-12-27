# modules/chronos/replan_skills.py

[Source](../../../../modules/chronos/replan_skills.py) · [Index](../../README.md)

Finds a new place for time blocks that you didn't finish.

## replan_missed

```python
replan_missed(ch: Any, text: str, m: dict) -> Any
```

Place the blocks of the last week that weren't done into the free time of the coming days, after a yes.

Say, for example: "reschedule my missed tasks".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `Any`: The plan with a question, or a confirmation.

**Raises**

- `ValueError`: When nothing was missed, or there is no room.
