# modules/hecate/dependencies.py

[Source](../../../../modules/hecate/dependencies.py) · [Index](../../README.md)

Preflight checks and eligibility for the existing Hecate task board.

## validate

```python
validate(tasks, limit)
```

Refuse a team plan that can't be carried out as written, before anything starts.

**Arguments**

- `tasks` (`list`): The tasks with ``id``, ``after``, ``optional`` and ``alternatives``.
- `limit` (`int`): The most tasks allowed.

**Raises**

- `ValueError`: For too many tasks, a double or missing ID, a link to nothing, or a cycle.

## ready

```python
ready(task, run)
```

Whether a task may start.

**Arguments**

- `task` (`Any`): The task.
- `run` (`Any`): The run, whose ``get`` finds tasks by ID.

**Returns**

- `tuple[str, str]`: ``ready``, ``wait`` or ``blocked``, and why.
