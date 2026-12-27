# modules/artemis/migrate.py

[Source](../../../../modules/artemis/migrate.py) · [Index](../../README.md)

Moves goals out of older databases into Artemis, which owns goals.

Mnemosyne used to keep a small ``goals`` table. Artemis now holds every goal,
so on start-up the active ones are copied into Artemis's tracker once.

## migrate_goals_from

```python
migrate_goals_from(old_db: str, tracker: Any) -> int
```

Copy active goals from an older ``goals`` table into Artemis's tracker.

Goals whose name Artemis already has are skipped, so calling this on
every start is safe. Invalid rows (an unreadable due date, a name that is
too long) are skipped with a log line.

**Arguments**

- `old_db` (`str`): Database that may hold the old ``goals`` table (Mnemosyne's).
- `tracker` (`Any`): Artemis's tracker (``get_goals()`` and ``add_goal(name, due_date=)``).

**Returns**

- `int`: Number of goals copied.
