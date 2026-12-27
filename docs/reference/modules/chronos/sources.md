# modules/chronos/sources.py

[Source](../../../../modules/chronos/sources.py) · [Index](../../README.md)

Read-only views of other modules' data that Chronos's agenda and week planner
use, built on the Query Port so Chronos never holds another module.

They are duck-typed to what ``modules/chronos/agenda.py`` expects: a calendar
source answers ``handle("list_events", {"days": n}, {})`` like Hermes, and a
goals source has a ``tracker`` whose ``get_goals()`` returns goal views like
Artemis's.

## CalendarSource

```python
class CalendarSource
```

Calendar events from Hermes's ``upcoming_events`` query.

### CalendarSource.__init__

```python
__init__(queries: Any) -> None
```

Bind to a module's query port.

**Arguments**

- `queries` (`Any`): Chronos's ``queries`` port.

### CalendarSource.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer ``list_events`` the way Hermes would.

**Arguments**

- `intent` (`str`): Only ``list_events`` is supported.
- `entities` (`dict`): ``days``, how far ahead to look.
- `context` (`dict`): Unused.

**Returns**

- `dict`: ``{"data": {"events": [...]}}``, or ``{"data": {}}`` when no calendar is connected.

## GoalView

```python
class GoalView
```

One goal from Artemis's ``active_goals`` query.

### GoalView.__init__

```python
__init__(d: dict) -> None
```

Wrap a goal dict.

**Arguments**

- `d` (`dict`): ``name``, ``progress`` (0-1), ``due_date`` and ``priority``.

### GoalView.days_until_due

```python
days_until_due(day: date) -> Optional[int]
```

Days from *day* to the due date.

**Arguments**

- `day` (`date`): The day to count from.

**Returns**

- `Optional[int]`: Negative when overdue, or None when the goal has no due date.

## HabitView

```python
class HabitView
```

One habit from Artemis's ``habit_history`` query.

### HabitView.__init__

```python
__init__(d: dict) -> None
```

Wrap a habit dict.

**Arguments**

- `d` (`dict`): ``streak`` and ``ends_if_skipped_today``.

### HabitView.streak_ends_if_skipped_today

```python
streak_ends_if_skipped_today(today: date, default_grace: int=0) -> bool
```

Whether skipping today breaks the streak (Artemis has already worked it out for today).

**Arguments**

- `today` (`date`): Unused.
- `default_grace` (`int`): Unused. Defaults to ``0``.

**Returns**

- `bool`: True if so.

## _GoalTracker

```python
class _GoalTracker
```

``tracker``-shaped wrapper over the goals and habits queries.

### _GoalTracker.__init__

```python
__init__(queries: Any) -> None
```

Bind to a module's query port.

**Arguments**

- `queries` (`Any`): Chronos's ``queries`` port.

### _GoalTracker.get_goals

```python
get_goals() -> dict
```

Return active goals by name.

**Returns**

- `dict`: Goal name to :class:`GoalView`.

### _GoalTracker.get_habits

```python
get_habits() -> dict
```

Return habits by name. The week planner asks for them to warn about a streak that ends today.

**Returns**

- `dict`: Habit name to :class:`HabitView`.

## GoalsSource

```python
class GoalsSource
```

Goals from Artemis's ``active_goals`` query, shaped like the Artemis engine.

### GoalsSource.__init__

```python
__init__(queries: Any) -> None
```

Bind to a module's query port.

**Arguments**

- `queries` (`Any`): Chronos's ``queries`` port.
