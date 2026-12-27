# modules/artemis/drift.py

[Source](../../../../modules/artemis/drift.py) · [Index](../../README.md)

Is a goal on track? Three plain checks, each with its reason:

* **deadline**: due within a week (or overdue) with less than half done;
* **behind pace**: less done than the share of time already gone, by a clear
  margin (a goal three-quarters of the way to its date at 20% is behind);
* **stalled**: no progress recorded for three weeks.

Goals without a due date can still stall. Nothing here writes anything.

## _day

```python
_day(text: str) -> Optional[date]
```

Read the date part of an ISO date or timestamp.

**Arguments**

- `text` (`str`): ISO text.

**Returns**

- `Optional[date]`: The date, or None.

## expected_progress

```python
expected_progress(goal: Any, today: date) -> Optional[float]
```

The share of the goal that "should" be done by now, if it ran at an even pace.

**Arguments**

- `goal` (`Any`): An Artemis Goal (``created_at``, ``due_date``).
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[float]`: 0 to 1, or None without both dates.

## check_goal

```python
check_goal(goal: Any, today: date) -> Optional[str]
```

Return why a goal is at risk, or None when it looks on track.

**Arguments**

- `goal` (`Any`): An Artemis Goal.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[str]`: A short reason ("due in 3 days at 20%", "behind pace: 20% done, 60% of the time gone",
  "no progress in 25 days"), or None.

## next_action

```python
next_action(goal: Any) -> Optional[str]
```

The goal's next undone milestone, if it has milestones.

**Arguments**

- `goal` (`Any`): An Artemis Goal.

**Returns**

- `Optional[str]`: The milestone title, or None.
