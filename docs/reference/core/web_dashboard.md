# core/web_dashboard.py

[Source](../../../core/web_dashboard.py) · [Index](../README.md)

core/web_dashboard.py - the single-screen "Today" view.

``build_today(ui)`` gathers, in one dict, what the Project_Hestia "launcher"
home screen shows at a glance: today's agenda, the one thing to do first,
deadlines coming up, habits left today, the health numbers so far today, this
month's spending and study cards due.

Every section is fetched independently. A module that is switched off gives
``None`` for its section; one that raises gives ``None`` plus a line in
``errors``. One broken module never blanks the page.

Top priority
------------
There is no "priority" field across Hestia, so the pick is a score over
things that really do have one (all arithmetic below, nothing hidden):

  goal          priority weight (high 30 / medium 20 / none 15 / low 10)
                + urgency from its due date (overdue 50, due today 40,
                  within 3 days 25, within 7 days 10)
                - up to 10 for progress already made
  reminder      35 when due in the next hours today, 45 when already overdue
  habit streak  25 + streak/3 (max 10) when a streak of 3+ would break if
                today is skipped

The highest score wins and carries a plain-English ``reason`` so the page can
say *why* it is the top item.

## _urgency

```python
_urgency(days_left: Optional[int]) -> tuple[int, str]
```

Rate a deadline and say it in words.

**Arguments**

- `days_left` (`Optional[int]`): The days that are left; None when there is no date.

**Returns**

- `tuple[int, str]`: The rating.

## score_goal

```python
score_goal(goal: dict, today: date) -> Optional[dict]
```

Score one active goal. *goal*: name, priority, due_date, progress.

**Arguments**

- `goal` (`dict`): *goal*: name, priority, due_date, progress.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `Optional[dict]`: The computed goal.

## score_reminder

```python
score_reminder(item: dict, now: datetime) -> Optional[dict]
```

Score a reminder-sourced agenda item (dict from AgendaItem.to_dict).

**Arguments**

- `item` (`dict`): The item to work on.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[dict]`: The computed reminder.

## score_habit

```python
score_habit(name: str, streak: int, done_today: bool) -> Optional[dict]
```

Rate how much a habit needs doing today; only a streak worth keeping counts.

**Arguments**

- `name` (`str`): Name to use.
- `streak` (`int`): How many days in a row.
- `done_today` (`bool`): Whether it was already done today.

**Returns**

- `Optional[dict]`: The computed habit.

## pick_top

```python
pick_top(candidates: list[Optional[dict]]) -> Optional[dict]
```

Highest score; ties go to the earlier candidate (goals list first).

**Arguments**

- `candidates` (`list[Optional[dict]]`): The suggestions; None entries are left out.

**Returns**

- `Optional[dict]`: Highest score; ties go to the earlier candidate (goals list first).

## _goals

```python
_goals(ui) -> list[dict]
```

The open goals with progress and deadline.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `list[dict]`: The open goals with progress and deadline.

## _habits

```python
_habits(ui, today: date) -> dict
```

The habits, first those that are open today.

**Arguments**

- `ui`: The web app, which knows all modules.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``total``, ``done``, ``left`` and ``all``.

## _health

```python
_health(ui, today: date) -> dict
```

Today's sleep, water, mood and weight.

**Arguments**

- `ui`: The web app, which knows all modules.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``water_ml``, ``water_goal_ml``, ``steps``, ``mood``,
  ``sleep_hours``, ``sleep_date`` and ``units``.

## _finance

```python
_finance(ui, today: date) -> dict
```

This month's spending and where most of it went.

**Arguments**

- `ui`: The web app, which knows all modules.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``month``, ``spent`` and ``top_categories``.

## _study

```python
_study(ui) -> Optional[dict]
```

What is due for review.

**Arguments**

- `ui`: The web app, which knows all modules.

**Returns**

- `Optional[dict]`: What is due for review.

## _deadlines

```python
_deadlines(goals: list[dict], upcoming: list[dict], today: date) -> list[dict]
```

Goals with a due date and reminders over the next fortnight, soonest first.

**Arguments**

- `goals` (`list[dict]`): The goals.
- `upcoming` (`list[dict]`): The bills to come.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `list[dict]`: Goals with a due date and reminders over the next fortnight, soonest first.

## _protection

```python
_protection(ui) -> dict
```

How well the devices are protected (Soteria). Nothing is checked here; it shows the last results.

**Arguments**

- `ui`: The web UI.

**Returns**

- `dict`: ``scores``, ``filter`` (``on``, ``off`` or ``broken``) and ``blocked`` today.

## _devices

```python
_devices(ui) -> list[dict]
```

Your connected devices, those in use first.

**Arguments**

- `ui`: The web UI.

**Returns**

- `list[dict]`: ``name``, ``online``, ``battery`` and ``charging``.

## _house

```python
_house(ui) -> Optional[dict]
```

The house in short, when Home Assistant is connected. A house that doesn't answer never holds up the page.

**Arguments**

- `ui`: The web UI.

**Returns**

- `Optional[dict]`: ``on``, ``kwh`` and ``offline``, or ``error``; None when no house is set up.

## _trip

```python
_trip(ui, today: date) -> Optional[dict]
```

The trip that is under way or comes next.

**Arguments**

- `ui`: The web UI.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[dict]`: ``name``, ``days`` until it starts and ``ends``.

## build_today

```python
build_today(ui, now: Optional[datetime]=None) -> dict
```

Collect everything for the Today page; one part that fails doesn't stop the others.

**Arguments**

- `ui`: The web app, which knows all modules.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict`: A dictionary; the first of its keys are ``date``, ``generated_at``, ``holiday``,
  ``agenda``, ``agenda_notes``, ``top_priority``, ``deadlines``, ``habits``, ``health``
  and ``finance``.
