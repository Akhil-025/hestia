# modules/chronos/planning.py

[Source](../../../../modules/chronos/planning.py) · [Index](../../README.md)

The intents for time blocks (modules/chronos/blocks.py): set time aside,
plan backward from a deadline, say a block is done or needs longer, and
snooze a reminder until you're next free. Also the check-in when a block
ends, run from the heartbeat.

## _hour

```python
_hour(h: int, ap: Optional[str], other_ap: Optional[str]=None) -> int
```

Turn a clock hour into 24-hour time, guessing afternoon for 1 to 7 with no am/pm.

**Arguments**

- `h` (`int`): Hour as said.
- `ap` (`Optional[str]`): ``am``/``pm``, if said.
- `other_ap` (`Optional[str]`): The other end's ``am``/``pm``, used when this end has none.

**Returns**

- `int`: Hour 0 to 23.

## parse_span

```python
parse_span(text: str, day: date, tz: Any) -> Optional[tuple[datetime, datetime]]
```

Read "2 to 4", "from 9:30 to 11am", or "at 3 for 90 minutes" on *day*.

**Arguments**

- `text` (`str`): What you said.
- `day` (`date`): The day meant.
- `tz` (`Any`): Time zone.

**Returns**

- `Optional[tuple[datetime, datetime]]`: Start and end, or None.

## _title

```python
_title(text: str) -> str
```

The "for ..." part of a block request ("block 2 to 4 for thesis writing" -> "thesis writing").

**Arguments**

- `text` (`str`): What you said.

**Returns**

- `str`: The title, or ``Focus time``.

## _fmt

```python
_fmt(d: datetime) -> str
```

Short clock time ("2:30 PM").

**Arguments**

- `d` (`datetime`): The time.

**Returns**

- `str`: Formatted time.

## ChronosPlanningMixin

```python
class ChronosPlanningMixin
```

Time-block handlers for ChronosEngine (needs ``self._blocks``, ``self._tz``, ``self._now_in``).

### ChronosPlanningMixin._busy_for

```python
_busy_for(day: date) -> list[Any]
```

Everything that makes *day* busy: reminders, calendar events, goals and blocks.

**Arguments**

- `day` (`date`): The day it is about.

**Returns**

- `list[Any]`: Agenda items.

### ChronosPlanningMixin._dispatch_planning

```python
_dispatch_planning(intent: str, entities: dict) -> dict
```

Answer one of ``PLANNING_INTENTS``.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosPlanningMixin._p_block_time

```python
_p_block_time(entities: dict) -> dict
```

Set time aside ("block 2 to 4 tomorrow for thesis writing").

**Arguments**

- `entities` (`dict`): ``start``/``end`` (ISO) or words in the raw query; ``title``.

**Returns**

- `dict`: Response dict.

### ChronosPlanningMixin._p_plan_backward

```python
_p_plan_backward(entities: dict) -> dict
```

Place the hours a task needs in your free time before its deadline, latest first.

**Arguments**

- `entities` (`dict`): ``task``, ``hours`` (or a duration in the words) and ``deadline`` (or a day).

**Returns**

- `dict`: Response dict.

### ChronosPlanningMixin._p_block_done

```python
_p_block_done(entities: dict) -> dict
```

Mark the current (or most recent) block done.

**Arguments**

- `entities` (`dict`): ``block_id``. Optional.

**Returns**

- `dict`: Response dict.

### ChronosPlanningMixin._p_extend_block

```python
_p_extend_block(entities: dict) -> dict
```

Give the current (or just-ended) block more time ("30 more minutes").

**Arguments**

- `entities` (`dict`): ``minutes`` or a duration in the words; ``block_id``. Optional.

**Returns**

- `dict`: Response dict.

### ChronosPlanningMixin._p_smart_snooze

```python
_p_smart_snooze(entities: dict) -> dict
```

Snooze a reminder until you're next free, judged from your agenda and blocks.

**Arguments**

- `entities` (`dict`): ``task`` to pick which reminder. Optional.

**Returns**

- `dict`: Response dict.

### ChronosPlanningMixin.check_block_endings

```python
check_block_endings() -> int
```

Ask once about each block that just ended: done, or more time? (raised as an alert for Hestia).

**Returns**

- `int`: How many were asked about.

### ChronosPlanningMixin.run_background_jobs

```python
run_background_jobs() -> int
```

Heartbeat hook: check in on time blocks that just ended.

**Returns**

- `int`: How many were asked about.
