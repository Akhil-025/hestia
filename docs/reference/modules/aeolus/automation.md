# modules/aeolus/automation.py

[Source](../../../../modules/aeolus/automation.py) · [Index](../../README.md)

Automations for the house: reading them from a sentence, and deciding when they run.

A trigger is a time, sunrise or sunset, or a statement about the house that becomes true ("the hall motion sensor
detects motion", "co2 in the study goes above 1000", "everyone leaves"). Statements are also used as conditions. Only the
change from false to true starts an automation, so it runs once and not on every look.

## clock

```python
clock(h: str, mi: Optional[str], ap: Optional[str]) -> Optional[str]
```

A spoken time as ``HH:MM``.

**Arguments**

- `h` (`str`): Hour.
- `mi` (`Optional[str]`): Minutes. Optional.
- `ap` (`Optional[str]`): "am" or "pm". Optional.

**Returns**

- `Optional[str]`: The time, or None if there is no such time.

## days_in

```python
days_in(text: str) -> list[int]
```

The weekdays some words mean.

**Arguments**

- `text` (`str`): Such as "on weekdays".

**Returns**

- `list[int]`: 0 for Monday to 6 for Sunday.

## parse_statement

```python
parse_statement(text: str) -> Optional[dict]
```

Read a statement that is true or false about the house.

**Arguments**

- `text` (`str`): Such as "bedroom temperature goes above 28".

**Returns**

- `Optional[dict]`: The statement; ``hold`` is how long it must stay true, in seconds.

## House

```python
class House
```

The state of one property at one moment, for judging statements.

### House.__init__

```python
__init__(devices: list[Device], groups: Optional[dict]=None, sun: Optional[dict]=None, now: Optional[datetime]=None, me: str='', home_now: Optional[bool]=None) -> None
```

Keep the state.

**Arguments**

- `devices` (`list[Device]`): Every device.
- `groups` (`Optional[dict]`): Your groups. Optional.
- `sun` (`Optional[dict]`): The next ``sunrise`` and ``sunset``. Optional.
- `now` (`Optional[datetime]`): The time. Optional.
- `me` (`str`): Your name in the hub, for "when I leave". Defaults to ``''``.
- `home_now` (`Optional[bool]`): Whether your own device is at home, when the hub doesn't track people. Optional.

### House.people

```python
people() -> dict[str, bool]
```

Who is at home.

**Returns**

- `dict[str, bool]`: Lower-case name -> at home.

### House.dark

```python
dark() -> Optional[bool]
```

Whether the sun is down.

**Returns**

- `Optional[bool]`: True after sunset; None when unknown.

### House.measuring

```python
measuring(what: str, where: str='') -> list[Device]
```

The sensors that measure something, somewhere.

**Arguments**

- `what` (`str`): Such as ``temperature``.
- `where` (`str`): A room, floor or sensor name; anywhere when empty. Defaults to ``''``.

**Returns**

- `list[Device]`: The sensors that have a number now.

### House.occupied

```python
occupied(where: str='') -> Optional[bool]
```

Whether someone is in a room.

**Arguments**

- `where` (`str`): The room or sensor; the whole house when empty. Defaults to ``''``.

**Returns**

- `Optional[bool]`: None when no sensor covers it.

### House.true

```python
true(s: dict) -> Optional[bool]
```

Judge a statement.

**Arguments**

- `s` (`dict`): The statement.

**Returns**

- `Optional[bool]`: True or false, or None when the house can't tell.

## _actions

```python
_actions(text: str) -> Optional[list[dict]]
```

Read what an automation does: commands, waits and messages, in order.

**Arguments**

- `text` (`str`): Such as "turn on the porch light, wait 5 minutes, turn it off".

**Returns**

- `Optional[list[dict]]`: The actions, or None if a part isn't understood.

## _trigger

```python
_trigger(text: str) -> Optional[dict]
```

Read a time or sun trigger.

**Arguments**

- `text` (`str`): Such as "at 7 pm on weekdays".

**Returns**

- `Optional[dict]`: A time or sun trigger. None when there is nothing to give.

## parse_automation

```python
parse_automation(text: str) -> Optional[dict]
```

Read an automation from a sentence.

**Arguments**

- `text` (`str`): Such as "when motion is detected in the hall, turn on the hall light for 5 minutes, only after 6 pm".

**Returns**

- `Optional[dict]`: ``when`` (time, or a statement under ``if``), ``only`` (conditions), ``then`` (actions) and
  ``once``; None when it isn't one for the house.

## due

```python
due(when: dict, last: datetime, now: datetime, sun: dict) -> bool
```

Whether a time trigger fell between two looks.

**Arguments**

- `when` (`dict`): The trigger.
- `last` (`datetime`): The previous look.
- `now` (`datetime`): This look.
- `sun` (`dict`): The next ``sunrise`` and ``sunset`` as known at the previous look.

**Returns**

- `bool`: True if it is time.

## conflicts

```python
conflicts(rows: list[dict], same: Callable[[str, str], bool]) -> list[str]
```

Automations that work against each other.

**Arguments**

- `rows` (`list[dict]`): The automations.
- `same` (`Callable[[str, str], bool]`): Whether two targets share a device.

**Returns**

- `list[str]`: One line per problem.

## say_when

```python
say_when(when: dict) -> str
```

A trigger in words.

**Arguments**

- `when` (`dict`): The trigger.

**Returns**

- `str`: The words.

## say_statement

```python
say_statement(s: dict) -> str
```

A statement in words.

**Arguments**

- `s` (`dict`): The statement.

**Returns**

- `str`: The words.
