# modules/aeolus/store.py

[Source](../../../../modules/aeolus/store.py) · [Index](../../README.md)

What Aeolus keeps about the house: names, rooms and groups you gave, automations and what they did, readings over time,
state changes, meters, and who may control what. Lives at ``data/aeolus/aeolus.db``.

## HomeStore

```python
class HomeStore
```

SQLite store for the house.

### HomeStore.__init__

```python
__init__(path: str=':memory:') -> None
```

Open or create the store.

**Arguments**

- `path` (`str`): Database file; ``:memory:`` for tests. Defaults to ``':memory:'``.

### HomeStore._all

```python
_all(sql: str, args: tuple=()) -> list[dict]
```

Read rows.

**Arguments**

- `sql` (`str`): The query.
- `args` (`tuple`): Its values. Defaults to ``()``.

**Returns**

- `list[dict]`: The rows.

### HomeStore._do

```python
_do(sql: str, args: tuple=()) -> int
```

Change rows.

**Arguments**

- `sql` (`str`): The statement.
- `args` (`tuple`): Its values. Defaults to ``()``.

**Returns**

- `int`: Rows changed.

### HomeStore.device_notes

```python
device_notes(home: str) -> dict[str, dict]
```

What you said about devices: names, rooms, and devices you added by hand.

**Arguments**

- `home` (`str`): The property.

**Returns**

- `dict[str, dict]`: Device id -> its row.

### HomeStore.note_device

```python
note_device(home: str, id: str, **fields: Any) -> None
```

Set something about a device.

**Arguments**

- `home` (`str`): The property.
- `id` (`str`): The device.
- `**fields` (`Any`): Any of ``name``, ``room``, ``kind``, ``watts``, ``state`` and ``hidden``.

### HomeStore.forget_device

```python
forget_device(home: str, id: str) -> None
```

Forget what you said about a device, and one you added by hand altogether.

**Arguments**

- `home` (`str`): The property.
- `id` (`str`): The device.

### HomeStore.rename_device_id

```python
rename_device_id(home: str, old: str, new: str) -> None
```

Give a new device the name, room, groups, automations and history of the one it replaces.

**Arguments**

- `home` (`str`): The property.
- `old` (`str`): The old device's id.
- `new` (`str`): The new device's id.

### HomeStore.rooms

```python
rooms(home: str) -> dict[str, str]
```

The rooms you registered.

**Arguments**

- `home` (`str`): The property.

**Returns**

- `dict[str, str]`: Room -> floor.

### HomeStore.set_room

```python
set_room(home: str, name: str, floor: Optional[str]=None) -> None
```

Register a room, or put it on a floor.

**Arguments**

- `home` (`str`): The property.
- `name` (`str`): The room.
- `floor` (`Optional[str]`): Its floor; unchanged when omitted. Optional.

### HomeStore.drop_room

```python
drop_room(home: str, name: str) -> bool
```

Remove a room; its devices have no room afterwards.

**Arguments**

- `home` (`str`): The property.
- `name` (`str`): The room.

**Returns**

- `bool`: True if there was one.

### HomeStore.groups

```python
groups(home: str) -> dict[str, list[str]]
```

Your groups. A member is a device id, or ``room:name``.

**Arguments**

- `home` (`str`): The property.

**Returns**

- `dict[str, list[str]]`: Group -> members.

### HomeStore.set_group

```python
set_group(home: str, name: str, members: list[str]) -> None
```

Save a group, or delete it when it has no members.

**Arguments**

- `home` (`str`): The property.
- `name` (`str`): Its name.
- `members` (`list[str]`): Its members.

### HomeStore.add_automation

```python
add_automation(home: str, said: str, spec: dict) -> int
```

Save an automation.

**Arguments**

- `home` (`str`): The property.
- `said` (`str`): Your words.
- `spec` (`dict`): Trigger, conditions and actions.

**Returns**

- `int`: Its number.

### HomeStore.automations

```python
automations(home: Optional[str]=None, number: Optional[int]=None) -> list[dict]
```

Your automations.

**Arguments**

- `home` (`Optional[str]`): Only this property's. Optional.
- `number` (`Optional[int]`): Only this one. Optional.

**Returns**

- `list[dict]`: Your automations.

### HomeStore.set_automation

```python
set_automation(number: int, enabled: Optional[bool]=None, ran: Optional[float]=None) -> None
```

Pause, resume or stamp an automation.

**Arguments**

- `number` (`int`): Its number.
- `enabled` (`Optional[bool]`): On or off. Optional.
- `ran` (`Optional[float]`): When it last ran. Optional.

### HomeStore.drop_automation

```python
drop_automation(number: int) -> bool
```

Delete an automation and anything it still had to do.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `bool`: True if there was one.

### HomeStore.log_run

```python
log_run(number: int, ok: bool, detail: str) -> None
```

Record what an automation did.

**Arguments**

- `number` (`int`): Its number.
- `ok` (`bool`): Whether everything worked.
- `detail` (`str`): What happened.

### HomeStore.runs

```python
runs(since: float=0.0, limit: int=20, number: Optional[int]=None) -> list[dict]
```

What automations did.

**Arguments**

- `since` (`float`): Only after this time. Defaults to ``0.0``.
- `limit` (`int`): How many. Defaults to ``20``.
- `number` (`Optional[int]`): Only this automation. Optional.

**Returns**

- `list[dict]`: The runs, newest first.

### HomeStore.wait

```python
wait(number: int, due: float, actions: list) -> None
```

Keep the rest of a sequence for later. It survives a restart.

**Arguments**

- `number` (`int`): The automation.
- `due` (`float`): When to go on.
- `actions` (`list`): What is left.

### HomeStore.take_waiting

```python
take_waiting(now: float) -> list[dict]
```

Take the sequences whose wait is over.

**Arguments**

- `now` (`float`): The time now.

**Returns**

- `list[dict]`: ``automation``, ``due`` and ``actions``.

### HomeStore.add_readings

```python
add_readings(home: str, rows: list[tuple[str, float]], at: float) -> None
```

Record numbers.

**Arguments**

- `home` (`str`): The property.
- `rows` (`list[tuple[str, float]]`): Device and value.
- `at` (`float`): When.

### HomeStore.readings

```python
readings(home: str, device: str, since: float, until: float=1000000000000.0) -> list[tuple[float, float]]
```

A device's numbers over time.

**Arguments**

- `home` (`str`): The property.
- `device` (`str`): The device it is about.
- `since` (`float`): From.
- `until` (`float`): Up to this time. Defaults to ``1000000000000.0``.

**Returns**

- `list[tuple[float, float]]`: Time and value, oldest first.

### HomeStore.last_before

```python
last_before(home: str, device: str, at: float) -> Optional[tuple[float, float]]
```

The last number before a time.

**Arguments**

- `home` (`str`): The property.
- `device` (`str`): The device it is about.
- `at` (`float`): The time.

**Returns**

- `Optional[tuple[float, float]]`: Time and value, or None.

### HomeStore.add_change

```python
add_change(home: str, device: str, at: float, old: str, new: str) -> None
```

Record that a device changed state.

**Arguments**

- `home` (`str`): The property.
- `device` (`str`): The device it is about.
- `at` (`float`): When.
- `old` (`str`): From.
- `new` (`str`): The new value.

### HomeStore.changes

```python
changes(home: str, since: float, device: Optional[str]=None, until: float=1000000000000.0) -> list[dict]
```

State changes.

**Arguments**

- `home` (`str`): The property.
- `since` (`float`): From.
- `device` (`Optional[str]`): Only this device. Optional.
- `until` (`float`): Up to this time. Defaults to ``1000000000000.0``.

**Returns**

- `list[dict]`: The changes, oldest first.

### HomeStore.tidy

```python
tidy(now: float) -> None
```

Thin old readings to one an hour after 30 days, and drop everything after two years.

**Arguments**

- `now` (`float`): The time now.

### HomeStore.members

```python
members() -> dict[str, dict]
```

People with limited access.

**Returns**

- `dict[str, dict]`: Name -> ``chat``, ``kinds`` and ``homes``.

### HomeStore.set_member

```python
set_member(name: str, chat: str, kinds: list[str], homes: list[str]) -> None
```

Save what someone may control.

**Arguments**

- `name` (`str`): The person.
- `chat` (`str`): Their Telegram chat id, or empty.
- `kinds` (`list[str]`): Kinds of device they may control.
- `homes` (`list[str]`): Properties; empty for all.

### HomeStore.drop_member

```python
drop_member(name: str) -> bool
```

Remove someone.

**Arguments**

- `name` (`str`): The person.

**Returns**

- `bool`: True if they were there.

### HomeStore.setting

```python
setting(home: str, key: str, default: Any=None) -> Any
```

Read a setting of a home.

**Arguments**

- `home` (`str`): The property; empty for all of them.
- `key` (`str`): Its name.
- `default` (`Any`): When it isn't set. Optional.

**Returns**

- `Any`: A setting of a home.

### HomeStore.set_setting

```python
set_setting(home: str, key: str, value: Any) -> None
```

Save a setting.

**Arguments**

- `home` (`str`): The property; empty for all of them.
- `key` (`str`): Its name.
- `value` (`Any`): The value; None removes it.
