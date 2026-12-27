# modules/soteria/fortress.py

[Source](../../../../modules/soteria/fortress.py) · [Index](../../README.md)

The part of Soteria that stands guard: the bubble round this computer, the false doors and papers, the seal on sensitive places,
camera and microphone, leaked accounts, the safe box with copies of your documents, and rules for children's devices.

What needs your yes got it when you switched it on. A guard may only do by itself what you agreed to then: freeze a program that
encrypts files. It never deletes and never ends a program on its own.

## Fortress

```python
class Fortress
```

Mixed into ``SoteriaEngine``; uses its store, clock, alerts, filter and shield.

### Fortress._build

```python
_build(folder: Path) -> None
```

Set up the guards; nothing starts yet.

**Arguments**

- `folder` (`Path`): Soteria's folder.

### Fortress.alarm

```python
alarm(text: str, urgent: bool=False, kind: str='security') -> None
```

Tell you, and keep it for the page.

**Arguments**

- `text` (`str`): The words.
- `urgent` (`bool`): Whether it can't wait. Defaults to ``False``.
- `kind` (`str`): What it is about. Defaults to ``'security'``.

### Fortress._visitor

```python
_visitor(address: str, port: int, many: int) -> None
```

Somebody knocked on a false door.

**Arguments**

- `address` (`str`): Who.
- `port` (`int`): Which door.
- `many` (`int`): How many it tried lately.

### Fortress.guards

```python
guards() -> list[str]
```

Which guards stand.

Say, for example: "post the guards".

**Returns**

- `list[str]`: Which guards stand.

### Fortress.post

```python
post(which: list[str], act: bool=True) -> list[str]
```

Post guards. You said yes to this.

**Arguments**

- `which` (`list[str]`): Of ``GUARDS``.
- `act` (`bool`): Whether a program that encrypts files may be frozen. Defaults to ``True``.

**Returns**

- `list[str]`: What there is to know.

### Fortress._stand

```python
_stand() -> list[str]
```

Let the guards that are posted take their places; also after a restart.

**Returns**

- `list[str]`: What there is to know.

### Fortress.dismiss

```python
dismiss(which: list[str]) -> None
```

Take guards away.

**Arguments**

- `which` (`list[str]`): Of ``GUARDS``.

### Fortress._desks

```python
_desks() -> list[Path]
```

Where the false papers lie.

**Returns**

- `list[Path]`: Your folders.

### Fortress._nightwatch

```python
_nightwatch() -> None
```

Look at the papers every few seconds while that guard stands.

### Fortress.look_at_papers

```python
look_at_papers() -> list[dict]
```

Act when a false paper changed.

**Returns**

- `list[dict]`: The programs that were frozen.

### Fortress.frozen

```python
frozen(end: Optional[bool]=None) -> list[str]
```

The programs that stand frozen; let them go on or end them.

**Arguments**

- `end` (`Optional[bool]`): True ends them, False lets them go on, None only tells. Optional.

**Returns**

- `list[str]`: Their names.

### Fortress.rounds

```python
rounds() -> None
```

What is due: called every half minute by ``background``.

### Fortress.check_seal

```python
check_seal() -> list[str]
```

Compare the sensitive places with before, and speak up about what was added.

**Returns**

- `list[str]`: What was.

### Fortress.check_remote

```python
check_remote() -> list[str]
```

Speak up once when a remote control program runs.

**Returns**

- `list[str]`: New ones.

### Fortress.check_eyes

```python
check_eyes() -> list[dict]
```

Speak up when a program uses the camera or microphone for the first time.

**Returns**

- `list[dict]`: The new ones.

### Fortress.check_sticks

```python
check_sticks() -> list[str]
```

Scan a stick that was plugged in.

**Returns**

- `list[str]`: The new ones.

### Fortress.check_bubble

```python
check_bubble() -> None
```

Say when a level that was up for a time is over.

### Fortress.check_leaks

```python
check_leaks() -> list[tuple[str, dict]]
```

Look whether an account of yours stands in a new leak.

**Returns**

- `list[tuple[str, dict]]`: Address and leak.

### Fortress.box

```python
box() -> SafeBox
```

The safe box.

**Returns**

- `SafeBox`: It.

**Raises**

- `ValueError`: When none is set up, or the disk isn't there.

### Fortress.box_folders

```python
box_folders() -> list[str]
```

What goes into the safe box.

**Returns**

- `list[str]`: Your folders.

### Fortress.box_copy

```python
box_copy() -> dict
```

Make a copy now.

**Returns**

- `dict`: As from ``SafeBox.copy``.

**Raises**

- `ValueError`: When it can't be made.

### Fortress.box_if_due

```python
box_if_due() -> None
```

Make the copy of the day when the disk is there.

### Fortress.family_rules

```python
family_rules() -> None
```

Give the filter the rules for children's devices.

### Fortress.family_set

```python
family_set(device: str, rules: dict) -> list[str]
```

Set the rules of a device; an empty set takes them away.

**Arguments**

- `device` (`str`): Its lasting name, or "*" for all.
- `rules` (`dict`): ``adult``, ``gambling``, ``social``, ``bypass``, ``safe``, ``from`` and ``to``.

**Returns**

- `list[str]`: Lists that couldn't be fetched.

### Fortress.layers

```python
layers() -> list[dict]
```

Every layer of protection, whether it is up, and how to raise it.

**Returns**

- `list[dict]`: ``id``, ``name``, ``up`` (None for a tool that you use when you need it), ``say`` and ``more``.

### Fortress.fortress_data

```python
fortress_data() -> dict
```

What the page shows of all this.

Say, for example: "raise the shields".

**Returns**

- `dict`: ``layers``, ``bubble``, ``guards``, ``alarms``, ``frozen``, ``mails``, ``safebox``, ``family`` and ``eyes``.

### Fortress.local_dns

```python
local_dns() -> bool
```

Whether this computer asks its own network for addresses, so that asking outside can be shut.

**Returns**

- `bool`: True if so.
