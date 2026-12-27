# core/shield.py

[Source](../../../core/shield.py) · [Index](../README.md)

What makes a computer hard to attack: a fixed list of checks, and for most of them a change that can be undone.

The hub uses this file for its own computer and the companion uses the same file on yours (``/shield.py``), so it needs
nothing but Python. Another device can only name a check from this list; it can't send a command. Whoever calls
``apply`` has asked first. Every change is written down with the state it replaced before the next one starts.

## ShieldError

```python
class ShieldError(OSError)
```

Nothing could be checked or changed. The message is shown to you.

## Check

```python
class Check
```

One thing to look at, and how to put it right.

## _reg

```python
_reg(id: str, title: str, area: str, why: str, values: tuple, **more: Any) -> Check
```

A check of registry values.

**Arguments**

- `id` (`str`): Its id.
- `title` (`str`): Its title.
- `area` (`str`): Its area.
- `why` (`str`): Why it matters.
- `values` (`tuple`): ``(key, name, wanted, accepted PowerShell list, fine when missing)`` each.
- `**more` (`Any`): Other fields of ``Check``.

**Returns**

- `Check`: The check.

## _service

```python
_service(id: str, title: str, area: str, why: str, name: str, **more: Any) -> Check
```

A check that a Windows service is off.

**Arguments**

- `id` (`str`): Its id.
- `title` (`str`): Its title.
- `area` (`str`): Its area.
- `why` (`str`): Why it matters.
- `name` (`str`): The service.
- `**more` (`Any`): Other fields of ``Check``.

**Returns**

- `Check`: The check.

## _defender

```python
_defender(id: str, title: str, why: str, field: str, accepted: str, want: str, **more: Any) -> Check
```

A check of one Defender preference.

**Arguments**

- `id` (`str`): Its id.
- `title` (`str`): Its title.
- `why` (`str`): Why it matters.
- `field` (`str`): The preference.
- `accepted` (`str`): The values that are fine, as a PowerShell list.
- `want` (`str`): The value to set.
- `**more` (`Any`): Other fields of ``Check``.

**Returns**

- `Check`: The check.

## _asr

```python
_asr(id: str, title: str, why: str, rules: dict, **more: Any) -> Check
```

A check of Defender's attack surface rules.

**Arguments**

- `id` (`str`): Its id.
- `title` (`str`): Its title.
- `why` (`str`): Why it matters.
- `rules` (`dict`): Rule id to what it stops.
- `**more` (`Any`): Other fields of ``Check``.

**Returns**

- `Check`: The check.

## _win

```python
_win(c: Check, mode: str) -> str
```

The PowerShell for one check.

**Arguments**

- `c` (`Check`): The check.
- `mode` (`str`): ``look``, ``fix`` or ``undo``.

**Returns**

- `str`: The lines; they leave their result in ``$Out``.

## script

```python
script(checks: list[Check], mode: str, was: Optional[dict]=None) -> str
```

The whole PowerShell script for some checks.

**Arguments**

- `checks` (`list[Check]`): The checks to run.
- `mode` (`str`): ``look``, ``fix`` or ``undo``.
- `was` (`Optional[dict]`): For an undo, the states from before by check. Carried as base64, so it can't be read as code. Optional.

**Returns**

- `str`: The script; it leaves JSON in ``$J``.

## run_windows

```python
run_windows(text: str, admin: bool=False, seconds: int=240) -> dict
```

Run a script in Windows PowerShell. With *admin* Windows shows its own question first.

The process that has the rights reads the file again and checks that it is still the one that was written.

**Arguments**

- `text` (`str`): The script.
- `admin` (`bool`): Whether it needs administrator rights. Defaults to ``False``.
- `seconds` (`int`): How long it may take. Defaults to ``240``.

**Returns**

- `dict`: What it left in ``$J``.

**Raises**

- `ShieldError`: When it couldn't run or was refused.

## _sh

```python
_sh(text: str, seconds: int=60) -> tuple[int, str]
```

Run a fixed shell script.

**Arguments**

- `text` (`str`): The script.
- `seconds` (`int`): How long it may take. Defaults to ``60``.

**Returns**

- `tuple[int, str]`: The exit status and what it printed.

## _root

```python
_root(text: str, seconds: int=600) -> None
```

Run a fixed shell script as administrator; the system asks for the password itself.

**Arguments**

- `text` (`str`): The script.
- `seconds` (`int`): How long it may take. Defaults to ``600``.

**Raises**

- `ShieldError`: When it was refused or failed.

## _fine

```python
_fine(c: Check, text: str) -> bool
```

Whether a Linux or macOS check is in order.

**Arguments**

- `c` (`Check`): The check.
- `text` (`str`): What was read.

**Returns**

- `bool`: True if so.

## Shield

```python
class Shield
```

The checks for the computer this runs on, with a record of every change.

### Shield.__init__

```python
__init__(folder: Any, system: str='') -> None
```

Choose the list for this system.

**Arguments**

- `folder` (`Any`): Where the record is kept.
- `system` (`str`): ``windows``, ``linux`` or ``mac``; found out when empty. Defaults to ``''``.

### Shield.journal

```python
journal() -> list[dict]
```

What was changed, oldest first.

**Returns**

- `list[dict]`: ``number``, ``id``, ``at``, ``before`` and ``undone``.

### Shield._write

```python
_write(rows: list[dict]) -> None
```

Replace the record in one step, so a crash never leaves half of it.

**Arguments**

- `rows` (`list[dict]`): All of it.

### Shield._note

```python
_note(id: str, before: Any) -> int
```

Write a change down.

**Arguments**

- `id` (`str`): The check.
- `before` (`Any`): The state it replaced.

**Returns**

- `int`: Its number.

### Shield._read

```python
_read(ids: list[str], admin: bool) -> dict
```

Read the state of some checks.

**Arguments**

- `ids` (`list[str]`): Which.
- `admin` (`bool`): Ask for administrator rights, to see everything.

**Returns**

- `dict`: By check, ``ok`` and ``value``, or ``error``.

### Shield.audit

```python
audit(admin: bool=False) -> dict
```

Look at everything. Nothing is changed.

**Arguments**

- `admin` (`bool`): Ask for administrator rights, to see the few things Windows hides. Defaults to ``False``.

**Returns**

- `dict`: ``system``, ``name``, ``version`` and ``checks``.

### Shield.apply

```python
apply(ids: list[str]) -> list[dict]
```

Make some changes. Whoever calls this has asked first.

**Arguments**

- `ids` (`list[str]`): The checks to put right.

**Returns**

- `list[dict]`: For each: ``id``, ``done``, ``ok``, ``number`` in the record and ``error``.

**Raises**

- `ShieldError`: For something that isn't on the list.

### Shield._change

```python
_change(group: list[Check], admin: bool) -> dict
```

The same for Linux and macOS.

**Arguments**

- `group` (`list[Check]`): The checks.
- `admin` (`bool`): Whether they need administrator rights.

**Returns**

- `dict`: By check, ``before``, ``done``, ``ok`` and ``error``.

### Shield.undo

```python
undo(numbers: list[int]) -> list[dict]
```

Put changes back, the newest first, from this computer's own record.

**Arguments**

- `numbers` (`list[int]`): Their numbers.

**Returns**

- `list[dict]`: For each: ``id``, ``number``, ``done`` and ``error``.

**Raises**

- `ShieldError`: When there is nothing to undo.

### Shield._back

```python
_back(group: dict, admin: bool) -> dict
```

Undo a group that needs the same rights.

**Arguments**

- `group` (`dict`): Check to its line in the record.
- `admin` (`bool`): Whether they need administrator rights.

**Returns**

- `dict`: By check, ``done`` and ``error``.

### Shield._known

```python
_known(id: str, undo: bool=False) -> Check
```

A check from the list.

**Arguments**

- `id` (`str`): Its id.
- `undo` (`bool`): Whether it is to be undone. Defaults to ``False``.

**Returns**

- `Check`: The check.

**Raises**

- `ShieldError`: When it isn't on the list, or only you can do it.

## describe

```python
describe(system: str) -> dict
```

The list for a system, to show next to what a device reported.

**Arguments**

- `system` (`str`): ``windows``, ``linux`` or ``mac``.

**Returns**

- `dict`: Check id to its texts.
