# modules/tethys/runner.py

[Source](../../../../modules/tethys/runner.py) · [Index](../../README.md)

Runs one catalogue operation in Windows PowerShell and returns what it said.

* Values are passed as base64 JSON and read as ``$P``; nothing you typed is ever part of the script.
* An operation that needs administrator rights starts its own elevated PowerShell, so Windows shows its usual
  permission prompt every time. Hestia itself never runs elevated and never sees a password.
* State before, the change and the check afterwards run in that one process, so there is one prompt per change.

## RunnerError

```python
class RunnerError(RuntimeError)
```

The command couldn't be run at all. The message is shown to the user.

## on_windows

```python
on_windows() -> bool
```

Whether this computer runs Windows.

**Returns**

- `bool`: True if so.

## powershell

```python
powershell() -> str
```

Windows PowerShell's full path, so a planted ``powershell.exe`` on PATH is never used.

**Returns**

- `str`: The path.

## _data

```python
_data(name: str, value: Any) -> str
```

A PowerShell line that sets ``$name`` to *value*, carried as base64 so it can't be read as code.

**Arguments**

- `name` (`str`): Variable name.
- `value` (`Any`): JSON-serialisable value.

**Returns**

- `str`: The line.

## build

```python
build(script: str, params: dict, before: str='', verify: str='', state: Any=None, check: str='', waits: tuple=(0, 700, 1500, 3000)) -> str
```

The complete PowerShell for one operation.

**Arguments**

- `script` (`str`): The operation's template.
- `params` (`dict`): Its values (``$P``).
- `before` (`str`): Reads the state first. Defaults to ``''``.
- `verify` (`str`): Reads the result afterwards. Defaults to ``''``.
- `state` (`Any`): For an undo, the saved state (``$B``). Optional.
- `check` (`str`): Gives true when the wanted state is there; its answer becomes ``held``. Defaults to ``''``.
- `waits` (`tuple`): Milliseconds to wait before each look. Defaults to four looks within about five seconds.

**Returns**

- `str`: PowerShell that leaves its JSON result in ``$J``.

## readable

```python
readable(script: str, params: dict) -> str
```

The command as shown for approval, with its values written in.

**Arguments**

- `script` (`str`): The template.
- `params` (`dict`): Its values.

**Returns**

- `str`: PowerShell to read, not to run.

## PowerShellRunner

```python
class PowerShellRunner
```

Runs operations on this computer.

### PowerShellRunner.__init__

```python
__init__(exe: Optional[str]=None) -> None
```

Create the runner.

**Arguments**

- `exe` (`Optional[str]`): PowerShell to use; Windows PowerShell when omitted. Optional.

### PowerShellRunner.run

```python
run(script: str, params: dict, *, before: str='', verify: str='', state: Any=None, admin: bool=False, window: bool=False, timeout: int=120, check: str='') -> dict
```

Run one operation and wait for it.

**Arguments**

- `script` (`str`): The template.
- `params` (`dict`): Its values.
- `before` (`str`): Reads the state first. Defaults to ``''``.
- `verify` (`str`): Reads the result afterwards. Defaults to ``''``.
- `state` (`Any`): The saved state, for an undo. Optional.
- `admin` (`bool`): Ask Windows for administrator rights. Defaults to ``False``.
- `window` (`bool`): Show the console, for commands that ask you something. Defaults to ``False``.
- `timeout` (`int`): Seconds to wait. Defaults to ``120``.
- `check` (`str`): Gives true when the wanted state is there. Defaults to ``''``.

**Returns**

- `dict`: ``ok``, ``before``, ``output``, ``after``, ``error`` and ``held``: whether the state was seen, None when it couldn't be told.

**Raises**

- `RunnerError`: When it couldn't start, was refused at the prompt or took too long.

### PowerShellRunner._run

```python
_run(full: str, folder: Path, admin: bool, window: bool, timeout: int) -> dict
```

Write the script, start it and read the result.

The elevated process re-reads the file, so it checks the file's hash first: if anything changed it between
your yes and the prompt, nothing runs.

**Arguments**

- `full` (`str`): The complete script.
- `folder` (`Path`): A new, private folder.
- `admin` (`bool`): Elevate.
- `window` (`bool`): Show the console.
- `timeout` (`int`): Seconds to wait.

**Returns**

- `dict`: The operation's result.

**Raises**

- `RunnerError`: When it couldn't start, was refused or took too long.
