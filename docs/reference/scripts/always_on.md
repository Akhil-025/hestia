# scripts/always_on.py

[Source](../../../scripts/always_on.py) · [Index](../README.md)

Makes Hestia start by itself and come back after a crash, on Windows, macOS and Linux (a Raspberry Pi too).

    python scripts/always_on.py install      start with the computer from now on, and start now
    python scripts/always_on.py install --voice    the same, and keep listening for "Hey Hestia" here
    python scripts/always_on.py status       is it running, and can your devices reach it
    python scripts/always_on.py uninstall
    python scripts/always_on.py show         print what would be installed, change nothing

It runs ``python main.py --headless --quiet``: everything except the terminal and the wake word. Nothing needs administrator
rights. On Windows it starts when you sign in.

## command

```python
command() -> list[str]
```

What is started: everything without a terminal, or with the wake word when you asked for ``--voice``.

**Returns**

- `list[str]`: Python without a console window on Windows, and its arguments.

## task_xml

```python
task_xml(cmd: list[str], user: str) -> str
```

The Windows task: at sign-in, no time limit, also on battery, again a minute after a crash.

**Arguments**

- `cmd` (`list[str]`): The command.
- `user` (`str`): Whose sign-in starts it.

**Returns**

- `str`: The XML that ``schtasks`` reads.

## plist

```python
plist(cmd: list[str]) -> str
```

The macOS launch agent.

**Arguments**

- `cmd` (`list[str]`): The command.

**Returns**

- `str`: The property list.

## unit

```python
unit(cmd: list[str]) -> str
```

The Linux service.

**Arguments**

- `cmd` (`list[str]`): The command.

**Returns**

- `str`: The unit file.

## target

```python
target() -> tuple[str, Path, str]
```

What this system needs.

**Returns**

- `tuple[str, Path, str]`: The kind (``task``, ``launchd`` or ``systemd``), the file and its text.

## call

```python
call(*cmd: str) -> tuple[bool, str]
```

Run a system command.

**Arguments**

- `*cmd` (`str`): The command.

**Returns**

- `tuple[bool, str]`: Whether it worked and what it said.

## startup_folder

```python
startup_folder() -> Path
```

The Windows folder whose contents start at sign-in, for computers that don't allow tasks.

**Returns**

- `Path`: The file in it.

## install

```python
install() -> str
```

Install and start.

**Returns**

- `str`: What to tell you.

**Raises**

- `RuntimeError`: When the system refuses.

## uninstall

```python
uninstall() -> str
```

Remove it again.

**Returns**

- `str`: What to tell you.

## status

```python
status() -> str
```

Whether Hestia answers, and whether other devices can reach it.

**Returns**

- `str`: The answer.

## main

```python
main(argv: list[str] | None=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
