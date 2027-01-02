# scripts/connect_mail.py

[Source](../../../scripts/connect_mail.py) · [Index](../README.md)

Connects a mailbox or a calendar to Hestia. What you type here goes into her encrypted vault on this computer and nowhere else.

    python scripts/connect_mail.py                connect a mailbox (asks for the address and an app password)
    python scripts/connect_mail.py --calendar     connect a calendar by its private link (read only)
    python scripts/connect_mail.py --list         what is connected
    python scripts/connect_mail.py --remove NAME  disconnect one

## mailbox

```python
mailbox() -> int
```

Connect a mailbox.

**Returns**

- `int`: 0 when it worked.

## calendar

```python
calendar() -> int
```

Connect a calendar by its link.

**Returns**

- `int`: 0 when it worked.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
