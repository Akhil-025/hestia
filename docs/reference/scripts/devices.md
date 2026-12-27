# scripts/devices.py

[Source](../../../scripts/devices.py) · [Index](../README.md)

Connect or remove devices without the web page, for a computer without a screen.

    python scripts/devices.py add                  a code for a phone, tablet or computer
    python scripts/devices.py add --for companion  a code for the companion program
    python scripts/devices.py tv K7QP-3MXA         let the TV that shows this code join
    python scripts/devices.py list
    python scripts/devices.py remove "Old phone"

## main

```python
main(argv: list[str] | None=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
