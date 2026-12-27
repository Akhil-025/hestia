# scripts/backup.py

[Source](../../../scripts/backup.py) · [Index](../README.md)

Encrypted backups from the command line; also the way back on a new computer.

    python scripts/backup.py make [FOLDER]
    python scripts/backup.py phrase                 show the recovery phrase to write down
    python scripts/backup.py test FILE              can it be opened
    python scripts/backup.py restore FILE           stop Hestia first

## main

```python
main(argv: list[str] | None=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
