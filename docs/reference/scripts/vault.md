# scripts/vault.py

[Source](../../../scripts/vault.py) · [Index](../README.md)

Puts passwords and keys into Hestia's encrypted vault, and takes them out again in your terminal only.

    python scripts/vault.py put NAME ["what it is for"]     asks for the value without showing it
    python scripts/vault.py list | show NAME | drop NAME

In the config, write ``vault:NAME`` where the value belongs.

## main

```python
main(argv: list[str] | None=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
