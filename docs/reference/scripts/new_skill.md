# scripts/new_skill.py

[Source](../../../scripts/new_skill.py) · [Index](../README.md)

Writes a new plugin for Hestia: one file in ``skills/`` that is picked up at the next start, and a test for it.

    python scripts/new_skill.py coin_flip --say "toss a coin" --about "Tosses a coin"
    python scripts/new_skill.py --check               look at every plugin in skills/ without starting Hestia

## main

```python
main(argv: 'list[str] | None'=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
