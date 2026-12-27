# scripts/cleanup_memory_junk.py

[Source](../../../scripts/cleanup_memory_junk.py) · [Index](../README.md)

One-off: remove junk facts ('what: my name', 'hi my name: akhil').
Run scripts/export_memory.py FIRST. Dry-run by default; pass --apply to delete.

## main

```python
main(argv=None) -> int
```

Find and remove facts that were saved by mistake.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
