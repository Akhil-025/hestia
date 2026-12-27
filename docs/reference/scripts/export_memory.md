# scripts/export_memory.py

[Source](../../../scripts/export_memory.py) · [Index](../README.md)

scripts/export_memory.py - back up Hestia's memory without starting Hestia.

    python scripts/export_memory.py                     # JSON file next to the database
    python scripts/export_memory.py --format markdown   # readable Markdown instead
    python scripts/export_memory.py --stdout            # print instead of writing a file
    python scripts/export_memory.py --db path/to/mnemosyne.db --out backups/

Opens the SQLite database directly (read-only use), so it works while Hestia is
stopped and needs neither ChromaDB nor Ollama.

## main

```python
main(argv=None) -> int
```

Save what Hestia remembers, from the command line.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
