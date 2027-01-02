# scripts/import_funds.py

[Source](../../../scripts/import_funds.py) · [Index](../README.md)

Brings the funds of a CAMS/KFintech statement (a PDF with a password) into Pluto. The password is asked for here and isn't kept; the file is
read on this computer, and nothing is saved before you say yes.

    python scripts/import_funds.py "C:\Users\me\Downloads\statement.pdf"
    python scripts/import_funds.py statement.pdf --show     only show what is in it

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
