# modules/tethys/office_check.py

[Source](../../../../modules/tethys/office_check.py) · [Index](../../README.md)

Reopens an OpenDocument file and counts what is in it, without LibreOffice.

## check

```python
check(path: Path) -> dict
```

Sheets, pages, paragraphs and cells showing an error value.

**Raises**

- `ValueError`: When it is not a readable OpenDocument file.
