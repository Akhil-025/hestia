# core/anki.py

[Source](../../../core/anki.py) · [Index](../README.md)

Writes cards to learn from as a package that Anki imports.

## deck

```python
deck(title: str, rows: list[tuple[str, str]], path: Path) -> None
```

A deck for Anki.

**Arguments**

- `title` (`str`): Its name.
- `rows` (`list[tuple[str, str]]`): Front and back of each card.
- `path` (`Path`): The .apkg to write.
