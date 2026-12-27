# core/wake_phrase.py

[Source](../../../core/wake_phrase.py) · [Index](../README.md)

Finds "Hey Hestia" at the start of what a phone heard. Speech recognition rarely knows the name and writes "Hey, Estia" or
"Hey has tia", so the words are compared by likeness. A greeting is needed unless the name itself was heard clearly.

## _like

```python
_like(word: str) -> float
```

How much a word looks like the name.

**Arguments**

- `word` (`str`): The word in small letters.

**Returns**

- `float`: 0 to 1.

## woke

```python
woke(text: str) -> tuple[bool, str]
```

Whether some words begin with the wake phrase.

**Arguments**

- `text` (`str`): What was heard.

**Returns**

- `tuple[bool, str]`: Whether it did, and what you said after it.
