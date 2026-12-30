# core/devanagari.py

[Source](../../../core/devanagari.py) · [Index](../README.md)

Hindi in its own script, written the way people type it: "कल सुबह सात बजे उठाना" becomes "kal subah saat baje uthana". The speech
model writes Hindi in Devanagari, while Hestia's rules for Hinglish (``core/hinglish.py``) read Latin letters.

## _word

```python
_word(w: str) -> str
```

One word in Latin letters.

**Arguments**

- `w` (`str`): The word in Devanagari.

**Returns**

- `str`: The word as it is usually typed.

## romanise

```python
romanise(text: str) -> str
```

A text whose Devanagari words are written in Latin letters.

**Arguments**

- `text` (`str`): What was heard.

**Returns**

- `str`: The same text; unchanged when it holds no Devanagari.
