# core/hinglish.py

[Source](../../../core/hinglish.py) · [Index](../README.md)

Everyday requests in Hinglish, put into the English that every ability understands: "mujhe kal 9 baje doctor ko call karna yaad
dilana", "500 rupaye petrol pe kharch kiye", "bedroom ki light band karo". Your own words (names, tasks) stay as they are, and
a sentence that fits no rule is left alone for the language model. Emergencies are not touched: ``core/urgent.py`` reads them.

## english

```python
english(text: str) -> str
```

A Hinglish request in English.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The English request; the same text when no rule fits.
