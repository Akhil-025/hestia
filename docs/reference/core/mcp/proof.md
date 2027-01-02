# core/mcp/proof.py

[Source](../../../../core/mcp/proof.py) · [Index](../../README.md)

Checks a text that a language model wrote: every sum, every conversion of units, and every number that it backs with a receipt. A receipt is
the short mark, such as ``H-7K2Q``, that stands on each answer of Hestia. The model can't invent one, because Hestia knows which she gave.

## _value

```python
_value(text: str) -> float
```

A number as a value.

**Arguments**

- `text` (`str`): Such as "2,828.3".

**Returns**

- `float`: The value.

## _near

```python
_near(a: float, b: float, said: str) -> bool
```

Whether a number in a text is a fair rounding of another.

**Arguments**

- `a` (`float`): What the text says.
- `b` (`float`): What is right.
- `said` (`str`): How it was written, which shows how exact it claims to be.

**Returns**

- `bool`: True within half a step of its last digit, or half a percent.

## conversions

```python
conversions(text: str) -> list[tuple[str, str]]
```

The conversions in a text that are wrong.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[tuple[str, str]]`: The conversion as it stands, and the right one. Units that Hestia doesn't know aren't judged.

## check

```python
check(text: str, receipts: dict[str, str]) -> dict
```

Look a text over.

**Arguments**

- `text` (`str`): What a model wrote.
- `receipts` (`dict[str, str]`): The answers that Hestia gave to this app, by their mark.

**Returns**

- `dict`: ``ok``; ``wrong``, each with ``said`` and ``right``; ``backed``, the number of statements that agree with their receipt; and
  ``unbacked``, sentences with a number that rest on nothing.

## summary

```python
summary(found: dict) -> Optional[str]
```

The result in words.

**Arguments**

- `found` (`dict`): From ``check``.

**Returns**

- `Optional[str]`: A few lines.
