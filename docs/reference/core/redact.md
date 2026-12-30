# core/redact.py

[Source](../../../core/redact.py) · [Index](../README.md)

Hides passwords, keys, card numbers and one-time codes in a text before it leaves this computer or is written to a log.

It goes by patterns, so a secret with an unusual form can slip through. The values of your own keys (``.env``) are known exactly and
are always hidden.

## _is_card

```python
_is_card(digits: str) -> bool
```

Whether a number has the check digit of a payment card.

**Arguments**

- `digits` (`str`): Only digits.

**Returns**

- `bool`: True for 13 to 19 digits that pass the Luhn test.

## redact

```python
redact(text: str) -> str
```

Replace what looks like a secret with ``[hidden]``.

**Arguments**

- `text` (`str`): Any text.

**Returns**

- `str`: The same text without keys, passwords, one-time codes and card numbers.
