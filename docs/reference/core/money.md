# core/money.py

[Source](../../../core/money.py) · [Index](../README.md)

Amounts the way India writes them: ₹12,34,567.50. Other currencies keep groups of three.

## money

```python
money(value: float, symbol: str='₹', places: int=0) -> str
```

An amount of money.

**Arguments**

- `value` (`float`): The amount.
- `symbol` (`str`): The sign of the currency. Defaults to ``'₹'``.
- `places` (`int`): Digits after the point. Defaults to ``0``.

**Returns**

- `str`: Such as ``₹12,34,567``.
