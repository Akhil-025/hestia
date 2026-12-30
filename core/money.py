"""
core/money.py

Amounts the way India writes them: ₹12,34,567.50. Other currencies keep groups of three.
"""
from __future__ import annotations


def money(value: float, symbol: str = "₹", places: int = 0) -> str:
    """An amount of money.

    Args:
        value (float): The amount.
        symbol (str): The sign of the currency. Defaults to ``'₹'``.
        places (int): Digits after the point. Defaults to ``0``.

    Returns:
        str: Such as ``₹12,34,567``.
    """
    if symbol.strip() not in ("₹", "Rs", "Rs.", "INR"):
        return f"{symbol}{value:,.{places}f}"
    whole, _, rest = f"{abs(value):.{places}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups = [tail]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    minus = "-" if value < 0 and (whole.strip("0") or rest.strip("0")) else ""
    return f"{minus}{symbol}{','.join(groups)}" + (f".{rest}" if rest else "")
