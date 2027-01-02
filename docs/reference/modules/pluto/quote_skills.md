# modules/pluto/quote_skills.py

[Source](../../../../modules/pluto/quote_skills.py) · [Index](../../README.md)

What a share or the market stands at now. A look ahead is another ability; "price" alone never means a forecast.

## share_price

```python
share_price(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

The price of a share now, or the Nifty and the Sensex.

Say, for example: "what is the stock price of TCS today".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is the company, ``m`` the market.

**Returns**

- `tuple[str, dict]`: The price, and the change since the last close when that is known.

**Raises**

- `ValueError`: When no price can be had.
