# modules/pluto/portfolio.py

[Source](../../../../modules/pluto/portfolio.py) · [Index](../../README.md)

Real mean-variance portfolio optimisation over the user's own tracked
investments (modules/pluto/db.py's `investments` table), using
PyPortfolioOpt. Replaces the previous state where PyPortfolioOpt sat in
requirements.txt entirely unused.

Design notes:
- Only operates on the user's *own* holdings (PlutoDB.get_investments()),
  grouped by ticker — this is "how should I rebalance what I already
  hold", not a general stock screener.
- Needs >= 2 distinct tickers with fetchable history to produce a
  meaningful efficient frontier; degrades to a clear, non-crashing
  message otherwise (a single holding has nothing to diversify against).
- Never raises out of `optimize()` — every failure path returns a
  response dict, matching the rest of Pluto's manager classes.

## _pypfopt

```python
_pypfopt()
```

PyPortfolioOpt, imported on first use (it is large and most sessions never optimise). The names are also
reachable as module attributes (``portfolio.EfficientFrontier``) so tests and callers can patch them.

**Returns**

- The value of ``tuple((__getattr__(n) for n in _PYPFOPT_NAMES))``.

## __getattr__

```python
__getattr__(name)
```

Look up an attribute that was not found normally.

**Arguments**

- `name`: Name to use.

**Returns**

- An attribute that was not found normally.

**Raises**

- `AttributeError`: If ``name not in _PYPFOPT_NAMES``.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _err

```python
_err(response: str) -> dict
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## PortfolioOptimizer

```python
class PortfolioOptimizer
```

Wraps PyPortfolioOpt's EfficientFrontier over the user's held tickers.

### PortfolioOptimizer.__init__

```python
__init__(db: PlutoDB, currency: str='₹')
```

Initialise the ``PortfolioOptimizer``.

**Arguments**

- `db` (`PlutoDB`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.

### PortfolioOptimizer._distinct_holdings

```python
_distinct_holdings() -> dict[str, float]
```

Return {name: total_quantity} for non-crypto, non-zero-quantity
holdings. Crypto is excluded: Yahoo's chart endpoint used by
fetch_price_history is equities/index-focused, and mixing a
24/7 crypto return series with equity trading-day series would
silently misalign the covariance matrix.

**Returns**

- `dict[str, float]`: {name: total_quantity} for non-crypto, non-zero-quantity holdings.

### PortfolioOptimizer.optimize

```python
optimize(risk_free_rate: float=0.03) -> dict
```

Work out how to divide your money for the best return at the risk.

**Arguments**

- `risk_free_rate` (`float`): What safe money brings in a year, as a share. Defaults to
  ``0.03``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PortfolioOptimizer._align_prices

```python
_align_prices(price_by_ticker: dict[str, list[float]])
```

Build a pandas DataFrame of aligned closing prices, truncated to the
shortest series (PyPortfolioOpt needs a rectangular price matrix;
tickers with different listing/history lengths won't naturally align).

**Arguments**

- `price_by_ticker` (`dict[str, list[float]]`): The past prices of each share.

**Returns**

- A pandas DataFrame of aligned closing prices.
