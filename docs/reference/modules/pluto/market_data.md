# modules/pluto/market_data.py

[Source](../../../../modules/pluto/market_data.py) · [Index](../../README.md)

Shared historical price-series fetching for Pluto's quant features
(portfolio.py, backtest.py). Kept separate from personal_finance.py's
_fetch_yahoo_price (which only needs the latest tick) because
optimize_portfolio and backtest_strategy both need a full OHLC time
series and would otherwise duplicate this exact HTTP/parsing logic.

Uses the same unauthenticated Yahoo Finance "chart" endpoint the rest
of Pluto already relies on — no API key, but best-effort and can be
rate-limited or blocked without notice. Every caller must treat a
MarketDataError as a normal, expected failure mode (missing ticker,
delisted symbol, Yahoo hiccup) and degrade gracefully rather than
propagate a stack trace to the user.

## retry_settings

```python
retry_settings() -> dict
```

A copy of the retry tuning currently in force.

**Returns**

- `dict`: A copy of the retry tuning currently in force.

## configure_retry

```python
configure_retry(**changes) -> dict
```

Change retry tuning (max_retries, delay, backoff, jitter); returns the new settings.

Unknown names and out-of-range values raise ValueError instead of being
ignored, so a typo can't leave the old setting in place unnoticed.

**Arguments**

- `**changes`: The fields to change.

**Returns**

- `dict`: The new settings.

**Raises**

- `ValueError`: If ``key == 'max_retries' and (int(value) != value or value < 1)``.

## MarketDataError

```python
class MarketDataError(Exception)
```

Raised when a historical price series can't be retrieved or is unusable.

## MarketDataThrottled

```python
class MarketDataThrottled(MarketDataError)
```

The data source answered 429 (or is still inside a Retry-After window).

A subclass of MarketDataError, so existing ``except MarketDataError``
handlers keep working; callers that want to say "rate-limited, try again
in N seconds" can catch this one first. ``retry_after`` is in seconds.

### MarketDataThrottled.__init__

```python
__init__(message: str, retry_after: Optional[float]=None)
```

Initialise the ``MarketDataThrottled``.

**Arguments**

- `message` (`str`): Message text.
- `retry_after` (`Optional[float]`): ``retry_after`` is in seconds. Optional.

## throttle_hint

```python
throttle_hint(exc: Exception) -> str
```

A short ' (rate-limited, try again in about Ns)' suffix, or '' for other errors.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `str`: A short ' (rate-limited, try again in about Ns)' suffix, or '' for other errors.

## PriceSeries

```python
class PriceSeries
```

Price series record.

### PriceSeries.available

```python
available() -> bool
```

Whether there are enough prices.

**Returns**

- `bool`: True if there are enough prices, otherwise False.

### PriceSeries.daily_returns

```python
daily_returns() -> list[float]
```

Simple day-over-day percentage returns, one shorter than closes.

**Returns**

- `list[float]`: Simple day-over-day percentage returns, one shorter than closes.

## normalise_ticker

```python
normalise_ticker(name: str) -> str
```

Mirror PersonalFinanceManager._fetch_yahoo_price's ticker normalisation
so a name typed the same way ("HDFC Bank") resolves to the same symbol
across log_expense-style tracking and the new quant features.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The cleaned ticker.

## fetch_price_history

```python
fetch_price_history(ticker: str, range_: str='1y', interval: str='1d') -> PriceSeries
```

Fetch a daily close-price history for `ticker` from Yahoo Finance.
Raises MarketDataError (never a bare requests exception) on any failure
so callers can catch a single, documented exception type. A 429 raises
its subclass MarketDataThrottled, is not retried, and starts a cooldown
(the server's Retry-After, else a default) during which further calls
fail fast instead of hitting the API again. Every outcome is recorded in
modules/pluto/throttle.py's MONITOR.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `range_` (`str`): How far back, such as ``1y``. Defaults to ``'1y'``.
- `interval` (`str`): How many seconds between two looks. Defaults to ``'1d'``.

**Returns**

- `PriceSeries`: A daily close-price history for `ticker` from Yahoo Finance.

**Raises**

- `MarketDataThrottled`: If ``remaining > 0``.

## _fetch_price_history_once

```python
_fetch_price_history_once(ticker: str, range_: str, interval: str) -> PriceSeries
```

Fetch prices from Yahoo once.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `range_` (`str`): How far back, such as ``1y``.
- `interval` (`str`): How many seconds between two looks.

**Returns**

- `PriceSeries`: The ``PriceSeries``.

**Raises**

- `MarketDataError`: If ``len(closes) < 2``.
- `MarketDataThrottled`: If ``MONITOR.note_http(SOURCE, getattr(err_resp, 'status_code', None), g...``.
