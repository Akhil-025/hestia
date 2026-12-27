# modules/pluto/forecasting.py

[Source](../../../../modules/pluto/forecasting.py) · [Index](../../README.md)

Spending forecasting via LightGBM, trained on the user's own logged
expenses (modules/pluto/db.py's `expenses` table). Replaces the previously
-unused lightgbm entry in requirements.txt.

Deliberately local-data-only: unlike market_intelligence.py's stock
"quant_score" (which depends on a Postgres/TimescaleDB market-data
pipeline that isn't wired up in the laptop_config.yaml single-user
deployment), this trains a small model on the user's own SQLite expense
history every time it runs. That fits Hestia's "local-first" design
far better than a pretrained/registry model would, and it's honest
about what it is: a short-horizon trend extrapolation, not a market
predictor.

The model is deliberately tiny (LightGBM with a handful of trees, no
external labels) — this is meant to answer "at this rate, what will I
spend next week", not to be a rigorous forecasting product.

Uncertainty ranges
---------------------------------
Every forecast also carries an 80% range, not just a point estimate. How it
is built, so nobody mistakes it for more than it is:

* The model is re-fitted on a growing window and asked to predict each of
  the last few real days (a walk-forward backtest, never scoring a day it
  was trained on). The root-mean-square of those misses is ``sigma``, the
  typical one-day error. Too few misses (< MIN_RESIDUALS) falls back to the
  spread of recent daily spending and says so.
* A day's range is prediction +/- 1.2816 * sigma, widened by 10% per day
  ahead because each step feeds on the previous prediction. The widening is
  a rule of thumb, not something fitted. The low end is cut at zero.
* The total's range combines the daily errors as if independent
  (square root of the sum of squares), so it can come out a little narrow
  when errors are correlated, as they are after a big purchase.
* Spending is lumpy and skewed; a symmetric band is a simplification.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.85) -> dict
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.85``.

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

## SpendForecaster

```python
class SpendForecaster
```

Spend forecaster.

### SpendForecaster.__init__

```python
__init__(db: PlutoDB, currency: str='₹')
```

Initialise the ``SpendForecaster``.

**Arguments**

- `db` (`PlutoDB`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.

### SpendForecaster._daily_totals

```python
_daily_totals() -> dict[date, float]
```

Bucket every logged expense into its calendar day and sum. Days
with zero spending are NOT present here yet — _dense_series()
below fills those gaps with 0.0 so the model sees genuine "no
spend that day" signal rather than a hole in the index.

**Returns**

- `dict[date, float]`: Bucket every logged expense into its calendar day and sum.

### SpendForecaster._dense_series

```python
_dense_series(totals: dict[date, float]) -> tuple[list[date], list[float]]
```

Fill the days without spending with zero.

**Arguments**

- `totals` (`dict[date, float]`): The sums.

**Returns**

- `tuple[list[date], list[float]]`: In this order: ``days`` and ``values``.

### SpendForecaster._build_features

```python
_build_features(days: list[date], values: list[float]) -> tuple[list[list[float]], list[float]]
```

For each day i >= LOOKBACK_WINDOW, build a feature row from the
preceding LOOKBACK_WINDOW days plus day-of-week, with `values[i]`
as the label. Pure lag/rolling features — no leakage from the
future.

**Arguments**

- `days` (`list[date]`): Number of days.
- `values` (`list[float]`): The values.

**Returns**

- `tuple[list[list[float]], list[float]]`: In this order: ``X`` and ``y``.

### SpendForecaster._walk_forward_residuals

```python
_walk_forward_residuals(X: list[list[float]], y: list[float]) -> list[float]
```

Actual minus predicted for the most recent days, each predicted by a
model that never saw that day. Returns [] when there is too little data.

**Arguments**

- `X` (`list[list[float]]`): What is known about each day.
- `y` (`list[float]`): What was spent on each day.

**Returns**

- `list[float]`: Actual minus predicted for the most recent days, each predicted by a model
  that never saw that day.

### SpendForecaster._interval_sigma

```python
_interval_sigma(residuals: list[float], values: list[float]) -> tuple[float, str]
```

(typical one-day error, where it came from).

**Arguments**

- `residuals` (`list[float]`): How far past forecasts were off.
- `values` (`list[float]`): The values.

**Returns**

- `tuple[float, str]`: (typical one-day error, where it came from).

### SpendForecaster._build_interval

```python
_build_interval(predictions: list[float], sigma: float) -> dict
```

80% range per day and for the total, from the one-day error ``sigma``.

**Arguments**

- `predictions` (`list[float]`): The expected values.
- `sigma` (`float`): How much the values go up and down.

**Returns**

- `dict`: A dictionary with ``daily_lower``, ``daily_upper``, ``total_lower`` and
  ``total_upper``.

### SpendForecaster.forecast

```python
forecast(horizon_days: int=FORECAST_HORIZON_DAYS) -> dict
```

Forecast what you will spend.

**Arguments**

- `horizon_days` (`int`): How many days ahead. Defaults to ``FORECAST_HORIZON_DAYS``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### SpendForecaster._fit_model

```python
_fit_model(X: list[list[float]], y: list[float])
```

Train a small model on your spending.

**Arguments**

- `X` (`list[list[float]]`): What is known about each day.
- `y` (`list[float]`): What was spent on each day.

**Returns**

- The trained model.

### SpendForecaster._fmt

```python
_fmt(amount: float) -> str
```

Write an amount in your currency.

**Arguments**

- `amount` (`float`): Amount of money.

**Returns**

- `str`: The formatted text.
