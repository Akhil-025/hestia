# modules/pluto/backtest.py

[Source](../../../../modules/pluto/backtest.py) · [Index](../../README.md)

Real strategy backtesting via vectorbt, replacing the previously-unused
vectorbt entry in requirements.txt.

Deliberately scoped to a single, well-understood strategy — an SMA
(simple moving average) crossover — rather than a general strategy
DSL. Hestia has no code-execution surface exposed to a voice/chat
assistant, so "backtest this arbitrary strategy" isn't a safe or
sane feature to expose; a fixed, parameterised strategy with two
window-length inputs is.

Parameter sweeps and equity curves
-------------------------------------------------
``sweep_sma_crossover`` runs a grid of (fast, slow) windows over one price
download and returns every combination's stats plus equity curves for the web
UI. It uses ``simulate_sma_crossover``, a small pure-Python simulator that
follows the same rules as the vectorbt run in ``backtest_sma_crossover``
(enter on the bar where the fast average crosses above the slow one, exit on
the cross below, trade at that bar's close, all-in, 0.1% fee per side, long
only). It exists because a grid of dozens of runs, and an equity curve per
run, is simpler and faster without building a vectorbt Portfolio each time,
and because it runs wherever vectorbt does not (vectorbt does not install on
Python 3.12). Its numbers have not been cross-checked against a live vectorbt
run; expect small differences (annualisation, how open trades are counted).

Picking the best cell of a grid on the same prices it was tested on is
in-sample fitting. The sweep reports how many cells beat buy-and-hold and the
median across the grid, so one lucky cell is visible as one lucky cell.

Known packaging caveat (documented so it isn't rediscovered blind):
vectorbt 1.1.0 imports `plotly.graph_objects.Scattermapbox`, which
newer Plotly (6.x+) renamed to `Scattermap` — importing vectorbt
against Plotly 6+ raises at import time. requirements.txt pins
`plotly<6` for this reason. If that pin is ever removed, vectorbt
must be re-verified or dropped.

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

## StrategyBacktester

```python
class StrategyBacktester
```

SMA-crossover backtest over a single ticker's trailing price history.

### StrategyBacktester.backtest_sma_crossover

```python
backtest_sma_crossover(ticker: str, fast_window: int=10, slow_window: int=50, initial_cash: float=100000.0, range_: str='1y') -> dict
```

Test how buying and selling at the crossing of two averages would have gone.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `fast_window` (`int`): How many days the quick average covers. Defaults to ``10``.
- `slow_window` (`int`): How many days the slow average covers. Defaults to ``50``.
- `initial_cash` (`float`): The money to begin with. Defaults to ``100000.0``.
- `range_` (`str`): How far back, such as ``1y``. Defaults to ``'1y'``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### StrategyBacktester.sweep_sma_crossover

```python
sweep_sma_crossover(ticker: str, fast_windows, slow_windows, initial_cash: float=100000.0, range_: str='1y') -> dict
```

Grid of (fast, slow) SMA windows over one download, with equity curves.
See the module docstring and ``_sweep_sma_crossover``. Never raises.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `fast_windows`: The lengths to try for the quick average.
- `slow_windows`: The lengths to try for the slow average.
- `initial_cash` (`float`): The money to begin with. Defaults to ``100000.0``.
- `range_` (`str`): How far back, such as ``1y``. Defaults to ``'1y'``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### StrategyBacktester._run_vectorbt

```python
_run_vectorbt(series, fast_window: int, slow_window: int, initial_cash: float) -> dict
```

Run the test and measure it.

**Arguments**

- `series`: The past prices.
- `fast_window` (`int`): How many days the quick average covers.
- `slow_window` (`int`): How many days the slow average covers.
- `initial_cash` (`float`): The money to begin with.

**Returns**

- `dict`: A dictionary with ``ticker``, ``fast_window``, ``slow_window``,
  ``total_return_pct``, ``buy_and_hold_pct``, ``max_drawdown_pct``, ``sharpe_ratio``
  and ``num_trades``.

## _sma

```python
_sma(closes: Sequence[float], window: int) -> list[Optional[float]]
```

Simple moving average; None until ``window`` closes exist.

**Arguments**

- `closes` (`Sequence[float]`): The closing prices.
- `window` (`int`): How many days the average covers.

**Returns**

- `list[Optional[float]]`: Simple moving average; None until ``window`` closes exist.

## simulate_sma_crossover

```python
simulate_sma_crossover(closes: Sequence[float], fast: int, slow: int, initial_cash: float=100000.0, fee: float=FEE_RATE) -> dict
```

Long-only SMA crossover over ``closes``. Returns stats and the equity curve.

Rules (match backtest_sma_crossover): buy everything on the bar where the
fast SMA crosses above the slow SMA, sell everything on the cross below,
both at that bar's close, paying ``fee`` per side. ``equity[i]`` is cash
plus holdings marked at ``closes[i]``; before both averages exist it is
just the starting cash.

**Arguments**

- `closes` (`Sequence[float]`): Long-only SMA crossover over ``closes``.
- `fast` (`int`): How many days the quick average covers.
- `slow` (`int`): How many days the slow average covers.
- `initial_cash` (`float`): The money to begin with. Defaults to ``100000.0``.
- `fee` (`float`): What each trade costs, as a share. Defaults to ``FEE_RATE``.

**Returns**

- `dict`: A dictionary with ``fast_window``, ``slow_window``, ``total_return_pct``,
  ``max_drawdown_pct``, ``sharpe_ratio``, ``num_trades``, ``in_market_at_end`` and
  ``equity``.

## _thin

```python
_thin(values: Sequence, max_points: int=CURVE_POINTS) -> list
```

Evenly thinned copy, always keeping the first and last element.

**Arguments**

- `values` (`Sequence`): The values.
- `max_points` (`int`): Maximum points. Defaults to ``CURVE_POINTS``.

**Returns**

- `list`: The entries, as a list.

## _thin_index

```python
_thin_index(n: int, max_points: int=CURVE_POINTS) -> list[int]
```

Choose evenly spread points, so that a chart stays small.

**Arguments**

- `n` (`int`): How many lives or courses to simulate.
- `max_points` (`int`): Maximum points. Defaults to ``CURVE_POINTS``.

**Returns**

- `list[int]`: The entries, each a ``int``.

## parse_window_list

```python
parse_window_list(raw, name: str) -> list[int]
```

'5, 10 20' / [5, 10] -> [5, 10, 20]; raises ValueError with a plain message.

**Arguments**

- `raw`: The value as you said it.
- `name` (`str`): Name to use.

**Returns**

- `list[int]`: The parsed window list.

**Raises**

- `ValueError`: If ``len(out) > MAX_SWEEP_VALUES``.

## _sweep_sma_crossover

```python
_sweep_sma_crossover(ticker: str, fast_windows, slow_windows, initial_cash: float=100000.0, range_: str='1y') -> dict
```

Run every (fast, slow) pair with fast < slow over one price download.

``data`` holds ``grid`` (one dict per cell, without curves), ``best_by_return``
and ``best_by_sharpe`` (the cell dicts), ``curves`` (dates, buy-and-hold, and
the equity curve of the best-by-return and best-by-Sharpe cells) and summary
counts. Never raises.

**Arguments**

- `ticker` (`str`): Ticker symbol.
- `fast_windows`: The lengths to try for the quick average.
- `slow_windows`: The lengths to try for the slow average.
- `initial_cash` (`float`): The money to begin with. Defaults to ``100000.0``.
- `range_` (`str`): How far back, such as ``1y``. Defaults to ``'1y'``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
