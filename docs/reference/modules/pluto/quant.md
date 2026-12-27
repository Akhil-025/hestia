# modules/pluto/quant.py

[Source](../../../../modules/pluto/quant.py) · [Index](../../README.md)

modules/pluto/quant.py  -  forecasting, regimes and portfolio construction on your own holdings

Forecasting (outputs a distribution, and says honestly whether it beats a random walk):
    forecast_models / walk_forward      drift, AR(1), Holt exponential smoothing, Kalman local level; rolling-origin
                                        validation picks weights by out-of-sample error; intervals from those errors
    fit_garch / garch_forecast          GARCH(1,1) volatility by maximum likelihood
    fit_hmm                             two-state Gaussian hidden Markov model of returns (calm / turbulent regimes)
    engle_granger                       cointegration of two prices, half-life and current spread z-score

Portfolio construction (long-only, with per-holding bounds):
    min_variance, max_sharpe, mean_variance (risk aversion + turnover cost), risk_parity (equal risk contribution),
    hrp (hierarchical risk parity), black_litterman (your views blended with market-implied returns), efficient_frontier
    Expected returns are shrunk toward long-run class assumptions (Bayesian update) because one year of prices says
    little about future returns; the covariance is shrunk toward its diagonal.

Tail metrics: skewness, kurtosis, Cornish-Fisher VaR, Calmar, tracking error, information ratio, up/down capture.

QuantManager wraps these for Pluto intents, reading positions and history through RiskManager.

## _ar1

```python
_ar1(r: np.ndarray) -> tuple[float, float]
```

How much one day's return carries over to the next.

**Arguments**

- `r` (`np.ndarray`): The daily returns.

**Returns**

- `tuple[float, float]`: In this order: ``c`` and ``phi``.

## _holt

```python
_holt(y: np.ndarray) -> tuple[float, float]
```

Best (alpha, beta) for Holt's linear method on a small grid, by one-step squared error.

**Arguments**

- `y` (`np.ndarray`): The values.

**Returns**

- `tuple[float, float]`: Best (alpha, beta) for Holt's linear method on a small grid, by
  one-step squared error.

## _kalman_level

```python
_kalman_level(y: np.ndarray, ratio: float) -> float
```

Filtered level of a local-level model (signal/noise variance ratio *ratio*).

**Arguments**

- `y` (`np.ndarray`): The values.
- `ratio` (`float`): How fast the level moves against the noise.

**Returns**

- `float`: Filtered level of a local-level model (signal/noise variance ratio *ratio*).

## forecast_models

```python
forecast_models(logp: np.ndarray, h: int, holt: Optional[tuple[float, float]]=None) -> dict[str, float]
```

h-step-ahead forecasts of the log price from each model (Holt parameters fitted here unless given).

**Arguments**

- `logp` (`np.ndarray`): The prices as logarithms.
- `h` (`int`): How many days ahead.
- `holt` (`Optional[tuple[float, float]]`): The settings of the trend method; worked out when left
  out.

**Returns**

- `dict[str, float]`: A dictionary with ``random walk`` and ``drift``.

## walk_forward

```python
walk_forward(logp: np.ndarray, h: int, origins: int=40) -> dict
```

Rolling-origin test: from each of the last *origins* dates, forecast h days ahead with data up to that date only.

**Arguments**

- `logp` (`np.ndarray`): The prices as logarithms.
- `h` (`int`): How many days ahead.
- `origins` (`int`): From how many past days to test the forecast. Defaults to ``40``.

**Returns**

- `dict`: A dictionary with the details.

**Raises**

- `ValueError`: If ``not errs``.

## ensemble_forecast

```python
ensemble_forecast(prices: np.ndarray, h: int) -> dict
```

Forecast a price with several simple methods, and test them on the past.

**Arguments**

- `prices` (`np.ndarray`): Price series.
- `h` (`int`): How many days ahead.

**Returns**

- `dict`: A dictionary with ``horizon``, ``last``, ``median``, ``p10``, ``p90``, ``p2_5``,
  ``p97_5``, ``models``, ``weights``, ``rmse``, ``ensemble_rmse``,
  ``skill_vs_random_walk`` and ``origins``.

**Raises**

- `ValueError`: If ``p.size < MIN_POINTS * 3``.

## fit_garch

```python
fit_garch(r: np.ndarray) -> dict
```

GARCH(1,1) on daily returns by maximum likelihood (Gaussian). Returns omega, alpha, beta and the last variance.

**Arguments**

- `r` (`np.ndarray`): The daily returns.

**Returns**

- `dict`: A dictionary with ``omega``, ``alpha``, ``beta``, ``persistence``, ``next_var``,
  ``long_run_var`` and ``half_life_days``.

**Raises**

- `ValueError`: If ``x.size < 100``.

## garch_forecast

```python
garch_forecast(g: dict, days: int) -> float
```

Average daily variance over the next *days*, then annualised volatility.

**Arguments**

- `g` (`dict`): The model of the fluctuations.
- `days` (`int`): How many days.

**Returns**

- `float`: Average daily variance over the next *days*, then annualised volatility.

## fit_hmm

```python
fit_hmm(r: np.ndarray, iters: int=150, seed: int=3) -> dict
```

Two-state Gaussian HMM by Baum-Welch (scaled). State 0 = calmer (lower volatility).

**Arguments**

- `r` (`np.ndarray`): The daily returns.
- `iters` (`int`): How many steps to calculate. Defaults to ``150``.
- `seed` (`int`): Random seed. Defaults to ``3``.

**Returns**

- `dict`: A dictionary with ``mu``, ``sd``, ``A``, ``current``, ``share_of_time``,
  ``expected_days``, ``loglik`` and ``path``.

**Raises**

- `ValueError`: If ``n < 120``.

## engle_granger

```python
engle_granger(y: np.ndarray, x: np.ndarray) -> dict
```

log y = a + b log x + e; ADF (one lag) on e. Cointegrated if the t-stat is below the 5% critical value.

**Arguments**

- `y` (`np.ndarray`): The logarithm of the second price.
- `x` (`np.ndarray`): The logarithm of the first price.

**Returns**

- `dict`: A dictionary with ``hedge_ratio``, ``t_stat``, ``cointegrated``, ``significance``,
  ``half_life_days`` and ``spread_z``.

**Raises**

- `ValueError`: If ``n < 60``.

## shrink_cov

```python
shrink_cov(R: np.ndarray, intensity: float=0.2) -> np.ndarray
```

Estimate how holdings move together, held back where the data are thin.

**Arguments**

- `R` (`np.ndarray`): The daily returns, one column for each holding.
- `intensity` (`float`): How strongly to correct the figures, from 0 to 1. Defaults to ``0.2``.

**Returns**

- `np.ndarray`: How holdings move together.

## bayes_mean

```python
bayes_mean(sample_annual: np.ndarray, vol_annual: np.ndarray, years: float, prior_annual: np.ndarray, prior_sd: float=0.05) -> np.ndarray
```

Posterior mean of each asset's return: precision-weighted blend of a prior and the sample mean.

**Arguments**

- `sample_annual` (`np.ndarray`): The returns in the data.
- `vol_annual` (`np.ndarray`): How much the value goes up and down in a year.
- `years` (`float`): Number of years.
- `prior_annual` (`np.ndarray`): The return that was assumed before looking at the data.
- `prior_sd` (`float`): How unsure that assumption is. Defaults to ``0.05``.

**Returns**

- `np.ndarray`: Posterior mean of each asset's return: precision-weighted blend of a prior and
  the sample mean.

## project_box_simplex

```python
project_box_simplex(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray
```

Euclidean projection onto {sum w = 1, lo <= w <= hi} (bisection on the shift).

**Arguments**

- `v` (`np.ndarray`): The shares that aren't within their limits yet.
- `lo` (`np.ndarray`): The smallest share a holding may have.
- `hi` (`np.ndarray`): The largest share a holding may have.

**Returns**

- `np.ndarray`: Euclidean projection onto {sum w = 1, lo <= w <= hi} (bisection on the shift).

## _bounds

```python
_bounds(n: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]
```

Limits for the share of each holding that can be kept.

**Arguments**

- `n` (`int`): How many lives or courses to simulate.
- `lo` (`float`): The smallest share a holding may have.
- `hi` (`float`): The largest share a holding may have.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Limits for the share of each holding that can be kept.

## _solve

```python
_solve(obj: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray], n: int, lo: float, hi: float, w0: Optional[np.ndarray]=None, iters: int=3000) -> np.ndarray
```

Projected gradient descent with backtracking, from equal weights (or w0).

**Arguments**

- `obj` (`Callable[[np.ndarray], float]`): The function whose value should become small.
- `grad` (`Callable[[np.ndarray], np.ndarray]`): Gives the direction in which the value grows
  fastest.
- `n` (`int`): How many holdings there are.
- `lo` (`float`): The smallest share a holding may have.
- `hi` (`float`): The largest share a holding may have.
- `w0` (`Optional[np.ndarray]`): The mix to start from. Optional.
- `iters` (`int`): How many steps to calculate. Defaults to ``3000``.

**Returns**

- `np.ndarray`: Projected gradient descent with backtracking, from equal weights (or w0).

## min_variance

```python
min_variance(S: np.ndarray, lo: float=0.0, hi: float=1.0) -> np.ndarray
```

The mix with the least fluctuation.

**Arguments**

- `S` (`np.ndarray`): How the holdings move together.
- `lo` (`float`): The smallest share a holding may have. Defaults to ``0.0``.
- `hi` (`float`): The largest share a holding may have. Defaults to ``1.0``.

**Returns**

- `np.ndarray`: The mix with the least fluctuation.

## mean_variance

```python
mean_variance(mu: np.ndarray, S: np.ndarray, risk_aversion: float=3.0, lo: float=0.0, hi: float=1.0, w0: Optional[np.ndarray]=None, cost: float=0.0) -> np.ndarray
```

max w'mu - (lambda/2) w'Sw - cost * sum|w - w0|, the cost term smoothed so gradient steps work.

**Arguments**

- `mu` (`np.ndarray`): The return to expect.
- `S` (`np.ndarray`): How the holdings move together.
- `risk_aversion` (`float`): How much you dislike risk; higher is more careful. Defaults to
  ``3.0``.
- `lo` (`float`): The smallest share a holding may have. Defaults to ``0.0``.
- `hi` (`float`): The largest share a holding may have. Defaults to ``1.0``.
- `w0` (`Optional[np.ndarray]`): The mix to start from. Optional.
- `cost` (`float`): What trading costs, as a share. Defaults to ``0.0``.

**Returns**

- `np.ndarray`: max w'mu - (lambda/2) w'Sw - cost * sum|w - w0|, the cost term smoothed so
  gradient steps work.

## max_sharpe

```python
max_sharpe(mu: np.ndarray, S: np.ndarray, rf: float, lo: float=0.0, hi: float=1.0) -> np.ndarray
```

Search over risk aversion for the mean-variance portfolio with the best Sharpe ratio (robust to bounds).

**Arguments**

- `mu` (`np.ndarray`): The return to expect.
- `S` (`np.ndarray`): How the holdings move together.
- `rf` (`float`): What safe money brings in a year, as a share.
- `lo` (`float`): The smallest share a holding may have. Defaults to ``0.0``.
- `hi` (`float`): The largest share a holding may have. Defaults to ``1.0``.

**Returns**

- `np.ndarray`: The values, as an array.

## risk_parity

```python
risk_parity(S: np.ndarray, iters: int=5000) -> np.ndarray
```

Equal risk contribution (each holding adds the same share of variance), by multiplicative updates.

**Arguments**

- `S` (`np.ndarray`): How the holdings move together.
- `iters` (`int`): How many steps to calculate. Defaults to ``5000``.

**Returns**

- `np.ndarray`: Equal risk contribution (each holding adds the same share of variance), by
  multiplicative updates.

## hrp

```python
hrp(R: np.ndarray) -> np.ndarray
```

Hierarchical risk parity (Lopez de Prado 2016): cluster by correlation, order, split variance recursively.

**Arguments**

- `R` (`np.ndarray`): The daily returns, one column for each holding.

**Returns**

- `np.ndarray`: Hierarchical risk parity (Lopez de Prado 2016): cluster by correlation, order,
  split variance recursively.

## black_litterman

```python
black_litterman(S: np.ndarray, w_mkt: np.ndarray, views: dict[int, float], delta: float=2.5, tau: float=0.05, confidence: float=0.5) -> np.ndarray
```

Posterior expected returns from equilibrium (pi = delta S w_mkt) and absolute views {asset index: return}.

**Arguments**

- `S` (`np.ndarray`): How the holdings move together.
- `w_mkt` (`np.ndarray`): The mix that the market itself holds.
- `views` (`dict[int, float]`): What you expect of single holdings, as a yearly return.
- `delta` (`float`): How much the market itself is trusted. Defaults to ``2.5``.
- `tau` (`float`): How unsure the market's own view is. Defaults to ``0.05``.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.5``.

**Returns**

- `np.ndarray`: Posterior expected returns from equilibrium (pi = delta S w_mkt) and absolute
  views {asset index: return}.

## efficient_frontier

```python
efficient_frontier(mu: np.ndarray, S: np.ndarray, points: int=12, lo: float=0.0, hi: float=1.0) -> list[dict]
```

The best mixes for each level of risk.

**Arguments**

- `mu` (`np.ndarray`): The return to expect.
- `S` (`np.ndarray`): How the holdings move together.
- `points` (`int`): How many mixes to work out. Defaults to ``12``.
- `lo` (`float`): The smallest share a holding may have. Defaults to ``0.0``.
- `hi` (`float`): The largest share a holding may have. Defaults to ``1.0``.

**Returns**

- `list[dict]`: The best mixes for each level of risk.

## tail_metrics

```python
tail_metrics(r: np.ndarray, bench: Optional[np.ndarray]=None) -> dict
```

Measure how bad the worst days are.

**Arguments**

- `r` (`np.ndarray`): The daily returns.
- `bench` (`Optional[np.ndarray]`): The returns of the market. Optional.

**Returns**

- `dict`: A dictionary with ``skew`` and ``excess_kurtosis``.

## QuantManager

```python
class QuantManager
```

Quant manager.

### QuantManager.__init__

```python
__init__(risk: RiskManager) -> None
```

Initialise the ``QuantManager``.

**Arguments**

- `risk` (`RiskManager`): Your risk manager, who knows the holdings.

### QuantManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### QuantManager._reply

```python
_reply(text: str, data: Optional[dict]=None, confidence: float=0.84) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.84``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager._series

```python
_series(name: str) -> Optional[np.ndarray]
```

The prices of a holding.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[np.ndarray]`: The prices of a holding.

### QuantManager._name

```python
_name(e: dict) -> Optional[str]
```

Read a name from the request; None when there is none.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `Optional[str]`: A name from the request.

### QuantManager.price_forecast

```python
price_forecast(e: dict) -> dict
```

Forecast a price as a range.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager.volatility_forecast

```python
volatility_forecast(e: dict) -> dict
```

Forecast how much a price or your portfolio will fluctuate.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager.market_regime

```python
market_regime(e: dict) -> dict
```

Say whether the market is calm or nervous.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager.cointegration_check

```python
cointegration_check(e: dict) -> dict
```

Check whether two prices belong together in the long run.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager._universe

```python
_universe(e: dict) -> Optional[dict]
```

Collect returns and risks of your holdings.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `Optional[dict]`: A dictionary with ``a``, ``names``, ``R``, ``S``, ``mu``, ``w0``,
  ``invested``, ``rf``, ``prior`` and ``sample``. None if ``not m or len(m['names']) <
  2``.

### QuantManager.optimize_allocation

```python
optimize_allocation(e: dict) -> dict
```

Suggest a better mix of what you hold.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager.efficient_frontier

```python
efficient_frontier(e: dict) -> dict
```

Show the best possible mixes beside yours.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### QuantManager.tail_risk

```python
tail_risk(e: dict) -> dict
```

Say how bad a very bad day would be for you.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
