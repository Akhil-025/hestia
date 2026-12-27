# modules/pluto/risk.py

[Source](../../../../modules/pluto/risk.py) · [Index](../../README.md)

modules/pluto/risk.py  -  Pluto Risk: an Aladdin-style risk view of your own portfolio

BlackRock's Aladdin puts every holding in one place and answers "how much could I lose, where is the risk coming from,
what happens in a crisis, and am I inside my limits?". This module does the same for a personal portfolio, locally:

    risk_dashboard          one page: value, mix, volatility, VaR, beta, concentration, liquidity, limit breaches
    value_at_risk           historical and parametric VaR and CVaR (expected shortfall), 1 and 10 days, 95% and 99%
    stress_test             instant shocks from config/pluto_risk.yaml scenarios (2008, Covid, rates +2%, rupee -15% ...)
    monte_carlo             bootstrapped one-year paths: the range of outcomes and the odds of a big loss
    goal_probability        the chance a savings goal is reached, and the SIP that gets it to 80% / 90%
    correlation_check       pairs that move together, so "diversified" holdings that aren't
    concentration_check     largest holdings, effective number of holdings (1/HHI), asset-class mix
    risk_contribution       which holdings the portfolio's volatility actually comes from (component risk)
    performance_attribution each holding's return and its contribution to the portfolio's
    liquidity_check         what you could raise in a day / week / month / quarter, against months of expenses
    set_risk_limits         your own limits (single holding, asset class, crypto, VaR, liquidity)
    risk_limits_check       every limit with its current value; the heartbeat speaks a breach once a day
    risk_report             all of the above as a standalone HTML file in Pluto's exports folder

Inputs: your logged investments (aggregated by name), live prices where Pluto can get them (cost otherwise, and the
reply says so), liquid savings and other assets from your profile, and daily price history from Pluto's existing
market-data fetcher. Everything degrades: a holding with no history is left out of VaR (and named), and stress tests,
concentration and liquidity still work with no network at all.

The maths is plain numpy so it is fast and testable; every reply ends by saying it is a risk estimate from past data,
not a forecast or advice.

## _num

```python
_num(v: Any, lo: float=-1000000000000.0, hi: float=1000000000000.0) -> bool
```

Whether a value is a number within limits.

**Arguments**

- `v` (`Any`): The value.
- `lo` (`float`): The least allowed value. Defaults to ``-1000000000000.0``.
- `hi` (`float`): The greatest allowed value. Defaults to ``1000000000000.0``.

**Returns**

- `bool`: True if a value is a number within limits, otherwise False.

## _valid

```python
_valid(name: str, v: Any) -> bool
```

Whether a setting from the config makes sense.

**Arguments**

- `name` (`str`): Name to use.
- `v` (`Any`): The value.

**Returns**

- `bool`: True if a setting from the config makes sense, otherwise False.

## load_risk_config

```python
load_risk_config(path: Optional[os.PathLike]=None) -> tuple[dict, list[str]]
```

(config, problems). Each section falls back to its built-in default if missing or invalid; dict sections are
merged over the defaults, so a file that sets only a few classes or limits keeps the rest.

**Arguments**

- `path` (`Optional[os.PathLike]`): Filesystem path to work on. Optional.

**Returns**

- `tuple[dict, list[str]]`: In this order: ``cfg`` and ``problems``.

**Raises**

- `ValueError`: If ``not isinstance(raw, dict)``.

## classify

```python
classify(type_: str, name: str='', cfg: Optional[dict]=None) -> str
```

Asset class from the logged type (then the name). First match in config order wins; default 'other'.

**Arguments**

- `type_` (`str`): Which kind it is.
- `name` (`str`): Name to use. Defaults to ``''``.
- `cfg` (`Optional[dict]`): Configuration mapping. Optional.

**Returns**

- `str`: Asset class from the logged type (then the name).

## series_from

```python
series_from(obj: Any) -> tuple[Optional[list[str]], np.ndarray]
```

(dates or None, prices) from a pandas Series/DataFrame, a {date: price} dict, a list of numbers, or a list of
{"date": ..., "close": ...} rows. Non-positive and non-finite prices are dropped. Raises ValueError if unusable.

**Arguments**

- `obj` (`Any`): The value to turn into something simple.

**Returns**

- `tuple[Optional[list[str]], np.ndarray]`: (dates or None, prices) from a pandas
  Series/DataFrame, a {date: price} dict, a list of numbers, or a list of {"date": ...,
  "close": ...} rows.

**Raises**

- `ValueError`: If ``len(keep) < MIN_POINTS``.

## align

```python
align(series: dict[str, tuple[Optional[list[str]], np.ndarray]]) -> tuple[list[str], np.ndarray]
```

Names and a (T x N) price matrix. Dated series are joined on common dates; otherwise the last common length.

**Arguments**

- `series` (`dict[str, tuple[Optional[list[str]], np.ndarray]]`): The past prices.

**Returns**

- `tuple[list[str], np.ndarray]`: Names and a (T x N) price matrix.

## daily_returns

```python
daily_returns(prices: np.ndarray) -> np.ndarray
```

The change from each day to the next.

**Arguments**

- `prices` (`np.ndarray`): Price series.

**Returns**

- `np.ndarray`: The change from each day to the next.

## historical_var

```python
historical_var(returns: np.ndarray, conf: float=0.95) -> float
```

Loss (positive fraction) not exceeded with probability *conf*, from the empirical distribution.

**Arguments**

- `returns` (`np.ndarray`): The daily returns.
- `conf` (`float`): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

**Returns**

- `float`: Loss (positive fraction) not exceeded with probability *conf*, from the empirical
  distribution.

## historical_cvar

```python
historical_cvar(returns: np.ndarray, conf: float=0.95) -> float
```

Expected shortfall: the average loss on the days worse than the VaR.

**Arguments**

- `returns` (`np.ndarray`): The daily returns.
- `conf` (`float`): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

**Returns**

- `float`: Expected shortfall: the average loss on the days worse than the VaR.

## parametric_var

```python
parametric_var(mu: float, sigma: float, conf: float=0.95) -> float
```

The loss that is only exceeded on bad days, if changes follow the bell curve.

**Arguments**

- `mu` (`float`): The return to expect.
- `sigma` (`float`): How much the values go up and down.
- `conf` (`float`): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

**Returns**

- `float`: The loss that is only exceeded on bad days, if changes follow the bell curve.

## scale_horizon

```python
scale_horizon(one_day: float, days: int) -> float
```

Square-root-of-time scaling (assumes independent days; real crashes cluster, so treat as a floor).

**Arguments**

- `one_day` (`float`): The loss for one day.
- `days` (`int`): Number of days.

**Returns**

- `float`: The number.

## max_drawdown

```python
max_drawdown(values: np.ndarray) -> float
```

The deepest fall from a peak.

**Arguments**

- `values` (`np.ndarray`): The values.

**Returns**

- `float`: The deepest fall from a peak.

## beta

```python
beta(asset_r: np.ndarray, market_r: np.ndarray) -> Optional[float]
```

How strongly a holding moves with the market.

**Arguments**

- `asset_r` (`np.ndarray`): The daily returns of the holding.
- `market_r` (`np.ndarray`): The daily returns of the market.

**Returns**

- `Optional[float]`: How strongly a holding moves with the market. None if ``n < MIN_POINTS``.

## sharpe_sortino

```python
sharpe_sortino(r: np.ndarray, rf_annual_pct: float) -> tuple[Optional[float], Optional[float]]
```

Rate the return for the risk that was taken.

**Arguments**

- `r` (`np.ndarray`): The daily returns.
- `rf_annual_pct` (`float`): What safe money brings in a year, in percent.

**Returns**

- `tuple[Optional[float], Optional[float]]`: The rating.

## component_risk

```python
component_risk(cov: np.ndarray, w: np.ndarray) -> np.ndarray
```

Each holding's share of portfolio variance (sums to 1). Negative = it is reducing risk.

**Arguments**

- `cov` (`np.ndarray`): How the holdings move together.
- `w` (`np.ndarray`): The share of each holding.

**Returns**

- `np.ndarray`: Each holding's share of portfolio variance (sums to 1).

## correlated_pairs

```python
correlated_pairs(names: list[str], returns: np.ndarray, threshold: float=0.8) -> list[tuple[str, str, float]]
```

Find holdings that move almost alike.

**Arguments**

- `names` (`list[str]`): The names.
- `returns` (`np.ndarray`): The daily returns.
- `threshold` (`float`): Threshold to compare against. Defaults to ``0.8``.

**Returns**

- `list[tuple[str, str, float]]`: The entries, each a ``tuple``.

## concentration

```python
concentration(weights: dict[str, float]) -> dict
```

Measure how much depends on the largest holdings.

**Arguments**

- `weights` (`dict[str, float]`): How much each part counts.

**Returns**

- `dict`: A dictionary with ``hhi``, ``effective_n``, ``top``, ``top1`` and ``top3``.

## stress

```python
stress(positions: list['Position'], shocks: dict, debt_duration: float=4.0) -> dict
```

Instant shock. 'market' hits equity classes scaled by beta; class keys hit that class; 'rates_bps' moves debt by
-duration x change (a holding's own duration when known); anything unlisted falls back to 'other' when given, else 0.

**Arguments**

- `positions` (`list['Position']`): The holdings.
- `shocks` (`dict`): How far each kind of investment falls.
- `debt_duration` (`float`): How strongly bonds react to interest rates, in years. Defaults to
  ``4.0``.

**Returns**

- `dict`: A dictionary with ``before``, ``after``, ``change``, ``change_pct`` and ``rows``.

## bootstrap_paths

```python
bootstrap_paths(daily: np.ndarray, days: int, n: int, seed: int=7, block: int=5) -> np.ndarray
```

Growth multipliers after *days*, from n block-bootstrapped paths of past daily returns (blocks keep some of the
clustering of bad days).

**Arguments**

- `daily` (`np.ndarray`): The daily returns.
- `days` (`int`): How many days ahead.
- `n` (`int`): How many lives or courses to simulate.
- `seed` (`int`): Random seed. Defaults to ``7``.
- `block` (`int`): How many days are drawn together, so that bad days stay together. Defaults to
  ``5``.

**Returns**

- `np.ndarray`: Growth multipliers after *days*, from n block-bootstrapped paths of past daily
  returns (blocks keep some of the clustering of bad days).

## parametric_paths

```python
parametric_paths(mu_annual: float, vol_annual: float, days: int, n: int, seed: int=7) -> np.ndarray
```

Simulate many possible courses of a value.

**Arguments**

- `mu_annual` (`float`): The return expected in a year.
- `vol_annual` (`float`): How much the value goes up and down in a year.
- `days` (`int`): Number of days.
- `n` (`int`): How many lives or courses to simulate.
- `seed` (`int`): Random seed. Defaults to ``7``.

**Returns**

- `np.ndarray`: The values, as an array.

## goal_odds

```python
goal_odds(current: float, monthly: float, months: int, target: float, mu_annual: float, vol_annual: float, n: int=4000, seed: int=11) -> dict
```

Monthly lognormal simulation of a pot with a fixed monthly contribution. Probability of ending >= target.

**Arguments**

- `current` (`float`): What you have now.
- `monthly` (`float`): What you put aside each month.
- `months` (`int`): Number of months.
- `target` (`float`): The target to act on.
- `mu_annual` (`float`): The return expected in a year.
- `vol_annual` (`float`): How much the value goes up and down in a year.
- `n` (`int`): How many lives or courses to simulate. Defaults to ``4000``.
- `seed` (`int`): Random seed. Defaults to ``11``.

**Returns**

- `dict`: A dictionary with ``probability``, ``median``, ``p10``, ``p90``, ``sip_for_80`` and
  ``sip_for_90``.

**Raises**

- `ValueError`: If ``not all((math.isfinite(x) and x >= 0 for x in (current, monthly, ta...``.

## liquidity_ladder

```python
liquidity_ladder(positions: list['Position'], days_by_class: dict) -> dict
```

Work out how much could be turned into money within a day, a week, a month and longer.

**Arguments**

- `positions` (`list['Position']`): The holdings.
- `days_by_class` (`dict`): How many days it takes to sell each kind of investment.

**Returns**

- `dict`: How much could be turned into money within a day.

## check_limits

```python
check_limits(snapshot: dict, limits: dict) -> list[dict]
```

[{limit, value, threshold, breached, text}] for every limit that can be evaluated.

**Arguments**

- `snapshot` (`dict`): The state of your portfolio.
- `limits` (`dict`): Your limits.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## Position

```python
class Position
```

Position record.

## RiskManager

```python
class RiskManager
```

Risk manager.

### RiskManager.__init__

```python
__init__(db: Any, currency: str='₹', *, history_fn: Optional[Callable[..., Any]]=None, price_fn: Optional[Callable[[str, str], Optional[float]]]=None, today_fn: Callable[[], date]=date.today, now_fn: Callable[[], datetime]=datetime.now, export_dir: Optional[Path]=None, config_path: Optional[os.PathLike]=None, cache_seconds: float=3600.0, sims: int=4000) -> None
```

Initialise the ``RiskManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `history_fn` (`Optional[Callable[..., Any]]`): Fetches past prices. Optional.
- `price_fn` (`Optional[Callable[[str, str], Optional[float]]]`): Fetches a price. Optional.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.
- `now_fn` (`Callable[[], datetime]`): Gives the present time; for tests. Defaults to
  ``datetime.now``.
- `export_dir` (`Optional[Path]`): Path of the export folder. Optional.
- `config_path` (`Optional[os.PathLike]`): The settings file. Optional.
- `cache_seconds` (`float`): How many seconds a result is kept. Defaults to ``3600.0``.
- `sims` (`int`): How many lives or futures to simulate. Defaults to ``4000``.

### RiskManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### RiskManager._reply

```python
_reply(text: str, data: Optional[dict]=None, confidence: float=0.85) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.85``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._setting

```python
_setting(key: str) -> Optional[float]
```

Read an amount from the settings.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount from the settings. None if ``(TypeError, ValueError,
  AttributeError)`` is caught or ``Exception`` is caught.

### RiskManager.limits

```python
limits() -> dict
```

Your limits for risk.

**Returns**

- `dict`: Your limits for risk.

### RiskManager._monthly_expenses

```python
_monthly_expenses() -> Optional[float]
```

What you spend in a month, from the settings or your records.

**Returns**

- `Optional[float]`: What you spend in a month, from the settings or your records. None if
  ``Exception`` is caught.

### RiskManager.positions

```python
positions() -> list[Position]
```

Your holdings at today's value.

**Returns**

- `list[Position]`: Your holdings at today's value.

### RiskManager._bond_positions

```python
_bond_positions() -> list[Position]
```

Bonds from the bond book (modules/pluto/fixed_income.py), valued at their recorded price, with duration.

**Returns**

- `list[Position]`: Bonds from the bond book (modules/pluto/fixed_income.py), valued at
  their recorded price, with duration.

### RiskManager._history

```python
_history(name: str) -> Optional[tuple[Optional[list[str]], np.ndarray]]
```

The past prices of a holding, fetched once a while.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[tuple[Optional[list[str]], np.ndarray]]`: The past prices of a holding, fetched
  once a while. None if ``self.history_fn is None`` or ``Exception`` is caught.

### RiskManager.analyse

```python
analyse(with_market: bool=True) -> dict
```

Work out everything about your portfolio's risk in one go.

**Arguments**

- `with_market` (`bool`): Whether to fetch prices too. Defaults to ``True``.

**Returns**

- `dict`: A dictionary with ``positions``, ``total``, ``weights``, ``class_weights``,
  ``priced_share``, ``concentration``, ``market`` and ``gaps``.

### RiskManager._market

```python
_market(pos: list[Position], snap: dict) -> Optional[dict]
```

Bring the prices of all holdings to the same days.

**Arguments**

- `pos` (`list[Position]`): The holdings.
- `snap` (`dict`): What is known about the holdings.

**Returns**

- `Optional[dict]`: A dictionary; the first of its keys are ``names``, ``days``,
  ``covered_value``, ``covered_share``, ``returns``, ``asset_returns``, ``weights``,
  ``vol_annual``, ``return_annual`` and ``var``. None if ``not series``.

### RiskManager._empty

```python
_empty() -> dict
```

Say that there are no investments yet, and how to add one.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._coverage_note

```python
_coverage_note(a: dict) -> str
```

Say for which part of your money prices were missing.

**Arguments**

- `a` (`dict`): The analysis of the portfolio.

**Returns**

- `str`: The finished text.

### RiskManager.risk_dashboard

```python
risk_dashboard(entities: Optional[dict]=None) -> dict
```

Give an overview of your portfolio's risk.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.value_at_risk

```python
value_at_risk(entities: Optional[dict]=None) -> dict
```

Say how much you could lose on a bad day and in a bad month.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._scenario_key

```python
_scenario_key(raw: Any) -> Optional[str]
```

Find the crisis that a request names.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[str]`: The crisis that a request names. None when there is nothing to give.

### RiskManager.stress_test

```python
stress_test(entities: Optional[dict]=None) -> dict
```

Show what past crises would do to your holdings.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.monte_carlo

```python
monte_carlo(entities: Optional[dict]=None) -> dict
```

Simulate many futures of your portfolio.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._blend

```python
_blend(a: dict) -> tuple[float, float]
```

Value-weighted long-run return and volatility of the current mix (volatilities combined as if correlated 0.5).

**Arguments**

- `a` (`dict`): The analysis of the portfolio.

**Returns**

- `tuple[float, float]`: The values, in a fixed order: ``float``, ``float``.

### RiskManager.goal_probability

```python
goal_probability(entities: Optional[dict]=None) -> dict
```

Say how likely you are to reach a goal.

Say, for example: "what is the chance I reach 50 lakh in 10 years with 20000 a month" or
"what are the odds my house goal gets funded if I put 25000 a month".

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.correlation_check

```python
correlation_check(entities: Optional[dict]=None) -> dict
```

Say which of your holdings move together.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.concentration_check

```python
concentration_check(entities: Optional[dict]=None) -> dict
```

Say how much depends on single holdings.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.risk_contribution

```python
risk_contribution(entities: Optional[dict]=None) -> dict
```

Say which holdings bring the most risk.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.performance_attribution

```python
performance_attribution(entities: Optional[dict]=None) -> dict
```

Say which holdings brought the gain or loss.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.liquidity_check

```python
liquidity_check(entities: Optional[dict]=None) -> dict
```

Say how fast your holdings could be turned into money.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.set_risk_limits

```python
set_risk_limits(entities: Optional[dict]=None) -> dict
```

Set your limits for risk.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._limits_text

```python
_limits_text(lim: dict) -> str
```

Write the limits as a sentence.

**Arguments**

- `lim` (`dict`): Your limits.

**Returns**

- `str`: The limits as a sentence.

### RiskManager.risk_limits_check

```python
risk_limits_check(entities: Optional[dict]=None) -> dict
```

Check your portfolio against your limits.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager.check_alerts

```python
check_alerts() -> Optional[str]
```

Heartbeat hook: one sentence when a concentration/crypto/liquidity limit is breached, once a day per breach set.
Uses no network (no VaR) and stays silent until the user has positions. Never raises.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### RiskManager.risk_report

```python
risk_report(entities: Optional[dict]=None) -> dict
```

Save a risk report as a page.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RiskManager._public

```python
_public(a: dict) -> dict
```

Keep the figures of an analysis that matter outside.

**Arguments**

- `a` (`dict`): The analysis of the portfolio.

**Returns**

- `dict`: A dictionary with ``total``, ``class_weights``, ``weights``, ``priced_share``,
  ``concentration``, ``liquidity``, ``liquid_months``, ``limits``, ``gaps``,
  ``positions`` and ``market``.

## render_html

```python
render_html(a: dict, scen: dict, mc: Optional[dict], limits: dict, money: Callable[[float], str], when: datetime) -> str
```

Write the risk report as a page.

**Arguments**

- `a` (`dict`): The analysis of the portfolio.
- `scen` (`dict`): The results for each crisis.
- `mc` (`Optional[dict]`): The simulated futures.
- `limits` (`dict`): Your limits.
- `money` (`Callable[[float], str]`): Writes an amount of money.
- `when` (`datetime`): When it should happen.

**Returns**

- `str`: The risk report as a page.
