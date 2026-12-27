# modules/pluto/fundamentals.py

[Source](../../../../modules/pluto/fundamentals.py) · [Index](../../README.md)

modules/pluto/fundamentals.py  -  company analysis from financial-statement figures

Pure functions (published formulas, tested against worked examples):
    dcf, reverse_dcf, comparables, dupont, altman_z, piotroski_f, beneish_m, wacc, roic_vs_wacc,
    fcf_analysis, earnings_quality, debt_sustainability

FundamentalsManager: one intent per analysis. Figures come from what you tell Pluto (in any unit, as long as one
analysis uses one unit). For the two-year tests (Piotroski, Beneish) give last year's figure with a `_prev` suffix, e.g.
net_income and net_income_prev. Economic moat and management quality are judgements, not formulas, so they are not scored;
ROIC staying above WACC for years is the measurable sign of a moat and is reported as such.

## _pos

```python
_pos(*vals: float) -> None
```

Refuse values that aren't numbers.

**Arguments**

- `*vals` (`float`): The figures to check.

**Raises**

- `ValueError`: If ``not (isinstance(v, (int, float)) and math.isfinite(v))``.

## dcf

```python
dcf(fcf: float, growth_pct: float, years: int, discount_pct: float, terminal_pct: float, net_debt: float=0.0, shares: Optional[float]=None) -> dict
```

Two-stage DCF: FCF grows at growth_pct for *years*, then at terminal_pct forever (Gordon growth).

**Arguments**

- `fcf` (`float`): The cash that is left to the company in a year.
- `growth_pct` (`float`): How much it grows in a year, in percent.
- `years` (`int`): How many years.
- `discount_pct` (`float`): The yearly rate by which later money counts less, in percent.
- `terminal_pct` (`float`): How much it grows for ever after, in percent.
- `net_debt` (`float`): What the company owes, less its cash. Defaults to ``0.0``.
- `shares` (`Optional[float]`): How many shares there are. Optional.

**Returns**

- `dict`: A dictionary with ``pv_forecast``, ``terminal_value``, ``pv_terminal``,
  ``enterprise_value``, ``equity_value``, ``per_share`` and ``terminal_share``.

**Raises**

- `ValueError`: If ``r <= gt``.

## dcf_sensitivity

```python
dcf_sensitivity(fcf: float, growth_pct: float, years: int, discount_pct: float, terminal_pct: float, net_debt: float, shares: Optional[float]) -> dict
```

Show how a company's value changes with the assumptions.

**Arguments**

- `fcf` (`float`): The cash that is left to the company in a year.
- `growth_pct` (`float`): How much it grows in a year, in percent.
- `years` (`int`): Number of years.
- `discount_pct` (`float`): The yearly rate by which later money counts less, in percent.
- `terminal_pct` (`float`): How much it grows for ever after, in percent.
- `net_debt` (`float`): What the company owes, less its cash.
- `shares` (`Optional[float]`): How many shares there are.

**Returns**

- `dict`: How a company's value changes with the assumptions.

## reverse_dcf

```python
reverse_dcf(price: float, shares: float, fcf: float, years: int, discount_pct: float, terminal_pct: float, net_debt: float=0.0) -> float
```

Growth (% a year over *years*) the market price implies, by bisection.

**Arguments**

- `price` (`float`): The price of a share.
- `shares` (`float`): How many shares there are.
- `fcf` (`float`): The cash that is left to the company in a year.
- `years` (`int`): How many years.
- `discount_pct` (`float`): The yearly rate by which later money counts less, in percent.
- `terminal_pct` (`float`): How much it grows for ever after, in percent.
- `net_debt` (`float`): What the company owes, less its cash. Defaults to ``0.0``.

**Returns**

- `float`: Growth (% a year over *years*) the market price implies, by bisection.

**Raises**

- `ValueError`: If ``f(hi) < 0``.

## comparables

```python
comparables(metric_value: float, peer_multiples: list[float], net_debt: float=0.0, shares: Optional[float]=None, enterprise: bool=False) -> dict
```

Value from the median peer multiple (P/E on EPS or earnings, or EV/EBITDA on EBITDA when enterprise=True).

**Arguments**

- `metric_value` (`float`): The company's figure that is compared, such as its profit.
- `peer_multiples` (`list[float]`): How many times this figure similar companies cost.
- `net_debt` (`float`): What the company owes, less its cash. Defaults to ``0.0``.
- `shares` (`Optional[float]`): How many shares there are. Optional.
- `enterprise` (`bool`): Whether the figure is about the whole company with its debts, not only
  the shares. Defaults to ``False``.

**Returns**

- `dict`: A dictionary with ``median``, ``low``, ``high``, ``implied``, ``equity_value``,
  ``per_share`` and ``range``.

**Raises**

- `ValueError`: If ``len(peers) < 2``.

## dupont

```python
dupont(net_income: float, revenue: float, assets: float, equity: float, ebt: Optional[float]=None, ebit: Optional[float]=None) -> dict
```

Take the return on equity apart into its causes.

**Arguments**

- `net_income` (`float`): The company's profit after tax.
- `revenue` (`float`): What the company sold for.
- `assets` (`float`): Everything the company owns.
- `equity` (`float`): What belongs to the shareholders.
- `ebt` (`Optional[float]`): The profit before tax. Optional.
- `ebit` (`Optional[float]`): The profit before interest and tax. Optional.

**Returns**

- `dict`: A dictionary with ``roe``, ``net_margin``, ``asset_turnover`` and
  ``equity_multiplier``.

**Raises**

- `ValueError`: If ``revenue <= 0 or assets <= 0 or equity <= 0``.

## altman_z

```python
altman_z(working_capital: float, retained_earnings: float, ebit: float, market_equity: float, sales: float, total_assets: float, total_liabilities: float, model: str='public') -> dict
```

'public' (manufacturers, 1968): zones 2.99 / 1.81. 'emerging' (Z'', non-manufacturers and emerging markets, with
book equity in place of market equity): zones 2.60 / 1.10.

**Arguments**

- `working_capital` (`float`): What the company can use at short notice.
- `retained_earnings` (`float`): The profits that stayed in the company.
- `ebit` (`float`): The profit before interest and tax.
- `market_equity` (`float`): What all shares together cost.
- `sales` (`float`): What the company sold for.
- `total_assets` (`float`): Everything the company owns.
- `total_liabilities` (`float`): Everything the company owes.
- `model` (`str`): Name of the model to use. Defaults to ``'public'``.

**Returns**

- `dict`: A dictionary with ``z``, ``zone``, ``model`` and ``ratios``.

**Raises**

- `ValueError`: If ``total_assets <= 0 or total_liabilities <= 0``.

## piotroski_f

```python
piotroski_f(cur: dict, prev: dict) -> dict
```

Nine pass/fail tests on profitability, leverage/liquidity and efficiency (Piotroski 2000).

**Arguments**

- `cur` (`dict`): Database cursor.
- `prev` (`dict`): The figures of the year before.

**Returns**

- `dict`: A dictionary with ``score``, ``tests`` and ``verdict``.

**Raises**

- `ValueError`: If ``k not in d``.

## beneish_m

```python
beneish_m(cur: dict, prev: dict) -> dict
```

Eight-variable M-score (Beneish 1999). Above -1.78 the pattern resembles past manipulators; -2.22 is a stricter cut.

**Arguments**

- `cur` (`dict`): Database cursor.
- `prev` (`dict`): The figures of the year before.

**Returns**

- `dict`: A dictionary with ``m``, ``indices`` and ``manipulation``.

**Raises**

- `ValueError`: If ``k not in d``.

## wacc

```python
wacc(equity_value: float, debt_value: float, cost_equity_pct: float, cost_debt_pct: float, tax_pct: float) -> float
```

The average cost of a company's capital, in percent.

**Arguments**

- `equity_value` (`float`): What all shares together are worth.
- `debt_value` (`float`): What the company owes.
- `cost_equity_pct` (`float`): The return that shareholders ask for, in percent.
- `cost_debt_pct` (`float`): The interest on the company's debt in percent.
- `tax_pct` (`float`): The tax rate in percent.

**Returns**

- `float`: The average cost of a company's capital, in percent.

**Raises**

- `ValueError`: If ``v <= 0``.

## capm

```python
capm(rf_pct: float, beta: float, erp_pct: float) -> float
```

The return that investors ask for a risk, in percent.

**Arguments**

- `rf_pct` (`float`): What safe money brings in a year, in percent.
- `beta` (`float`): How strongly the share moves with the market.
- `erp_pct` (`float`): How much more shares bring than safe money, in percent.

**Returns**

- `float`: The return that investors ask for a risk, in percent.

## roic_vs_wacc

```python
roic_vs_wacc(ebit: float, tax_pct: float, invested_capital: float, wacc_pct: float) -> dict
```

Whether a company earns more than its capital costs.

**Arguments**

- `ebit` (`float`): The profit before interest and tax.
- `tax_pct` (`float`): The tax rate in percent.
- `invested_capital` (`float`): The money that works in the company.
- `wacc_pct` (`float`): What the company's money costs, in percent.

**Returns**

- `dict`: A dictionary with ``nopat``, ``roic``, ``spread`` and ``economic_profit``.

**Raises**

- `ValueError`: If ``invested_capital <= 0``.

## fcf_analysis

```python
fcf_analysis(cfo: float, capex: float, revenue: float, net_income: float, market_cap: Optional[float]=None) -> dict
```

Judge a company's free cash flow.

**Arguments**

- `cfo` (`float`): The cash from the company's daily business.
- `capex` (`float`): What the company spent on buildings and machines.
- `revenue` (`float`): What the company sold for.
- `net_income` (`float`): The company's profit after tax.
- `market_cap` (`Optional[float]`): What all shares together cost. Optional.

**Returns**

- `dict`: A dictionary with ``fcf``, ``margin``, ``conversion``, ``yield`` and
  ``capex_intensity``.

**Raises**

- `ValueError`: If ``revenue <= 0``.

## earnings_quality

```python
earnings_quality(net_income: float, cfo: float, total_assets: float, total_assets_prev: Optional[float]=None) -> dict
```

Judge whether a company's profit arrives as cash.

**Arguments**

- `net_income` (`float`): The company's profit after tax.
- `cfo` (`float`): The cash from the company's daily business.
- `total_assets` (`float`): Everything the company owns.
- `total_assets_prev` (`Optional[float]`): The same a year earlier. Optional.

**Returns**

- `dict`: A dictionary with ``accruals_ratio``, ``cash_to_profit`` and ``quality``.

**Raises**

- `ValueError`: If ``avg <= 0``.

## debt_sustainability

```python
debt_sustainability(ebit: float, interest: float, net_debt: float, ebitda: float, equity: float, cfo: Optional[float]=None, principal_due: float=0.0) -> dict
```

Judge whether a company can carry its debt.

**Arguments**

- `ebit` (`float`): The profit before interest and tax.
- `interest` (`float`): What the company pays for its debts in a year.
- `net_debt` (`float`): What the company owes, less its cash.
- `ebitda` (`float`): The profit before interest, tax and wear.
- `equity` (`float`): What belongs to the shareholders.
- `cfo` (`Optional[float]`): The cash from the company's daily business. Optional.
- `principal_due` (`float`): What the company must pay back this year. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``interest_cover``, ``net_debt_to_ebitda``, ``debt_to_equity``,
  ``dscr`` and ``risk``.

## FundamentalsManager

```python
class FundamentalsManager
```

Fundamentals manager.

### FundamentalsManager.__init__

```python
__init__(currency: str='₹') -> None
```

Initialise the ``FundamentalsManager``.

**Arguments**

- `currency` (`str`): Currency code. Defaults to ``'₹'``.

### FundamentalsManager._reply

```python
_reply(text: str, data: Optional[dict]=None, confidence: float=0.86) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.86``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager._ask

```python
_ask(what: str, example: str) -> dict
```

Ask for a missing figure, with an example.

**Arguments**

- `what` (`str`): What is missing.
- `example` (`str`): A request that would work.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager._bad

```python
_bad(exc: Exception) -> dict
```

Say why something can't be calculated.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager._v

```python
_v(e: dict, *keys: str) -> Optional[float]
```

A signed number (losses allowed) from the first key present.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: A signed number (losses allowed) from the first key present.

### FundamentalsManager._two_years

```python
_two_years(e: dict, keys: tuple) -> tuple[dict, dict, list[str]]
```

Read the figures of two years, and name those that are missing.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `keys` (`tuple`): The names of the details to try, in this order.

**Returns**

- `tuple[dict, dict, list[str]]`: In this order: ``cur``, ``prev`` and ``missing``.

### FundamentalsManager.dcf_valuation

```python
dcf_valuation(e: dict) -> dict
```

Value a company by its future cash.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.reverse_dcf

```python
reverse_dcf(e: dict) -> dict
```

Work out what growth a share price expects.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.comparable_valuation

```python
comparable_valuation(e: dict) -> dict
```

Value a company by comparing it with similar ones.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.dupont_analysis

```python
dupont_analysis(e: dict) -> dict
```

Say what drives a company's return on equity.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.altman_z

```python
altman_z(e: dict) -> dict
```

Rate how close a company is to bankruptcy.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.piotroski_f

```python
piotroski_f(e: dict) -> dict
```

Rate a company's strength by nine signs.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.beneish_m

```python
beneish_m(e: dict) -> dict
```

Rate how likely it is that a company dresses up its figures.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.roic_wacc

```python
roic_wacc(e: dict) -> dict
```

Say whether a company creates value.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.fcf_analysis

```python
fcf_analysis(e: dict) -> dict
```

Say how much free cash a company makes.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.earnings_quality

```python
earnings_quality(e: dict) -> dict
```

Say how far a company's profit can be trusted.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FundamentalsManager.debt_sustainability

```python
debt_sustainability(e: dict) -> dict
```

Say whether a company's debt is safe.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
