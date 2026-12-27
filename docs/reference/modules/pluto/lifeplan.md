# modules/pluto/lifeplan.py

[Source](../../../../modules/pluto/lifeplan.py) · [Index](../../README.md)

modules/pluto/lifeplan.py  -  a financial digital twin and decision tools

Pure functions:
    simulate_life        monthly Monte Carlo of a whole financial life: salary growth, job loss, surprise expenses,
                         regime-switching volatility with market jumps, variable inflation, retirement withdrawals
    life_outcomes        probability of a target, of financial independence by an age, of running out, median and worst 5%
    required_saving      the monthly saving that reaches a target with a chosen probability (common random numbers)
    safe_withdrawal_rate the highest starting withdrawal that lasts the horizon with a chosen probability
    human_capital        present value of future earnings, risk-adjusted
    runway_months        how long savings last without income
    prepay_vs_invest     guaranteed post-tax loan saving against uncertain post-tax returns, with the odds investing wins
    opportunity_cost, inflation_drag, recovery_years, reverse_stress (market fall that causes a given loss)

LifePlanManager adds what needs your data: lifestyle inflation from your expenses, counterfactuals on your holdings,
a decision journal, a behavioural check of your investment log, tax-aware selling (FIFO-correct for Indian demat
holdings), sensitivity to markets, rates and inflation, and the digital twin seeded from your profile.

## LifeInputs

```python
class LifeInputs
```

Life inputs record.

## simulate_life

```python
simulate_life(x: LifeInputs, n: int=3000, seed: int=21, saving_override: Optional[float]=None) -> dict
```

Real (today's money) wealth paths at yearly points, plus depletion and FI flags. Vectorised over n paths.

**Arguments**

- `x` (`LifeInputs`): What is known about your life and money.
- `n` (`int`): How many lives or courses to simulate. Defaults to ``3000``.
- `seed` (`int`): Random seed. Defaults to ``21``.
- `saving_override` (`Optional[float]`): What you would save each month instead. Optional.

**Returns**

- `dict`: A dictionary with ``yearly_real``, ``depleted_at``, ``fi_at``, ``retire_index`` and
  ``ages``.

**Raises**

- `ValueError`: If ``x.wealth < 0 or x.monthly_expenses <= 0``.

## life_outcomes

```python
life_outcomes(x: LifeInputs, sim: dict) -> dict
```

Sum up many simulated lives: how often the money lasts and what is left.

**Arguments**

- `x` (`LifeInputs`): What is known about your life and money.
- `sim` (`dict`): The simulated lives.

**Returns**

- `dict`: A dictionary with ``paths``, ``median_at_retirement``, ``worst5_at_retirement``,
  ``median_terminal``, ``worst5_terminal``, ``p_depleted``, ``median_depletion_age``,
  ``median_fi_age`` and ``p_fi_ever``.

## required_saving

```python
required_saving(x: LifeInputs, prob: float=0.8, n: int=1500) -> float
```

Smallest monthly saving with P(target reached by retirement) >= prob, or with P(never running out) >= prob if no
target. Same random draws for every trial, so the answer is monotone and stable.

**Arguments**

- `x` (`LifeInputs`): What is known about your life and money.
- `prob` (`float`): How sure it should be, from 0 to 1. Defaults to ``0.8``.
- `n` (`int`): How many lives or courses to simulate. Defaults to ``1500``.

**Returns**

- `float`: Smallest monthly saving with P(target reached by retirement) >= prob, or with P(never
  running out) >= prob if no target.

**Raises**

- `ValueError`: If ``hi > 1000000000.0``.

## safe_withdrawal_rate

```python
safe_withdrawal_rate(years: float, expected_return: float, volatility: float, inflation: float=0.06, success: float=0.9, n: int=4000, seed: int=5, inflation_vol: float=0.015) -> float
```

Highest starting withdrawal (% of the corpus, rising with inflation) that lasts *years* with P >= success.

**Arguments**

- `years` (`float`): How many years.
- `expected_return` (`float`): The return you expect in a year, as a share.
- `volatility` (`float`): How much the value goes up and down in a year.
- `inflation` (`float`): How much prices rise in a year. Defaults to ``0.06``.
- `success` (`float`): How often the money must last, from 0 to 1. Defaults to ``0.9``.
- `n` (`int`): How many lives or courses to simulate. Defaults to ``4000``.
- `seed` (`int`): Random seed. Defaults to ``5``.
- `inflation_vol` (`float`): How much inflation itself goes up and down. Defaults to ``0.015``.

**Returns**

- `float`: Highest starting withdrawal (% of the corpus, rising with inflation) that lasts
  *years* with P >= success.

**Raises**

- `ValueError`: If ``not 1 <= years <= 60``.

## human_capital

```python
human_capital(annual_income: float, years: float, growth: float=0.07, discount: float=0.09, risk_premium: float=0.02) -> float
```

PV of earnings to retirement, discounted at a rate that includes a premium for income risk.

**Arguments**

- `annual_income` (`float`): What you earn in a year.
- `years` (`float`): Number of years.
- `growth` (`float`): How much it grows in a year, as a share. Defaults to ``0.07``.
- `discount` (`float`): The yearly rate by which later money counts less, as a share. Defaults to
  ``0.09``.
- `risk_premium` (`float`): How unsure your income is, as a yearly rate. Defaults to ``0.02``.

**Returns**

- `float`: PV of earnings to retirement, discounted at a rate that includes a premium for income
  risk.

**Raises**

- `ValueError`: If ``annual_income <= 0 or years <= 0``.

## runway_months

```python
runway_months(liquid: float, monthly_expenses: float, monthly_emi: float=0.0, severance: float=0.0, cut_pct: float=0.0) -> float
```

The months for which money lasts without an income.

**Arguments**

- `liquid` (`float`): What you could use at once.
- `monthly_expenses` (`float`): What you spend each month.
- `monthly_emi` (`float`): What you pay for loans each month. Defaults to ``0.0``.
- `severance` (`float`): What your employer pays you when you leave. Defaults to ``0.0``.
- `cut_pct` (`float`): By how much you could cut your spending, in percent. Defaults to ``0.0``.

**Returns**

- `float`: The months for which money lasts without an income.

**Raises**

- `ValueError`: If ``burn <= 0``.

## prepay_vs_invest

```python
prepay_vs_invest(loan_rate: float, years: float, expected_return: float, volatility: float=0.15, loan_tax_benefit_pct: float=0.0, return_tax_pct: float=12.5, n: int=5000, seed: int=9) -> dict
```

Effective loan cost after any interest deduction vs post-tax investment return; P(investing ends ahead).

**Arguments**

- `loan_rate` (`float`): The loan's yearly interest, as a share.
- `years` (`float`): Number of years.
- `expected_return` (`float`): The return you expect in a year, as a share.
- `volatility` (`float`): How much the value goes up and down in a year. Defaults to ``0.15``.
- `loan_tax_benefit_pct` (`float`): How much of the interest the tax gives back, in percent.
  Defaults to ``0.0``.
- `return_tax_pct` (`float`): The tax on returns, in percent. Defaults to ``12.5``.
- `n` (`int`): How many lives or courses to simulate. Defaults to ``5000``.
- `seed` (`int`): Random seed. Defaults to ``9``.

**Returns**

- `dict`: A dictionary with ``loan_effective``, ``invest_median_post_tax``, ``p_invest_wins``,
  ``prepay_multiple`` and ``invest_p10_multiple``.

## opportunity_cost

```python
opportunity_cost(amount: float, years: float, rate_pct: float, monthly: bool=False, inflation_pct: float=0.0) -> dict
```

What an expense would have grown to.

**Arguments**

- `amount` (`float`): Amount of money.
- `years` (`float`): Number of years.
- `rate_pct` (`float`): The yearly rate in percent.
- `monthly` (`bool`): Whether the expense comes every month, not once. Defaults to ``False``.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``future_value``, ``spent`` and ``real_future_value``.

## inflation_drag

```python
inflation_drag(balance: float, interest_pct: float, inflation_pct: float, slab_pct: float=30.0) -> dict
```

What inflation takes from money that lies in an account.

**Arguments**

- `balance` (`float`): The money in the account.
- `interest_pct` (`float`): What the account pays in a year, in percent.
- `inflation_pct` (`float`): How much prices rise in a year, in percent.
- `slab_pct` (`float`): Your tax rate in percent. Defaults to ``30.0``.

**Returns**

- `dict`: A dictionary with ``post_tax_rate``, ``real_rate``, ``yearly_real_change`` and
  ``ten_year_real_value``.

## recovery_years

```python
recovery_years(drawdown: float, expected_return_pct: float) -> float
```

The years until a loss is made up.

**Arguments**

- `drawdown` (`float`): How much was lost, as a share.
- `expected_return_pct` (`float`): The return you expect in a year, in percent.

**Returns**

- `float`: The years until a loss is made up.

**Raises**

- `ValueError`: If ``not 0 < drawdown < 1``.

## reverse_stress

```python
reverse_stress(positions: list, target_loss_pct: float, debt_duration: float=4.0) -> Optional[float]
```

The stock-market fall (%) that, with crypto at 1.5x and property at 0.3x of it, produces target_loss_pct.

**Arguments**

- `positions` (`list`): The holdings.
- `target_loss_pct` (`float`): The loss you couldn't bear, in percent.
- `debt_duration` (`float`): How strongly bonds react to interest rates, in years. Defaults to
  ``4.0``.

**Returns**

- `Optional[float]`: The stock-market fall (%) that, with crypto at 1.5x and property at 0.3x of
  it, produces target_loss_pct. None when there is nothing to give.

## lt_days

```python
lt_days(months: int) -> int
```

Turn months into days.

**Arguments**

- `months` (`int`): Number of months.

**Returns**

- `int`: The number.

## fifo_sale

```python
fifo_sale(lots: list[dict], qty: float, price: float, today: date, lt_months: int) -> dict
```

Sell *qty* units at *price* taking the oldest lots first (mandatory for demat holdings). Splits ST and LT gains.

**Arguments**

- `lots` (`list[dict]`): The purchases, the oldest first.
- `qty` (`float`): How many pieces.
- `price` (`float`): The price.
- `today` (`date`): Today's date (injectable for tests).
- `lt_months` (`int`): From how many months a gain counts as long-term.

**Returns**

- `dict`: A dictionary with ``st_gain``, ``lt_gain``, ``lots`` and ``unfilled``.

## LifePlanManager

```python
class LifePlanManager
```

Life plan manager.

### LifePlanManager.__init__

```python
__init__(db: Any, risk: RiskManager, currency: str='₹', today_fn: Callable[[], date]=date.today, sims: int=3000) -> None
```

Initialise the ``LifePlanManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `risk` (`RiskManager`): Your risk manager, who knows the holdings.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.
- `sims` (`int`): How many lives or futures to simulate. Defaults to ``3000``.

### LifePlanManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### LifePlanManager._reply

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

### LifePlanManager._bad

```python
_bad(exc: Exception) -> dict
```

Say why something can't be calculated.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager._n

```python
_n(e: dict, *k: str) -> Optional[float]
```

Read the first of several details as a number.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `*k` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: The first of several details as a number.

### LifePlanManager._a

```python
_a(e: dict, *k: str) -> Optional[float]
```

Read the first of several details as an amount.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `*k` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: The first of several details as an amount.

### LifePlanManager._d

```python
_d(e: dict, default: float, *k: str) -> float
```

A number from the entities, or *default* only when it is absent (0% inflation or a 0% slab are real answers).

**Arguments**

- `e` (`dict`): The exception that was raised.
- `default` (`float`): What to give when nothing fits.
- `*k` (`str`): The names to try, in this order.

**Returns**

- `float`: A number from the entities, or *default* only when it is absent (0% inflation or
  a 0% slab are real answers).

### LifePlanManager._setting

```python
_setting(key: str) -> Optional[float]
```

Read an amount from the settings.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount from the settings.

### LifePlanManager._inputs

```python
_inputs(e: dict) -> tuple[Optional[LifeInputs], list[str]]
```

Collect what a life plan needs, from your words and your records, and name what is
missing.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `tuple[Optional[LifeInputs], list[str]]`: What a life plan needs.

### LifePlanManager.wealth_simulation

```python
wealth_simulation(e: dict) -> dict
```

Simulate your money until old age many times over.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.safe_withdrawal

```python
safe_withdrawal(e: dict) -> dict
```

Say how much you can take out each year without running dry.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.human_capital

```python
human_capital(e: dict) -> dict
```

Work out what your future income is worth today.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.job_loss_runway

```python
job_loss_runway(e: dict) -> dict
```

Say how long you could live without your job.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.prepay_or_invest

```python
prepay_or_invest(e: dict) -> dict
```

Say whether to repay a loan early or to invest.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.opportunity_cost

```python
opportunity_cost(e: dict) -> dict
```

Say what an expense costs you in the long run.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.inflation_drag

```python
inflation_drag(e: dict) -> dict
```

Say what inflation takes from your savings.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.lifestyle_inflation

```python
lifestyle_inflation(e: Optional[dict]=None) -> dict
```

Say whether your spending grows faster than prices.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager._lots

```python
_lots(name: Optional[str]=None) -> list[dict]
```

Your purchases, the oldest first.

**Arguments**

- `name` (`Optional[str]`): Name to use. Optional.

**Returns**

- `list[dict]`: Your purchases, the oldest first.

### LifePlanManager.counterfactual

```python
counterfactual(e: dict) -> dict
```

Work out where you would stand with another choice.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.behaviour_check

```python
behaviour_check(e: Optional[dict]=None) -> dict
```

Look for costly habits in your trades, such as selling winners too early.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.log_decision

```python
log_decision(e: dict) -> dict
```

Save a money decision, to look back at it later.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.review_decisions

```python
review_decisions(e: Optional[dict]=None) -> dict
```

Look back at money decisions, or save how one turned out.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.tax_aware_sell

```python
tax_aware_sell(e: dict) -> dict
```

Choose what to sell for the least tax.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.reverse_stress_test

```python
reverse_stress_test(e: dict) -> dict
```

Find out which fall in the market would hurt you.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.recovery_time

```python
recovery_time(e: dict) -> dict
```

Say how long a loss takes to make up.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### LifePlanManager.sensitivity_analysis

```python
sensitivity_analysis(e: Optional[dict]=None) -> dict
```

Show which changes would move your wealth most.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
