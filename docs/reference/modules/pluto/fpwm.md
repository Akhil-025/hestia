# modules/pluto/fpwm.py

[Source](../../../../modules/pluto/fpwm.py) · [Index](../../README.md)

Planning calculators taken from the FPWM (Financial Planning and Wealth
Management) course, modules 1-6, and wired to what Pluto already stores:

  emergency fund      6-12 x monthly expenses                     (module 1)
  EMI                 loan EMI, total interest, 35%-of-income cap (module 2)
  tax regimes         old vs new regime, slabs, cess, 87A rebate  (module 2)
  goal plan           inflate the goal, SIP needed, asset mix by horizon (modules 1, 3)
  insurance cover     income multiple and human-life-value        (module 5)
  retirement / FIRE   expenses at retirement, corpus, SIP, FIRE number,
                      two-bucket split, sustainability test       (module 6)
  real return         return minus inflation, purchasing power    (module 1)

Everything numeric is a pure function that takes its inputs as arguments, so
it is tested without a database or a clock. ``FPWMManager`` at the bottom is
the thin layer that reads Pluto's SQLite settings and expenses and words the
result.

Conventions (kept the same as the course's Excel sheets so the numbers match):
  * Monthly rate = yearly rate / 12 (nominal), not the compounding-equivalent
    rate that ``planning.scenario`` uses. ``PMT``/``PV``/``FV`` below mirror
    Excel's functions, with payments at the END of each period.
  * Inflation grows yearly: expense_at_retirement = expense * (1 + i) ** years.

Where this module departs from the course slides, on purpose:
  * Surcharge (10% above Rs 50 lakh up to 37% above Rs 5 crore, 25% maximum under the new regime) is
    included with marginal relief. The slides stop at Rs 24 lakh and do not cover it.
  * Tax: the slides' worked example leaves out the Section 87A rebate and uses
    a Rs 75,000 standard deduction under the old regime. Under current rules
    (unchanged for FY 2026-27) the new regime has a rebate of up to Rs 60,000
    for taxable income up to Rs 12 lakh and the old regime's standard
    deduction is Rs 50,000. ``tax_for`` applies the current rules by default
    and reproduces the slide numbers with ``course_mode=True``.
  * The 4% / 3% / 2% "rules" are rules of thumb from US data, shown as
    Lean / Standard / Fat FIRE, not as promises.

Honest limits, repeated in the replies where they matter:
  * Returns are assumptions, not guarantees. Inflation is assumed constant.
  * Tax covers resident individuals under 60, salary income only, with a
    simple 80C/80D style deduction total supplied by the user. No surcharge.
  * Insurance and retirement figures are rules of thumb, not advice.

## fv

```python
fv(rate: float, nper: float, pmt: float=0.0, pv: float=0.0) -> float
```

Future value, positive result for positive pmt/pv (the sign convention is flipped from Excel).

**Arguments**

- `rate` (`float`): Rate (as a fraction unless noted).
- `nper` (`float`): How many payments there are.
- `pmt` (`float`): What is paid each time. Defaults to ``0.0``.
- `pv` (`float`): What it is worth now. Defaults to ``0.0``.

**Returns**

- `float`: Future value, positive result for positive pmt/pv (the sign convention is flipped
  from Excel).

## pv_annuity

```python
pv_annuity(rate: float, nper: float, pmt: float) -> float
```

Present value of *nper* end-of-period payments of *pmt*. Excel's PV(rate, nper, -pmt).

**Arguments**

- `rate` (`float`): Rate (as a fraction unless noted).
- `nper` (`float`): How many payments there are.
- `pmt` (`float`): What is paid each time.

**Returns**

- `float`: Present value of *nper* end-of-period payments of *pmt*.

## pmt_for_target

```python
pmt_for_target(rate: float, nper: float, target: float, present: float=0.0) -> float
```

Level end-of-period payment that grows *present* to *target*. Excel's PMT(rate, nper, -present, target).

**Arguments**

- `rate` (`float`): Rate (as a fraction unless noted).
- `nper` (`float`): How many payments there are.
- `target` (`float`): What you want to have in the end.
- `present` (`float`): What you have already. Defaults to ``0.0``.

**Returns**

- `float`: Level end-of-period payment that grows *present* to *target*.

## indian_money

```python
indian_money(value: float, symbol: str='₹') -> str
```

Whole-unit money with lakh/crore grouping for rupees: ₹1,27,92,898. Other currencies use 1,234,567.

**Arguments**

- `value` (`float`): The value to work on.
- `symbol` (`str`): Ticker symbol. Defaults to ``'₹'``.

**Returns**

- `str`: The text.

## _rate_ok

```python
_rate_ok(pct: float, lo: float=-50.0) -> bool
```

Whether a rate is possible.

**Arguments**

- `pct` (`float`): The rate in percent.
- `lo` (`float`): The least allowed value. Defaults to ``-50.0``.

**Returns**

- `bool`: True if a rate is possible, otherwise False.

## _years_ok

```python
_years_ok(y: float) -> bool
```

Whether a number of years is possible.

**Arguments**

- `y` (`float`): How many years.

**Returns**

- `bool`: True if a number of years is possible, otherwise False.

## emergency_fund

```python
emergency_fund(monthly_expenses: float, saved: Optional[float]=None) -> dict
```

6-12 months of expenses; with *saved*, how many months that covers and the gap.

**Arguments**

- `monthly_expenses` (`float`): What you spend each month.
- `saved` (`Optional[float]`): What you have saved. Optional.

**Returns**

- `dict`: A dictionary with ``monthly_expenses``, ``min``, ``max``, ``saved``,
  ``months_covered``, ``gap_to_min`` and ``status``.

**Raises**

- `ValueError`: If ``not (math.isfinite(saved) and saved >= 0)``.

## real_return

```python
real_return(nominal_pct: float, inflation_pct: float) -> dict
```

Module 1: real return = nominal - inflation (the slide's formula), plus the exact Fisher figure.

**Arguments**

- `nominal_pct` (`float`): The return before inflation, in percent.
- `inflation_pct` (`float`): How much prices rise in a year, in percent.

**Returns**

- `dict`: A dictionary with ``nominal_pct``, ``inflation_pct``, ``real_simple_pct``,
  ``real_exact_pct`` and ``beats_inflation``.

**Raises**

- `ValueError`: If ``not (_rate_ok(nominal_pct) and _rate_ok(inflation_pct, lo=-10.0))``.

## inflate

```python
inflate(amount: float, inflation_pct: float, years: float) -> float
```

Cost of something that costs *amount* today, after *years* of inflation.

**Arguments**

- `amount` (`float`): The amount to convert.
- `inflation_pct` (`float`): How much prices rise in a year, in percent.
- `years` (`float`): How many years.

**Returns**

- `float`: Cost of something that costs *amount* today, after *years* of inflation.

## purchasing_power

```python
purchasing_power(amount: float, inflation_pct: float, years: float) -> float
```

What *amount* will buy, in today's money, after *years*. 1 lakh at 6% for 10 years is about 55,839.

**Arguments**

- `amount` (`float`): The amount to convert.
- `inflation_pct` (`float`): How much prices rise in a year, in percent.
- `years` (`float`): How many years.

**Returns**

- `float`: What *amount* will buy, in today's money, after *years*. 1 lakh at 6% for 10 years is
  about 55,839.

## emi

```python
emi(principal: float, annual_rate_pct: float, years: float) -> dict
```

EMI = P r (1+r)^n / ((1+r)^n - 1), r monthly. Raises ValueError for silly inputs.

Say, for example: "what is the EMI on a 30 lakh home loan at 8.5 percent for 20 years".

**Arguments**

- `principal` (`float`): What was borrowed.
- `annual_rate_pct` (`float`): The interest per year in percent.
- `years` (`float`): Number of years.

**Returns**

- `dict`: A dictionary with ``emi``, ``months``, ``total_repaid``, ``total_interest``,
  ``principal``, ``annual_rate_pct`` and ``years``.

**Raises**

- `ValueError`: If ``n < 1``.

## emi_burden

```python
emi_burden(emi_amount: float, monthly_income: float) -> dict
```

Share of income going to EMIs, against the course's 35% cap.

**Arguments**

- `emi_amount` (`float`): The monthly payment.
- `monthly_income` (`float`): What you earn in a month.

**Returns**

- `dict`: A dictionary with ``share``, ``within_cap`` and ``max_emi``.

## slab_tax

```python
slab_tax(taxable: float, slabs: tuple) -> float
```

Work out tax by its slabs.

**Arguments**

- `taxable` (`float`): The income that is taxed.
- `slabs` (`tuple`): The steps of the tax.

**Returns**

- `float`: The number.

## surcharge_rate

```python
surcharge_rate(taxable: float, regime: str) -> float
```

The surcharge for a high income.

**Arguments**

- `taxable` (`float`): The income that is taxed.
- `regime` (`str`): The tax regime, ``old`` or ``new``.

**Returns**

- `float`: The surcharge for a high income.

## surcharge_amount

```python
surcharge_amount(taxable: float, regime: str, tax: float) -> float
```

Surcharge on *tax*, with marginal relief: tax plus surcharge may not exceed the tax-plus-surcharge
at the band's threshold by more than the income above that threshold.

**Arguments**

- `taxable` (`float`): The income that is taxed.
- `regime` (`str`): The tax regime, ``old`` or ``new``.
- `tax` (`float`): The tax before the surcharge.

**Returns**

- `float`: Surcharge on *tax*, with marginal relief: tax plus surcharge may not exceed the
  tax-plus-surcharge at the band's threshold by more than the income above that threshold.

## tax_for

```python
tax_for(gross_salary: float, regime: str, deductions: float=0.0, *, rebate: bool=True, course_mode: bool=False, surcharge: bool=True) -> dict
```

Tax for one regime. *deductions* (80C, 80D, NPS...) count under the old regime only.

``course_mode`` reproduces the slides: a Rs 75,000 standard deduction under both
regimes and no 87A rebate.

**Arguments**

- `gross_salary` (`float`): Your salary for the year before tax.
- `regime` (`str`): The tax regime, ``old`` or ``new``.
- `deductions` (`float`): *deductions* (80C, 80D, NPS...) count under the old regime only. Defaults to
  ``0.0``.
- `rebate` (`bool`): Whether to subtract the rebate for small incomes. Defaults to ``True``.
- `course_mode` (`bool`): ``course_mode`` reproduces the slides: a Rs 75,000 standard deduction under both
  regimes and no 87A rebate. Defaults to ``False``.
- `surcharge` (`bool`): Whether to add the surcharge for high incomes. Defaults to ``True``.

**Returns**

- `dict`: A dictionary with ``regime``, ``gross``, ``standard_deduction``, ``deductions``,
  ``taxable``, ``slab_tax``, ``rebate``, ``surcharge``, ``cess`` and ``total``.

**Raises**

- `ValueError`: If ``not (math.isfinite(deductions) and deductions >= 0)``.

## compare_regimes

```python
compare_regimes(gross_salary: float, deductions: float=0.0, *, course_mode: bool=False, surcharge: bool=True) -> dict
```

Compare the old and the new tax regime.

**Arguments**

- `gross_salary` (`float`): Your salary for the year before tax.
- `deductions` (`float`): What you can deduct from your income. Defaults to ``0.0``.
- `course_mode` (`bool`): Whether to calculate as on the slides of the course. Defaults to
  ``False``.
- `surcharge` (`bool`): Whether to add the surcharge for high incomes. Defaults to ``True``.

**Returns**

- `dict`: A dictionary with ``old``, ``new``, ``better`` and ``saving``.

## horizon_bucket

```python
horizon_bucket(years: float) -> dict
```

The course's goal buckets: <3 years capital protection, 3-7 balanced, >7 growth.

**Arguments**

- `years` (`float`): Number of years.

**Returns**

- `dict`: A dictionary with ``bucket``, ``focus``, ``suggest``, ``equity_pct`` and
  ``default_return_pct``.

## goal_plan

```python
goal_plan(target_today: float, years: float, inflation_pct: float, return_pct: Optional[float]=None, saved: float=0.0) -> dict
```

Steps 1-6 of the goal-based framework: future cost, horizon, SIP needed.

*target_today* is the cost in today's money; it is inflated to the goal date.
*return_pct* defaults to the horizon bucket's assumption.

Say, for example: "how much should I save a month for a 20 lakh car in 5 years".

**Arguments**

- `target_today` (`float`): *target_today* is the cost in today's money; it is inflated to the goal date.
- `years` (`float`): Number of years.
- `inflation_pct` (`float`): How much prices rise in a year, in percent.
- `return_pct` (`Optional[float]`): *return_pct* defaults to the horizon bucket's assumption.
- `saved` (`float`): What you have saved. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``target_today``, ``years``, ``inflation_pct``, ``return_pct``,
  ``future_cost``, ``monthly_sip``, ``lump_sum_today``, ``saved``, ``bucket`` and
  ``return_was_default``.

**Raises**

- `ValueError`: If ``not _rate_ok(rate)``.

## insurance_need

```python
insurance_need(annual_income: float, *, loans: float=0.0, education_goal: float=0.0, living_corpus: float=0.0, existing_investments: float=0.0, existing_cover: float=0.0) -> dict
```

Two methods from the course: income multiple (10-15 x) and human life value (needs minus assets).

**Arguments**

- `annual_income` (`float`): What you earn in a year.
- `loans` (`float`): What you still owe. Defaults to ``0.0``.
- `education_goal` (`float`): What your children's education will cost. Defaults to ``0.0``.
- `living_corpus` (`float`): What your family would need to live on. Defaults to ``0.0``.
- `existing_investments` (`float`): What you have already saved. Defaults to ``0.0``.
- `existing_cover` (`float`): The insurance you already have. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``multiple_low``, ``multiple_high``, ``needs``, ``hlv_cover``,
  ``existing_cover``, ``extra_hlv``, ``extra_multiple_low`` and ``has_inputs_for_hlv``.

**Raises**

- `ValueError`: If ``not (math.isfinite(v) and 0 <= v <= MAX_AMOUNT)``.

## retirement_plan

```python
retirement_plan(current_age: float, retire_age: float, survival_age: float, monthly_expense: float, inflation_pct: float=6.0, post_return_pct: float=7.0, pre_return_pct: float=12.0, existing_corpus: float=0.0) -> dict
```

Three steps: expenses at retirement, corpus needed, monthly investment (the "retirement EMI").

**Arguments**

- `current_age` (`float`): Your age now.
- `retire_age` (`float`): The age at which you stop working.
- `survival_age` (`float`): The age until which the money must last.
- `monthly_expense` (`float`): What you spend each month.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``6.0``.
- `post_return_pct` (`float`): The return in retirement, in percent. Defaults to ``7.0``.
- `pre_return_pct` (`float`): The return until retirement, in percent. Defaults to ``12.0``.
- `existing_corpus` (`float`): What you have already saved. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``years_to_retirement``, ``years_in_retirement``,
  ``expense_at_retirement``, ``corpus_needed``, ``monthly_sip``, ``pre_return_pct``,
  ``post_return_pct``, ``inflation_pct``, ``existing_corpus``, ``fire``,
  ``annual_withdrawal``, ``first_year_return``, ``corpus_grows`` and
  ``sip_by_instrument``.

**Raises**

- `ValueError`: If ``not _rate_ok(p, lo=-10.0)``.

## two_bucket

```python
two_bucket(corpus: float, monthly_expense: float, inflation_pct: float=6.0, income_return_pct: float=8.0, years: int=12) -> dict
```

Module 6: park about 12 years of (inflating) expenses in debt, the rest in equity.

The course discounts the income bucket at the real rate, (income return - inflation),
so the bucket pays an expense that grows with inflation. 8% - 6% = 2% reproduces the slide's
PV(2%/12, 12*12, -100000), about 1.28 crore for 1 lakh a month.

**Arguments**

- `corpus` (`float`): The money you have or need.
- `monthly_expense` (`float`): What you spend each month.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``6.0``.
- `income_return_pct` (`float`): What the safe part brings in a year, in percent. Defaults to
  ``8.0``.
- `years` (`int`): Number of years. Defaults to ``12``.

**Returns**

- `dict`: A dictionary with ``income_bucket``, ``growth_bucket``, ``years``, ``covers_all`` and
  ``real_rate_pct``.

**Raises**

- `ValueError`: If ``not (math.isfinite(corpus) and corpus > 0 and math.isfinite(monthly...``.

## sustainable_withdrawal

```python
sustainable_withdrawal(corpus: float, annual_withdrawal: float, return_pct: float) -> dict
```

Average return > annual withdrawal means the corpus does not shrink (module 6).

**Arguments**

- `corpus` (`float`): The money you have or need.
- `annual_withdrawal` (`float`): What you take out each year.
- `return_pct` (`float`): The return in a year, in percent.

**Returns**

- `dict`: A dictionary with ``annual_return``, ``annual_withdrawal``, ``net``,
  ``withdrawal_rate`` and ``sustainable``.

## _num

```python
_num(entities: dict, *keys: str) -> Optional[float]
```

A signed plain number (age, years, rate) from the first key that has one. Not an amount parser.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: A signed plain number (age, years, rate) from the first key that has one.
  None when there is nothing to give.

## _amt

```python
_amt(entities: dict, *keys: str) -> Optional[float]
```

Read the first of several details as an amount.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: The first of several details as an amount. None when there is nothing to
  give.

## FPWMManager

```python
class FPWMManager
```

Reads Pluto's SQLite settings/expenses, runs the pure functions, words the result.

### FPWMManager.__init__

```python
__init__(db: Any, currency: str='₹', today_fn: Callable[[], date]=date.today)
```

Initialise the ``FPWMManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.

### FPWMManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### FPWMManager._setting

```python
_setting(key: str) -> Optional[float]
```

Read an amount from the settings.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount from the settings. None if ``self.db is None`` or
  ``(TypeError, ValueError)`` is caught.

### FPWMManager._avg_spend

```python
_avg_spend() -> Optional[float]
```

Your average spending in a month.

**Returns**

- `Optional[float]`: Your average spending in a month. None if ``self.db is None`` or
  ``Exception`` is caught.

### FPWMManager.set_profile

```python
set_profile(entities: dict) -> dict
```

Save the few facts several calculators reuse: savings, EMI, age, retirement age.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.emergency_fund

```python
emergency_fund(entities: dict) -> dict
```

Say how large your emergency fund should be and how far it is.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.real_return

```python
real_return(entities: dict) -> dict
```

Work out what a return is worth after inflation.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.emi

```python
emi(entities: dict) -> dict
```

Work out the monthly payment of a loan.

Say, for example: "what is the EMI on a 30 lakh home loan at 8.5 percent for 20 years".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager._other_emis

```python
_other_emis() -> float
```

EMIs already being paid: the figure the user stated, else the sum of their saved loans.

**Returns**

- `float`: EMIs already being paid: the figure the user stated, else the sum of their saved
  loans.

### FPWMManager._income

```python
_income() -> Optional[float]
```

Your monthly income, if you told it.

**Returns**

- `Optional[float]`: Your monthly income, if you told it.

### FPWMManager.tax_regime

```python
tax_regime(entities: dict) -> dict
```

Compare the old and the new tax regime for your income.

Say, for example: "compare the old and new tax regime on 12 lakh with 1.75 lakh deductions".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.goal_plan

```python
goal_plan(entities: dict) -> dict
```

Work out what you must save each month for a goal.

Say, for example: "how much should I save a month for a 20 lakh car in 5 years".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.insurance_need

```python
insurance_need(entities: dict) -> dict
```

Work out how much life insurance your family would need.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.retirement_plan

```python
retirement_plan(entities: dict) -> dict
```

Work out what you must save for retirement.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.fire_number

```python
fire_number(entities: dict) -> dict
```

Work out the amount on which you could live without working.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FPWMManager.bucket_plan

```python
bucket_plan(entities: dict) -> dict
```

Divide a retirement fund by when the money is needed.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
