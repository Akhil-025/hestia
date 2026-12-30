# modules/pluto/wealth.py

[Source](../../../../modules/pluto/wealth.py) · [Index](../../README.md)

Second batch of planning tools, building on ``fpwm.py``. Grouped by what they do:

  growth        cagr, doubling time (rule of 72), step-up SIP, SIP vs lump sum
  drawdown      systematic withdrawal plan (SWP): how long a corpus lasts
  debt          loan balance, prepayment, avalanche vs snowball payoff,
                a saved list of loans (feeds the health score's EMI measure)
  tax           HRA exemption, capital gains (equity; debt funds, gold, property),
                ESOP tax, 80C / NPS headroom
  schemes       PPF and NPS projections
  property      rent vs buy, purchase cost
  profile       risk profile (capacity vs tolerance) -> illustrative asset mix,
                50/30/20 budget check from logged expenses
  goals         saved goals with progress and the SIP each still needs
  equity        valuation ratios (P/E, P/B, ROE, yields)
  returns       XIRR from dated cash flows or from your logged investments
  alerts        goal nudges for the heartbeat (once each, never in quiet hours)
  review        one scorecard that pulls the above together

Everything numeric is a pure function of its arguments. ``WealthManager`` reads
Pluto's SQLite database, calls them and words the result.

Conventions follow ``fpwm.py``: monthly rate = yearly / 12, payments at the end
of the period, inflation compounds yearly.

Tax figures are Indian, resident individuals, and as of FY 2026-27 (equity
STCG 20%, LTCG 12.5% above Rs 1.25 lakh a year, 12-month threshold, 4% cess).
Rates that the government resets (PPF) are defaults that the reply says to
check. None of this is advice, and returns are assumptions, not promises.

## _ok_money

```python
_ok_money(v: Any, allow_zero: bool=False) -> bool
```

Whether an amount is possible.

**Arguments**

- `v` (`Any`): The amount to check.
- `allow_zero` (`bool`): Whether 0 is a possible amount. Defaults to ``False``.

**Returns**

- `bool`: True if an amount is possible, otherwise False.

## cagr

```python
cagr(start: float, end: float, years: float) -> dict
```

Compound annual growth rate. Start must be positive; an end of zero is a 100% loss.

**Arguments**

- `start` (`float`): Start of the range.
- `end` (`float`): End of the range.
- `years` (`float`): Number of years.

**Returns**

- `dict`: A dictionary with ``cagr_pct``, ``total_return_pct``, ``years``, ``start`` and
  ``end``.

**Raises**

- `ValueError`: If ``not _years_ok(years)``.

## doubling_time

```python
doubling_time(rate_pct: float) -> dict
```

Years to double: the rule of 72 and the exact figure.

**Arguments**

- `rate_pct` (`float`): The yearly rate in percent.

**Returns**

- `dict`: A dictionary with ``rate_pct``, ``rule_of_72`` and ``exact``.

**Raises**

- `ValueError`: If ``not (math.isfinite(rate_pct) and 0 < rate_pct <= MAX_RATE)``.

## step_up_sip

```python
step_up_sip(monthly: float, years: float, return_pct: float, step_pct: float) -> dict
```

SIP raised by *step_pct* each year, against a flat SIP of the same starting size.

**Arguments**

- `monthly` (`float`): What you put aside each month.
- `years` (`float`): Number of years.
- `return_pct` (`float`): The return in a year, in percent.
- `step_pct` (`float`): How much more each year, in percent.

**Returns**

- `dict`: A dictionary with ``final``, ``invested``, ``gain``, ``last_monthly``, ``flat_final``,
  ``flat_invested``, ``extra_vs_flat`` and ``months``.

**Raises**

- `ValueError`: If ``n < 1``.

## sip_vs_lumpsum

```python
sip_vs_lumpsum(total: float, years: float, return_pct: float) -> dict
```

The same *total* put in all at once today, or spread evenly month by month (the rest earns nothing).

**Arguments**

- `total` (`float`): The sum.
- `years` (`float`): Number of years.
- `return_pct` (`float`): The return in a year, in percent.

**Returns**

- `dict`: A dictionary with ``lump_final``, ``sip_final``, ``total``, ``months``,
  ``lump_advantage`` and ``lump_better``.

**Raises**

- `ValueError`: If ``not (_years_ok(years) and _rate_ok(return_pct))``.

## swp

```python
swp(corpus: float, monthly_withdrawal: float, return_pct: float, years: float, step_pct: float=0.0) -> dict
```

Withdraw each month (rising by *step_pct* a year) from a corpus earning *return_pct*.

Returns the month the money runs out (None if it lasts the whole horizon) and the balance left.

**Arguments**

- `corpus` (`float`): The money you have or need.
- `monthly_withdrawal` (`float`): What you take out each month.
- `return_pct` (`float`): The return in a year, in percent.
- `years` (`float`): Number of years.
- `step_pct` (`float`): How much more each year, in percent. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``ends_at_month``, ``balance``, ``total_withdrawn``, ``months``,
  ``lasts`` and ``first_year_rate``.

**Raises**

- `ValueError`: If ``not (_years_ok(years) and _rate_ok(return_pct) and (0 <= step_pct <...``.

## amortize

```python
amortize(balance: float, annual_rate_pct: float, payment: float, *, extra: float=0.0, lump: float=0.0, lump_month: int=1, max_months: int=MAX_MONTHS) -> dict
```

Month-by-month repayment. ``never`` is True when the loan is not cleared within *max_months*
(the usual cause is a payment that does not cover the interest).

**Arguments**

- `balance` (`float`): What is still owed.
- `annual_rate_pct` (`float`): The interest per year in percent.
- `payment` (`float`): What is paid each month.
- `extra` (`float`): Anything else to keep with it. Defaults to ``0.0``.
- `lump` (`float`): What you pay in one sum. Defaults to ``0.0``.
- `lump_month` (`int`): In which month you pay it. Defaults to ``1``.
- `max_months` (`int`): ``never`` is True when the loan is not cleared within *max_months* (the usual cause
  is a payment that does not cover the interest). Defaults to ``MAX_MONTHS``.

**Returns**

- `dict`: A dictionary with ``months``, ``interest``, ``never`` and ``left``.

## loan_balance

```python
loan_balance(principal: float, annual_rate_pct: float, years: float, after_months: float) -> dict
```

What is still owed on a loan after some months.

**Arguments**

- `principal` (`float`): What was borrowed.
- `annual_rate_pct` (`float`): The interest per year in percent.
- `years` (`float`): Number of years.
- `after_months` (`float`): How many months have been paid.

**Returns**

- `dict`: A dictionary with ``emi``, ``balance``, ``paid``, ``principal_paid``,
  ``interest_paid``, ``months_left`` and ``months``.

**Raises**

- `ValueError`: If ``not 0 <= k <= n``.

## prepayment

```python
prepayment(principal: float, annual_rate_pct: float, years: float, *, extra_monthly: float=0.0, lump: float=0.0, lump_after: int=1) -> dict
```

What an extra monthly amount and/or a one-off lump sum saves on a loan you pay by EMI.

**Arguments**

- `principal` (`float`): What was borrowed.
- `annual_rate_pct` (`float`): The interest per year in percent.
- `years` (`float`): Number of years.
- `extra_monthly` (`float`): What you pay on top each month. Defaults to ``0.0``.
- `lump` (`float`): What you pay in one sum. Defaults to ``0.0``.
- `lump_after` (`int`): In which month you pay it. Defaults to ``1``.

**Returns**

- `dict`: A dictionary with ``emi``, ``base_months``, ``base_interest``, ``new_months``,
  ``new_interest``, ``months_saved`` and ``interest_saved``.

**Raises**

- `ValueError`: If ``base['never']``.

## debt_payoff

```python
debt_payoff(debts: list[dict], extra: float, strategy: str) -> dict
```

Pay every loan's EMI, put *extra* (plus EMIs freed by cleared loans) on one target.

``avalanche`` targets the highest rate first, ``snowball`` the smallest balance first.

**Arguments**

- `debts` (`list[dict]`): The loans.
- `extra` (`float`): Anything else to keep with it.
- `strategy` (`str`): Which loan is paid first: the dearest or the smallest.

**Returns**

- `dict`: A dictionary with ``strategy``, ``months``, ``interest``, ``order`` and ``paid_off``.

**Raises**

- `ValueError`: If ``not debts``.

## hra_exemption

```python
hra_exemption(basic_annual: float, hra_annual: float, rent_annual: float, metro: bool) -> dict
```

Old-regime HRA exemption: the least of HRA received, rent minus a share of basic, and a share of basic that depends on the city.

**Arguments**

- `basic_annual` (`float`): Your basic salary for the year.
- `hra_annual` (`float`): The rent allowance you get in a year.
- `rent_annual` (`float`): What you pay in rent in a year.
- `metro` (`bool`): Whether you live in one of the cities with the higher allowance.

**Returns**

- `dict`: A dictionary with ``exempt``, ``taxable_hra``, ``limiting`` and ``parts``.

**Raises**

- `ValueError`: If ``basic_annual <= 0``.

## capital_gains_tax

```python
capital_gains_tax(stcg: float=0.0, ltcg: float=0.0) -> dict
```

Listed equity and equity funds, FY 2026-27. A short-term loss may be set against long-term gains;
a long-term loss only against long-term gains. Unused losses are carried forward (not modelled).

**Arguments**

- `stcg` (`float`): The short-term gain. Defaults to ``0.0``.
- `ltcg` (`float`): The long-term gain. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``stcg_after_setoff``, ``ltcg_after_setoff``, ``ltcg_taxable``,
  ``exemption_used``, ``tax``, ``cess``, ``total``, ``loss_carried_forward`` and
  ``exemption_unused``.

**Raises**

- `ValueError`: If ``not (math.isfinite(v) and abs(v) <= MAX_AMOUNT)``.

## tax_saving_headroom

```python
tax_saving_headroom(used_80c: float, used_nps: float, marginal_rate_pct: float) -> dict
```

Old regime: 80C up to 1.5 lakh and an extra 50,000 for NPS. Tax saved at the marginal slab plus cess.

**Arguments**

- `used_80c` (`float`): What you already put into tax-saving investments.
- `used_nps` (`float`): What you already paid into the pension.
- `marginal_rate_pct` (`float`): The highest tax rate that you pay, in percent.

**Returns**

- `dict`: A dictionary with ``room_80c``, ``room_nps``, ``used_80c``, ``used_nps``,
  ``tax_saved_if_filled`` and ``over_80c``.

**Raises**

- `ValueError`: If ``not 0 <= marginal_rate_pct <= 40``.

## financial_year

```python
financial_year(d: date) -> int
```

The year in which the financial year of a day began.

**Arguments**

- `d` (`date`): The day.

**Returns**

- `int`: The year in which the financial year of a day began.

## capital_gains_other

```python
capital_gains_other(kind: str, held_months: float, slab_pct: float, *, gain: Optional[float]=None, cost: Optional[float]=None, sale: Optional[float]=None, bought: Optional[date]=None, sale_fy: Optional[int]=None) -> dict
```

Tax on debt funds, gold and property, FY 2026-27, resident individual. Surcharge not included.

debt_fund  units bought on or after 1 Apr 2023 are taxed at your slab rate whatever the holding;
           older units held more than 24 months pay 12.5%, otherwise slab.
gold       more than 24 months: 12.5%; otherwise slab. (Listed gold ETFs can use a shorter threshold.)
property   more than 24 months: 12.5% without indexation; if acquired before 23 Jul 2024 you may instead pick 20%
           with indexation when cost, sale value and purchase date are given, and the lower tax is used.
           24 months or less: slab.

**Arguments**

- `kind` (`str`): Kind of item.
- `held_months` (`float`): How many months you held it.
- `slab_pct` (`float`): Your tax rate in percent.
- `gain` (`Optional[float]`): The profit you made. Optional.
- `cost` (`Optional[float]`): What you paid. Optional.
- `sale` (`Optional[float]`): What it was sold for. Optional.
- `bought` (`Optional[date]`): When it was bought. Optional.
- `sale_fy` (`Optional[int]`): The financial year of the sale. Optional.

**Returns**

- `dict`: A dictionary with ``kind``, ``gain``, ``long_term``, ``method``, ``rate_used``,
  ``taxable_gain``, ``tax``, ``cess``, ``total`` and ``note``.

**Raises**

- `ValueError`: If ``gain is None or not math.isfinite(gain) or abs(gain) > MAX_AMOUNT``.

## esop_tax

```python
esop_tax(shares: float, exercise_price: float, fmv_at_exercise: float, slab_pct: float, *, sale_price: Optional[float]=None, held_months: Optional[float]=None, listed: bool=True) -> dict
```

Two taxes: the perquisite at exercise (fair value minus exercise price, taxed as salary at your slab) and,
if you sell, the capital gain over the fair value on the exercise date. Surcharge not included.

**Arguments**

- `shares` (`float`): How many shares.
- `exercise_price` (`float`): What you pay your employer for a share.
- `fmv_at_exercise` (`float`): What a share was worth on that day.
- `slab_pct` (`float`): Your tax rate in percent.
- `sale_price` (`Optional[float]`): What it was sold for. Optional.
- `held_months` (`Optional[float]`): How many months you held it. Optional.
- `listed` (`bool`): Whether the shares are traded at a stock exchange. Defaults to ``True``.

**Returns**

- `dict`: A dictionary with ``perquisite``, ``perquisite_tax``, ``cost_to_exercise``,
  ``cash_needed_to_exercise`` and ``sold``.

**Raises**

- `ValueError`: If ``not _ok_money(sale_price) or held_months is None or (not (math.isfi...``.

## _parse_date

```python
_parse_date(text: str) -> Optional[date]
```

Read a date in one of the usual forms.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[date]`: The parsed date.

## parse_cashflows

```python
parse_cashflows(raw: Any) -> tuple[list[tuple[date, float]], bool]
```

Dated amounts from text such as ``-10000 on 2024-01-01, -10000 on 2024-06-01, 25000 on 2025-01-01``.

A leading minus (or brackets) marks money you put in. If no amount has a sign, every flow except the latest is
treated as money put in and the latest as the value you got back; the second return value is True when that
guess was used. Returns ([], False) when nothing parses.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `tuple[list[tuple[date, float]], bool]`: The parsed cashflows.

## xirr

```python
xirr(flows: list[tuple[date, float]]) -> dict
```

Annualised return of dated cash flows (money in negative, money out positive), actual days / 365.

**Arguments**

- `flows` (`list[tuple[date, float]]`): The payments with their dates; money you paid in is
  negative.

**Returns**

- `dict`: A dictionary with ``xirr_pct``, ``put_in``, ``received``, ``gain``, ``days`` and
  ``flows``.

**Raises**

- `ValueError`: If ``f(hi) * flo > 0``.

## ppf

```python
ppf(annual_deposit: float, years: float=15, rate_pct: float=PPF_DEFAULT_RATE) -> dict
```

Deposits at the start of each year, interest compounded yearly. Deposits above 1.5 lakh a year earn nothing.

**Arguments**

- `annual_deposit` (`float`): What is paid in each year.
- `years` (`float`): Number of years. Defaults to ``15``.
- `rate_pct` (`float`): The yearly rate in percent. Defaults to ``PPF_DEFAULT_RATE``.

**Returns**

- `dict`: A dictionary with ``deposit_used``, ``capped``, ``years``, ``rate_pct``, ``invested``,
  ``maturity`` and ``interest``.

**Raises**

- `ValueError`: If ``not (math.isfinite(years) and 1 <= years <= 50 and _rate_ok(rate_pc...``.

## nps

```python
nps(monthly: float, years: float, return_pct: float=10.0, annuity_pct: float=40.0, annuity_rate_pct: float=6.0) -> dict
```

Corpus at exit, the lump sum and a monthly pension from the annuity part. Assumes constant returns.

**Arguments**

- `monthly` (`float`): What you put aside each month.
- `years` (`float`): Number of years.
- `return_pct` (`float`): The return in a year, in percent. Defaults to ``10.0``.
- `annuity_pct` (`float`): The share of the pension that buys a monthly income, in percent.
  Defaults to ``40.0``.
- `annuity_rate_pct` (`float`): The yearly income from that share, in percent. Defaults to
  ``6.0``.

**Returns**

- `dict`: A dictionary with ``corpus``, ``invested``, ``lump_sum``, ``annuity_corpus``,
  ``monthly_pension``, ``annuity_pct``, ``return_pct`` and ``annuity_rate_pct``.

**Raises**

- `ValueError`: If ``not 0 <= annuity_pct <= 100``.

## rent_vs_buy

```python
rent_vs_buy(price: float, rent_monthly: float, years: float, *, down_pct: float=20.0, loan_rate_pct: float=8.5, loan_years: float=20, rent_rise_pct: float=5.0, appreciation_pct: float=5.0, upkeep_pct: float=1.0, invest_pct: float=10.0, buying_costs_pct: float=0.0, selling_costs_pct: float=0.0) -> dict
```

Net wealth after *years* if you buy, against renting and investing what you would have put into the house.

Each month the cheaper option invests the difference at *invest_pct*. Upkeep covers society charges,
property tax and repairs as a share of the price each year. Stamp duty and brokerage go in *buying_costs_pct*
(default 0, so leaving it out favours buying).

**Arguments**

- `price` (`float`): What it costs.
- `rent_monthly` (`float`): What the rent is in a month.
- `years` (`float`): How many years.
- `down_pct` (`float`): What you pay at once, in percent of the price. Defaults to ``20.0``.
- `loan_rate_pct` (`float`): The loan's yearly interest in percent. Defaults to ``8.5``.
- `loan_years` (`float`): How many years the loan runs. Defaults to ``20``.
- `rent_rise_pct` (`float`): How much the rent rises in a year, in percent. Defaults to ``5.0``.
- `appreciation_pct` (`float`): How much the property gains in a year, in percent. Defaults to
  ``5.0``.
- `upkeep_pct` (`float`): What the upkeep costs in a year, in percent of the price. Defaults to
  ``1.0``.
- `invest_pct` (`float`): Each month the cheaper option invests the difference at *invest_pct*. Defaults to
  ``10.0``.
- `buying_costs_pct` (`float`): Stamp duty and brokerage go in *buying_costs_pct* (default 0, so leaving it
  out favours buying).
- `selling_costs_pct` (`float`): What selling costs, in percent of the price. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``buy_wealth``, ``rent_wealth``, ``house_value``, ``loan_left``,
  ``emi``, ``difference``, ``buy_wins``, ``first_year_rent``, ``first_year_buy_outgo`` and
  ``rental_yield_pct``.

**Raises**

- `ValueError`: If ``not (math.isfinite(p) and lo <= p <= hi)``.

## property_cost

```python
property_cost(price: float, stamp_pct: float=0.0, registration_pct: float=0.0, brokerage_pct: float=0.0, other: float=0.0, rent_monthly: float=0.0) -> dict
```

Add up what buying a home costs beyond its price.

**Arguments**

- `price` (`float`): What it costs.
- `stamp_pct` (`float`): What the stamp duty costs, in percent of the price. Defaults to ``0.0``.
- `registration_pct` (`float`): What registering costs, in percent of the price. Defaults to
  ``0.0``.
- `brokerage_pct` (`float`): The agent's share in percent. Defaults to ``0.0``.
- `other` (`float`): The object to compare with. Defaults to ``0.0``.
- `rent_monthly` (`float`): What the rent is in a month. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``price``, ``extras``, ``total``, ``extras_pct``,
  ``gross_yield_pct`` and ``yield_on_total_pct``.

**Raises**

- `ValueError`: If ``not _ok_money(other, allow_zero=True) or not _ok_money(rent_monthly...``.

## parse_reaction

```python
parse_reaction(raw: Any) -> Optional[int]
```

Read how you would react to a fall in the market.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[int]`: The parsed reaction.

## parse_stability

```python
parse_stability(raw: Any) -> Optional[bool]
```

Read whether your income is steady.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[bool]`: The parsed stability.

## risk_profile

```python
risk_profile(age: float, horizon_years: float, dependents: int, stable_income: bool, reaction_score: int) -> dict
```

Capacity (can you afford a loss) and tolerance (can you stomach it); the lower of the two decides.

**Arguments**

- `age` (`float`): Your age in years.
- `horizon_years` (`float`): In how many years you need the money.
- `dependents` (`int`): How many people live on your income.
- `stable_income` (`bool`): Whether your income is steady.
- `reaction_score` (`int`): How calmly you take losses.

**Returns**

- `dict`: A dictionary with ``capacity``, ``tolerance``, ``score``, ``label``, ``limited_by``
  and ``allocation``.

**Raises**

- `ValueError`: If ``not (10 <= age <= 100 and 0 < horizon_years <= MAX_YEARS and (0 <= ...``.

## classify_spend

```python
classify_spend(category: str, description: str='') -> str
```

Sort an expense into needs, wants or savings.

**Arguments**

- `category` (`str`): Category name.
- `description` (`str`): What the money was spent on. Defaults to ``''``.

**Returns**

- `str`: The group it belongs to.

## budget_rule

```python
budget_rule(income: float, rows: Iterable[dict]) -> dict
```

50/30/20 on one month's logged spending. Whatever isn't spent counts as savings.

**Arguments**

- `income` (`float`): What you earn in a month.
- `rows` (`Iterable[dict]`): Database rows.

**Returns**

- `dict`: A dictionary with ``income``, ``spent``, ``amounts``, ``share``, ``unsorted_top`` and
  ``overspent``.

**Raises**

- `ValueError`: If ``not _ok_money(income)``.

## valuation_ratios

```python
valuation_ratios(price: float, eps: Optional[float]=None, book_value: Optional[float]=None, dividend: Optional[float]=None, net_income: Optional[float]=None, equity: Optional[float]=None, earnings_growth_pct: Optional[float]=None) -> dict
```

Work out price ratios of a share.

**Arguments**

- `price` (`float`): The price of a share.
- `eps` (`Optional[float]`): The profit for each share. Optional.
- `book_value` (`Optional[float]`): What the company is worth on paper for each share. Optional.
- `dividend` (`Optional[float]`): What a share pays out in a year. Optional.
- `net_income` (`Optional[float]`): The company's profit after tax. Optional.
- `equity` (`Optional[float]`): What belongs to the shareholders. Optional.
- `earnings_growth_pct` (`Optional[float]`): How fast the profit grows, in percent. Optional.

**Returns**

- `dict`: A dictionary with ``price``.

**Raises**

- `ValueError`: If ``not _ok_money(price)``.

## goal_requirement

```python
goal_requirement(g: dict, today: date) -> dict
```

Cost at the due date and the monthly SIP still needed.

The target is in the money of the day the goal was added, so it is inflated over the whole
span from then to the due date, and the SIP covers only the time left.

**Arguments**

- `g` (`dict`): The savings goal.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``future_cost``, ``sip``, ``left_years``, ``due`` and ``progress``.

## review_findings

```python
review_findings(f: dict) -> list[dict]
```

Rule-based scorecard from whatever facts are known; each finding has a priority (1 = act first).

**Arguments**

- `f` (`dict`): Open file handle.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## add_months

```python
add_months(d: date, months: int) -> date
```

Same day *months* later, clamped to the month's last day (31 Aug + 6 months -> 28/29 Feb).

**Arguments**

- `d` (`date`): The day.
- `months` (`int`): How many months.

**Returns**

- `date`: Same day *months* later, clamped to the month's last day (31 Aug + 6 months -> 28/29
  Feb).

## reinvestment_relief

```python
reinvestment_relief(ltcg: float, asset: str, *, net_sale: Optional[float]=None, new_house: float=0.0, bonds: float=0.0, sold_on: Optional[date]=None) -> dict
```

How much of a long-term gain is exempt if it is reinvested.

asset: "house" (a residential house: section 54 on the gain), "land_building" (other land or building: 54F on the
net sale proceeds) or "other" (shares, gold, funds...: 54F). 54EC bonds apply to land and buildings only, houses
included. 54/54F count the new house up to the cap; 54F exempts gain x (invested / net sale proceeds).

**Arguments**

- `ltcg` (`float`): The long-term gain.
- `asset` (`str`): "house" (a residential house: section 54 on the gain), "land_building" (other land or
  building: 54F on the.
- `net_sale` (`Optional[float]`): What the sale brought after costs. Optional.
- `new_house` (`float`): What the new home costs. Defaults to ``0.0``.
- `bonds` (`float`): How much of the gain goes into the special bonds. Defaults to ``0.0``.
- `sold_on` (`Optional[date]`): When it was sold. Optional.

**Returns**

- `dict`: A dictionary; the first of its keys are ``ltcg``, ``asset``, ``house_section``,
  ``house_exempt``, ``bonds_exempt``, ``exempt``, ``taxable``, ``tax``, ``tax_without``
  and ``rate``.

**Raises**

- `ValueError`: If ``net_sale is not None and net_sale < ltcg``.

## loss_setoff

```python
loss_setoff(*, st_gain: float=0.0, st_loss: float=0.0, lt_gain: float=0.0, lt_loss: float=0.0, bf_st_loss: float=0.0, bf_lt_loss: float=0.0, equity: bool=True, slab_pct: float=30.0) -> dict
```

Set this year's and brought-forward capital losses against this year's gains, the way that leaves the least tax.

A short-term loss can absorb short- or long-term gains; a long-term loss only long-term gains. Set-off is not optional
while gains remain, but the taxpayer chooses which gains a short-term loss absorbs, so it goes first to the
higher-taxed gains. Equity: short term 20%, long term 12.5% above the yearly exemption. Other assets: short term at
the slab rate, long term 12.5%, no exemption. What can't be used is carried forward (8 years, return filed on time).

**Arguments**

- `st_gain` (`float`): The short-term gain. Defaults to ``0.0``.
- `st_loss` (`float`): The short-term loss. Defaults to ``0.0``.
- `lt_gain` (`float`): The long-term gain. Defaults to ``0.0``.
- `lt_loss` (`float`): The long-term loss. Defaults to ``0.0``.
- `bf_st_loss` (`float`): Short-term losses left from earlier years. Defaults to ``0.0``.
- `bf_lt_loss` (`float`): Long-term losses left from earlier years. Defaults to ``0.0``.
- `equity` (`bool`): Whether the assets are shares, which have their own tax rules. Defaults to
  ``True``.
- `slab_pct` (`float`): Your tax rate in percent. Defaults to ``30.0``.

**Returns**

- `dict`: A dictionary with ``net_st``, ``net_lt``, ``exemption_used``, ``used``, ``tax``,
  ``tax_without_setoff``, ``carry_forward``, ``carry_years``, ``equity``, ``st_rate`` and
  ``lt_rate``.

**Raises**

- `ValueError`: If ``not 0 <= slab_pct <= 50``.

## _flag

```python
_flag(entities: dict, *keys: str) -> Optional[bool]
```

Read a yes or no; None when it wasn't said.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[bool]`: True for yes, False for no.

## WealthManager

```python
class WealthManager
```

Wealth manager.

### WealthManager.__init__

```python
__init__(db: Any, currency: str='₹', today_fn: Callable[[], date]=date.today, now_fn: Callable[[], datetime]=datetime.now)
```

Initialise the ``WealthManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.
- `now_fn` (`Callable[[], datetime]`): Gives the present time; for tests. Defaults to
  ``datetime.now``.

### WealthManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### WealthManager._bad

```python
_bad(exc: Exception) -> dict
```

Say why something can't be calculated.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager._setting

```python
_setting(key: str) -> Optional[float]
```

Read an amount from the settings.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount from the settings. None if ``self.db is None`` or
  ``(TypeError, ValueError)`` is caught.

### WealthManager._name

```python
_name(entities: dict) -> Optional[str]
```

Read a name from the request; None when there is none.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[str]`: A name from the request.

### WealthManager._years_months

```python
_years_months(entities: dict) -> Optional[float]
```

Read a length of time in years.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[float]`: A length of time in years.

### WealthManager.cagr

```python
cagr(entities: dict) -> dict
```

Work out the yearly growth between two values.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.doubling_time

```python
doubling_time(entities: dict) -> dict
```

Say how long money takes to double.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.step_up_sip

```python
step_up_sip(entities: dict) -> dict
```

Work out a monthly saving that rises each year.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.sip_vs_lumpsum

```python
sip_vs_lumpsum(entities: dict) -> dict
```

Compare investing at once with investing monthly.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.swp_plan

```python
swp_plan(entities: dict) -> dict
```

Say how long a sum lasts when you take some out each month.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.loan_balance

```python
loan_balance(entities: dict) -> dict
```

Say what is still owed on a loan.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.loan_prepayment

```python
loan_prepayment(entities: dict) -> dict
```

Say what an early repayment saves.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.add_loan

```python
add_loan(entities: dict) -> dict
```

Save a loan.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

**Raises**

- `ValueError`: If ``res['never']``.

### WealthManager.list_loans

```python
list_loans(entities: Optional[dict]=None) -> dict
```

List your loans with balance and payment.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.remove_loan

```python
remove_loan(entities: dict) -> dict
```

Remove a loan.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.debt_payoff

```python
debt_payoff(entities: dict) -> dict
```

Compare two orders of paying off your loans.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.hra_exemption

```python
hra_exemption(entities: dict) -> dict
```

Work out how much of the rent allowance is free of tax.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.capital_gains_tax

```python
capital_gains_tax(entities: dict) -> dict
```

Work out the tax on gains from shares.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.tax_saving_headroom

```python
tax_saving_headroom(entities: dict) -> dict
```

Say how much you can still save tax on this year.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager._logged_tax_saving

```python
_logged_tax_saving() -> tuple[float, float]
```

What you already put into tax-saving investments this year.

**Returns**

- `tuple[float, float]`: In this order: ``a`` and ``n``.

### WealthManager.ppf_calc

```python
ppf_calc(entities: dict) -> dict
```

Work out what a public provident fund grows to.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.nps_calc

```python
nps_calc(entities: dict) -> dict
```

Work out what a pension account grows to.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.rent_vs_buy

```python
rent_vs_buy(entities: dict) -> dict
```

Compare renting with buying a home.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.property_cost

```python
property_cost(entities: dict) -> dict
```

Say what buying a home costs altogether.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.risk_profile

```python
risk_profile(entities: dict) -> dict
```

Find out how much risk suits you.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.budget_rule

```python
budget_rule(entities: dict) -> dict
```

Divide your income into needs, wants and savings.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.add_goal

```python
add_goal(entities: dict) -> dict
```

Answer requests such as "add savings goal Car 10 lakh in 4 years".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.goal_status

```python
goal_status(entities: Optional[dict]=None) -> dict
```

Say how far your savings goals are.

Say, for example: "how are my savings goals doing".

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.goal_contribute

```python
goal_contribute(entities: dict) -> dict
```

Add money to a savings goal.

Say, for example: "add 5000 to my Car savings goal".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.remove_goal

```python
remove_goal(entities: dict) -> dict
```

Answer requests such as "delete the Car savings goal".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager._kind

```python
_kind(raw: Any) -> Optional[str]
```

Read which kind of thing was sold: fund, gold or property.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[str]`: Which kind of thing was sold. None when there is nothing to give.

### WealthManager._when

```python
_when(entities: dict, *keys: str) -> Optional[date]
```

Read a date from one of several details.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[date]`: A date from one of several details. None when there is nothing to give.

### WealthManager.capital_gains_other

```python
capital_gains_other(entities: dict) -> dict
```

Work out the tax on gains from funds, gold or property.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager._relief_asset

```python
_relief_asset(raw: Any) -> Optional[str]
```

Read what was sold, for the rules on reinvesting.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[str]`: What was sold. None when there is nothing to give.

### WealthManager.reinvestment_relief

```python
reinvestment_relief(entities: dict) -> dict
```

Say how much tax reinvesting a gain saves.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.loss_setoff

```python
loss_setoff(entities: dict) -> dict
```

Say how losses can be set against gains.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.esop_tax

```python
esop_tax(entities: dict) -> dict
```

Work out the tax on shares from your employer.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.xirr

```python
xirr(entities: dict) -> dict
```

Work out the yearly return of irregular payments.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager.check_goal_alerts

```python
check_goal_alerts() -> Optional[str]
```

Text to speak about a savings goal that needs attention, else None.

Three cases, each announced once: a goal due within 90 days with under 80% saved; a goal past its date and not met;
and a goal well behind where its timeline says it should be (at most once a month). In quiet hours nothing is returned
and nothing is recorded, so the alert comes out later.

**Returns**

- `Optional[str]`: Text to speak about a savings goal that needs attention, else None.

### WealthManager.valuation_ratios

```python
valuation_ratios(entities: dict) -> dict
```

Work out price ratios of a share and explain them.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WealthManager._avg_spend

```python
_avg_spend() -> Optional[float]
```

Your average spending in a month.

**Returns**

- `Optional[float]`: Your average spending in a month. None if ``Exception`` is caught.

### WealthManager.financial_review

```python
financial_review(entities: Optional[dict]=None) -> dict
```

Look over your finances and name what needs doing first.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _signed

```python
_signed(entities: dict, *keys: str, limit: float=1000000000.0) -> Optional[float]
```

A signed amount such as a loss. parse_amount rejects negatives, so strip the sign and put it back.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.
- `limit` (`float`): The largest amount that can be meant. Defaults to ``1e9``.

**Returns**

- `Optional[float]`: The amount, below 0 for a loss. None when there is nothing to give.

## _signed_or_none

```python
_signed_or_none(entities: dict, key: str) -> Optional[float]
```

Read an amount that may be negative; None when it wasn't said.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount that may be negative.
