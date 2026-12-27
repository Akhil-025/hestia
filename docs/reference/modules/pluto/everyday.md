# modules/pluto/everyday.py

[Source](../../../../modules/pluto/everyday.py) · [Index](../../README.md)

Everyday money tools for the finance bot, alongside ``fpwm.py`` (course planning) and ``wealth.py``
(growth, debt, tax, goals):

  bills       saved monthly bills with due dates, and spoken reminders from the heartbeat
  people      split a bill, and a ledger of money lent and borrowed (IOUs)
  position    balance sheet, progress to financial independence, "can I afford this?"
  cards       what paying only the minimum on a credit card really costs
  india       FD / RD maturity after tax, CTC to take-home, gratuity, EPF, advance tax
  your data   budgets suggested from your last three months, and unusual spending

Everything numeric is a pure function of its arguments; ``EverydayManager`` reads Pluto's SQLite database,
calls them and words the result. Conventions follow ``fpwm.py`` (monthly rate = yearly / 12, end-of-month payments).

Tax and scheme figures are Indian and as of FY 2026-27. The EPF rate and professional tax are defaults that the reply says to check.
Nothing here is advice; returns and rates are assumptions.

## _clamp_day

```python
_clamp_day(year: int, month: int, day: int) -> date
```

Make a date, and take the last day when a month is shorter.

**Arguments**

- `year` (`int`): The year.
- `month` (`int`): The month, from 1 to 12.
- `day` (`int`): The day to use.

**Returns**

- `date`: A date.

## next_due

```python
next_due(due_day: int, paid_month: Optional[str], today: date) -> dict
```

Where a monthly bill stands. ``paid_month`` is the cycle (YYYY-MM) last paid.

An unpaid bill whose date has passed stays overdue until it is marked paid. Once this month's is paid,
the next due date is next month's.

**Arguments**

- `due_day` (`int`): The day of the month on which it is due.
- `paid_month` (`Optional[str]`): ``paid_month`` is the cycle (YYYY-MM) last paid.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``due``, ``days``, ``status``, ``cycle`` and ``paid_this_month``.

## split_bill

```python
split_bill(total: float, people: int, tip_pct: float=0.0, weights: Optional[list[float]]=None) -> dict
```

Equal shares, or shares in proportion to *weights* (one per person). Tip is added before splitting.

**Arguments**

- `total` (`float`): The sum.
- `people` (`int`): How many people share it.
- `tip_pct` (`float`): The tip in percent. Defaults to ``0.0``.
- `weights` (`Optional[list[float]]`): How much each part counts. Optional.

**Returns**

- `dict`: A dictionary with ``total``, ``tip``, ``grand_total``, ``shares`` and ``people``.

**Raises**

- `ValueError`: If ``len(weights) != people or any((not (math.isfinite(x) and x > 0) for...``.

## fi_progress

```python
fi_progress(monthly_expenses: float, corpus: float, monthly_saving: float, return_pct: float=10.0, inflation_pct: float=6.0, age: Optional[float]=None, retire_age: float=60.0) -> dict
```

Progress to the Lean FIRE number (25x yearly expenses, in today's money) and the years still to go.

Works in real terms: contributions and expenses stay at today's value and money grows at the real return.
"Coast" means the corpus already grows to the target by *retire_age* with no more saving.

**Arguments**

- `monthly_expenses` (`float`): What you spend each month.
- `corpus` (`float`): The money you have or need.
- `monthly_saving` (`float`): What you put aside each month.
- `return_pct` (`float`): The return in a year, in percent. Defaults to ``10.0``.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``6.0``.
- `age` (`Optional[float]`): Your age in years. Optional.
- `retire_age` (`float`): "Coast" means the corpus already grows to the target by *retire_age* with no more
  saving. Defaults to ``60.0``.

**Returns**

- `dict`: A dictionary with ``target``, ``corpus``, ``pct``, ``months_to_go``, ``years_to_go``,
  ``real_return_pct`` and ``needed_saving_20y``.

**Raises**

- `ValueError`: If ``not (_rate_ok(return_pct, lo=-10) and _rate_ok(inflation_pct, lo=-10))``.

## affordability

```python
affordability(price: float, *, income: Optional[float], avg_spend: Optional[float], savings: Optional[float], existing_emi: float=0.0, new_emi: Optional[float]=None, down_payment: float=0.0) -> dict
```

A plain-rules verdict on a purchase, paid in cash or financed.

Cash: stays above six months of expenses = yes; above three = stretch; otherwise no.
Financed: all EMIs within 35% of income and the new EMI covered by monthly surplus = yes.

**Arguments**

- `price` (`float`): What it costs.
- `income` (`Optional[float]`): What you earn in a month.
- `avg_spend` (`Optional[float]`): What you spend in an average month.
- `savings` (`Optional[float]`): What you have saved.
- `existing_emi` (`float`): What you already pay for loans each month. Defaults to ``0.0``.
- `new_emi` (`Optional[float]`): What the new loan would cost each month. Optional.
- `down_payment` (`float`): What you pay at once. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``verdict``, ``reasons``, ``wait_months``, ``surplus`` and
  ``financed``.

**Raises**

- `ValueError`: If ``not _ok_money(price)``.

## card_minimum_only

```python
card_minimum_only(balance: float, apr_pct: float, min_pct: float=5.0, floor: float=200.0, fixed_payment: Optional[float]=None) -> dict
```

Paying only the minimum due each month, against paying a fixed amount. Charges and GST on interest excluded.

**Arguments**

- `balance` (`float`): What is owed on the card.
- `apr_pct` (`float`): The card's yearly interest in percent.
- `min_pct` (`float`): Minimum pct. Defaults to ``5.0``.
- `floor` (`float`): The least the bank wants each month. Defaults to ``200.0``.
- `fixed_payment` (`Optional[float]`): What you pay each month instead of the minimum. Optional.

**Returns**

- `dict`: A dictionary with ``min_months``, ``min_interest``, ``min_finished``,
  ``first_min_due`` and ``monthly_interest``.

**Raises**

- `ValueError`: If ``not _ok_money(fixed_payment)``.

## fd_maturity

```python
fd_maturity(principal: float, rate_pct: float, years: float, slab_pct: float=30.0, inflation_pct: float=6.0, compounding: int=4) -> dict
```

Fixed deposit: maturity, and the yield after tax on the interest and after inflation.

**Arguments**

- `principal` (`float`): What you put in.
- `rate_pct` (`float`): The yearly rate in percent.
- `years` (`float`): Number of years.
- `slab_pct` (`float`): Your tax rate in percent. Defaults to ``30.0``.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``6.0``.
- `compounding` (`int`): How often a year interest is added. Defaults to ``4``.

**Returns**

- `dict`: A dictionary with ``maturity``, ``interest``, ``effective_pct``,
  ``post_tax_maturity``, ``post_tax_interest``, ``post_tax_yield_pct``, ``real_yield_pct``
  and ``beats_inflation``.

**Raises**

- `ValueError`: If ``compounding not in (1, 2, 4, 12)``.

## rd_maturity

```python
rd_maturity(monthly: float, rate_pct: float, years: float, slab_pct: float=30.0, inflation_pct: float=6.0) -> dict
```

Recurring deposit with quarterly compounding, deposits at the end of each month.

**Arguments**

- `monthly` (`float`): What you put aside each month.
- `rate_pct` (`float`): The yearly rate in percent.
- `years` (`float`): Number of years.
- `slab_pct` (`float`): Your tax rate in percent. Defaults to ``30.0``.
- `inflation_pct` (`float`): How much prices rise in a year, in percent. Defaults to ``6.0``.

**Returns**

- `dict`: A dictionary with ``maturity``, ``invested``, ``interest``, ``post_tax_interest``,
  ``post_tax_maturity``, ``approx_post_tax_yield_pct`` and ``approx_real_yield_pct``.

**Raises**

- `ValueError`: If ``not (_rate_ok(rate_pct, lo=0) and _years_ok(years) and (0 <= slab_p...``.

## ctc_to_inhand

```python
ctc_to_inhand(ctc: float, *, basic_pct: float=40.0, employer_nps_pct: float=0.0, professional_tax: float=PT_DEFAULT, deductions: float=0.0) -> dict
```

Monthly take-home from an annual CTC. Assumes basic is *basic_pct* of CTC, employer EPF and employee EPF are both 12% of basic,
and gratuity is 4.81% of basic, all inside the CTC. Tax is worked out under both regimes (old regime uses *deductions*)
and the cheaper is used. Professional tax is deducted from pay but is not a deduction against tax in the new regime.

**Arguments**

- `ctc` (`float`): What your employer spends on you in a year.
- `basic_pct` (`float`): Assumes basic is *basic_pct* of CTC, employer EPF and employee EPF are both 12% of
  basic, and gratuity is 4.81% of basic, all inside the CTC. Defaults to ``40.0``.
- `employer_nps_pct` (`float`): What your employer pays into the pension, in percent of the basic
  salary. Defaults to ``0.0``.
- `professional_tax` (`float`): The tax on working that some states take in a year. Defaults to
  ``PT_DEFAULT``.
- `deductions` (`float`): Tax is worked out under both regimes (old regime uses *deductions*) and the
  cheaper is used. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``ctc``, ``basic``, ``employer_epf``, ``gratuity``,
  ``employer_nps``, ``taxable_gross``, ``employee_epf``, ``professional_tax``, ``tax``,
  ``regime``, ``annual_inhand``, ``monthly_inhand``, ``monthly_gross`` and
  ``share_of_ctc``.

**Raises**

- `ValueError`: If ``not (10 <= basic_pct <= 80 and 0 <= employer_nps_pct <= 14 and _ok_...``.

## gratuity

```python
gratuity(last_basic_da: float, years_of_service: float, covered_by_act: bool=True) -> dict
```

15/26 x last monthly basic+DA x completed years (more than 6 months rounds up). Employers outside the Act use 15/30 x full years.

Say, for example: "gratuity on a basic of 60000 after 12 years".

**Arguments**

- `last_basic_da` (`float`): Your last basic salary with the allowance for prices.
- `years_of_service` (`float`): How many years you worked there.
- `covered_by_act` (`bool`): Whether your employer falls under the Gratuity Act. Defaults to
  ``True``.

**Returns**

- `dict`: A dictionary with ``amount``, ``years_counted``, ``eligible``, ``exempt``, ``taxable``
  and ``covered_by_act``.

**Raises**

- `ValueError`: If ``not (math.isfinite(years_of_service) and 0 < years_of_service <= 60)``.

## epf_projection

```python
epf_projection(basic_monthly: float, years: float, rate_pct: float=EPF_DEFAULT_RATE, hike_pct: float=7.0) -> dict
```

Employee 12% of basic, employer 12% less 8.33% of basic (capped at 15,000) going to the pension scheme.
Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.

**Arguments**

- `basic_monthly` (`float`): Your basic salary for a month.
- `years` (`float`): Number of years.
- `rate_pct` (`float`): Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.
  Defaults to ``EPF_DEFAULT_RATE``.
- `hike_pct` (`float`): Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.
  Defaults to ``7.0``.

**Returns**

- `dict`: A dictionary with ``corpus``, ``employee``, ``employer``, ``interest``,
  ``final_basic`` and ``rate_pct``.

**Raises**

- `ValueError`: If ``not (math.isfinite(years) and 0 < years <= 45 and _rate_ok(rate_pct...``.

## advance_tax

```python
advance_tax(liability: float, tds: float, today: date) -> dict
```

Instalments for the financial year containing *today*: 15% by 15 Jun, 45% by 15 Sep, 75% by 15 Dec, 100% by 15 Mar (cumulative).

**Arguments**

- `liability` (`float`): The tax for the whole year.
- `tds` (`float`): The tax that was already paid for you.
- `today` (`date`): The day that counts as today.

**Returns**

- `dict`: A dictionary with ``net``, ``required``, ``schedule``, ``next`` and ``fy``.

**Raises**

- `ValueError`: If ``not (_ok_money(liability, allow_zero=True) and _ok_money(tds, allow...``.

## suggest_budgets

```python
suggest_budgets(rows: list[dict], months: int) -> list[dict]
```

A monthly limit per category from *months* of history: needs +5%, wants -10%, anything else as spent. Rounded to 100.

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `months` (`int`): How many months.

**Returns**

- `list[dict]`: A monthly limit per category from *months* of history: needs +5%, wants -10%,
  anything else as spent.

**Raises**

- `ValueError`: If ``months < 1``.

## unusual_spending

```python
unusual_spending(history: list[dict], recent: list[dict], *, factor: float=3.0, min_amount: float=500.0, min_history: int=5) -> list[dict]
```

Recent expenses much bigger than that category's usual one (more than *factor* times its median, from at least
*min_history* earlier entries).

**Arguments**

- `history` (`list[dict]`): Conversation or value history.
- `recent` (`list[dict]`): The expenses to judge.
- `factor` (`float`): How many times the usual amount counts as unusual. Defaults to ``3.0``.
- `min_amount` (`float`): Minimum amount. Defaults to ``500.0``.
- `min_history` (`int`): How many expenses a category needs before it is judged. Defaults to
  ``5``.

**Returns**

- `list[dict]`: Recent expenses much bigger than that category's usual one (more than *factor*
  times its median, from at least *min_history* earlier entries).

## _direction

```python
_direction(raw: Any) -> Optional[int]
```

Read whether you lent (1) or borrowed (-1); None when unclear.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[int]`: The number.

## _people

```python
_people(raw: Any) -> list[str]
```

Read a list of names.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `list[str]`: A list of names.

## EverydayManager

```python
class EverydayManager
```

Everyday manager.

### EverydayManager.__init__

```python
__init__(db: Any, currency: str='₹', today_fn: Callable[[], date]=date.today, now_fn: Callable[[], datetime]=datetime.now)
```

Initialise the ``EverydayManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.
- `now_fn` (`Callable[[], datetime]`): Gives the present time; for tests. Defaults to
  ``datetime.now``.

### EverydayManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### EverydayManager._bad

```python
_bad(exc: Exception) -> dict
```

Say why something can't be calculated.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager._setting

```python
_setting(key: str) -> Optional[float]
```

Read an amount from the settings.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: An amount from the settings. None if ``(TypeError, ValueError)`` is
  caught.

### EverydayManager._avg_spend

```python
_avg_spend() -> Optional[float]
```

Your average spending in a month.

**Returns**

- `Optional[float]`: Your average spending in a month. None if ``Exception`` is caught.

### EverydayManager._emis

```python
_emis() -> float
```

What you pay for loans each month.

**Returns**

- `float`: What you pay for loans each month.

### EverydayManager._name

```python
_name(entities: dict, *keys: str) -> Optional[str]
```

Read a name from the request; None when there is none.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[str]`: A name from the request.

### EverydayManager.add_bill

```python
add_bill(entities: dict) -> dict
```

Save a bill that comes every month.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.list_bills

```python
list_bills(entities: Optional[dict]=None) -> dict
```

List the bills with what is due next.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.remove_bill

```python
remove_bill(entities: dict) -> dict
```

Remove a bill.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.bill_paid

```python
bill_paid(entities: dict) -> dict
```

Note that a bill is paid.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.check_bill_alerts

```python
check_bill_alerts() -> Optional[str]
```

Text to speak about bills due within 3 days or overdue, else None. Each is announced once per month's cycle.

In quiet hours nothing is returned and nothing is recorded, so the reminder comes out later.

**Returns**

- `Optional[str]`: Text to speak about bills due within 3 days or overdue, else None.

### EverydayManager.split_bill

```python
split_bill(entities: dict) -> dict
```

Split a bill, and note who owes you.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.add_iou

```python
add_iou(entities: dict) -> dict
```

Note a debt between you and somebody.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.list_ious

```python
list_ious(entities: Optional[dict]=None) -> dict
```

List who owes whom.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.settle_iou

```python
settle_iou(entities: dict) -> dict
```

Note that a debt was paid back, in whole or in part.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.balance_sheet

```python
balance_sheet(entities: Optional[dict]=None) -> dict
```

Set what you own against what you owe.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.fi_progress

```python
fi_progress(entities: dict) -> dict
```

Say how far you are from living on your savings.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.can_i_afford

```python
can_i_afford(entities: dict) -> dict
```

Say whether you can afford something without endangering your reserves.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: A dictionary with the details.

### EverydayManager.credit_card_cost

```python
credit_card_cost(entities: dict) -> dict
```

Show what paying only the minimum on a credit card costs.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.fd_calc

```python
fd_calc(entities: dict) -> dict
```

Work out what a fixed deposit pays, before and after tax.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.ctc_to_inhand

```python
ctc_to_inhand(entities: dict) -> dict
```

Work out what reaches your account from a yearly salary.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.gratuity

```python
gratuity(entities: dict) -> dict
```

Work out what your employer owes you when you leave.

Say, for example: "gratuity on a basic of 60000 after 12 years".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.epf_calc

```python
epf_calc(entities: dict) -> dict
```

Work out how much your provident fund grows to.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.advance_tax

```python
advance_tax(entities: dict) -> dict
```

Say when and how much advance tax is due.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager._complete_months

```python
_complete_months(n: int) -> tuple[date, date]
```

The first and last day of the latest whole months.

**Arguments**

- `n` (`int`): How many lives or courses to simulate.

**Returns**

- `tuple[date, date]`: In this order: ``start`` and ``end``.

### EverydayManager.suggest_budgets

```python
suggest_budgets(entities: Optional[dict]=None) -> dict
```

Suggest budgets from what you spent in the last three months.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### EverydayManager.unusual_spending

```python
unusual_spending(entities: Optional[dict]=None) -> dict
```

Find expenses that are far from your usual.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
