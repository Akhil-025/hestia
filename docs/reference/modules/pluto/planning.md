# modules/pluto/planning.py

[Source](../../../../modules/pluto/planning.py) · [Index](../../README.md)

Money-planning features built only on what Pluto already stores (the local
SQLite ``expenses`` and ``investments`` tables):

  - recurring-expense (subscription) detection
  - per-category budgets with variance alerts
  - "safe to spend today"
  - financial health score (savings rate, volatility, diversification, plus
        emergency fund and EMI burden once the user has said what they are)
  - scenario planning ("what if I invest X a month for Y years")
  - tax-year CSV export

Everything numeric is a pure function that takes its inputs (and "today") as
arguments, so it is tested without a database, a clock or the network. The
``PlanningManager`` at the bottom is the thin layer that reads the database,
calls those functions, and turns the result into a reply.

Honest limits, repeated in the replies where they matter:
  * Dates come from SQLite's ``CURRENT_TIMESTAMP``, which is UTC, so an expense
    logged in the first hours of a month in India can land in the previous one.
  * Recurring detection needs three or more charges of a similar size at a
    regular gap; two charges is not a pattern.
  * The health score is a rule of thumb built from three simple measures, not
    financial advice, and it says which measures it could not compute.
  * Scenario results assume a constant return. Real returns vary year to year.
  * The tax export lists transactions with a hint where a category often
    matters for Indian tax filing; it does not decide what is deductible.

## parse_amount

```python
parse_amount(raw: Any, limit: float=MAX_AMOUNT) -> Optional[float]
```

A positive, finite amount from whatever the NLU handed over.

Accepts numbers and strings like ``"₹1,500"``, ``"1500 rupees"``, ``"5k"``,
``"2.5 lakh"``. Returns ``None`` for zero, negatives, anything non-finite,
bools, or anything above ``MAX_AMOUNT``. Never raises.

**Arguments**

- `raw` (`Any`): The value as you said it.
- `limit` (`float`): The largest value that can be meant. Defaults to ``MAX_AMOUNT``.

**Returns**

- `Optional[float]`: The parsed amount.

## money

```python
money(value: float, symbol: str='₹') -> str
```

Whole-unit money for spoken replies: ``₹12,345``.

**Arguments**

- `value` (`float`): The value to work on.
- `symbol` (`str`): Ticker symbol. Defaults to ``'₹'``.

**Returns**

- `str`: The text.

## parse_day

```python
parse_day(value: Any) -> Optional[date]
```

``YYYY-MM-DD`` (optionally followed by a time) -> date, else None.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[date]`: The parsed day.

## month_bounds

```python
month_bounds(today: date) -> tuple[date, date]
```

First day of *today*'s month and first day of the next.

**Arguments**

- `today` (`date`): The day that counts as today.

**Returns**

- `tuple[date, date]`: In this order: ``start`` and ``nxt``.

## days_left_in_month

```python
days_left_in_month(today: date) -> int
```

Days remaining in the month including *today* (never below 1).

**Arguments**

- `today` (`date`): The day that counts as today.

**Returns**

- `int`: Days remaining in the month including *today* (never below 1).

## financial_year_bounds

```python
financial_year_bounds(start_year: int) -> tuple[date, date]
```

Indian financial year starting April of *start_year*: (first day, first day after).

**Arguments**

- `start_year` (`int`): The year in which it begins.

**Returns**

- `tuple[date, date]`: Indian financial year starting April of *start_year*: (first day, first
  day after).

## current_financial_year_start

```python
current_financial_year_start(today: date) -> int
```

The year in which the current financial year began.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `int`: The year in which the current financial year began.

## parse_financial_year

```python
parse_financial_year(raw: Any, today: date) -> Optional[int]
```

"2025-26", "2025/26", "FY2025", "2025" -> 2025; empty -> the current year; junk -> None.

**Arguments**

- `raw` (`Any`): The value as you said it.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `Optional[int]`: The parsed financial year.

## normalise_description

```python
normalise_description(text: str) -> str
```

Key for "the same payee": lower-case letters only, no months or years.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned description.

## add_months

```python
add_months(d: date, months: int) -> date
```

*d* plus whole calendar months, clamped to the target month's last day (Jan 31 + 1 -> Feb 28).

**Arguments**

- `d` (`date`): The day.
- `months` (`int`): Number of months.

**Returns**

- `date`: The date.

## _cadence_for

```python
_cadence_for(gap: float) -> Optional[tuple[str, float]]
```

Name how often a payment comes: weekly, monthly or yearly.

**Arguments**

- `gap` (`float`): The usual number of days between payments.

**Returns**

- `Optional[tuple[str, float]]`: In this order: ``name`` and ``per_month``. None when there is
  nothing to give.

## detect_recurring

```python
detect_recurring(expenses: Iterable[dict], today: date) -> list[dict]
```

Subscriptions and other regular charges found in *expenses*.

A charge is recurring when the same normalised description appears at least
``MIN_RECURRING_OCCURRENCES`` times on different days, the gaps between
them are all close to one standard cadence, and the amounts are within 25%
of their median. Each result carries ``active`` (the next charge is not yet
a full cycle overdue) and ``price_changed`` (the latest amount differs from
the typical one by more than 5%). Newest-active first, then by monthly cost.

**Arguments**

- `expenses` (`Iterable[dict]`): The expenses.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `list[dict]`: Subscriptions and other regular charges found in *expenses*.

## upcoming_recurring_total

```python
upcoming_recurring_total(recurring: Iterable[dict], today: date, only_categories: Optional[set[str]]=None) -> float
```

Recurring charges expected after *today* and before the month ends.

**Arguments**

- `recurring` (`Iterable[dict]`): The payments that come again and again.
- `today` (`date`): The day that counts as today.
- `only_categories` (`Optional[set[str]]`): Only these categories. Optional.

**Returns**

- `float`: Recurring charges expected after *today* and before the month ends.

## budget_status

```python
budget_status(budgets: dict[str, float], spent: dict[str, float]) -> list[dict]
```

One row per budget: spent, percent used, remaining and a state.

``state`` is ``ok`` below 80%, ``warn`` from 80% up to the limit, and
``over`` once spending exceeds it. Keys are compared case-insensitively;
the budget's own spelling is what is shown. Worst first.

**Arguments**

- `budgets` (`dict[str, float]`): The monthly budget of each category.
- `spent` (`dict[str, float]`): What was spent.

**Returns**

- `list[dict]`: One row per budget: spent, percent used, remaining and a state.

## safe_to_spend

```python
safe_to_spend(budget: float, spent: float, upcoming: float, today: date) -> dict
```

What is left per day, after money already spent and recurring bills still to come.

**Arguments**

- `budget` (`float`): What you want to spend this month.
- `spent` (`float`): What was spent.
- `upcoming` (`float`): What must still be paid this month.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict`: A dictionary with ``budget``, ``spent``, ``upcoming_recurring``, ``remaining``,
  ``days_left``, ``per_day`` and ``overspent``.

## _clamp

```python
_clamp(x: float, lo: float=0.0, hi: float=1.0) -> float
```

Keep a number within limits.

**Arguments**

- `x` (`float`): The value.
- `lo` (`float`): The least allowed value. Defaults to ``0.0``.
- `hi` (`float`): The greatest allowed value. Defaults to ``1.0``.

**Returns**

- `float`: The number.

## savings_rate_score

```python
savings_rate_score(income: float, avg_monthly_spend: float) -> Optional[dict]
```

Rate how much of your income you save.

**Arguments**

- `income` (`float`): What you earn in a month.
- `avg_monthly_spend` (`float`): What you spend in an average month.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``value``, ``score`` and ``detail``. None if
  ``income <= 0``.

## volatility_score

```python
volatility_score(weekly_totals: list[float]) -> Optional[dict]
```

Steadier week-to-week spending scores higher. Needs four or more weeks.

**Arguments**

- `weekly_totals` (`list[float]`): What was spent in each week.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``value``, ``score`` and ``detail``. None if
  ``len(weekly_totals) < 4`` or ``mean <= 0``.

## diversification_score

```python
diversification_score(holding_values: list[float]) -> Optional[dict]
```

Spread across holdings, by cost. One holding scores 0; five equal ones score 100.

**Arguments**

- `holding_values` (`list[float]`): What each holding is worth.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``value``, ``score`` and ``detail``. None if
  ``not values``.

## emergency_fund_score

```python
emergency_fund_score(saved: float, avg_monthly_spend: float) -> Optional[dict]
```

Months of expenses covered by liquid savings. Six months (FPWM module 1) scores full marks.

**Arguments**

- `saved` (`float`): What you have saved.
- `avg_monthly_spend` (`float`): What you spend in an average month.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``value``, ``score`` and ``detail``. None when
  there is nothing to give.

## debt_burden_score

```python
debt_burden_score(monthly_emi: float, income: float) -> Optional[dict]
```

EMIs as a share of income. Up to 35% (FPWM module 2) is acceptable; 70% or more scores zero.

**Arguments**

- `monthly_emi` (`float`): What you pay for loans each month.
- `income` (`float`): What you earn in a month.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``value``, ``score`` and ``detail``. None when
  there is nothing to give.

## health_score

```python
health_score(components: list[Optional[dict]]) -> dict
```

Weighted average of whichever components could be computed.

Returns ``{"score": None, ...}`` when fewer than two are available, because
one number alone isn't a health score.

**Arguments**

- `components` (`list[Optional[dict]]`): The parts of the score; None when one is unknown.

**Returns**

- `dict`: A dictionary with ``score``, ``components``, ``missing`` and ``label``.

## weekly_totals

```python
weekly_totals(expenses: Iterable[dict], today: date, weeks: int=8) -> list[float]
```

Spend per full 7-day block over the last *weeks* weeks, oldest first.

Weeks before the first logged expense are dropped, so a new user is not
scored on weeks they weren't tracking.

**Arguments**

- `expenses` (`Iterable[dict]`): The expenses.
- `today` (`date`): Today's date (injectable for tests).
- `weeks` (`int`): How many weeks. Defaults to ``8``.

**Returns**

- `list[float]`: Spend per full 7-day block over the last *weeks* weeks, oldest first.

## monthly_spend_average

```python
monthly_spend_average(expenses: Iterable[dict], today: date, months: int=3) -> Optional[float]
```

Average spend over the last *months* COMPLETE calendar months that have any spending.

**Arguments**

- `expenses` (`Iterable[dict]`): The expenses.
- `today` (`date`): Today's date (injectable for tests).
- `months` (`int`): How many months. Defaults to ``3``.

**Returns**

- `Optional[float]`: Average spend over the last *months* COMPLETE calendar months that have any
  spending. None if ``not complete``.

## scenario

```python
scenario(monthly: float, years: int, annual_return_pct: float, initial: float=0.0) -> dict
```

Value of investing *monthly* for *years* at a constant annual return.

Contributions are made at the start of each month and growth compounds
monthly at the rate equivalent to the annual figure. Returns the final
value, total contributed, the gain, and a year-by-year table. Raises
``ValueError`` for inputs outside sensible bounds.

**Arguments**

- `monthly` (`float`): What you put aside each month.
- `years` (`int`): How many years.
- `annual_return_pct` (`float`): The return per year in percent.
- `initial` (`float`): What you begin with. Defaults to ``0.0``.

**Returns**

- `dict`: A dictionary with ``final``, ``contributed``, ``gain``, ``years``,
  ``annual_return_pct`` and ``table``.

**Raises**

- `ValueError`: If ``monthly == 0 and initial == 0``.

## expense_hint

```python
expense_hint(category: str, description: str) -> str
```

Pointer for the tax_hint column: the category hint, else a description keyword hint, else ''.

**Arguments**

- `category` (`str`): Category name.
- `description` (`str`): What the money was spent on.

**Returns**

- `str`: Pointer for the tax_hint column: the category hint, else a description keyword hint,
  else ''.

## csv_safe

```python
csv_safe(value: Any) -> str
```

Neutralise spreadsheet formulas: a cell starting with = + - @ is prefixed with '.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `str`: The text.

## investment_hint

```python
investment_hint(name: str, type_: str) -> str
```

Say which tax rule an investment may fall under.

**Arguments**

- `name` (`str`): Name to use.
- `type_` (`str`): Which kind it is.

**Returns**

- `str`: The finished text.

## write_tax_csvs

```python
write_tax_csvs(directory: Path, fy_start: int, expenses: list[dict], investments: list[dict]) -> list[Path]
```

Write ``expenses_FY<yy-yy>.csv`` and ``investments_FY<yy-yy>.csv``.

**Arguments**

- `directory` (`Path`): Directory to work in.
- `fy_start` (`int`): The year in which the financial year began.
- `expenses` (`list[dict]`): The expenses.
- `investments` (`list[dict]`): The investments.

**Returns**

- `list[Path]`: The entries, each a ``Path``.

## _reply

```python
_reply(text: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## PlanningManager

```python
class PlanningManager
```

Reads Pluto's SQLite data, runs the pure functions above, and words the result.

### PlanningManager.__init__

```python
__init__(db: Any, currency: str='₹', export_dir: Optional[Path]=None, today_fn: Callable[[], date]=date.today, now_fn: Callable[[], datetime]=datetime.now)
```

Initialise the ``PlanningManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `export_dir` (`Optional[Path]`): Path of the export folder. Optional.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.
- `now_fn` (`Callable[[], datetime]`): Gives the present time; for tests. Defaults to
  ``datetime.now``.

### PlanningManager._m

```python
_m(v: float) -> str
```

Write an amount in your currency.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in your currency.

### PlanningManager._canonical_category

```python
_canonical_category(raw: str) -> str
```

Match a category to the usual names.

**Arguments**

- `raw` (`str`): The value as you said it.

**Returns**

- `str`: The text.

### PlanningManager._month_spend

```python
_month_spend(today: date) -> dict[str, float]
```

Add up this month's spending by category.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `dict[str, float]`: This month's spending by category.

### PlanningManager._recurring

```python
_recurring(today: date) -> list[dict]
```

Find payments that come again and again.

**Arguments**

- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### PlanningManager.set_budget

```python
set_budget(entities: dict) -> dict
```

Set a monthly budget for a category.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.budget_status

```python
budget_status(entities: Optional[dict]=None) -> dict
```

Say how far each budget is used.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.recurring_expenses

```python
recurring_expenses() -> dict
```

List the payments that come again and again.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.safe_to_spend

```python
safe_to_spend() -> dict
```

Say what you can still spend this month and per day.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.set_income

```python
set_income(entities: dict) -> dict
```

Save your monthly income.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager._income

```python
_income() -> Optional[float]
```

Your monthly income, if you told it.

**Returns**

- `Optional[float]`: Your monthly income, if you told it. None if ``(TypeError,
  ValueError)`` is caught.

### PlanningManager._profile_number

```python
_profile_number(key: str) -> Optional[float]
```

Read a figure of your finances.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: A figure of your finances.

### PlanningManager.financial_health

```python
financial_health() -> dict
```

Rate your finances and say what would help most.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.scenario_plan

```python
scenario_plan(entities: dict) -> dict
```

Show what saving monthly comes to under different returns.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.export_tax

```python
export_tax(entities: dict) -> dict
```

Save the year's expenses and investments for your tax return.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PlanningManager.check_budget_alerts

```python
check_budget_alerts() -> Optional[str]
```

Text to speak when a budget newly crosses 80% or its limit this month, else None.

Each (month, category, state) is announced once: it is recorded when
returned, so the next tick stays quiet. During quiet hours nothing is
returned and nothing is recorded, so the alert comes out later.

**Returns**

- `Optional[str]`: Text to speak when a budget newly crosses 80% or its limit this month,
  else None.
