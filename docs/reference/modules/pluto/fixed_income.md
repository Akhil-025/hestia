# modules/pluto/fixed_income.py

[Source](../../../../modules/pluto/fixed_income.py) · [Index](../../README.md)

modules/pluto/fixed_income.py  -  bonds, G-Secs, T-bills, SDLs, corporate bonds and deposits

Pure functions (each tested against textbook values):
    bond_price, ytm, yield_to_call, yield_to_worst, macaulay_duration, modified_duration, convexity,
    price_change (duration + convexity), accrued_interest, tbill_yield, expected_credit_loss,
    post_tax_yield, build_ladder, nelson_siegel / fit_nelson_siegel, deposit_insurance

FixedIncomeManager (intents):
    bond_calc            yield, price, duration, convexity and rate sensitivity of one bond
    add_bond / list_bonds / remove_bond   a bond book (bonds table, upgraded in place)
    rate_shock           what a rate move (an RBI cut or hike) does to your bond book
    bond_ladder          split an amount into a maturity ladder
    credit_loss          expected credit loss (PD x LGD x exposure) and the yield needed to cover it
    compare_post_tax_yield   bonds, FDs, T-bills and tax-free bonds on an after-tax basis
    yield_curve          fit a Nelson-Siegel curve through yields you give
    deposit_insurance_check  deposits per bank against the DICGC Rs 5 lakh cover
    tbill_yield          discount and annualised yield of a T-bill

Conventions: yields and coupons are % a year; coupons paid `freq` times a year; settlement assumed on a coupon date
unless a settlement date is given (then accrued interest is separated out and clean/dirty prices reported).

## _check

```python
_check(face: float, coupon_pct: float, years: float, freq: int) -> None
```

Refuse impossible values for a bond.

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays.

**Raises**

- `ValueError`: If ``freq not in (1, 2, 4, 12)``.

## cash_flows

```python
cash_flows(face: float, coupon_pct: float, years: float, freq: int=2, call_price: Optional[float]=None) -> tuple[np.ndarray, np.ndarray]
```

(times in years, amounts). A part period at the start is allowed (years not a multiple of 1/freq).

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.
- `call_price` (`Optional[float]`): What is paid when the bond is called back. Optional.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: In this order: ``t`` and ``cf``.

## bond_price

```python
bond_price(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int=2, call_price: Optional[float]=None) -> float
```

Present value at the yield (compounded freq times a year).

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `ytm_pct` (`float`): The return in a year until the end, in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.
- `call_price` (`Optional[float]`): What is paid when the bond is called back. Optional.

**Returns**

- `float`: Present value at the yield (compounded freq times a year).

**Raises**

- `ValueError`: If ``y <= -1``.

## ytm

```python
ytm(price: float, face: float, coupon_pct: float, years: float, freq: int=2, call_price: Optional[float]=None) -> float
```

Yield (% a year) that prices the bond at *price*, by bisection (robust for any sane bond).

**Arguments**

- `price` (`float`): The price.
- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.
- `call_price` (`Optional[float]`): What is paid when the bond is called back. Optional.

**Returns**

- `float`: Yield (% a year) that prices the bond at *price*, by bisection (robust for any sane
  bond).

**Raises**

- `ValueError`: If ``flo * fhi > 0``.

## yield_to_call

```python
yield_to_call(price: float, face: float, coupon_pct: float, years_to_call: float, call_price: float, freq: int=2) -> float
```

The yield if a bond is called back early.

**Arguments**

- `price` (`float`): The price.
- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `years_to_call` (`float`): In how many years the bond can be called back.
- `call_price` (`float`): What is paid when the bond is called back.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.

**Returns**

- `float`: The yield if a bond is called back early.

## yield_to_worst

```python
yield_to_worst(price: float, face: float, coupon_pct: float, years: float, calls: list[tuple[float, float]], freq: int=2) -> dict
```

Lowest of the yield to maturity and every yield to call. calls: [(years_to_call, call_price), ...].

**Arguments**

- `price` (`float`): The price.
- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `years` (`float`): Number of years.
- `calls` (`list[tuple[float, float]]`): The dates in years at which the bond can be called back,
  each with its price.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.

**Returns**

- `dict`: A dictionary with ``worst``, ``scenario`` and ``all``.

## macaulay_duration

```python
macaulay_duration(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int=2) -> float
```

The average time until a bond's money is back, in years.

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `ytm_pct` (`float`): The return in a year until the end, in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.

**Returns**

- `float`: The average time until a bond's money is back, in years.

## modified_duration

```python
modified_duration(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int=2) -> float
```

How much a bond's price moves when yields change by one point, in percent.

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `ytm_pct` (`float`): The return in a year until the end, in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.

**Returns**

- `float`: How much a bond's price moves when yields change by one point, in percent.

## convexity

```python
convexity(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int=2) -> float
```

Annual convexity (the C in dP/P = -D dy + C/2 dy^2, with dy as a decimal).

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `ytm_pct` (`float`): The return in a year until the end, in percent.
- `years` (`float`): Number of years.
- `freq` (`int`): How often a year the bond pays. Defaults to ``2``.

**Returns**

- `float`: Annual convexity (the C in dP/P = -D dy + C/2 dy^2, with dy as a decimal).

## price_change

```python
price_change(mod_dur: float, conv: float, dy_bps: float) -> float
```

Fractional price change for a yield move of dy_bps basis points.

**Arguments**

- `mod_dur` (`float`): How much the price reacts to the yield.
- `conv` (`float`): How much the yield's effect itself changes.
- `dy_bps` (`float`): The change of the yield, in hundredths of a point.

**Returns**

- `float`: Fractional price change for a yield move of dy_bps basis points.

## accrued_interest

```python
accrued_interest(face: float, coupon_pct: float, freq: int, days_since_coupon: int, days_in_period: int) -> float
```

The interest that has gathered since the last coupon.

**Arguments**

- `face` (`float`): What the bond pays back at the end.
- `coupon_pct` (`float`): The bond's yearly interest in percent.
- `freq` (`int`): How often a year the bond pays.
- `days_since_coupon` (`int`): The days since the last coupon.
- `days_in_period` (`int`): The days between two coupons.

**Returns**

- `float`: The interest that has gathered since the last coupon.

**Raises**

- `ValueError`: If ``not (0 <= days_since_coupon <= days_in_period and days_in_period > 0)``.

## tbill_yield

```python
tbill_yield(price: float, face: float, days: int) -> dict
```

RBI convention: yield = (face - price) / price x 365 / days. Also the discount yield and the effective annual.

**Arguments**

- `price` (`float`): The price.
- `face` (`float`): What the bond pays back at the end.
- `days` (`int`): Number of days.

**Returns**

- `dict`: A dictionary with ``yield``, ``discount_yield`` and ``effective_annual``.

**Raises**

- `ValueError`: If ``not (0 < price < face and 0 < days <= 366)``.

## expected_credit_loss

```python
expected_credit_loss(exposure: float, pd_pct: float, lgd_pct: float, years: float=1.0) -> dict
```

ECL = PD x LGD x EAD, with PD compounded over *years* (pd_pct is a one-year default probability).

**Arguments**

- `exposure` (`float`): How much the borrower would owe.
- `pd_pct` (`float`): How likely it is that the borrower can't pay, in percent.
- `lgd_pct` (`float`): How much is lost if the borrower can't pay, in percent.
- `years` (`float`): How many years. Defaults to ``1.0``.

**Returns**

- `dict`: A dictionary with ``pd_cumulative``, ``ecl``, ``ecl_pct`` and ``spread_needed_pct``.

**Raises**

- `ValueError`: If ``not (exposure > 0 and 0 <= pd_pct <= 100 and (0 <= lgd_pct <= 100) ...``.

## post_tax_yield

```python
post_tax_yield(yield_pct: float, slab_pct: float, kind: str='taxable') -> float
```

After-tax yield. 'taxable' (bond interest, FD, T-bill gain: slab + 4% cess), 'tax_free' (tax-free bonds).

**Arguments**

- `yield_pct` (`float`): The return in a year, in percent.
- `slab_pct` (`float`): Your tax rate in percent.
- `kind` (`str`): Kind of item. Defaults to ``'taxable'``.

**Returns**

- `float`: The number.

## build_ladder

```python
build_ladder(amount: float, years: int, yields: Optional[dict[int, float]]=None) -> list[dict]
```

Equal amounts maturing each year for *years* years; with yields per maturity, the income each rung earns.

**Arguments**

- `amount` (`float`): Amount of money.
- `years` (`int`): How many years.
- `yields` (`Optional[dict[int, float]]`): The return for each term, in percent. Optional.

**Returns**

- `list[dict]`: Equal amounts maturing each year for *years* years; with yields per maturity,
  the income each rung earns.

**Raises**

- `ValueError`: If ``not (amount > 0 and 1 <= years <= 30)``.

## nelson_siegel

```python
nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float) -> np.ndarray
```

The yield for each term on a smooth curve.

**Arguments**

- `t` (`np.ndarray`): The terms in years.
- `b0` (`float`): The level of the yields in the long run.
- `b1` (`float`): How far short terms lie from that level.
- `b2` (`float`): How strongly the curve bends in the middle.
- `tau` (`float`): How fast the curve bends.

**Returns**

- `np.ndarray`: The yield for each term on a smooth curve.

## fit_nelson_siegel

```python
fit_nelson_siegel(maturities: list[float], yields: list[float]) -> dict
```

Least squares for (b0, b1, b2) on a grid of tau; returns the parameters, fitted curve and RMSE (pp).

**Arguments**

- `maturities` (`list[float]`): The terms in years.
- `yields` (`list[float]`): The return for each term, in percent.

**Returns**

- `dict`: A dictionary with ``b0``, ``b1``, ``b2``, ``tau``, ``rmse``, ``curve`` and ``shape``.

**Raises**

- `ValueError`: If ``m.size < 3 or m.size != y.size or np.any(m <= 0)``.

## deposit_insurance

```python
deposit_insurance(deposits: dict[str, float], limit: float=DICGC_LIMIT) -> dict
```

Per bank: insured and uninsured amounts against the per-depositor-per-bank cover.

**Arguments**

- `deposits` (`dict[str, float]`): What lies at each bank.
- `limit` (`float`): Up to which sum each bank's deposits are insured. Defaults to
  ``DICGC_LIMIT``.

**Returns**

- `dict`: A dictionary with ``rows``, ``uninsured_total`` and ``limit``.

## _bank_of

```python
_bank_of(name: str) -> str
```

The bank in the name of a deposit.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The bank in the name of a deposit.

## FixedIncomeManager

```python
class FixedIncomeManager
```

Fixed income manager.

### FixedIncomeManager.__init__

```python
__init__(db: Any, currency: str='₹', today_fn: Callable[[], date]=date.today) -> None
```

Initialise the ``FixedIncomeManager``.

**Arguments**

- `db` (`Any`): Database handle.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `today_fn` (`Callable[[], date]`): Gives the present day; for tests. Defaults to
  ``date.today``.

### FixedIncomeManager._m

```python
_m(v: float) -> str
```

Write an amount in Indian style.

**Arguments**

- `v` (`float`): The amount.

**Returns**

- `str`: An amount in Indian style.

### FixedIncomeManager._reply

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

### FixedIncomeManager._bad

```python
_bad(exc: Exception) -> dict
```

Say why something can't be calculated.

**Arguments**

- `exc` (`Exception`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager._n

```python
_n(e: dict, *keys: str) -> Optional[float]
```

Read the first of several details as a number.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: The first of several details as a number.

### FixedIncomeManager._a

```python
_a(e: dict, *keys: str) -> Optional[float]
```

Read the first of several details as an amount.

**Arguments**

- `e` (`dict`): The exception that was raised.
- `*keys` (`str`): The names to try, in this order.

**Returns**

- `Optional[float]`: The first of several details as an amount.

### FixedIncomeManager._freq

```python
_freq(e: dict) -> int
```

Read how often a year a bond pays; twice without a word about it.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `int`: How often a year a bond pays.

### FixedIncomeManager._years

```python
_years(e: dict) -> Optional[float]
```

Read the years to maturity, also from a date.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `Optional[float]`: The years to maturity.

### FixedIncomeManager.bond_calc

```python
bond_calc(e: dict) -> dict
```

Work out yield, duration and risk of a bond.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.tbill_yield

```python
tbill_yield(e: dict) -> dict
```

Work out the yield of a treasury bill.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager._book

```python
_book() -> list[dict]
```

The bonds in your book.

**Returns**

- `list[dict]`: The bonds in your book.

### FixedIncomeManager.add_bond

```python
add_bond(e: dict) -> dict
```

Save a bond in your book.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

**Raises**

- `ValueError`: If ``len(self._book()) >= MAX_BONDS and name.lower() not in {b['name'].l...``.

### FixedIncomeManager.remove_bond

```python
remove_bond(e: dict) -> dict
```

Remove a bond from your book.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager._analyse_book

```python
_analyse_book() -> dict
```

Work out every bond in your book and their totals.

**Returns**

- `dict`: A dictionary with ``rows``, ``live`` and ``agg``.

### FixedIncomeManager.list_bonds

```python
list_bonds(e: Optional[dict]=None) -> dict
```

List your bonds with yield and risk.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.rate_shock

```python
rate_shock(e: dict) -> dict
```

Show what a change of interest rates would do to your bonds.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.bond_ladder

```python
bond_ladder(e: dict) -> dict
```

Spread an amount over bonds that mature year after year.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.credit_loss

```python
credit_loss(e: dict) -> dict
```

Work out the loss to expect from a borrower.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.compare_post_tax_yield

```python
compare_post_tax_yield(e: dict) -> dict
```

Compare what interest from different sources leaves after tax.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.yield_curve

```python
yield_curve(e: dict) -> dict
```

Judge the shape of the yield curve.

**Arguments**

- `e` (`dict`): The exception that was raised.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### FixedIncomeManager.deposit_insurance_check

```python
deposit_insurance_check(e: Optional[dict]=None) -> dict
```

Check whether your deposits at each bank are within the insured limit.

**Arguments**

- `e` (`Optional[dict]`): The exception that was raised. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
