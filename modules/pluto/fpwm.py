"""
modules/pluto/fpwm.py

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
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Callable, Optional

from .logging_config import get_logger
from .rules import RULES, dated_reply, pct as _pct, slabs as _rule_slabs
from .planning import (
    MAX_AMOUNT, MAX_YEARS, _SIGNED_NUM_RE, _reply, monthly_spend_average, money, parse_amount,
)

logger = get_logger(__name__)

EMI_INCOME_CAP = 0.35                 # module 2: EMIs <= 35% of income
EMERGENCY_MONTHS = (6, 12)            # module 1: 6-12 months of expenses
INCOME_MULTIPLE = (10, 15)            # module 5: life cover 10-15 x annual income
_IT = RULES["income_tax"]               # config/india_rules.yaml
CESS = float(_IT["cess"])             # health and education cess
FIRE_RULES = (("Lean FIRE", 25, 0.04), ("Standard FIRE", 33, 0.03), ("Fat FIRE", 50, 0.02))
MAX_RATE = 60.0                       # per cent a year; anything higher is a typo

# ---------------------------------------------------------------------------
# Excel-style time-value functions
# ---------------------------------------------------------------------------


def fv(rate: float, nper: float, pmt: float = 0.0, pv: float = 0.0) -> float:
    """Future value, positive result for positive pmt/pv (the sign convention is flipped from Excel).

    Args:
        rate (float): Rate (as a fraction unless noted).
        nper (float): How many payments there are.
        pmt (float): What is paid each time. Defaults to ``0.0``.
        pv (float): What it is worth now. Defaults to ``0.0``.

    Returns:
        float: Future value, positive result for positive pmt/pv (the sign convention is flipped
            from Excel).
    """
    if rate == 0:
        return pv + pmt * nper
    g = (1 + rate) ** nper
    return pv * g + pmt * (g - 1) / rate


def pv_annuity(rate: float, nper: float, pmt: float) -> float:
    """Present value of *nper* end-of-period payments of *pmt*. Excel's PV(rate, nper, -pmt).

    Args:
        rate (float): Rate (as a fraction unless noted).
        nper (float): How many payments there are.
        pmt (float): What is paid each time.

    Returns:
        float: Present value of *nper* end-of-period payments of *pmt*.
    """
    if rate == 0:
        return pmt * nper
    return pmt * (1 - (1 + rate) ** -nper) / rate


def pmt_for_target(rate: float, nper: float, target: float, present: float = 0.0) -> float:
    """Level end-of-period payment that grows *present* to *target*. Excel's PMT(rate, nper, -present, target).

    Args:
        rate (float): Rate (as a fraction unless noted).
        nper (float): How many payments there are.
        target (float): What you want to have in the end.
        present (float): What you have already. Defaults to ``0.0``.

    Returns:
        float: Level end-of-period payment that grows *present* to *target*.
    """
    need = target - present * (1 + rate) ** nper if rate else target - present
    if need <= 0:
        return 0.0
    if rate == 0:
        return need / nper
    return need * rate / ((1 + rate) ** nper - 1)


def indian_money(value: float, symbol: str = "₹") -> str:
    """Whole-unit money with lakh/crore grouping for rupees: ₹1,27,92,898. Other currencies use 1,234,567.

    Args:
        value (float): The value to work on.
        symbol (str): Ticker symbol. Defaults to ``'₹'``.

    Returns:
        str: The text.
    """
    if symbol != "₹":
        return money(value, symbol)
    n = int(round(abs(value)))
    digits = str(n)
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        digits = ",".join(parts + [tail])
    return f"{'-' if value < 0 and n else ''}{symbol}{digits}"


def _rate_ok(pct: float, lo: float = -50.0) -> bool:
    """Whether a rate is possible.

    Args:
        pct (float): The rate in percent.
        lo (float): The least allowed value. Defaults to ``-50.0``.

    Returns:
        bool: True if a rate is possible, otherwise False.
    """
    return math.isfinite(pct) and lo <= pct <= MAX_RATE


def _years_ok(y: float) -> bool:
    """Whether a number of years is possible.

    Args:
        y (float): How many years.

    Returns:
        bool: True if a number of years is possible, otherwise False.
    """
    return math.isfinite(y) and 0 < y <= MAX_YEARS


# ---------------------------------------------------------------------------
# Module 1: emergency fund, inflation, real return
# ---------------------------------------------------------------------------

def emergency_fund(monthly_expenses: float, saved: Optional[float] = None) -> dict:
    """6-12 months of expenses; with *saved*, how many months that covers and the gap.

    Args:
        monthly_expenses (float): What you spend each month.
        saved (Optional[float]): What you have saved. Optional.

    Returns:
        dict: A dictionary with ``monthly_expenses``, ``min``, ``max``, ``saved``,
            ``months_covered``, ``gap_to_min`` and ``status``.

    Raises:
        ValueError: If ``not (math.isfinite(saved) and saved >= 0)``.
    """
    if not (math.isfinite(monthly_expenses) and 0 < monthly_expenses <= MAX_AMOUNT):
        raise ValueError("monthly expenses out of range")
    lo, hi = (monthly_expenses * m for m in EMERGENCY_MONTHS)
    out = {"monthly_expenses": monthly_expenses, "min": lo, "max": hi, "saved": saved,
           "months_covered": None, "gap_to_min": None, "status": "unknown"}
    if saved is not None:
        if not (math.isfinite(saved) and saved >= 0):
            raise ValueError("savings out of range")
        months = saved / monthly_expenses
        out["months_covered"] = months
        out["gap_to_min"] = max(0.0, lo - saved)
        out["status"] = ("short" if months < EMERGENCY_MONTHS[0]
                         else "adequate" if months <= EMERGENCY_MONTHS[1] else "more than needed")
    return out


def real_return(nominal_pct: float, inflation_pct: float) -> dict:
    """Module 1: real return = nominal - inflation (the slide's formula), plus the exact Fisher figure.

    Args:
        nominal_pct (float): The return before inflation, in percent.
        inflation_pct (float): How much prices rise in a year, in percent.

    Returns:
        dict: A dictionary with ``nominal_pct``, ``inflation_pct``, ``real_simple_pct``,
            ``real_exact_pct`` and ``beats_inflation``.

    Raises:
        ValueError: If ``not (_rate_ok(nominal_pct) and _rate_ok(inflation_pct, lo=-10.0))``.
    """
    if not (_rate_ok(nominal_pct) and _rate_ok(inflation_pct, lo=-10.0)):
        raise ValueError("rate out of range")
    simple = nominal_pct - inflation_pct
    exact = ((1 + nominal_pct / 100) / (1 + inflation_pct / 100) - 1) * 100
    return {"nominal_pct": nominal_pct, "inflation_pct": inflation_pct, "real_simple_pct": simple,
            "real_exact_pct": exact, "beats_inflation": simple > 0}


def inflate(amount: float, inflation_pct: float, years: float) -> float:
    """Cost of something that costs *amount* today, after *years* of inflation.

    Args:
        amount (float): The amount to convert.
        inflation_pct (float): How much prices rise in a year, in percent.
        years (float): How many years.

    Returns:
        float: Cost of something that costs *amount* today, after *years* of inflation.
    """
    return amount * (1 + inflation_pct / 100) ** years


def purchasing_power(amount: float, inflation_pct: float, years: float) -> float:
    """What *amount* will buy, in today's money, after *years*. 1 lakh at 6% for 10 years is about 55,839.

    Args:
        amount (float): The amount to convert.
        inflation_pct (float): How much prices rise in a year, in percent.
        years (float): How many years.

    Returns:
        float: What *amount* will buy, in today's money, after *years*. 1 lakh at 6% for 10 years is
            about 55,839.
    """
    return amount / (1 + inflation_pct / 100) ** years


# ---------------------------------------------------------------------------
# Module 2: EMI and income tax
# ---------------------------------------------------------------------------

def emi(principal: float, annual_rate_pct: float, years: float) -> dict:
    """EMI = P r (1+r)^n / ((1+r)^n - 1), r monthly. Raises ValueError for silly inputs.

    Say, for example: "what is the EMI on a 30 lakh home loan at 8.5 percent for 20 years".

    Args:
        principal (float): What was borrowed.
        annual_rate_pct (float): The interest per year in percent.
        years (float): Number of years.

    Returns:
        dict: A dictionary with ``emi``, ``months``, ``total_repaid``, ``total_interest``,
            ``principal``, ``annual_rate_pct`` and ``years``.

    Raises:
        ValueError: If ``n < 1``.
    """
    if not (math.isfinite(principal) and 0 < principal <= MAX_AMOUNT):
        raise ValueError("loan amount out of range")
    if not (math.isfinite(annual_rate_pct) and 0 <= annual_rate_pct <= 60):
        raise ValueError("interest rate must be between 0% and 60% a year")
    if not _years_ok(years):
        raise ValueError(f"tenure must be between 0 and {MAX_YEARS} years")
    n = round(years * 12)
    if n < 1:
        raise ValueError("tenure is under a month")
    r = annual_rate_pct / 100 / 12
    payment = principal / n if r == 0 else principal * r * (1 + r) ** n / ((1 + r) ** n - 1)
    total = payment * n
    return {"emi": payment, "months": n, "total_repaid": total, "total_interest": total - principal,
            "principal": principal, "annual_rate_pct": annual_rate_pct, "years": years}


def emi_burden(emi_amount: float, monthly_income: float) -> dict:
    """Share of income going to EMIs, against the course's 35% cap.

    Args:
        emi_amount (float): The monthly payment.
        monthly_income (float): What you earn in a month.

    Returns:
        dict: A dictionary with ``share``, ``within_cap`` and ``max_emi``.
    """
    share = emi_amount / monthly_income
    return {"share": share, "within_cap": share <= EMI_INCOME_CAP,
            "max_emi": monthly_income * EMI_INCOME_CAP}


# Slabs are (upper bound of the slab, rate). Taxable income, after deductions.
_NEW_SLABS = _rule_slabs(_IT["new_regime"]["slabs"])
_OLD_SLABS = _rule_slabs(_IT["old_regime"]["slabs"])
_STD_DEDUCTION = {"new": float(_IT["new_regime"]["standard_deduction"]), "old": float(_IT["old_regime"]["standard_deduction"])}
_COURSE_STD_DEDUCTION = 75_000.0      # the slides use 75,000 for both regimes
_REBATE = {r: (float(_IT[f"{r}_regime"]["rebate_limit"]), float(_IT[f"{r}_regime"]["rebate_max"])) for r in ("new", "old")}  # (taxable limit, max rebate)


def slab_tax(taxable: float, slabs: tuple) -> float:
    """Work out tax by its slabs.

    Args:
        taxable (float): The income that is taxed.
        slabs (tuple): The steps of the tax.

    Returns:
        float: The number.
    """
    tax, lower = 0.0, 0.0
    for upper, rate in slabs:
        if taxable > lower:
            tax += (min(taxable, upper) - lower) * rate
        lower = upper
        if taxable <= upper:
            break
    return tax


# Surcharge on the tax (not the income) once net taxable income crosses a band. The 37% band is old regime only;
# the new regime stops at 25%. Capital gains and dividends are capped at 15% (not modelled here).
_SURCHARGE_BANDS = tuple((int(limit), float(rate)) for limit, rate in _IT["surcharge"]["bands"])
_SURCHARGE_NEW_CAP = float(_IT["surcharge"]["new_regime_cap"])


def surcharge_rate(taxable: float, regime: str) -> float:
    """The surcharge for a high income.

    Args:
        taxable (float): The income that is taxed.
        regime (str): The tax regime, ``old`` or ``new``.

    Returns:
        float: The surcharge for a high income.
    """
    rate = 0.0
    for threshold, r in _SURCHARGE_BANDS:
        if taxable > threshold:
            rate = r
    return min(rate, _SURCHARGE_NEW_CAP) if regime == "new" else rate


def surcharge_amount(taxable: float, regime: str, tax: float) -> float:
    """Surcharge on *tax*, with marginal relief: tax plus surcharge may not exceed the tax-plus-surcharge
    at the band's threshold by more than the income above that threshold.

    Args:
        taxable (float): The income that is taxed.
        regime (str): The tax regime, ``old`` or ``new``.
        tax (float): The tax before the surcharge.

    Returns:
        float: Surcharge on *tax*, with marginal relief: tax plus surcharge may not exceed the
            tax-plus-surcharge at the band's threshold by more than the income above that threshold.
    """
    rate = surcharge_rate(taxable, regime)
    if rate == 0:
        return 0.0
    amount = tax * rate
    threshold = max(t for t, _ in _SURCHARGE_BANDS if taxable > t)
    below = surcharge_rate(threshold, regime)
    if rate > below:
        at_threshold = slab_tax(threshold, _OLD_SLABS if regime == "old" else _NEW_SLABS) * (1 + below)
        amount = min(amount, max(0.0, at_threshold + (taxable - threshold) - tax))
    return amount


def tax_for(gross_salary: float, regime: str, deductions: float = 0.0, *,
            rebate: bool = True, course_mode: bool = False, surcharge: bool = True) -> dict:
    """Tax for one regime. *deductions* (80C, 80D, NPS...) count under the old regime only.

    ``course_mode`` reproduces the slides: a Rs 75,000 standard deduction under both
    regimes and no 87A rebate.

    Args:
        gross_salary (float): Your salary for the year before tax.
        regime (str): The tax regime, ``old`` or ``new``.
        deductions (float): *deductions* (80C, 80D, NPS...) count under the old regime only. Defaults to
            ``0.0``.
        rebate (bool): Whether to subtract the rebate for small incomes. Defaults to ``True``.
        course_mode (bool): ``course_mode`` reproduces the slides: a Rs 75,000 standard deduction under both
            regimes and no 87A rebate. Defaults to ``False``.
        surcharge (bool): Whether to add the surcharge for high incomes. Defaults to ``True``.

    Returns:
        dict: A dictionary with ``regime``, ``gross``, ``standard_deduction``, ``deductions``,
            ``taxable``, ``slab_tax``, ``rebate``, ``surcharge``, ``cess`` and ``total``.

    Raises:
        ValueError: If ``not (math.isfinite(deductions) and deductions >= 0)``.
    """
    if regime not in ("old", "new"):
        raise ValueError("regime must be 'old' or 'new'")
    if not (math.isfinite(gross_salary) and 0 < gross_salary <= MAX_AMOUNT):
        raise ValueError("salary out of range")
    if not (math.isfinite(deductions) and deductions >= 0):
        raise ValueError("deductions out of range")
    std = _COURSE_STD_DEDUCTION if course_mode else _STD_DEDUCTION[regime]
    ded = deductions if regime == "old" else 0.0
    taxable = max(0.0, gross_salary - std - ded)
    base = slab_tax(taxable, _OLD_SLABS if regime == "old" else _NEW_SLABS)
    relief = 0.0
    if rebate and not course_mode:
        limit, cap = _REBATE[regime]
        if taxable <= limit:
            relief = min(base, cap)
        elif regime == "new":
            # Marginal relief: tax never exceeds the income above the rebate limit.
            relief = max(0.0, base - (taxable - limit))
    after = base - relief
    extra = surcharge_amount(taxable, regime, after) if (surcharge and not course_mode) else 0.0
    cess = (after + extra) * CESS
    return {"regime": regime, "gross": gross_salary, "standard_deduction": std, "deductions": ded,
            "taxable": taxable, "slab_tax": base, "rebate": relief, "surcharge": extra, "cess": cess,
            "total": after + extra + cess}


def compare_regimes(gross_salary: float, deductions: float = 0.0, *, course_mode: bool = False,
                    surcharge: bool = True) -> dict:
    """Compare the old and the new tax regime.

    Args:
        gross_salary (float): Your salary for the year before tax.
        deductions (float): What you can deduct from your income. Defaults to ``0.0``.
        course_mode (bool): Whether to calculate as on the slides of the course. Defaults to
            ``False``.
        surcharge (bool): Whether to add the surcharge for high incomes. Defaults to ``True``.

    Returns:
        dict: A dictionary with ``old``, ``new``, ``better`` and ``saving``.
    """
    old = tax_for(gross_salary, "old", deductions, course_mode=course_mode, surcharge=surcharge)
    new = tax_for(gross_salary, "new", deductions, course_mode=course_mode, surcharge=surcharge)
    better = "new" if new["total"] <= old["total"] else "old"
    return {"old": old, "new": new, "better": better, "saving": abs(old["total"] - new["total"])}


# ---------------------------------------------------------------------------
# Module 3: goals and asset mix by horizon
# ---------------------------------------------------------------------------

def horizon_bucket(years: float) -> dict:
    """The course's goal buckets: <3 years capital protection, 3-7 balanced, >7 growth.

    Args:
        years (float): Number of years.

    Returns:
        dict: A dictionary with ``bucket``, ``focus``, ``suggest``, ``equity_pct`` and
            ``default_return_pct``.
    """
    if years < 3:
        return {"bucket": "short term", "focus": "capital protection",
                "suggest": "savings account, FD, liquid or short-term debt funds (debt only)",
                "equity_pct": 0, "default_return_pct": 6.5}
    if years <= 7:
        return {"bucket": "medium term", "focus": "balanced growth",
                "suggest": "balanced funds, about 60% equity and 40% debt, or long debt funds",
                "equity_pct": 60, "default_return_pct": 9.0}
    return {"bucket": "long term", "focus": "wealth creation",
            "suggest": "index funds, ETFs, diversified equity funds",
            "equity_pct": 100, "default_return_pct": 12.0}


def goal_plan(target_today: float, years: float, inflation_pct: float, return_pct: Optional[float] = None,
              saved: float = 0.0) -> dict:
    """Steps 1-6 of the goal-based framework: future cost, horizon, SIP needed.

    *target_today* is the cost in today's money; it is inflated to the goal date.
    *return_pct* defaults to the horizon bucket's assumption.

    Say, for example: "how much should I save a month for a 20 lakh car in 5 years".

    Args:
        target_today (float): *target_today* is the cost in today's money; it is inflated to the goal date.
        years (float): Number of years.
        inflation_pct (float): How much prices rise in a year, in percent.
        return_pct (Optional[float]): *return_pct* defaults to the horizon bucket's assumption.
        saved (float): What you have saved. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``target_today``, ``years``, ``inflation_pct``, ``return_pct``,
            ``future_cost``, ``monthly_sip``, ``lump_sum_today``, ``saved``, ``bucket`` and
            ``return_was_default``.

    Raises:
        ValueError: If ``not _rate_ok(rate)``.
    """
    if not (math.isfinite(target_today) and 0 < target_today <= MAX_AMOUNT):
        raise ValueError("goal amount out of range")
    if not _years_ok(years):
        raise ValueError(f"years must be between 0 and {MAX_YEARS}")
    if not _rate_ok(inflation_pct, lo=-10.0):
        raise ValueError("inflation out of range")
    if not (math.isfinite(saved) and 0 <= saved <= MAX_AMOUNT):
        raise ValueError("amount already saved out of range")
    bucket = horizon_bucket(years)
    rate = bucket["default_return_pct"] if return_pct is None else return_pct
    if not _rate_ok(rate):
        raise ValueError("return out of range")
    future_cost = inflate(target_today, inflation_pct, years)
    months = max(1, round(years * 12))
    sip = pmt_for_target(rate / 100 / 12, months, future_cost, saved)
    lump = future_cost / (1 + rate / 100) ** years - saved       # one payment today instead of a SIP
    return {"target_today": target_today, "years": years, "inflation_pct": inflation_pct,
            "return_pct": rate, "future_cost": future_cost, "monthly_sip": sip,
            "lump_sum_today": max(0.0, lump), "saved": saved, "bucket": bucket,
            "return_was_default": return_pct is None}


# ---------------------------------------------------------------------------
# Module 5: insurance cover
# ---------------------------------------------------------------------------

def insurance_need(annual_income: float, *, loans: float = 0.0, education_goal: float = 0.0,
                   living_corpus: float = 0.0, existing_investments: float = 0.0,
                   existing_cover: float = 0.0) -> dict:
    """Two methods from the course: income multiple (10-15 x) and human life value (needs minus assets).

    Args:
        annual_income (float): What you earn in a year.
        loans (float): What you still owe. Defaults to ``0.0``.
        education_goal (float): What your children's education will cost. Defaults to ``0.0``.
        living_corpus (float): What your family would need to live on. Defaults to ``0.0``.
        existing_investments (float): What you have already saved. Defaults to ``0.0``.
        existing_cover (float): The insurance you already have. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``multiple_low``, ``multiple_high``, ``needs``, ``hlv_cover``,
            ``existing_cover``, ``extra_hlv``, ``extra_multiple_low`` and ``has_inputs_for_hlv``.

    Raises:
        ValueError: If ``not (math.isfinite(v) and 0 <= v <= MAX_AMOUNT)``.
    """
    if not (math.isfinite(annual_income) and 0 < annual_income <= MAX_AMOUNT):
        raise ValueError("income out of range")
    for v in (loans, education_goal, living_corpus, existing_investments, existing_cover):
        if not (math.isfinite(v) and 0 <= v <= MAX_AMOUNT):
            raise ValueError("an amount is out of range")
    lo, hi = (annual_income * m for m in INCOME_MULTIPLE)
    needs = loans + education_goal + living_corpus
    hlv = max(0.0, needs - existing_investments)
    return {"multiple_low": lo, "multiple_high": hi, "needs": needs, "hlv_cover": hlv,
            "existing_cover": existing_cover,
            "extra_hlv": max(0.0, hlv - existing_cover),
            "extra_multiple_low": max(0.0, lo - existing_cover),
            "has_inputs_for_hlv": needs > 0}


# ---------------------------------------------------------------------------
# Module 6: retirement, FIRE, buckets, sustainability
# ---------------------------------------------------------------------------

def retirement_plan(current_age: float, retire_age: float, survival_age: float, monthly_expense: float,
                    inflation_pct: float = 6.0, post_return_pct: float = 7.0, pre_return_pct: float = 12.0,
                    existing_corpus: float = 0.0) -> dict:
    """Three steps: expenses at retirement, corpus needed, monthly investment (the "retirement EMI").

    Args:
        current_age (float): Your age now.
        retire_age (float): The age at which you stop working.
        survival_age (float): The age until which the money must last.
        monthly_expense (float): What you spend each month.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``6.0``.
        post_return_pct (float): The return in retirement, in percent. Defaults to ``7.0``.
        pre_return_pct (float): The return until retirement, in percent. Defaults to ``12.0``.
        existing_corpus (float): What you have already saved. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``years_to_retirement``, ``years_in_retirement``,
            ``expense_at_retirement``, ``corpus_needed``, ``monthly_sip``, ``pre_return_pct``,
            ``post_return_pct``, ``inflation_pct``, ``existing_corpus``, ``fire``,
            ``annual_withdrawal``, ``first_year_return``, ``corpus_grows`` and
            ``sip_by_instrument``.

    Raises:
        ValueError: If ``not _rate_ok(p, lo=-10.0)``.
    """
    if not (0 < current_age < retire_age < survival_age <= 120):
        raise ValueError("ages must satisfy current < retirement < survival (and be at most 120)")
    if not (math.isfinite(monthly_expense) and 0 < monthly_expense <= MAX_AMOUNT):
        raise ValueError("monthly expenses out of range")
    if not (math.isfinite(existing_corpus) and 0 <= existing_corpus <= MAX_AMOUNT):
        raise ValueError("existing corpus out of range")
    for p in (inflation_pct, post_return_pct, pre_return_pct):
        if not _rate_ok(p, lo=-10.0):
            raise ValueError("rate out of range")
    years_to_go = retire_age - current_age
    years_after = survival_age - retire_age
    exp_at_ret = inflate(monthly_expense, inflation_pct, years_to_go)             # step 1
    corpus = pv_annuity(post_return_pct / 100 / 12, years_after * 12, exp_at_ret)  # step 2 (flat withdrawals, as the course)
    months = round(years_to_go * 12)
    sip = pmt_for_target(pre_return_pct / 100 / 12, months, corpus, existing_corpus)  # step 3
    annual_at_ret = exp_at_ret * 12
    fire = [{"name": n, "multiple": m, "rule": r, "corpus": annual_at_ret * m} for n, m, r in FIRE_RULES]
    # Sustainability (module 6): does the return on the corpus beat a year's withdrawals?
    first_year_return = corpus * post_return_pct / 100
    return {"years_to_retirement": years_to_go, "years_in_retirement": years_after,
            "expense_at_retirement": exp_at_ret, "corpus_needed": corpus, "monthly_sip": sip,
            "pre_return_pct": pre_return_pct, "post_return_pct": post_return_pct,
            "inflation_pct": inflation_pct, "existing_corpus": existing_corpus, "fire": fire,
            "annual_withdrawal": annual_at_ret, "first_year_return": first_year_return,
            "corpus_grows": first_year_return > annual_at_ret,
            "sip_by_instrument": {name: pmt_for_target(rate / 100 / 12, months, corpus, existing_corpus)
                                  for name, rate in (("bank FD (7%)", 7.0), ("EPF/PPF (8%)", 8.0),
                                                     ("index fund (12%)", 12.0))}}


def two_bucket(corpus: float, monthly_expense: float, inflation_pct: float = 6.0,
               income_return_pct: float = 8.0, years: int = 12) -> dict:
    """Module 6: park about 12 years of (inflating) expenses in debt, the rest in equity.

    The course discounts the income bucket at the real rate, (income return - inflation),
    so the bucket pays an expense that grows with inflation. 8% - 6% = 2% reproduces the slide's
    PV(2%/12, 12*12, -100000), about 1.28 crore for 1 lakh a month.

    Args:
        corpus (float): The money you have or need.
        monthly_expense (float): What you spend each month.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``6.0``.
        income_return_pct (float): What the safe part brings in a year, in percent. Defaults to
            ``8.0``.
        years (int): Number of years. Defaults to ``12``.

    Returns:
        dict: A dictionary with ``income_bucket``, ``growth_bucket``, ``years``, ``covers_all`` and
            ``real_rate_pct``.

    Raises:
        ValueError: If ``not (math.isfinite(corpus) and corpus > 0 and math.isfinite(monthly...``.
    """
    if not (math.isfinite(corpus) and corpus > 0 and math.isfinite(monthly_expense) and monthly_expense > 0):
        raise ValueError("corpus and expenses must be positive")
    real = (income_return_pct - inflation_pct) / 100
    income = pv_annuity(real / 12, years * 12, monthly_expense)
    income = min(income, corpus)
    return {"income_bucket": income, "growth_bucket": corpus - income, "years": years,
            "covers_all": income >= corpus, "real_rate_pct": real * 100}


def sustainable_withdrawal(corpus: float, annual_withdrawal: float, return_pct: float) -> dict:
    """Average return > annual withdrawal means the corpus does not shrink (module 6).

    Args:
        corpus (float): The money you have or need.
        annual_withdrawal (float): What you take out each year.
        return_pct (float): The return in a year, in percent.

    Returns:
        dict: A dictionary with ``annual_return``, ``annual_withdrawal``, ``net``,
            ``withdrawal_rate`` and ``sustainable``.
    """
    gain = corpus * return_pct / 100
    return {"annual_return": gain, "annual_withdrawal": annual_withdrawal, "net": gain - annual_withdrawal,
            "withdrawal_rate": annual_withdrawal / corpus if corpus else math.inf,
            "sustainable": gain > annual_withdrawal}


# ---------------------------------------------------------------------------
# Reading numbers out of entities
# ---------------------------------------------------------------------------

def _num(entities: dict, *keys: str) -> Optional[float]:
    """A signed plain number (age, years, rate) from the first key that has one. Not an amount parser.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names to try, in this order.

    Returns:
        Optional[float]: A signed plain number (age, years, rate) from the first key that has one.
            None when there is nothing to give.
    """
    for k in keys:
        raw = entities.get(k)
        if raw is None or isinstance(raw, bool):
            continue
        m = _SIGNED_NUM_RE.search(str(raw))
        if m:
            try:
                v = float(m.group(1).replace("\u2212", "-").replace(" ", ""))
            except ValueError:
                continue
            if math.isfinite(v):
                return v
    return None


def _amt(entities: dict, *keys: str) -> Optional[float]:
    """Read the first of several details as an amount.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names to try, in this order.

    Returns:
        Optional[float]: The first of several details as an amount. None when there is nothing to
            give.
    """
    for k in keys:
        v = parse_amount(entities.get(k))
        if v is not None:
            return v
    return None


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class FPWMManager:
    """Reads Pluto's SQLite settings/expenses, runs the pure functions, words the result."""

    def __init__(self, db: Any, currency: str = "₹", today_fn: Callable[[], date] = date.today):
        """Initialise the ``FPWMManager``.

        Args:
            db (Any): Database handle.
            currency (str): Currency code. Defaults to ``'₹'``.
            today_fn (Callable[[], date]): Gives the present day; for tests. Defaults to
                ``date.today``.
        """
        self.db = db
        self.currency = currency
        self._today = today_fn

    def _m(self, v: float) -> str:
        """Write an amount in Indian style.

        Args:
            v (float): The amount.

        Returns:
            str: An amount in Indian style.
        """
        return indian_money(v, self.currency)

    def _setting(self, key: str) -> Optional[float]:
        """Read an amount from the settings.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[float]: An amount from the settings. None if ``self.db is None`` or
                ``(TypeError, ValueError)`` is caught.
        """
        if self.db is None:
            return None
        try:
            v = float(self.db.get_setting(key))
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v >= 0 else None

    def _avg_spend(self) -> Optional[float]:
        """Your average spending in a month.

        Returns:
            Optional[float]: Your average spending in a month. None if ``self.db is None`` or
                ``Exception`` is caught.
        """
        if self.db is None:
            return None
        today = self._today()
        try:
            rows = self.db.get_expenses_between("1970-01-01", (today + timedelta(days=1)).isoformat())
        except Exception:
            logger.exception("could not read expenses for the spend average")
            return None
        return monthly_spend_average(rows, today)

    # -- profile ---------------------------------------------------------------

    def set_profile(self, entities: dict) -> dict:
        """Save the few facts several calculators reuse: savings, EMI, age, retirement age.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self.db is None:
            return _reply("I don't have a database to save that in.", confidence=0.0)
        saved, bad = [], []
        for key in ("liquid_savings", "monthly_emi", "life_cover", "other_assets"):
            if entities.get(key) is None:
                continue
            v = _amt(entities, key)
            if v is None:
                if str(entities.get(key)).strip().lower() in ("0", "none", "nil", "no"):
                    v = 0.0
                else:
                    bad.append(key.replace("_", " "))
                    continue
            self.db.set_setting(key, repr(float(v)))
            saved.append(f"{key.replace('_', ' ')} {self._m(v)}")
        for key in ("age", "retirement_age"):
            if entities.get(key) is None:
                continue
            v = _num(entities, key)
            if v is None or not (10 <= v <= 100):
                bad.append(key.replace("_", " "))
                continue
            self.db.set_setting(key, repr(float(v)))
            saved.append(f"{key.replace('_', ' ')} {v:g}")
        if not saved and not bad:
            return _reply("What should I remember? For example: my savings are 3 lakh, my EMIs are 20000 a month, "
                          "my life cover is 1 crore, I'm 30 and want to retire at 60.", confidence=0.5)
        text = ("Noted: " + ", ".join(saved) + "." if saved else "")
        if bad:
            text += (" " if text else "") + "I couldn't read: " + ", ".join(bad) + "."
        return _reply(text, {"saved": saved}, 0.95 if saved else 0.4)

    # -- module 1 --------------------------------------------------------------

    def emergency_fund(self, entities: dict) -> dict:
        """Say how large your emergency fund should be and how far it is.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        monthly = _amt(entities, "monthly_expenses", "amount") or self._avg_spend()
        if monthly is None:
            return _reply("What are your monthly expenses? I can also work it out once you have logged a full month.",
                          confidence=0.5)
        saved = _amt(entities, "saved", "savings")
        if saved is None:
            saved = self._setting("liquid_savings")
        try:
            r = emergency_fund(monthly, saved)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"With monthly expenses of {self._m(monthly)}, keep {self._m(r['min'])} to {self._m(r['max'])} "
                f"(6 to 12 months) in a savings account, liquid fund or short FD, not in equity.")
        if r["months_covered"] is not None:
            text += f" You have {self._m(saved)}, which covers {r['months_covered']:.1f} months: {r['status']}."
            if r["gap_to_min"]:
                text += f" Another {self._m(r['gap_to_min'])} reaches the 6-month floor."
        else:
            text += " Tell me your liquid savings and I'll say how many months they cover."
        return _reply(text, r, 0.9)

    def real_return(self, entities: dict) -> dict:
        """Work out what a return is worth after inflation.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        nominal = _num(entities, "rate", "return", "nominal")
        infl = _num(entities, "inflation")
        if nominal is None:
            return _reply("What yearly return, and what inflation? For example: my FD gives 7 percent with 6 percent inflation.",
                          confidence=0.5)
        infl = 6.0 if infl is None else infl
        try:
            r = real_return(nominal, infl)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"A {nominal:g}% return with {infl:g}% inflation is a real return of {r['real_simple_pct']:.2f}% "
                f"({r['real_exact_pct']:.2f}% exactly). ")
        text += ("You are growing your purchasing power." if r["beats_inflation"]
                 else "That does not keep up with inflation, so the money buys less each year.")
        amount = _amt(entities, "amount")
        years = _num(entities, "years")
        if amount and years and _years_ok(years):
            text += (f" {self._m(amount)} today will buy what {self._m(purchasing_power(amount, infl, years))} buys "
                     f"now after {years:g} years, and the same basket would cost {self._m(inflate(amount, infl, years))}.")
        return _reply(text + " Inflation is assumed constant.", r, 0.9)

    # -- module 2 --------------------------------------------------------------

    def emi(self, entities: dict) -> dict:
        """Work out the monthly payment of a loan.

        Say, for example: "what is the EMI on a 30 lakh home loan at 8.5 percent for 20 years".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        principal = _amt(entities, "amount", "principal", "loan")
        rate = _num(entities, "rate", "interest")
        years = _num(entities, "years", "tenure")
        if principal is None or rate is None or years is None:
            return _reply("I need the loan amount, the yearly interest rate and the tenure in years. "
                          "For example: EMI on 30 lakh at 8.5 percent for 20 years.", confidence=0.5)
        try:
            r = emi(principal, rate, years)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"EMI on {self._m(principal)} at {rate:g}% for {years:g} years is {self._m(r['emi'])} a month. "
                f"You repay {self._m(r['total_repaid'])} in total, of which {self._m(r['total_interest'])} is interest.")
        data = dict(r)
        alt_years = _num(entities, "compare_years", "alt_years")
        if alt_years and _years_ok(alt_years) and alt_years != years:
            try:
                a = emi(principal, rate, alt_years)
            except ValueError:
                a = None
            if a:
                diff = a["total_interest"] - r["total_interest"]
                cheaper = "shorter" if a["total_interest"] < r["total_interest"] else "longer"
                text += (f" Over {alt_years:g} years it is {self._m(a['emi'])} a month and "
                         f"{self._m(a['total_interest'])} interest, so the {cheaper} tenure saves "
                         f"{self._m(abs(diff))}.")
                data["alternative"] = a
        income = self._income()
        existing = self._other_emis()
        if income:
            b = emi_burden(r["emi"] + existing, income)
            data["burden"] = b
            if b["within_cap"]:
                text += (f" With your other EMIs that is {b['share']:.0%} of your income, inside the 35% guideline.")
            else:
                text += (f" With your other EMIs that is {b['share']:.0%} of your income, above the 35% guideline "
                         f"(about {self._m(b['max_emi'])} a month in total).")
        else:
            text += " Tell me your monthly income and I'll check it against the 35% guideline."
        return _reply(text, data, 0.9)

    def _other_emis(self) -> float:
        """EMIs already being paid: the figure the user stated, else the sum of their saved loans.

        Returns:
            float: EMIs already being paid: the figure the user stated, else the sum of their saved
                loans.
        """
        stated = self._setting("monthly_emi")
        if stated is not None:
            return stated
        try:
            return float(self.db.total_loan_emi())
        except Exception:
            return 0.0

    def _income(self) -> Optional[float]:
        """Your monthly income, if you told it.

        Returns:
            Optional[float]: Your monthly income, if you told it.
        """
        return self._setting("monthly_income") or None

    @dated_reply
    def tax_regime(self, entities: dict) -> dict:
        """Compare the old and the new tax regime for your income.

        Say, for example: "compare the old and new tax regime on 12 lakh with 1.75 lakh deductions".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        gross = _amt(entities, "salary", "income", "amount")
        if gross is None:
            return _reply("What is your yearly gross salary? Add your 80C/80D deductions if you have them, "
                          "for example: compare tax regimes on 12 lakh with 1.75 lakh deductions.", confidence=0.5)
        ded = _amt(entities, "deductions", "deduction") or 0.0
        course = str(entities.get("course_mode", "")).lower() in ("true", "1", "yes")
        try:
            c = compare_regimes(gross, ded, course_mode=course)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        o, n = c["old"], c["new"]
        text = (f"On {self._m(gross)}: the old regime (taxable {self._m(o['taxable'])}"
                + (f" after {self._m(ded)} of deductions" if ded else "")
                + f") costs {self._m(o['total'])}; the new regime (taxable {self._m(n['taxable'])}) costs "
                f"{self._m(n['total'])}, both with 4% cess. ")
        if c["saving"] < 1:
            text += "They come to the same."
        else:
            text += f"The {c['better']} regime is cheaper by {self._m(c['saving'])}."
        if not course and (n["rebate"] or o["rebate"]):
            text += " The Section 87A rebate is included."
        if n["surcharge"] or o["surcharge"]:
            text += (f" Surcharge is included (old {self._m(o['surcharge'])}, new {self._m(n['surcharge'])}), "
                     f"with marginal relief.")
        if ded == 0 and c["better"] == "new":
            text += " Without deductions the new regime usually wins."
        text += (" Resident individual under 60, salary income only; check the figures with the "
                 "tax portal or a CA before filing.")
        return _reply(text, c, 0.88)

    # -- module 3 --------------------------------------------------------------

    def goal_plan(self, entities: dict) -> dict:
        """Work out what you must save each month for a goal.

        Say, for example: "how much should I save a month for a 20 lakh car in 5 years".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        target = _amt(entities, "amount", "target", "goal_amount")
        years = _num(entities, "years", "horizon")
        if target is None or years is None:
            return _reply("What is the goal, in today's prices, and in how many years? "
                          "For example: a 20 lakh car in 5 years.", confidence=0.5)
        infl = _num(entities, "inflation")
        infl = 6.0 if infl is None else infl
        ret = _num(entities, "rate", "return")
        saved = _amt(entities, "saved", "initial") or 0.0
        try:
            g = goal_plan(target, years, infl, ret, saved)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        b = g["bucket"]
        name = str(entities.get("goal") or entities.get("name") or "").strip()
        text = (f"{'For ' + name + ': ' if name else ''}{self._m(target)} today costs about {self._m(g['future_cost'])} "
                f"in {years:g} years at {infl:g}% inflation. To get there, invest about {self._m(g['monthly_sip'])} a month "
                f"at {g['return_pct']:g}%"
                + (f", or {self._m(g['lump_sum_today'])} once today" if g["lump_sum_today"] > 0 else "")
                + f". That is a {b['bucket']} goal ({b['focus']}): {b['suggest']}. ")
        if g["return_was_default"]:
            text += f"I assumed {g['return_pct']:g}% for that horizon; say a different return if you like. "
        text += "Returns are not guaranteed."
        return _reply(text, g, 0.9)

    # -- module 5 --------------------------------------------------------------

    def insurance_need(self, entities: dict) -> dict:
        """Work out how much life insurance your family would need.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        income = _amt(entities, "income", "annual_income", "salary", "amount")
        if income is None:
            income = (self._income() or 0) * 12 or None
        if income is None:
            return _reply("What is your yearly income? Add your loans, children's education goal and any "
                          "existing cover for a sharper answer.", confidence=0.5)
        try:
            r = insurance_need(income,
                               loans=_amt(entities, "loans", "loan") or 0.0,
                               education_goal=_amt(entities, "education") or 0.0,
                               living_corpus=_amt(entities, "living_corpus", "living") or 0.0,
                               existing_investments=_amt(entities, "investments", "existing_investments") or 0.0,
                               existing_cover=_amt(entities, "existing_cover", "cover") or 0.0)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"By the income-multiple rule (10 to 15 times yearly income) you want a term cover of "
                f"{self._m(r['multiple_low'])} to {self._m(r['multiple_high'])}.")
        if r["has_inputs_for_hlv"]:
            text += (f" By the needs method, your loans, education goal and living-expense corpus total {self._m(r['needs'])}; "
                     f"after your existing investments you need {self._m(r['hlv_cover'])}.")
        else:
            text += " Give me your loans, education goal and a living-expense corpus and I'll work out the needs-based figure too."
        if r["existing_cover"]:
            text += (f" You already have {self._m(r['existing_cover'])}; at the low end of the multiple you are short by "
                     f"{self._m(r['extra_multiple_low'])}.")
        text += " Term insurance is pure protection; keep investment and insurance separate. Not advice."
        return _reply(text, r, 0.88)

    # -- module 6 --------------------------------------------------------------

    def retirement_plan(self, entities: dict) -> dict:
        """Work out what you must save for retirement.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        age = _num(entities, "age", "current_age")
        if age is None:
            age = self._setting("age")
        retire = _num(entities, "retirement_age", "retire_age")
        if retire is None:
            retire = self._setting("retirement_age") or 60.0
        survive = _num(entities, "survival_age", "life_expectancy") or 90.0
        monthly = _amt(entities, "monthly_expenses", "expenses", "amount") or self._avg_spend()
        if age is None or monthly is None:
            return _reply("How old are you, and what do you spend a month? I'll assume you retire at 60 and "
                          "live to 90 unless you say otherwise.", confidence=0.5)
        infl = _num(entities, "inflation")
        post = _num(entities, "post_return", "retirement_return")
        pre = _num(entities, "rate", "return", "pre_return")
        existing = _amt(entities, "existing_corpus", "saved") or 0.0
        try:
            r = retirement_plan(age, retire, survive, monthly, 6.0 if infl is None else infl,
                                7.0 if post is None else post, 12.0 if pre is None else pre, existing)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        fire = r["fire"]
        text = (f"At {r['inflation_pct']:g}% inflation, {self._m(monthly)} a month today becomes about "
                f"{self._m(r['expense_at_retirement'])} a month at {retire:g}. To fund {r['years_in_retirement']:g} years "
                f"after that at {r['post_return_pct']:g}%, you need a corpus of about {self._m(r['corpus_needed'])}. "
                f"Investing for {r['years_to_retirement']:g} years at {r['pre_return_pct']:g}% takes about "
                f"{self._m(r['monthly_sip'])} a month"
                + (f" (after counting your {self._m(existing)} already saved)" if existing else "")
                + ". In a bank FD at 7% it would take "
                f"{self._m(r['sip_by_instrument']['bank FD (7%)'])}, which is why equity matters over long horizons. "
                f"Rule-of-thumb FIRE numbers on that spending: "
                + ", ".join(f"{f['name']} {self._m(f['corpus'])}" for f in fire) + ". ")
        if r["corpus_grows"]:
            text += "At that corpus your return beats a year's withdrawals, so it should keep growing."
        else:
            text += "That corpus is spent down over the years you chose rather than growing, by design."
        text += " Returns and inflation are assumptions, not promises."
        return _reply(text, r, 0.88)

    def fire_number(self, entities: dict) -> dict:
        """Work out the amount on which you could live without working.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        monthly = _amt(entities, "monthly_expenses", "expenses", "amount") or self._avg_spend()
        if monthly is None:
            return _reply("What do you spend a month? Add your age and the age you want to stop working to "
                          "include inflation.", confidence=0.5)
        age = _num(entities, "age", "current_age")
        if age is None:
            age = self._setting("age")
        retire = _num(entities, "retirement_age", "retire_age") or self._setting("retirement_age")
        infl = _num(entities, "inflation")
        infl = 6.0 if infl is None else infl
        years = (retire - age) if (age is not None and retire is not None and retire > age) else 0.0
        monthly_then = inflate(monthly, infl, years) if years else monthly
        annual = monthly_then * 12
        rows = [{"name": n, "rule": r, "corpus": annual * m} for n, m, r in FIRE_RULES]
        when = f" at {retire:g} (after {years:g} years of {infl:g}% inflation)" if years else " in today's prices"
        text = (f"Spending {self._m(monthly_then)} a month{when}, your FIRE number is "
                + ", ".join(f"{x['name']} {self._m(x['corpus'])} ({x['rule']:.0%} rule)" for x in rows)
                + ". These are rules of thumb from US data; a longer retirement or higher costs need a bigger number.")
        income = self._income()
        invested = sum(float(i.get("quantity") or 0) * float(i.get("buy_price") or 0)
                       for i in (self.db.get_investments() if self.db is not None else []))
        if invested > 0:
            text += f" You have about {self._m(invested)} invested at cost, which is {invested / rows[0]['corpus']:.0%} of Lean FIRE."
        return _reply(text, {"rows": rows, "monthly_then": monthly_then, "income": income}, 0.88)

    def bucket_plan(self, entities: dict) -> dict:
        """Divide a retirement fund by when the money is needed.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        corpus = _amt(entities, "corpus", "amount")
        monthly = _amt(entities, "monthly_expenses", "expenses")
        if corpus is None or monthly is None:
            return _reply("What is your corpus and your monthly expenses? For example: 3 crore corpus, 1 lakh a month.",
                          confidence=0.5)
        infl = _num(entities, "inflation")
        try:
            b = two_bucket(corpus, monthly, 6.0 if infl is None else infl)
            s = sustainable_withdrawal(corpus, monthly * 12, 10.0)
        except ValueError as exc:
            return _reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"Two-bucket split of {self._m(corpus)}: put about {self._m(b['income_bucket'])} in an income bucket "
                f"(FDs, liquid funds or bonds) to pay {b['years']} years of expenses as they inflate, and the other "
                f"{self._m(b['growth_bucket'])} in a growth bucket of equity. Refill the income bucket from the growth bucket "
                f"after about {b['years']} years. At a 10% average return your first-year withdrawal is "
                f"{s['withdrawal_rate']:.1%} of the corpus, "
                + ("which the return covers." if s["sustainable"] else "which the return does not cover, so it will shrink.")
                + (" Your corpus is too small to fill the income bucket." if b["covers_all"] else ""))
        return _reply(text, {"buckets": b, "sustainability": s}, 0.85)
