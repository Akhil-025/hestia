"""
modules/pluto/everyday.py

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
"""
from __future__ import annotations

import calendar
import math
import re
import statistics
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

from .fpwm import (
    CESS, EMERGENCY_MONTHS, EMI_INCOME_CAP, FIRE_RULES, MAX_RATE, _amt, _num, _rate_ok, _years_ok,
    emi as emi_calc, fv, indian_money, tax_for,
)
from .logging_config import get_logger
from .rules import RULES, dated_reply
from .planning import MAX_AMOUNT, MAX_YEARS, QUIET_HOURS, _reply, monthly_spend_average
from .wealth import _flag, _NAME_OK, _ok_money, amortize, classify_spend

logger = get_logger(__name__)

MAX_BILLS = 60
MAX_IOU_PEOPLE = 50
_SCH, _ADV = RULES["schemes"], RULES["advance_tax"]                         # config/india_rules.yaml
GRATUITY_EXEMPT = float(_SCH["gratuity"]["exempt_limit"])
EPS_RATE, EPS_WAGE_CAP = float(_SCH["epf"]["eps_rate"]), float(_SCH["epf"]["eps_wage_cap"])
EPF_DEFAULT_RATE = float(_SCH["epf"]["default_rate"])          # set by the government each year: always say "check"
PT_DEFAULT = float(_SCH["professional_tax_default"])            # varies by state
ADVANCE_TAX_MIN = float(_ADV["minimum"])
_ADVANCE_TAX_INSTALMENTS = tuple((int(m), int(d), float(cum)) for m, d, cum in _ADV["instalments"])


# ---------------------------------------------------------------------------
# Bills
# ---------------------------------------------------------------------------

def _clamp_day(year: int, month: int, day: int) -> date:
    """Make a date, and take the last day when a month is shorter.

    Args:
        year (int): The year.
        month (int): The month, from 1 to 12.
        day (int): The day to use.

    Returns:
        date: A date.
    """
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def next_due(due_day: int, paid_month: Optional[str], today: date) -> dict:
    """Where a monthly bill stands. ``paid_month`` is the cycle (YYYY-MM) last paid.

    An unpaid bill whose date has passed stays overdue until it is marked paid. Once this month's is paid,
    the next due date is next month's.

    Args:
        due_day (int): The day of the month on which it is due.
        paid_month (Optional[str]): ``paid_month`` is the cycle (YYYY-MM) last paid.
        today (date): Today's date (injectable for tests).

    Returns:
        dict: A dictionary with ``due``, ``days``, ``status``, ``cycle`` and ``paid_this_month``.
    """
    this_cycle = today.strftime("%Y-%m")
    paid_now = bool(paid_month) and paid_month >= this_cycle
    if paid_now:
        y, m = (int(x) for x in str(paid_month).split("-")[:2])                   # the month after the last one paid, which may be the next already
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        due = _clamp_day(y, m, due_day)
        return {"due": due, "days": (due - today).days, "status": "paid", "cycle": due.strftime("%Y-%m"), "paid_this_month": True}
    due = _clamp_day(today.year, today.month, due_day)
    days = (due - today).days
    status = "overdue" if days < 0 else "due_soon" if days <= 3 else "upcoming"
    return {"due": due, "days": days, "status": status, "cycle": due.strftime("%Y-%m"), "paid_this_month": False}


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def split_bill(total: float, people: int, tip_pct: float = 0.0, weights: Optional[list[float]] = None) -> dict:
    """Equal shares, or shares in proportion to *weights* (one per person). Tip is added before splitting.

    Args:
        total (float): The sum.
        people (int): How many people share it.
        tip_pct (float): The tip in percent. Defaults to ``0.0``.
        weights (Optional[list[float]]): How much each part counts. Optional.

    Returns:
        dict: A dictionary with ``total``, ``tip``, ``grand_total``, ``shares`` and ``people``.

    Raises:
        ValueError: If ``len(weights) != people or any((not (math.isfinite(x) and x > 0) for...``.
    """
    if not _ok_money(total):
        raise ValueError("bill out of range")
    if not (isinstance(people, int) and 2 <= people <= 50):
        raise ValueError("people must be between 2 and 50")
    if not (math.isfinite(tip_pct) and 0 <= tip_pct <= 50):
        raise ValueError("tip must be between 0% and 50%")
    if weights is not None:
        if len(weights) != people or any(not (math.isfinite(x) and x > 0) for x in weights):
            raise ValueError("give one positive share for each person")
    w = weights or [1.0] * people
    grand = total * (1 + tip_pct / 100)
    # Work in whole paise and give the leftover paise to the shares with the biggest fractional parts (largest remainder),
    # so the shares add up exactly, none is negative, and equal shares differ by at most one paisa.
    cents = int(round(grand * 100))
    exact = [cents * x / sum(w) for x in w]
    base = [int(math.floor(v + 1e-9)) for v in exact]
    leftover = cents - sum(base)
    order = sorted(range(people), key=lambda k: (-(exact[k] - base[k]), k))
    for k in order[:leftover]:
        base[k] += 1
    shares = [b / 100 for b in base]
    return {"total": total, "tip": grand - total, "grand_total": cents / 100, "shares": shares, "people": people}


# ---------------------------------------------------------------------------
# Position and decisions
# ---------------------------------------------------------------------------

def fi_progress(monthly_expenses: float, corpus: float, monthly_saving: float, return_pct: float = 10.0,
                inflation_pct: float = 6.0, age: Optional[float] = None, retire_age: float = 60.0) -> dict:
    """Progress to the Lean FIRE number (25x yearly expenses, in today's money) and the years still to go.

    Works in real terms: contributions and expenses stay at today's value and money grows at the real return.
    "Coast" means the corpus already grows to the target by *retire_age* with no more saving.

    Args:
        monthly_expenses (float): What you spend each month.
        corpus (float): The money you have or need.
        monthly_saving (float): What you put aside each month.
        return_pct (float): The return in a year, in percent. Defaults to ``10.0``.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``6.0``.
        age (Optional[float]): Your age in years. Optional.
        retire_age (float): "Coast" means the corpus already grows to the target by *retire_age* with no more
            saving. Defaults to ``60.0``.

    Returns:
        dict: A dictionary with ``target``, ``corpus``, ``pct``, ``months_to_go``, ``years_to_go``,
            ``real_return_pct`` and ``needed_saving_20y``.

    Raises:
        ValueError: If ``not (_rate_ok(return_pct, lo=-10) and _rate_ok(inflation_pct, lo=-10))``.
    """
    if not (_ok_money(monthly_expenses) and _ok_money(corpus, allow_zero=True) and _ok_money(monthly_saving, allow_zero=True)):
        raise ValueError("an amount is out of range")
    if not (_rate_ok(return_pct, lo=-10) and _rate_ok(inflation_pct, lo=-10)):
        raise ValueError("a rate is out of range")
    multiple = FIRE_RULES[0][1]
    target = monthly_expenses * 12 * multiple
    real = (1 + return_pct / 100) / (1 + inflation_pct / 100) - 1
    r = real / 12
    months = None
    bal = corpus
    if bal >= target:
        months = 0
    else:
        for m in range(1, 12 * 80 + 1):
            bal = bal * (1 + r) + monthly_saving
            if bal >= target:
                months = m
                break
    out: dict[str, Any] = {"target": target, "corpus": corpus, "pct": corpus / target, "months_to_go": months,
                           "years_to_go": None if months is None else months / 12, "real_return_pct": real * 100,
                           "needed_saving_20y": None}
    # What monthly saving would get there in 20 years, when saving is too small or unknown.
    n = 240
    need = target - corpus * (1 + r) ** n
    out["needed_saving_20y"] = 0.0 if need <= 0 else (need * r / ((1 + r) ** n - 1) if r else need / n)
    if age is not None and 10 <= age < retire_age:
        yrs = retire_age - age
        out["coast"] = corpus * (1 + real) ** yrs >= target
        out["coast_corpus_needed"] = target / (1 + real) ** yrs
        out["retire_age"] = retire_age
    return out


def affordability(price: float, *, income: Optional[float], avg_spend: Optional[float], savings: Optional[float],
                  existing_emi: float = 0.0, new_emi: Optional[float] = None, down_payment: float = 0.0) -> dict:
    """A plain-rules verdict on a purchase, paid in cash or financed.

    Cash: stays above six months of expenses = yes; above three = stretch; otherwise no.
    Financed: all EMIs within 35% of income and the new EMI covered by monthly surplus = yes.

    Args:
        price (float): What it costs.
        income (Optional[float]): What you earn in a month.
        avg_spend (Optional[float]): What you spend in an average month.
        savings (Optional[float]): What you have saved.
        existing_emi (float): What you already pay for loans each month. Defaults to ``0.0``.
        new_emi (Optional[float]): What the new loan would cost each month. Optional.
        down_payment (float): What you pay at once. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``verdict``, ``reasons``, ``wait_months``, ``surplus`` and
            ``financed``.

    Raises:
        ValueError: If ``not _ok_money(price)``.
    """
    if not _ok_money(price):
        raise ValueError("price out of range")
    reasons: list[str] = []
    surplus = (income - avg_spend) if (income is not None and avg_spend is not None) else None
    financed = new_emi is not None
    verdict = "unknown"
    wait = None
    if not financed:
        if savings is None or avg_spend is None:
            reasons.append("I need your savings and monthly spending to judge a cash purchase.")
        else:
            after = savings - price
            months_left = after / avg_spend if avg_spend else math.inf
            if months_left >= EMERGENCY_MONTHS[0]:
                verdict = "yes"
                reasons.append(f"You'd still hold {months_left:.1f} months of expenses afterwards.")
            elif months_left >= 3:
                verdict = "stretch"
                reasons.append(f"It leaves {months_left:.1f} months of expenses, under the 6-month cushion.")
            else:
                verdict = "no"
                reasons.append(f"It would leave only {max(months_left, 0):.1f} months of expenses." if after > 0
                               else "It costs more than you have saved.")
            if verdict != "yes" and surplus and surplus > 0:
                spare = max(0.0, savings - EMERGENCY_MONTHS[0] * avg_spend)
                wait = max(0.0, (price - spare) / surplus)
    else:
        if income is None:
            reasons.append("I need your monthly income to judge a loan.")
        else:
            share = (existing_emi + new_emi) / income
            ok_share = share <= EMI_INCOME_CAP
            reasons.append(f"All EMIs would take {share:.0%} of income ({'within' if ok_share else 'above'} the 35% guideline).")
            covered = surplus is None or surplus >= new_emi
            if surplus is not None:
                reasons.append(f"Your spare income of about {indian_money(max(surplus, 0))} {'covers' if covered else 'does not cover'} the new EMI.")
            cushion = None
            if savings is not None and avg_spend:
                cushion = (savings - down_payment) / avg_spend
                reasons.append(f"After the down payment you'd hold {max(cushion, 0):.1f} months of expenses.")
            if not ok_share:
                verdict = "no"
            elif covered and (cushion is None or cushion >= EMERGENCY_MONTHS[0]):
                verdict = "yes"
            else:
                verdict = "stretch"
    return {"verdict": verdict, "reasons": reasons, "wait_months": wait, "surplus": surplus, "financed": financed}


def card_minimum_only(balance: float, apr_pct: float, min_pct: float = 5.0, floor: float = 200.0,
                      fixed_payment: Optional[float] = None) -> dict:
    """Paying only the minimum due each month, against paying a fixed amount. Charges and GST on interest excluded.

    Args:
        balance (float): What is owed on the card.
        apr_pct (float): The card's yearly interest in percent.
        min_pct (float): Minimum pct. Defaults to ``5.0``.
        floor (float): The least the bank wants each month. Defaults to ``200.0``.
        fixed_payment (Optional[float]): What you pay each month instead of the minimum. Optional.

    Returns:
        dict: A dictionary with ``min_months``, ``min_interest``, ``min_finished``,
            ``first_min_due`` and ``monthly_interest``.

    Raises:
        ValueError: If ``not _ok_money(fixed_payment)``.
    """
    if not _ok_money(balance):
        raise ValueError("balance out of range")
    if not (math.isfinite(apr_pct) and 0 < apr_pct <= 100):
        raise ValueError("yearly interest must be above 0% and at most 100%")
    if not (math.isfinite(min_pct) and 0 < min_pct <= 100 and _ok_money(floor, allow_zero=True)):
        raise ValueError("minimum due rule out of range")
    r = apr_pct / 1200
    bal, months, interest = balance, 0, 0.0
    while bal > 1 and months < 1200:
        months += 1
        i = bal * r
        bal += i
        interest += i
        bal -= min(bal, max(bal * min_pct / 100, floor))
    out: dict[str, Any] = {"min_months": months if bal <= 1 else None, "min_interest": interest, "min_finished": bal <= 1,
                           "first_min_due": max(balance * (1 + r) * min_pct / 100, floor), "monthly_interest": balance * r}
    if fixed_payment is not None:
        if not _ok_money(fixed_payment):
            raise ValueError("payment out of range")
        a = amortize(balance, apr_pct, fixed_payment)
        out.update({"fixed_months": None if a["never"] else a["months"], "fixed_interest": None if a["never"] else a["interest"],
                    "fixed_never": a["never"]})
    return out


# ---------------------------------------------------------------------------
# India-specific calculators
# ---------------------------------------------------------------------------

def fd_maturity(principal: float, rate_pct: float, years: float, slab_pct: float = 30.0,
                inflation_pct: float = 6.0, compounding: int = 4) -> dict:
    """Fixed deposit: maturity, and the yield after tax on the interest and after inflation.

    Args:
        principal (float): What you put in.
        rate_pct (float): The yearly rate in percent.
        years (float): Number of years.
        slab_pct (float): Your tax rate in percent. Defaults to ``30.0``.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``6.0``.
        compounding (int): How often a year interest is added. Defaults to ``4``.

    Returns:
        dict: A dictionary with ``maturity``, ``interest``, ``effective_pct``,
            ``post_tax_maturity``, ``post_tax_interest``, ``post_tax_yield_pct``, ``real_yield_pct``
            and ``beats_inflation``.

    Raises:
        ValueError: If ``compounding not in (1, 2, 4, 12)``.
    """
    if not _ok_money(principal):
        raise ValueError("deposit out of range")
    if not (_rate_ok(rate_pct, lo=0) and _years_ok(years) and 0 <= slab_pct <= 40 and _rate_ok(inflation_pct, lo=-10)):
        raise ValueError("a rate or the term is out of range")
    if compounding not in (1, 2, 4, 12):
        raise ValueError("compounding must be 1, 2, 4 or 12 times a year")
    eff = (1 + rate_pct / 100 / compounding) ** compounding - 1
    maturity = principal * (1 + eff) ** years
    tax_factor = 1 - slab_pct / 100 * (1 + CESS)
    after_tax_eff = eff * tax_factor
    post_tax_maturity = principal * (1 + after_tax_eff) ** years
    real = (1 + after_tax_eff) / (1 + inflation_pct / 100) - 1
    return {"maturity": maturity, "interest": maturity - principal, "effective_pct": eff * 100,
            "post_tax_maturity": post_tax_maturity, "post_tax_interest": post_tax_maturity - principal,
            "post_tax_yield_pct": after_tax_eff * 100, "real_yield_pct": real * 100, "beats_inflation": real > 0}


def rd_maturity(monthly: float, rate_pct: float, years: float, slab_pct: float = 30.0, inflation_pct: float = 6.0) -> dict:
    """Recurring deposit with quarterly compounding, deposits at the end of each month.

    Args:
        monthly (float): What you put aside each month.
        rate_pct (float): The yearly rate in percent.
        years (float): Number of years.
        slab_pct (float): Your tax rate in percent. Defaults to ``30.0``.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``6.0``.

    Returns:
        dict: A dictionary with ``maturity``, ``invested``, ``interest``, ``post_tax_interest``,
            ``post_tax_maturity``, ``approx_post_tax_yield_pct`` and ``approx_real_yield_pct``.

    Raises:
        ValueError: If ``not (_rate_ok(rate_pct, lo=0) and _years_ok(years) and (0 <= slab_p...``.
    """
    if not _ok_money(monthly):
        raise ValueError("deposit out of range")
    if not (_rate_ok(rate_pct, lo=0) and _years_ok(years) and 0 <= slab_pct <= 40 and _rate_ok(inflation_pct, lo=-10)):
        raise ValueError("a rate or the term is out of range")
    n = round(years * 12)
    rm = (1 + rate_pct / 400) ** (1 / 3) - 1
    maturity = fv(rm, n, monthly)
    invested = monthly * n
    interest = maturity - invested
    post = interest * (1 - slab_pct / 100 * (1 + CESS))
    avg_years = years / 2 if years else 1
    post_yield = ((invested + post) / invested) ** (1 / avg_years) - 1 if invested else 0.0     # rough: money is invested for about half the term
    return {"maturity": maturity, "invested": invested, "interest": interest, "post_tax_interest": post,
            "post_tax_maturity": invested + post, "approx_post_tax_yield_pct": post_yield * 100,
            "approx_real_yield_pct": ((1 + post_yield) / (1 + inflation_pct / 100) - 1) * 100}


def ctc_to_inhand(ctc: float, *, basic_pct: float = 40.0, employer_nps_pct: float = 0.0, professional_tax: float = PT_DEFAULT,
                  deductions: float = 0.0) -> dict:
    """Monthly take-home from an annual CTC. Assumes basic is *basic_pct* of CTC, employer EPF and employee EPF are both 12% of basic,
    and gratuity is 4.81% of basic, all inside the CTC. Tax is worked out under both regimes (old regime uses *deductions*)
    and the cheaper is used. Professional tax is deducted from pay but is not a deduction against tax in the new regime.

    Args:
        ctc (float): What your employer spends on you in a year.
        basic_pct (float): Assumes basic is *basic_pct* of CTC, employer EPF and employee EPF are both 12% of
            basic, and gratuity is 4.81% of basic, all inside the CTC. Defaults to ``40.0``.
        employer_nps_pct (float): What your employer pays into the pension, in percent of the basic
            salary. Defaults to ``0.0``.
        professional_tax (float): The tax on working that some states take in a year. Defaults to
            ``PT_DEFAULT``.
        deductions (float): Tax is worked out under both regimes (old regime uses *deductions*) and the
            cheaper is used. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``ctc``, ``basic``, ``employer_epf``, ``gratuity``,
            ``employer_nps``, ``taxable_gross``, ``employee_epf``, ``professional_tax``, ``tax``,
            ``regime``, ``annual_inhand``, ``monthly_inhand``, ``monthly_gross`` and
            ``share_of_ctc``.

    Raises:
        ValueError: If ``not (10 <= basic_pct <= 80 and 0 <= employer_nps_pct <= 14 and _ok_...``.
    """
    if not _ok_money(ctc):
        raise ValueError("CTC out of range")
    if not (10 <= basic_pct <= 80 and 0 <= employer_nps_pct <= 14 and _ok_money(professional_tax, allow_zero=True)
            and _ok_money(deductions, allow_zero=True)):
        raise ValueError("a percentage or amount is out of range")
    basic = ctc * basic_pct / 100
    employer_epf = basic * 0.12
    gratuity = basic * 0.0481
    employer_nps = basic * employer_nps_pct / 100
    taxable_gross = ctc - employer_epf - gratuity - employer_nps         # employer EPF over 7.5 lakh a year can be taxable: ignored
    ded_old = deductions + employer_nps + professional_tax
    new_t = tax_for(max(taxable_gross, 1.0), "new")
    old_t = tax_for(max(taxable_gross, 1.0), "old", ded_old)
    tax = min(new_t["total"], old_t["total"])
    regime = "new" if new_t["total"] <= old_t["total"] else "old"
    employee_epf = basic * 0.12
    annual = taxable_gross - employee_epf - professional_tax - tax
    return {"ctc": ctc, "basic": basic, "employer_epf": employer_epf, "gratuity": gratuity, "employer_nps": employer_nps,
            "taxable_gross": taxable_gross, "employee_epf": employee_epf, "professional_tax": professional_tax,
            "tax": tax, "regime": regime, "annual_inhand": annual, "monthly_inhand": annual / 12,
            "monthly_gross": taxable_gross / 12, "share_of_ctc": annual / ctc}


def gratuity(last_basic_da: float, years_of_service: float, covered_by_act: bool = True) -> dict:
    """15/26 x last monthly basic+DA x completed years (more than 6 months rounds up). Employers outside the Act use 15/30 x full years.

    Say, for example: "gratuity on a basic of 60000 after 12 years".

    Args:
        last_basic_da (float): Your last basic salary with the allowance for prices.
        years_of_service (float): How many years you worked there.
        covered_by_act (bool): Whether your employer falls under the Gratuity Act. Defaults to
            ``True``.

    Returns:
        dict: A dictionary with ``amount``, ``years_counted``, ``eligible``, ``exempt``, ``taxable``
            and ``covered_by_act``.

    Raises:
        ValueError: If ``not (math.isfinite(years_of_service) and 0 < years_of_service <= 60)``.
    """
    if not _ok_money(last_basic_da):
        raise ValueError("salary out of range")
    if not (math.isfinite(years_of_service) and 0 < years_of_service <= 60):
        raise ValueError("years of service must be between 0 and 60")
    whole = int(years_of_service)
    frac = years_of_service - whole
    counted = whole + (1 if frac > 0.5 else 0) if covered_by_act else whole
    amount = last_basic_da * 15 / (26 if covered_by_act else 30) * counted
    return {"amount": amount, "years_counted": counted, "eligible": years_of_service >= 5,
            "exempt": min(amount, GRATUITY_EXEMPT), "taxable": max(0.0, amount - GRATUITY_EXEMPT),
            "covered_by_act": covered_by_act}


def epf_projection(basic_monthly: float, years: float, rate_pct: float = EPF_DEFAULT_RATE, hike_pct: float = 7.0) -> dict:
    """Employee 12% of basic, employer 12% less 8.33% of basic (capped at 15,000) going to the pension scheme.
    Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.

    Args:
        basic_monthly (float): Your basic salary for a month.
        years (float): Number of years.
        rate_pct (float): Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.
            Defaults to ``EPF_DEFAULT_RATE``.
        hike_pct (float): Basic rises *hike_pct* each year; interest is compounded monthly at *rate_pct* / 12.
            Defaults to ``7.0``.

    Returns:
        dict: A dictionary with ``corpus``, ``employee``, ``employer``, ``interest``,
            ``final_basic`` and ``rate_pct``.

    Raises:
        ValueError: If ``not (math.isfinite(years) and 0 < years <= 45 and _rate_ok(rate_pct...``.
    """
    if not _ok_money(basic_monthly):
        raise ValueError("basic salary out of range")
    if not (math.isfinite(years) and 0 < years <= 45 and _rate_ok(rate_pct, lo=0) and 0 <= hike_pct <= 50):
        raise ValueError("years, rate or hike out of range")
    bal = employee_total = employer_total = 0.0
    r = rate_pct / 1200
    n = round(years * 12)
    basic = basic_monthly
    for m in range(n):
        basic = basic_monthly * (1 + hike_pct / 100) ** (m // 12)
        emp = basic * 0.12
        er = basic * 0.12 - min(basic, EPS_WAGE_CAP) * EPS_RATE
        bal = bal * (1 + r) + emp + er
        employee_total += emp
        employer_total += er
    contributed = employee_total + employer_total
    return {"corpus": bal, "employee": employee_total, "employer": employer_total, "interest": bal - contributed,
            "final_basic": basic, "rate_pct": rate_pct}


def advance_tax(liability: float, tds: float, today: date) -> dict:
    """Instalments for the financial year containing *today*: 15% by 15 Jun, 45% by 15 Sep, 75% by 15 Dec, 100% by 15 Mar (cumulative).

    Args:
        liability (float): The tax for the whole year.
        tds (float): The tax that was already paid for you.
        today (date): The day that counts as today.

    Returns:
        dict: A dictionary with ``net``, ``required``, ``schedule``, ``next`` and ``fy``.

    Raises:
        ValueError: If ``not (_ok_money(liability, allow_zero=True) and _ok_money(tds, allow...``.
    """
    if not (_ok_money(liability, allow_zero=True) and _ok_money(tds, allow_zero=True)):
        raise ValueError("an amount is out of range")
    net = max(0.0, liability - tds)
    fy = today.year if today.month >= 4 else today.year - 1
    # instalments run June..March: a month before April falls in the next calendar year
    dates = [(date(fy if m >= 4 else fy + 1, m, d), cum) for m, d, cum in _ADVANCE_TAX_INSTALMENTS]
    out, prev = [], 0.0
    for d, cum in dates:
        out.append({"due": d, "cumulative": net * cum, "amount": net * (cum - prev), "past": d < today})
        prev = cum
    upcoming = next((x for x in out if not x["past"]), None)
    return {"net": net, "required": net >= ADVANCE_TAX_MIN, "schedule": out, "next": upcoming, "fy": fy}


# ---------------------------------------------------------------------------
# From your own data
# ---------------------------------------------------------------------------

def suggest_budgets(rows: list[dict], months: int) -> list[dict]:
    """A monthly limit per category from *months* of history: needs +5%, wants -10%, anything else as spent. Rounded to 100.

    Args:
        rows (list[dict]): Database rows.
        months (int): How many months.

    Returns:
        list[dict]: A monthly limit per category from *months* of history: needs +5%, wants -10%,
            anything else as spent.

    Raises:
        ValueError: If ``months < 1``.
    """
    if months < 1:
        raise ValueError("need at least one month of history")
    totals: dict[str, float] = {}
    kinds: dict[str, str] = {}
    for r in rows:
        amt = float(r.get("amount") or 0)
        if amt <= 0:
            continue
        cat = str(r.get("category") or "Other").strip() or "Other"
        totals[cat] = totals.get(cat, 0.0) + amt
        kinds.setdefault(cat, classify_spend(cat))
    out = []
    for cat, tot in totals.items():
        avg = tot / months
        if avg < 200:
            continue
        kind = kinds[cat]
        factor = 1.05 if kind == "needs" else 0.90 if kind == "wants" else 1.0
        limit = math.ceil(avg * factor / 100) * 100 if factor >= 1 else round(avg * factor / 100) * 100
        out.append({"category": cat, "average": avg, "kind": kind, "suggested": max(100.0, float(limit))})
    return sorted(out, key=lambda x: -x["average"])


def unusual_spending(history: list[dict], recent: list[dict], *, factor: float = 3.0, min_amount: float = 500.0,
                     min_history: int = 5) -> list[dict]:
    """Recent expenses much bigger than that category's usual one (more than *factor* times its median, from at least
    *min_history* earlier entries).

    Args:
        history (list[dict]): Conversation or value history.
        recent (list[dict]): The expenses to judge.
        factor (float): How many times the usual amount counts as unusual. Defaults to ``3.0``.
        min_amount (float): Minimum amount. Defaults to ``500.0``.
        min_history (int): How many expenses a category needs before it is judged. Defaults to
            ``5``.

    Returns:
        list[dict]: Recent expenses much bigger than that category's usual one (more than *factor*
            times its median, from at least *min_history* earlier entries).
    """
    by_cat: dict[str, list[float]] = {}
    for r in history:
        a = float(r.get("amount") or 0)
        if a > 0:
            by_cat.setdefault(str(r.get("category") or "Other").lower(), []).append(a)
    flags = []
    for r in recent:
        a = float(r.get("amount") or 0)
        cat = str(r.get("category") or "Other")
        past = by_cat.get(cat.lower(), [])
        if a < min_amount or len(past) < min_history:
            continue
        med = statistics.median(past)
        if med > 0 and a > factor * med:
            flags.append({"category": cat, "amount": a, "usual": med, "times": a / med,
                          "description": str(r.get("description") or ""), "when": str(r.get("logged_at") or "")[:10]})
    return sorted(flags, key=lambda x: -x["times"])[:5]


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

_LENT = ("lent", "gave", "owes me", "owe me", "they owe", "he owes", "she owes", "to receive", "lend")
_BORROWED = ("borrowed", "owe them", "i owe", "i owed", "took from", "owe him", "owe her", "to pay", "borrow")


def _direction(raw: Any) -> Optional[int]:
    """Read whether you lent (1) or borrowed (-1); None when unclear.

    Args:
        raw (Any): The value as you said it.

    Returns:
        Optional[int]: The number.
    """
    t = str(raw or "").lower()
    if any(k in t for k in _BORROWED):
        return -1
    if any(k in t for k in _LENT):
        return 1
    return None


def _people(raw: Any) -> list[str]:
    """Read a list of names.

    Args:
        raw (Any): The value as you said it.

    Returns:
        list[str]: A list of names.
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        parts = [str(x) for x in raw]
    else:
        parts = re.split(r",|&|\band\b|;", str(raw))
    seen, out = set(), []
    for p in parts:
        n = re.sub(r"\s+", " ", p).strip()
        if n and _NAME_OK.match(n) and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


class EverydayManager:
    """Everyday manager."""
    def __init__(self, db: Any, currency: str = "₹", today_fn: Callable[[], date] = date.today,
                 now_fn: Callable[[], datetime] = datetime.now):
        """Initialise the ``EverydayManager``.

        Args:
            db (Any): Database handle.
            currency (str): Currency code. Defaults to ``'₹'``.
            today_fn (Callable[[], date]): Gives the present day; for tests. Defaults to
                ``date.today``.
            now_fn (Callable[[], datetime]): Gives the present time; for tests. Defaults to
                ``datetime.now``.
        """
        self.db = db
        self.currency = currency
        self._today = today_fn
        self._now = now_fn

    def _m(self, v: float) -> str:
        """Write an amount in Indian style.

        Args:
            v (float): The amount.

        Returns:
            str: An amount in Indian style.
        """
        return indian_money(v, self.currency)

    def _bad(self, exc: Exception) -> dict:
        """Say why something can't be calculated.

        Args:
            exc (Exception): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return _reply(f"I can't work that out: {exc}.", confidence=0.4)

    def _setting(self, key: str) -> Optional[float]:
        """Read an amount from the settings.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[float]: An amount from the settings. None if ``(TypeError, ValueError)`` is
                caught.
        """
        try:
            v = float(self.db.get_setting(key))
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v >= 0 else None

    def _avg_spend(self) -> Optional[float]:
        """Your average spending in a month.

        Returns:
            Optional[float]: Your average spending in a month. None if ``Exception`` is caught.
        """
        today = self._today()
        try:
            rows = self.db.get_expenses_between("1970-01-01", (today + timedelta(days=1)).isoformat())
        except Exception:
            return None
        return monthly_spend_average(rows, today)

    def _emis(self) -> float:
        """What you pay for loans each month.

        Returns:
            float: What you pay for loans each month.
        """
        stated = self._setting("monthly_emi")
        if stated is not None:
            return stated
        try:
            return float(self.db.total_loan_emi())
        except Exception:
            return 0.0

    @staticmethod
    def _name(entities: dict, *keys: str) -> Optional[str]:
        """Read a name from the request; None when there is none.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            *keys (str): The names to try, in this order.

        Returns:
            Optional[str]: A name from the request.
        """
        for k in keys or ("name",):
            n = re.sub(r"\s+", " ", str(entities.get(k) or "")).strip()
            if n and _NAME_OK.match(n):
                return n
        return None

    # -- bills ---------------------------------------------------------------

    def add_bill(self, entities: dict) -> dict:
        """Save a bill that comes every month.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities, "name", "bill")
        amount = _amt(entities, "amount")
        day = _num(entities, "due_day", "day")
        if not name or amount is None or day is None or not (1 <= day <= 31) or day != int(day):
            return _reply("Give the bill a name, its monthly amount and the day of the month it is due. "
                          "For example: add bill Rent 25000 due on the 1st.", confidence=0.5)
        bills = self.db.get_bills()
        if len(bills) >= MAX_BILLS and not any(b["name"].lower() == name.lower() for b in bills):
            return _reply(f"That's the limit of {MAX_BILLS} bills. Remove one first.", confidence=0.4)
        cat = self._name(entities, "category") or "Bills"
        new, today = not any(b["name"].lower() == name.lower() for b in bills), self._today()
        self.db.upsert_bill(name, amount, int(day), cat)
        started = new and next_due(int(day), None, today)["days"] < 0
        if started:                                         # its day has passed this month: it isn't overdue, it starts next month
            self.db.set_bill_paid(name, today.strftime("%Y-%m"))
        total = sum(b["amount"] for b in self.db.get_bills())
        text = (f"Saved {name}: {self._m(amount)} due on day {int(day)} of each month. Your bills now come to {self._m(total)} a month.")
        if day > 28:
            text += " In shorter months I'll use the last day."
        inc = self._setting("monthly_income")
        if inc:
            text += f" That is {total / inc:.0%} of your income."
        if started:
            text += f" The {int(day)}{'th' if 10 <= day % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(int(day) % 10, 'th')} has passed this month, so I count from {next_due(int(day), today.strftime('%Y-%m'), today)['due']:%d %B}."
        return _reply(text + " I'll remind you a few days before each is due.", {"name": name, "amount": amount, "due_day": int(day)}, 0.93)

    def list_bills(self, entities: Optional[dict] = None) -> dict:
        """List the bills with what is due next.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        bills = self.db.get_bills()
        if not bills:
            return _reply("You have no bills saved. Add one, for example: add bill Rent 25000 due on the 1st.", {"bills": []}, 0.9)
        today = self._today()
        rows = []
        for b in bills:
            n = next_due(b["due_day"], b["paid_month"], today)
            rows.append({**b, **n})
        rows.sort(key=lambda r: (r["status"] == "paid", r["due"]))
        lines = []
        for r in rows:
            if r["status"] == "overdue":
                when = f"overdue by {-r['days']} day(s)"
            elif r["status"] == "paid" and r["days"] <= 7:
                when = f"due {r['due'].strftime('%d %b')} (in {r['days']} day{'s' if r['days'] != 1 else ''})"
            elif r["status"] == "paid":
                when = f"paid; next {r['due'].strftime('%d %b')}"
            elif r["days"] == 0:
                when = "due today"
            else:
                when = f"due {r['due'].strftime('%d %b')} (in {r['days']} days)"
            lines.append(f"{r['name']}: {self._m(r['amount'])}, {when}")
        total = sum(b["amount"] for b in bills)
        unpaid = sum(r["amount"] for r in rows if r["status"] != "paid")
        near = sum(r["amount"] for r in rows if r["days"] <= 7 and r["status"] != "overdue")
        soon = f", {self._m(near)} due within a week" if near else ""
        text = f"{len(bills)} bill(s) totalling {self._m(total)} a month; {self._m(unpaid)} still to pay this month{soon}.\n" + "\n".join(lines)
        inc = self._setting("monthly_income")
        if inc:
            text += f"\nBills are {total / inc:.0%} of your income."
        return _reply(text, {"bills": [{**r, "due": r["due"].isoformat()} for r in rows], "total": total}, 0.92)

    def remove_bill(self, entities: dict) -> dict:
        """Remove a bill.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities, "name", "bill")
        if not name:
            return _reply("Which bill should I remove?", confidence=0.5)
        bill = next((b for b in self.db.get_bills() if b["name"].lower() == name.lower()), None)
        if bill and self.db.delete_bill(bill["name"]):
            return _reply(f"Removed {bill['name']}.", {"name": bill["name"]}, 0.95)
        return _reply(f"I don't have a bill called {name}.", confidence=0.6)

    def bill_paid(self, entities: dict) -> dict:
        """Note that a bill is paid.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities, "name", "bill")
        if not name:
            return _reply("Which bill did you pay? For example: paid Rent.", confidence=0.5)
        bill = next((b for b in self.db.get_bills() if b["name"].lower() == name.lower()), None)
        if bill is None:
            return _reply(f"I don't have a bill called {name}.", confidence=0.6)
        today = self._today()
        n = next_due(bill["due_day"], bill["paid_month"], today)
        if n["paid_this_month"]:                 # already paid this month: this payment is for next month's cycle
            cycle = n["cycle"]
            note = " (counted for next month: this month's was already paid, or due before you added the bill)"
        else:
            cycle = today.strftime("%Y-%m")
            note = ""
        self.db.set_bill_paid(bill["name"], cycle)
        nxt = next_due(bill["due_day"], cycle, today)
        return _reply(f"Marked {bill['name']} paid{note}. Next due {nxt['due'].strftime('%d %b')}. "
                      f"This doesn't add it to your expenses; log it too if you want it in your spending.",
                      {"name": bill["name"], "cycle": cycle}, 0.93)

    def check_bill_alerts(self) -> Optional[str]:
        """Text to speak about bills due within 3 days or overdue, else None. Each is announced once per month's cycle.

        In quiet hours nothing is returned and nothing is recorded, so the reminder comes out later.

        Returns:
            Optional[str]: Text to speak about bills due within 3 days or overdue, else None.
        """
        now = self._now()
        lo, hi = QUIET_HOURS
        if now.hour >= lo or now.hour < hi:
            return None
        bills = self.db.get_bills()
        if not bills:
            return None
        today = now.date()
        found: list[tuple[str, str]] = []
        for b in bills:
            n = next_due(b["due_day"], b["paid_month"], today)
            key = b["name"].lower()
            if n["status"] == "overdue":
                k = f"bill:{key}:{n['cycle']}:overdue"
                if not self.db.alert_already_sent(k):
                    found.append((k, f"{b['name']} ({self._m(b['amount'])}) is overdue by {-n['days']} day(s)"))
            elif n["status"] == "due_soon" or n["status"] == "paid" and n["days"] <= 3:                    # the 1st of next month is near too
                k = f"bill:{key}:{n['cycle']}:soon"
                if not self.db.alert_already_sent(k):
                    when = "due today" if n["days"] == 0 else f"due in {n['days']} day(s)"
                    found.append((k, f"{b['name']} ({self._m(b['amount'])}) is {when}"))
        if not found:
            return None
        for k, _ in found:
            self.db.mark_alert_sent(k)
        return "Bills: " + "; ".join(t for _, t in found) + ". Say 'paid' and the bill's name once it's done."

    # -- people ---------------------------------------------------------------

    def split_bill(self, entities: dict) -> dict:
        """Split a bill, and note who owes you.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        total = _amt(entities, "amount", "total", "bill")
        names = _people(entities.get("people_names") or entities.get("with") or entities.get("names"))
        people = _num(entities, "people", "count", "ways")
        if (total is None or people is None) and (m := re.search(r"([\d,]+(?:\.\d+)?)\s*(k)?\b.*?\b(?:between|among|amongst|by|across|into|with)\s+(\d{1,2})\b", str(entities.get("raw_query") or ""), re.I)):
            total = total if total is not None else float(m[1].replace(",", "")) * (1000 if m[2] else 1)      # "split 12000 among 7 people" holds both
            people = people if people is not None else float(m[3])
        if people is None and names:
            people = len(names) + 1                        # the named people plus you
        if total is None or people is None or people != int(people):
            return _reply("What is the bill, and how many people are sharing it (you included)? "
                          "Name them (with Asha and Ravi) and say if you paid, and I'll note who owes you.", confidence=0.5)
        tip = _num(entities, "tip") or 0.0
        weights = None
        raw_w = entities.get("shares")
        if raw_w:
            try:
                weights = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(raw_w))]
            except ValueError:
                weights = None
        try:
            r = split_bill(total, int(people), tip, weights)
        except ValueError as exc:
            return self._bad(exc)
        text = f"{self._m(r['grand_total'])}" + (f" with a {tip:g}% tip" if tip else "") + f" split {r['people']} ways"
        if weights:
            text += " by the shares you gave: " + ", ".join(self._m(x) for x in r["shares"]) + "."
        else:
            text += f" is {self._m(r['shares'][0])} each" + (" (a few shares are a paisa less, so it adds up exactly)." if len(set(r["shares"])) > 1 else ".")
        payer = str(entities.get("paid_by") or entities.get("paid") or "").lower()
        i_paid = bool(set(re.findall(r"[a-z']+", payer)) & {"me", "i", "myself", "self", "true", "yes", "my"})
        data = dict(r)
        if names and i_paid and len(names) == int(people) - 1:
            if self.db.count_iou_people() + len(names) > MAX_IOU_PEOPLE:
                text += f" I couldn't note who owes you: the ledger is limited to {MAX_IOU_PEOPLE} people."
            else:
                share_for = {n: r["shares"][k + 1] for k, n in enumerate(names)} if weights else {n: r["shares"][0] for n in names}
                for n, amt in share_for.items():
                    self.db.add_iou(n, amt, f"split of {self._m(r['grand_total'])}", self._today().isoformat())
                text += " I've noted that " + ", ".join(f"{n} owes you {self._m(a)}" for n, a in share_for.items()) + ". Say 'settled with <name>' when they pay."
                data["recorded"] = share_for
        elif names and not i_paid:
            text += " Say that you paid and I'll note who owes you."
        return _reply(text, data, 0.9)

    def add_iou(self, entities: dict) -> dict:
        """Note a debt between you and somebody.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        person = self._name(entities, "person", "name")
        amount = _amt(entities, "amount")
        sign = _direction(entities.get("direction") or entities.get("kind"))
        if not person or amount is None:
            return _reply("Who, and how much? For example: I lent Asha 500, or I borrowed 2000 from Ravi.", confidence=0.5)
        if sign is None:
            return _reply(f"Did you lend {person} {self._m(amount)}, or borrow it from them?", confidence=0.5)
        known = {t["person"].lower() for t in self.db.get_iou_totals()}
        if person.lower() not in known and self.db.count_iou_people() >= MAX_IOU_PEOPLE:
            return _reply(f"The ledger is limited to {MAX_IOU_PEOPLE} people.", confidence=0.4)
        note = str(entities.get("note") or "")[:80]
        self.db.add_iou(person, sign * amount, note, self._today().isoformat())
        row = next((t for t in self.db.get_iou_totals() if t["person"].lower() == person.lower()), None)
        net = row["net"] if row else 0.0
        person = row["person"] if row else person                 # the spelling already on the books
        text = f"Noted: {'you lent' if sign > 0 else 'you borrowed'} {self._m(amount)} {'to' if sign > 0 else 'from'} {person}. "
        text += (f"{person} now owes you {self._m(net)}." if net > 0 else f"You now owe {person} {self._m(-net)}." if net < 0
                 else f"You and {person} are even.")
        return _reply(text, {"person": person, "net": net}, 0.93)

    def list_ious(self, entities: Optional[dict] = None) -> dict:
        """List who owes whom.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        totals = self.db.get_iou_totals()
        if not totals:
            return _reply("Nobody owes anybody anything on my books.", {"people": []}, 0.9)
        owed = sum(t["net"] for t in totals if t["net"] > 0)
        owe = -sum(t["net"] for t in totals if t["net"] < 0)
        lines = [f"{t['person']} owes you {self._m(t['net'])}" if t["net"] > 0 else f"You owe {t['person']} {self._m(-t['net'])}" for t in totals]
        return _reply(f"You are owed {self._m(owed)} and you owe {self._m(owe)}.\n" + "\n".join(lines),
                      {"people": totals, "owed": owed, "owe": owe}, 0.92)

    def settle_iou(self, entities: dict) -> dict:
        """Note that a debt was paid back, in whole or in part.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        person = self._name(entities, "person", "name")
        if not person:
            return _reply("Who did you settle up with?", confidence=0.5)
        t = next((x for x in self.db.get_iou_totals() if x["person"].lower() == person.lower()), None)
        if t is None:
            return _reply(f"You and {person} are already even on my books.", confidence=0.7)
        net = t["net"]
        amount = _amt(entities, "amount")
        pay = abs(net) if amount is None else min(amount, abs(net))
        self.db.add_iou(t["person"], -pay if net > 0 else pay, "settled", self._today().isoformat())
        left = abs(net) - pay
        text = (f"Settled {self._m(pay)} with {t['person']}." + (f" They still owe you {self._m(left)}." if net > 0 and left > 0.004
                else f" You still owe them {self._m(left)}." if left > 0.004 else " You're even now."))
        if amount is not None and amount > abs(net) + 0.004:
            text += f" (You said {self._m(amount)} but only {self._m(abs(net))} was outstanding.)"
        return _reply(text, {"person": t["person"], "settled": pay, "left": left}, 0.93)

    # -- position ---------------------------------------------------------------

    def balance_sheet(self, entities: Optional[dict] = None) -> dict:
        """Set what you own against what you owe.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        invested = sum(float(i.get("quantity") or 0) * float(i.get("buy_price") or 0) for i in self.db.get_investments())
        savings = self._setting("liquid_savings") or 0.0
        other = self._setting("other_assets") or 0.0
        loans = self.db.get_loans()
        debt = sum(l["balance"] for l in loans)
        ious = self.db.get_iou_totals()
        owed = sum(t["net"] for t in ious if t["net"] > 0)
        owe = -sum(t["net"] for t in ious if t["net"] < 0)
        assets = invested + savings + other + owed
        liabilities = debt + owe
        if assets == 0 and liabilities == 0:
            return _reply("I have nothing to add up yet. Tell me your savings (my savings are ...), other assets such as property "
                          "(my other assets are ...), log investments and add loans.", {}, 0.5)
        net = assets - liabilities
        parts = [f"Investments at cost {self._m(invested)}", f"savings {self._m(savings)}", f"other assets {self._m(other)}"]
        if owed:
            parts.append(f"money owed to you {self._m(owed)}")
        text = (f"Assets {self._m(assets)} ({', '.join(parts)}) less liabilities {self._m(liabilities)} "
                f"({self._m(debt)} of loans" + (f", {self._m(owe)} owed to friends" if owe else "") + f") gives a net worth of {self._m(net)}.")
        if assets:
            text += f" Debt is {liabilities / assets:.0%} of your assets."
        if other == 0:
            text += " Property or gold aren't counted unless you tell me (my other assets are ...)."
        text += " Investments are at what you paid; ask for your net worth for live prices."
        return _reply(text, {"assets": assets, "liabilities": liabilities, "net_worth": net}, 0.88)

    def fi_progress(self, entities: dict) -> dict:
        """Say how far you are from living on your savings.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        exp = _amt(entities, "monthly_expenses", "expenses", "amount") or self._avg_spend()
        if exp is None:
            return _reply("What do you spend a month? I'll use your investments and savings as the corpus unless you give one.",
                          confidence=0.5)
        invested = sum(float(i.get("quantity") or 0) * float(i.get("buy_price") or 0) for i in self.db.get_investments())
        corpus = _amt(entities, "corpus", "existing_corpus", "saved")
        corpus_src = "the corpus you gave"
        if corpus is None:
            corpus = invested + (self._setting("liquid_savings") or 0.0)
            corpus_src = "your investments at cost plus savings"
        saving = _amt(entities, "saving", "monthly_saving", "sip")
        saving_src = "the saving you gave"
        if saving is None:
            inc = self._setting("monthly_income")
            saving = max(0.0, inc - exp) if inc else 0.0
            saving_src = "your income less your spending" if inc else "nothing, since I don't know your income"
        ret, infl = _num(entities, "rate", "return"), _num(entities, "inflation")
        age = _num(entities, "age") or self._setting("age")
        retire = _num(entities, "retirement_age") or self._setting("retirement_age") or 60.0
        try:
            r = fi_progress(exp, corpus, saving, 10.0 if ret is None else ret, 6.0 if infl is None else infl, age, retire)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Spending {self._m(exp)} a month, your Lean FIRE number is {self._m(r['target'])} (25x a year's expenses, in today's money). "
                f"You are at {r['pct']:.0%} of it, counting {corpus_src} ({self._m(corpus)}).")
        if r["months_to_go"] == 0:
            text += " You are already there."
        elif r["years_to_go"] is None:
            text += (f" Saving {self._m(saving)} a month ({saving_src}) it is more than 80 years away; to get there in 20 years you'd "
                     f"need about {self._m(r['needed_saving_20y'])} a month.")
        else:
            text += (f" Saving {self._m(saving)} a month ({saving_src}) you'd get there in about {r['years_to_go']:.1f} years at a real return of "
                     f"{r['real_return_pct']:.1f}%. To do it in 20 years you'd need about {self._m(r['needed_saving_20y'])} a month.")
        if "coast" in r:
            text += (f" You have already reached 'coast' FI: your corpus alone grows to the target by {r['retire_age']:g}." if r["coast"]
                     else f" To 'coast' (stop saving and let it grow to the target by {r['retire_age']:g}) you'd need about "
                          f"{self._m(r['coast_corpus_needed'])} today.")
        if ret is None:
            text += " I assumed a 10% return and 6% inflation."
        return _reply(text + " The 25x rule is a US rule of thumb; Indian retirees may need more.", r, 0.85)

    def can_i_afford(self, entities: dict) -> dict:
        """Say whether you can afford something without endangering your reserves.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: A dictionary with the details.
        """
        price = _amt(entities, "price", "amount", "cost")
        if price is None:
            return _reply("What does it cost? Add a loan rate and years, or an EMI, if you'd finance it.", confidence=0.5)
        rate, years, emi_amt = _num(entities, "rate"), _num(entities, "years"), _amt(entities, "emi")
        down = _amt(entities, "down", "down_payment") or 0.0
        new_emi = emi_amt
        if new_emi is None and rate is not None and years is not None:
            try:
                new_emi = emi_calc(max(price - down, 1.0), rate, years)["emi"]
            except ValueError as exc:
                return self._bad(exc)
        income = self._setting("monthly_income")
        try:
            r = affordability(price, income=income, avg_spend=self._avg_spend(), savings=self._setting("liquid_savings"),
                              existing_emi=self._emis(), new_emi=new_emi, down_payment=down)
        except ValueError as exc:
            return self._bad(exc)
        head = {"yes": "Yes, you can afford it.", "stretch": "It's a stretch.", "no": "I wouldn't, not yet.",
                "unknown": "I can't judge it yet."}[r["verdict"]]
        text = f"{head} {self._m(price)}" + (f" financed at {self._m(new_emi)} a month" if r["financed"] else " in cash") + ". " + " ".join(r["reasons"])
        if r["wait_months"] is not None and r["wait_months"] > 0:
            text += f" Saving your spare income, you could pay cash with the cushion intact in about {math.ceil(r['wait_months'])} months."
        if r["verdict"] == "unknown":
            text += " Tell me your income, savings and monthly spending (set income, my savings are ..., log expenses)."
        return _reply(text + " This uses simple rules (a 6-month cushion, EMIs within 35% of income), not your full picture.", r, 0.82)

    def credit_card_cost(self, entities: dict) -> dict:
        """Show what paying only the minimum on a credit card costs.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        bal = _amt(entities, "amount", "balance", "outstanding")
        apr = _num(entities, "rate", "apr", "interest")
        if bal is None:
            return _reply("What is the outstanding balance, and the yearly interest rate on the card? "
                          "Add what you could pay a month to compare.", confidence=0.5)
        assumed = apr is None
        pay = _amt(entities, "pay", "payment", "monthly")
        try:
            r = card_minimum_only(bal, 40.0 if apr is None else apr, _num(entities, "min_pct") or 5.0, fixed_payment=pay)
        except ValueError as exc:
            return self._bad(exc)
        used = 40.0 if apr is None else apr
        if r["min_finished"]:
            y, m = divmod(r["min_months"], 12)
            text = (f"Paying only the minimum due on {self._m(bal)} at {used:g}% a year takes {y} years and {m} months and costs "
                    f"{self._m(r['min_interest'])} in interest, {r['min_interest'] / bal:.1f} times what you borrowed.")
        else:
            text = f"Paying only the minimum on {self._m(bal)} at {used:g}% would take over 100 years and cost more than {self._m(r['min_interest'])} in interest."
        text += f" The interest alone is about {self._m(r['monthly_interest'])} every month."
        if pay is not None:
            if r.get("fixed_never"):
                text += f" Paying {self._m(pay)} a month doesn't even cover the interest, so the balance would grow."
            else:
                saved = r["min_interest"] - r["fixed_interest"]
                text += (f" Paying {self._m(pay)} a month clears it in {r['fixed_months']} months for {self._m(r['fixed_interest'])} interest, "
                         f"saving {self._m(saved)}.")
        text += " Paying the full statement balance each month costs nothing in interest."
        if assumed:
            text += " I assumed 40% a year (3.3% a month); check your card's rate."
        return _reply(text + " Late fees and GST on interest are extra.", r, 0.85)

    # -- India calculators ------------------------------------------------------

    def fd_calc(self, entities: dict) -> dict:
        """Work out what a fixed deposit pays, before and after tax.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        years = _num(entities, "years")
        rate = _num(entities, "rate", "interest")
        monthly = _amt(entities, "monthly", "monthly_deposit")
        principal = _amt(entities, "amount", "principal", "deposit")
        kind = str(entities.get("kind") or entities.get("type") or "").lower()
        is_rd = monthly is not None or kind == "rd" or "recurring" in kind
        if rate is None or years is None or (principal is None and monthly is None):
            return _reply("What is the amount (or monthly deposit for an RD), the yearly interest rate and the years? "
                          "Add your tax slab to see the return after tax.", confidence=0.5)
        slab, infl = _num(entities, "slab", "tax_rate"), _num(entities, "inflation")
        slab_v, infl_v = 30.0 if slab is None else slab, 6.0 if infl is None else infl
        try:
            if is_rd:
                r = rd_maturity(monthly or principal, rate, years, slab_v, infl_v)
                text = (f"A recurring deposit of {self._m(monthly or principal)} a month for {years:g} years at {rate:g}% puts in {self._m(r['invested'])} "
                        f"and matures to about {self._m(r['maturity'])} ({self._m(r['interest'])} interest). After tax at {slab_v:g}% the interest is "
                        f"{self._m(r['post_tax_interest'])}, a yield of roughly {r['approx_post_tax_yield_pct']:.1f}% and "
                        f"{r['approx_real_yield_pct']:.1f}% after {infl_v:g}% inflation.")
            else:
                r = fd_maturity(principal, rate, years, slab_v, infl_v)
                text = (f"{self._m(principal)} in an FD at {rate:g}% for {years:g} years (compounded quarterly) matures to about {self._m(r['maturity'])}, "
                        f"{self._m(r['interest'])} of interest. After tax at {slab_v:g}% your effective yield falls from {r['effective_pct']:.2f}% to "
                        f"{r['post_tax_yield_pct']:.2f}% ({self._m(r['post_tax_maturity'])}), and after {infl_v:g}% inflation it is "
                        f"{r['real_yield_pct']:.2f}%. " + ("It keeps up with inflation." if r["beats_inflation"] else "That does not keep up with inflation."))
        except ValueError as exc:
            return self._bad(exc)
        if slab is None:
            text += " I assumed the 30% slab; say yours."
        return _reply(text + " Interest is taxed each year as it builds up, even before the FD matures; TDS applies above the bank's limit.", r, 0.86)

    @dated_reply
    def ctc_to_inhand(self, entities: dict) -> dict:
        """Work out what reaches your account from a yearly salary.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ctc = _amt(entities, "ctc", "salary", "amount")
        if ctc is None:
            return _reply("What is your annual CTC? Add 80C/80D deductions to compare the old regime.", confidence=0.5)
        basic_pct = _num(entities, "basic_pct", "basic")
        nps = _num(entities, "employer_nps", "nps")
        pt = _amt(entities, "professional_tax")
        try:
            r = ctc_to_inhand(ctc, basic_pct=40.0 if basic_pct is None else basic_pct, employer_nps_pct=nps or 0.0,
                              professional_tax=PT_DEFAULT if pt is None else pt, deductions=_amt(entities, "deductions") or 0.0)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"On a CTC of {self._m(ctc)} you'd take home about {self._m(r['monthly_inhand'])} a month ({r['share_of_ctc']:.0%} of CTC). "
                f"From the CTC, {self._m(r['employer_epf'])} goes to your employer's EPF share and {self._m(r['gratuity'])} to gratuity "
                f"(not paid monthly), your own EPF takes {self._m(r['employee_epf'])} a year, tax under the {r['regime']} regime is "
                f"{self._m(r['tax'])}, and professional tax {self._m(r['professional_tax'])}.")
        if basic_pct is None:
            text += " I assumed basic is 40% of CTC."
        if pt is None:
            text += " Professional tax varies by state; I used ₹2,500 a year."
        return _reply(text + " Your payslip is the truth: allowances, bonuses paid yearly and the EPF wage ceiling can change this.", r, 0.78)

    @dated_reply
    def gratuity(self, entities: dict) -> dict:
        """Work out what your employer owes you when you leave.

        Say, for example: "gratuity on a basic of 60000 after 12 years".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        basic = _amt(entities, "basic", "salary", "amount")
        years = _num(entities, "years")
        if basic is None or years is None:
            return _reply("What is your last monthly basic plus DA, and how many years have you worked there?", confidence=0.5)
        covered = _flag(entities, "covered")
        try:
            r = gratuity(basic, years, True if covered is None else covered)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Gratuity on {self._m(basic)} a month after {years:g} years ({r['years_counted']} counted) is about {self._m(r['amount'])}"
                f"; {self._m(r['exempt'])} of it is tax-free (the limit is ₹20 lakh).")
        if r["taxable"]:
            text += f" {self._m(r['taxable'])} above the limit is taxable."
        if not r["eligible"]:
            text += " You usually need 5 years of service to be paid (some employers pay from 4 years 240 days; death or disability is an exception)."
        if covered is None:
            text += " I assumed your employer is covered by the Gratuity Act."
        return _reply(text, r, 0.85)

    @dated_reply
    def epf_calc(self, entities: dict) -> dict:
        """Work out how much your provident fund grows to.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        basic = _amt(entities, "basic", "salary", "amount")
        years = _num(entities, "years")
        if years is None:
            age = _num(entities, "age") or self._setting("age")
            ret = _num(entities, "retirement_age") or self._setting("retirement_age") or 58.0
            if age and ret > age:
                years = ret - age
        if basic is None or years is None:
            return _reply("What is your monthly basic salary and for how many years will you contribute (or your age)?", confidence=0.5)
        rate, hike = _num(entities, "rate", "return"), _num(entities, "hike", "step")
        try:
            r = epf_projection(basic, years, EPF_DEFAULT_RATE if rate is None else rate, 7.0 if hike is None else hike)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Contributing for {years:g} years with a basic of {self._m(basic)} a month rising {7 if hike is None else hike:g}% a year "
                f"(to {self._m(r['final_basic'])}), your EPF grows to about {self._m(r['corpus'])} at {r['rate_pct']:g}%: "
                f"{self._m(r['employee'])} from you, {self._m(r['employer'])} from your employer and {self._m(r['interest'])} interest.")
        if rate is None:
            text += f" I used {EPF_DEFAULT_RATE:g}%, but the rate is set each year, so check the current one."
        return _reply(text + " The employer's 8.33% (up to a ₹15,000 wage) goes to the pension scheme, not here. Interest on your own contribution above "
                      "₹2.5 lakh a year is taxable.", r, 0.82)

    @dated_reply
    def advance_tax(self, entities: dict) -> dict:
        """Say when and how much advance tax is due.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        liability = _amt(entities, "tax", "liability", "amount")
        if liability is None:
            return _reply("What is your estimated tax for this financial year? Add the TDS already deducted.", confidence=0.5)
        today = self._today()
        try:
            r = advance_tax(liability, _amt(entities, "tds") or 0.0, today)
        except ValueError as exc:
            return self._bad(exc)
        if not r["required"]:
            return _reply(f"After TDS you'd owe {self._m(r['net'])}, under ₹10,000, so advance tax isn't required; pay it with your return.", r, 0.88)
        lines = [f"{x['due'].strftime('%d %b %Y')}: {self._m(x['amount'])} (total paid by then {self._m(x['cumulative'])})" + (" - past" if x["past"] else "")
                 for x in r["schedule"]]
        text = f"Net tax {self._m(r['net'])} is due in four instalments:\n" + "\n".join(lines)
        if r["next"]:
            text += f"\nNext: {self._m(r['next']['amount'])} by {r['next']['due'].strftime('%d %b %Y')}."
            if r["next"]["due"] != r["schedule"][-1]["due"] and any(x["past"] for x in r["schedule"]):
                text += " If you've missed earlier ones, pay the shortfall now; interest is 1% a month."
        return _reply(text + "\nSenior citizens with no business income don't pay advance tax; presumptive-scheme taxpayers pay it all by 15 March. "
                      "Check the dates on the tax portal.", r, 0.85)

    # -- your data ---------------------------------------------------------------

    def _complete_months(self, n: int) -> tuple[date, date]:
        """The first and last day of the latest whole months.

        Args:
            n (int): How many lives or courses to simulate.

        Returns:
            tuple[date, date]: In this order: ``start`` and ``end``.
        """
        first_this = self._today().replace(day=1)
        end = first_this
        start = first_this
        for _ in range(n):
            start = (start - timedelta(days=1)).replace(day=1)
        return start, end

    def suggest_budgets(self, entities: Optional[dict] = None) -> dict:
        """Suggest budgets from what you spent in the last three months.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        start, end = self._complete_months(3)
        try:
            rows = self.db.get_expenses_between(start.isoformat(), end.isoformat())
        except Exception:
            logger.exception("could not read expenses for budget suggestions")
            return _reply("I couldn't read your expenses just now.", confidence=0.3)
        if not rows:
            return _reply("I need at least a month of logged spending to suggest budgets.", confidence=0.6)
        first = min(str(r["logged_at"])[:7] for r in rows)
        months = max(1, min(3, (end.year - int(first[:4])) * 12 + end.month - int(first[5:7])))
        sugg = suggest_budgets(rows, months)
        if not sugg:
            return _reply("Nothing you spend in a category is big enough to need a budget yet.", confidence=0.6)
        existing = self.db.get_budgets()
        lines = [f"{s['category']}: spent about {self._m(s['average'])} a month, suggest {self._m(s['suggested'])}"
                 + (f" (you have {self._m(existing[s['category']])})" if s["category"] in existing else "") for s in sugg[:8]]
        text = f"From your last {months} month(s):\n" + "\n".join(lines)
        if str(entities and entities.get("apply") or "").lower() in ("true", "yes", "1"):
            for s in sugg[:8]:
                self.db.set_budget(s["category"], s["suggested"])
            text += f"\nI've set these {min(len(sugg), 8)} budgets."
        else:
            text += "\nSay 'apply suggested budgets' and I'll set them, or set any one yourself."
        return _reply(text + "\nNeeds get 5% room, wants a 10% trim; the rest is as you spent.", {"suggestions": sugg[:8]}, 0.85)

    def unusual_spending(self, entities: Optional[dict] = None) -> dict:
        """Find expenses that are far from your usual.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        today = self._today()
        recent_start = (today - timedelta(days=30)).isoformat()
        end = (today + timedelta(days=1)).isoformat()
        try:
            history = self.db.get_expenses_between("1970-01-01", recent_start)
            recent = self.db.get_expenses_between(recent_start, end)
        except Exception:
            logger.exception("could not read expenses for the unusual-spending check")
            return _reply("I couldn't read your expenses just now.", confidence=0.3)
        flags = unusual_spending(history, recent)
        if not flags:
            return _reply("Nothing in the last 30 days stands out against your usual spending (I need at least 5 earlier entries in a category to compare).",
                          {"flags": []}, 0.8)
        lines = [f"{f['when']}: {self._m(f['amount'])} on {f['category']}" + (f" ({f['description']})" if f["description"] else "")
                 + f", {f['times']:.1f} times your usual {self._m(f['usual'])}" for f in flags]
        return _reply("These stand out from the last 30 days:\n" + "\n".join(lines) + "\nOne-off purchases are normal; this just points them out.",
                      {"flags": flags}, 0.82)
