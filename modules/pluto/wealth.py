"""
modules/pluto/wealth.py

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
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Any, Callable, Iterable, Optional

from .fpwm import (
    CESS, EMI_INCOME_CAP, EMERGENCY_MONTHS, INCOME_MULTIPLE, MAX_RATE, _amt, _num, _rate_ok, _years_ok,
    emi as emi_calc, fv, goal_plan as goal_calc, indian_money, inflate, pmt_for_target, pv_annuity,
)
from .logging_config import get_logger
from .rules import RULES, dated_reply, pct as _pct
from .planning import MAX_AMOUNT, MAX_YEARS, QUIET_HOURS, _reply, monthly_spend_average, parse_amount

logger = get_logger(__name__)

MAX_MONTHS = 12 * MAX_YEARS
_CG, _DED, _SCH = RULES["capital_gains"], RULES["deductions"], RULES["schemes"]      # config/india_rules.yaml
LIMIT_80C = float(_DED["limit_80c"])                  # old regime only
LIMIT_NPS_1B = float(_DED["limit_nps_1b"])            # extra NPS deduction, old regime only
PPF_ANNUAL_CAP = float(_SCH["ppf"]["annual_cap"])
PPF_DEFAULT_RATE = float(_SCH["ppf"]["default_rate"])  # reset quarterly by the government: always say "check"
LTCG_EXEMPT = float(_CG["equity"]["ltcg_exemption"])
STCG_RATE, LTCG_RATE = float(_CG["equity"]["stcg_rate"]), float(_CG["equity"]["ltcg_rate"])
_EQUITY_LT_MONTHS = int(_CG["equity"]["long_term_months"])
_OTHER_LT_MONTHS = int(_CG["other"]["long_term_months"])
_OTHER_LTCG_RATE = float(_CG["other"]["ltcg_rate"])
_INDEXATION_RATE = float(_CG["indexation_rate"])
_DEBT_FUND_CUTOFF = _CG["debt_fund_cutoff"]
_HRA = _DED["hra"]
MAX_LOANS = 30
MAX_GOALS = 30


def _ok_money(v: Any, allow_zero: bool = False) -> bool:
    """Whether an amount is possible.

    Args:
        v (Any): The amount to check.
        allow_zero (bool): Whether 0 is a possible amount. Defaults to ``False``.

    Returns:
        bool: True if an amount is possible, otherwise False.
    """
    return isinstance(v, (int, float)) and math.isfinite(v) and (v >= 0 if allow_zero else v > 0) and v <= MAX_AMOUNT


# ---------------------------------------------------------------------------
# Growth
# ---------------------------------------------------------------------------

def cagr(start: float, end: float, years: float) -> dict:
    """Compound annual growth rate. Start must be positive; an end of zero is a 100% loss.

    Args:
        start (float): Start of the range.
        end (float): End of the range.
        years (float): Number of years.

    Returns:
        dict: A dictionary with ``cagr_pct``, ``total_return_pct``, ``years``, ``start`` and
            ``end``.

    Raises:
        ValueError: If ``not _years_ok(years)``.
    """
    if not (_ok_money(start) and _ok_money(end, allow_zero=True)):
        raise ValueError("amounts must be positive and sensible")
    if not _years_ok(years):
        raise ValueError(f"years must be between 0 and {MAX_YEARS}")
    rate = (end / start) ** (1 / years) - 1
    return {"cagr_pct": rate * 100, "total_return_pct": (end / start - 1) * 100, "years": years,
            "start": start, "end": end}


def doubling_time(rate_pct: float) -> dict:
    """Years to double: the rule of 72 and the exact figure.

    Args:
        rate_pct (float): The yearly rate in percent.

    Returns:
        dict: A dictionary with ``rate_pct``, ``rule_of_72`` and ``exact``.

    Raises:
        ValueError: If ``not (math.isfinite(rate_pct) and 0 < rate_pct <= MAX_RATE)``.
    """
    if not (math.isfinite(rate_pct) and 0 < rate_pct <= MAX_RATE):
        raise ValueError("rate must be above 0% and at most 60%")
    return {"rate_pct": rate_pct, "rule_of_72": 72 / rate_pct,
            "exact": math.log(2) / math.log(1 + rate_pct / 100)}


def step_up_sip(monthly: float, years: float, return_pct: float, step_pct: float) -> dict:
    """SIP raised by *step_pct* each year, against a flat SIP of the same starting size.

    Args:
        monthly (float): What you put aside each month.
        years (float): Number of years.
        return_pct (float): The return in a year, in percent.
        step_pct (float): How much more each year, in percent.

    Returns:
        dict: A dictionary with ``final``, ``invested``, ``gain``, ``last_monthly``, ``flat_final``,
            ``flat_invested``, ``extra_vs_flat`` and ``months``.

    Raises:
        ValueError: If ``n < 1``.
    """
    if not _ok_money(monthly):
        raise ValueError("SIP amount out of range")
    if not _years_ok(years):
        raise ValueError(f"years must be between 0 and {MAX_YEARS}")
    if not (_rate_ok(return_pct) and 0 <= step_pct <= 50):
        raise ValueError("return or step-up out of range")
    n = round(years * 12)
    if n < 1:
        raise ValueError("under a month")
    r = return_pct / 100 / 12
    bal = invested = 0.0
    last = monthly
    for m in range(n):
        last = monthly * (1 + step_pct / 100) ** (m // 12)
        bal = bal * (1 + r) + last
        invested += last
    flat = fv(r, n, monthly)
    return {"final": bal, "invested": invested, "gain": bal - invested, "last_monthly": last,
            "flat_final": flat, "flat_invested": monthly * n, "extra_vs_flat": bal - flat, "months": n}


def sip_vs_lumpsum(total: float, years: float, return_pct: float) -> dict:
    """The same *total* put in all at once today, or spread evenly month by month (the rest earns nothing).

    Args:
        total (float): The sum.
        years (float): Number of years.
        return_pct (float): The return in a year, in percent.

    Returns:
        dict: A dictionary with ``lump_final``, ``sip_final``, ``total``, ``months``,
            ``lump_advantage`` and ``lump_better``.

    Raises:
        ValueError: If ``not (_years_ok(years) and _rate_ok(return_pct))``.
    """
    if not _ok_money(total):
        raise ValueError("amount out of range")
    if not (_years_ok(years) and _rate_ok(return_pct)):
        raise ValueError("years or return out of range")
    n = max(1, round(years * 12))
    r = return_pct / 100 / 12
    lump = total * (1 + r) ** n
    sip = fv(r, n, total / n)
    return {"lump_final": lump, "sip_final": sip, "total": total, "months": n,
            "lump_advantage": lump - sip, "lump_better": lump >= sip}


# ---------------------------------------------------------------------------
# Drawdown
# ---------------------------------------------------------------------------

def swp(corpus: float, monthly_withdrawal: float, return_pct: float, years: float, step_pct: float = 0.0) -> dict:
    """Withdraw each month (rising by *step_pct* a year) from a corpus earning *return_pct*.

    Returns the month the money runs out (None if it lasts the whole horizon) and the balance left.

    Args:
        corpus (float): The money you have or need.
        monthly_withdrawal (float): What you take out each month.
        return_pct (float): The return in a year, in percent.
        years (float): Number of years.
        step_pct (float): How much more each year, in percent. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``ends_at_month``, ``balance``, ``total_withdrawn``, ``months``,
            ``lasts`` and ``first_year_rate``.

    Raises:
        ValueError: If ``not (_years_ok(years) and _rate_ok(return_pct) and (0 <= step_pct <...``.
    """
    if not (_ok_money(corpus) and _ok_money(monthly_withdrawal)):
        raise ValueError("amounts out of range")
    if not (_years_ok(years) and _rate_ok(return_pct) and 0 <= step_pct <= 30):
        raise ValueError("years, return or step-up out of range")
    r = return_pct / 100 / 12
    bal, total_out = corpus, 0.0
    out_month = None
    n = round(years * 12)
    for m in range(1, n + 1):
        w = monthly_withdrawal * (1 + step_pct / 100) ** ((m - 1) // 12)
        bal = bal * (1 + r)
        if bal < w - 1e-9:
            total_out += bal
            bal, out_month = 0.0, m
            break
        bal -= w
        total_out += w
    return {"ends_at_month": out_month, "balance": bal, "total_withdrawn": total_out, "months": n,
            "lasts": out_month is None, "first_year_rate": monthly_withdrawal * 12 / corpus}


# ---------------------------------------------------------------------------
# Debt
# ---------------------------------------------------------------------------

def amortize(balance: float, annual_rate_pct: float, payment: float, *, extra: float = 0.0,
             lump: float = 0.0, lump_month: int = 1, max_months: int = MAX_MONTHS) -> dict:
    """Month-by-month repayment. ``never`` is True when the loan is not cleared within *max_months*
    (the usual cause is a payment that does not cover the interest).

    Args:
        balance (float): What is still owed.
        annual_rate_pct (float): The interest per year in percent.
        payment (float): What is paid each month.
        extra (float): Anything else to keep with it. Defaults to ``0.0``.
        lump (float): What you pay in one sum. Defaults to ``0.0``.
        lump_month (int): In which month you pay it. Defaults to ``1``.
        max_months (int): ``never`` is True when the loan is not cleared within *max_months* (the usual cause
            is a payment that does not cover the interest). Defaults to ``MAX_MONTHS``.

    Returns:
        dict: A dictionary with ``months``, ``interest``, ``never`` and ``left``.
    """
    r = annual_rate_pct / 1200
    months, interest_total = 0, 0.0
    bal = balance
    while bal > 0.005 and months < max_months:
        months += 1
        if months == lump_month and lump:
            bal = max(0.0, bal - lump)
            if bal <= 0.005:
                break
        interest = bal * r
        bal += interest
        interest_total += interest
        bal -= min(payment + extra, bal)
    return {"months": months, "interest": interest_total, "never": bal > 0.005, "left": max(0.0, bal)}


def loan_balance(principal: float, annual_rate_pct: float, years: float, after_months: float) -> dict:
    """What is still owed on a loan after some months.

    Args:
        principal (float): What was borrowed.
        annual_rate_pct (float): The interest per year in percent.
        years (float): Number of years.
        after_months (float): How many months have been paid.

    Returns:
        dict: A dictionary with ``emi``, ``balance``, ``paid``, ``principal_paid``,
            ``interest_paid``, ``months_left`` and ``months``.

    Raises:
        ValueError: If ``not 0 <= k <= n``.
    """
    e = emi_calc(principal, annual_rate_pct, years)
    n = e["months"]
    k = int(after_months)
    if not (0 <= k <= n):
        raise ValueError(f"months must be between 0 and {n}")
    r = annual_rate_pct / 1200
    bal = principal if r == 0 else principal * ((1 + r) ** n - (1 + r) ** k) / ((1 + r) ** n - 1)
    if r == 0:
        bal = principal - e["emi"] * k
    paid = e["emi"] * k
    principal_paid = principal - bal
    return {"emi": e["emi"], "balance": max(0.0, bal), "paid": paid, "principal_paid": principal_paid,
            "interest_paid": paid - principal_paid, "months_left": n - k, "months": n}


def prepayment(principal: float, annual_rate_pct: float, years: float, *, extra_monthly: float = 0.0,
               lump: float = 0.0, lump_after: int = 1) -> dict:
    """What an extra monthly amount and/or a one-off lump sum saves on a loan you pay by EMI.

    Args:
        principal (float): What was borrowed.
        annual_rate_pct (float): The interest per year in percent.
        years (float): Number of years.
        extra_monthly (float): What you pay on top each month. Defaults to ``0.0``.
        lump (float): What you pay in one sum. Defaults to ``0.0``.
        lump_after (int): In which month you pay it. Defaults to ``1``.

    Returns:
        dict: A dictionary with ``emi``, ``base_months``, ``base_interest``, ``new_months``,
            ``new_interest``, ``months_saved`` and ``interest_saved``.

    Raises:
        ValueError: If ``base['never']``.
    """
    e = emi_calc(principal, annual_rate_pct, years)
    if extra_monthly < 0 or lump < 0 or not (math.isfinite(extra_monthly) and math.isfinite(lump)):
        raise ValueError("extra payments cannot be negative")
    if extra_monthly == 0 and lump == 0:
        raise ValueError("give an extra monthly amount or a lump sum")
    if lump >= principal:
        raise ValueError("a lump sum that large clears the loan outright")
    base = amortize(principal, annual_rate_pct, e["emi"])
    if base["never"]:
        raise ValueError("this loan is not repaid in time at that EMI")
    fast = amortize(principal, annual_rate_pct, e["emi"], extra=extra_monthly, lump=lump,
                    lump_month=max(1, int(lump_after)))
    return {"emi": e["emi"], "base_months": base["months"], "base_interest": base["interest"],
            "new_months": fast["months"], "new_interest": fast["interest"],
            "months_saved": base["months"] - fast["months"], "interest_saved": base["interest"] - fast["interest"]}


def debt_payoff(debts: list[dict], extra: float, strategy: str) -> dict:
    """Pay every loan's EMI, put *extra* (plus EMIs freed by cleared loans) on one target.

    ``avalanche`` targets the highest rate first, ``snowball`` the smallest balance first.

    Args:
        debts (list[dict]): The loans.
        extra (float): Anything else to keep with it.
        strategy (str): Which loan is paid first: the dearest or the smallest.

    Returns:
        dict: A dictionary with ``strategy``, ``months``, ``interest``, ``order`` and ``paid_off``.

    Raises:
        ValueError: If ``not debts``.
    """
    if strategy not in ("avalanche", "snowball"):
        raise ValueError("strategy must be avalanche or snowball")
    if not debts:
        raise ValueError("no debts")
    state = [{"name": d["name"], "bal": float(d["balance"]), "rate": float(d["annual_rate"]) / 1200,
              "emi": float(d["emi"])} for d in debts]
    budget = sum(s["emi"] for s in state) + max(0.0, extra)
    months, interest_total, order = 0, 0.0, []
    while any(s["bal"] > 0.005 for s in state) and months < MAX_MONTHS:
        months += 1
        for s in state:
            if s["bal"] > 0.005:
                i = s["bal"] * s["rate"]
                s["bal"] += i
                interest_total += i
        left = budget
        live = [s for s in state if s["bal"] > 0.005]
        for s in live:                                    # minimums first
            pay = min(s["emi"], s["bal"], left)
            s["bal"] -= pay
            left -= pay
        live = [s for s in state if s["bal"] > 0.005]
        live.sort(key=(lambda s: -s["rate"]) if strategy == "avalanche" else (lambda s: s["bal"]))
        for s in live:                                    # the rest, onto the target
            if left <= 0:
                break
            pay = min(s["bal"], left)
            s["bal"] -= pay
            left -= pay
        for s in state:
            if s["bal"] <= 0.005 and s["name"] not in order:
                order.append(s["name"])
    done = all(s["bal"] <= 0.005 for s in state)
    return {"strategy": strategy, "months": months if done else None, "interest": interest_total if done else None,
            "order": order, "paid_off": done}


# ---------------------------------------------------------------------------
# Tax
# ---------------------------------------------------------------------------

def hra_exemption(basic_annual: float, hra_annual: float, rent_annual: float, metro: bool) -> dict:
    """Old-regime HRA exemption: the least of HRA received, rent minus a share of basic, and a share of basic that depends on the city.

    Args:
        basic_annual (float): Your basic salary for the year.
        hra_annual (float): The rent allowance you get in a year.
        rent_annual (float): What you pay in rent in a year.
        metro (bool): Whether you live in one of the cities with the higher allowance.

    Returns:
        dict: A dictionary with ``exempt``, ``taxable_hra``, ``limiting`` and ``parts``.

    Raises:
        ValueError: If ``basic_annual <= 0``.
    """
    for v in (basic_annual, hra_annual, rent_annual):
        if not _ok_money(v, allow_zero=True):
            raise ValueError("an amount is out of range")
    if basic_annual <= 0:
        raise ValueError("basic salary must be positive")
    a = hra_annual
    rent_pct = float(_HRA["rent_less_pct_of_basic"])
    pct_of_basic = float(_HRA["metro_pct"] if metro else _HRA["non_metro_pct"])
    b = max(0.0, rent_annual - rent_pct / 100 * basic_annual)
    c = basic_annual * pct_of_basic / 100
    ex = min(a, b, c)
    which = ("HRA received", f"rent minus {rent_pct:g}% of basic", f"{pct_of_basic:g}% of basic")[(a, b, c).index(ex)]
    return {"exempt": ex, "taxable_hra": max(0.0, hra_annual - ex), "limiting": which,
            "parts": {"hra_received": a, "rent_less_10pct_basic": b, "pct_of_basic": c}}


def capital_gains_tax(stcg: float = 0.0, ltcg: float = 0.0) -> dict:
    """Listed equity and equity funds, FY 2026-27. A short-term loss may be set against long-term gains;
    a long-term loss only against long-term gains. Unused losses are carried forward (not modelled).

    Args:
        stcg (float): The short-term gain. Defaults to ``0.0``.
        ltcg (float): The long-term gain. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``stcg_after_setoff``, ``ltcg_after_setoff``, ``ltcg_taxable``,
            ``exemption_used``, ``tax``, ``cess``, ``total``, ``loss_carried_forward`` and
            ``exemption_unused``.

    Raises:
        ValueError: If ``not (math.isfinite(v) and abs(v) <= MAX_AMOUNT)``.
    """
    for v in (stcg, ltcg):
        if not (math.isfinite(v) and abs(v) <= MAX_AMOUNT):
            raise ValueError("an amount is out of range")
    st, lt = stcg, ltcg
    carried = 0.0
    if st < 0:
        lt += st
        st = 0.0
    if lt < 0:
        carried = -lt
        lt = 0.0
    taxable_lt = max(0.0, lt - LTCG_EXEMPT)
    base = st * STCG_RATE + taxable_lt * LTCG_RATE
    cess = base * CESS
    return {"stcg_after_setoff": st, "ltcg_after_setoff": lt, "ltcg_taxable": taxable_lt,
            "exemption_used": min(lt, LTCG_EXEMPT), "tax": base, "cess": cess, "total": base + cess,
            "loss_carried_forward": carried, "exemption_unused": max(0.0, LTCG_EXEMPT - lt)}


def tax_saving_headroom(used_80c: float, used_nps: float, marginal_rate_pct: float) -> dict:
    """Old regime: 80C up to 1.5 lakh and an extra 50,000 for NPS. Tax saved at the marginal slab plus cess.

    Args:
        used_80c (float): What you already put into tax-saving investments.
        used_nps (float): What you already paid into the pension.
        marginal_rate_pct (float): The highest tax rate that you pay, in percent.

    Returns:
        dict: A dictionary with ``room_80c``, ``room_nps``, ``used_80c``, ``used_nps``,
            ``tax_saved_if_filled`` and ``over_80c``.

    Raises:
        ValueError: If ``not 0 <= marginal_rate_pct <= 40``.
    """
    for v in (used_80c, used_nps):
        if not _ok_money(v, allow_zero=True):
            raise ValueError("an amount is out of range")
    if not (0 <= marginal_rate_pct <= 40):
        raise ValueError("tax rate out of range")
    room_80c = max(0.0, LIMIT_80C - used_80c)
    room_nps = max(0.0, LIMIT_NPS_1B - used_nps)
    eff = marginal_rate_pct / 100 * (1 + CESS)
    return {"room_80c": room_80c, "room_nps": room_nps, "used_80c": min(used_80c, LIMIT_80C),
            "used_nps": min(used_nps, LIMIT_NPS_1B), "tax_saved_if_filled": (room_80c + room_nps) * eff,
            "over_80c": max(0.0, used_80c - LIMIT_80C)}


# Cost Inflation Index by financial year (the year the FY starts in). FY 2026-27 is 384; check the notified table.
CII = {int(k): int(v) for k, v in _CG["cii"].items()}
_INDEXATION_CUTOFF = _CG["indexation_cutoff"]


def financial_year(d: date) -> int:
    """The year in which the financial year of a day began.

    Args:
        d (date): The day.

    Returns:
        int: The year in which the financial year of a day began.
    """
    return d.year if d.month >= 4 else d.year - 1


def capital_gains_other(kind: str, held_months: float, slab_pct: float, *, gain: Optional[float] = None,
                        cost: Optional[float] = None, sale: Optional[float] = None,
                        bought: Optional[date] = None, sale_fy: Optional[int] = None) -> dict:
    """Tax on debt funds, gold and property, FY 2026-27, resident individual. Surcharge not included.

    debt_fund  units bought on or after 1 Apr 2023 are taxed at your slab rate whatever the holding;
               older units held more than 24 months pay 12.5%, otherwise slab.
    gold       more than 24 months: 12.5%; otherwise slab. (Listed gold ETFs can use a shorter threshold.)
    property   more than 24 months: 12.5% without indexation; if acquired before 23 Jul 2024 you may instead pick 20%
               with indexation when cost, sale value and purchase date are given, and the lower tax is used.
               24 months or less: slab.

    Args:
        kind (str): Kind of item.
        held_months (float): How many months you held it.
        slab_pct (float): Your tax rate in percent.
        gain (Optional[float]): The profit you made. Optional.
        cost (Optional[float]): What you paid. Optional.
        sale (Optional[float]): What it was sold for. Optional.
        bought (Optional[date]): When it was bought. Optional.
        sale_fy (Optional[int]): The financial year of the sale. Optional.

    Returns:
        dict: A dictionary with ``kind``, ``gain``, ``long_term``, ``method``, ``rate_used``,
            ``taxable_gain``, ``tax``, ``cess``, ``total`` and ``note``.

    Raises:
        ValueError: If ``gain is None or not math.isfinite(gain) or abs(gain) > MAX_AMOUNT``.
    """
    if kind not in ("debt_fund", "gold", "property"):
        raise ValueError("kind must be debt_fund, gold or property")
    if not (math.isfinite(held_months) and 0 <= held_months <= 1200):
        raise ValueError("holding period out of range")
    if not (math.isfinite(slab_pct) and 0 <= slab_pct <= 40):
        raise ValueError("slab rate out of range")
    if cost is not None and sale is not None:
        if not (_ok_money(cost) and _ok_money(sale)):
            raise ValueError("cost or sale value out of range")
        gain = sale - cost
    if gain is None or not math.isfinite(gain) or abs(gain) > MAX_AMOUNT:
        raise ValueError("give the gain, or the cost and the sale value")
    long_term = held_months > _OTHER_LT_MONTHS
    note = ""
    if kind == "debt_fund":
        if bought is not None and bought >= _DEBT_FUND_CUTOFF:
            long_term, note = False, "units bought on or after 1 Apr 2023 are taxed at your slab rate"
        elif bought is None:
            long_term, note = False, "assumed bought on or after 1 Apr 2023, so taxed at your slab rate"
    if gain <= 0:
        return {"kind": kind, "gain": gain, "long_term": long_term, "rate_used": 0.0, "tax": 0.0, "cess": 0.0,
                "total": 0.0, "method": "loss", "note": "a loss pays no tax and can be set off against other gains of the same kind"}
    method, rate, taxable = "slab", slab_pct / 100, gain
    if long_term:
        rate = _OTHER_LTCG_RATE
        method = f"{_pct(rate)} without indexation"
        if (kind == "property" and bought is not None and bought < _INDEXATION_CUTOFF and cost is not None
                and sale is not None):
            fy_buy = max(2001, financial_year(bought))
            fy_sale = sale_fy or financial_year(date.today())
            if fy_buy in CII and fy_sale in CII:
                indexed_cost = cost * CII[fy_sale] / CII[fy_buy]
                alt_gain = max(0.0, sale - indexed_cost)
                if alt_gain * _INDEXATION_RATE < gain * _OTHER_LTCG_RATE:
                    method, rate, taxable = f"{_pct(_INDEXATION_RATE)} with indexation", _INDEXATION_RATE, alt_gain
                    note = f"indexed cost {indexed_cost:,.0f} (CII {CII[fy_buy]} to {CII[fy_sale]})"
    tax = taxable * rate
    cess = tax * CESS
    return {"kind": kind, "gain": gain, "long_term": long_term, "method": method, "rate_used": rate,
            "taxable_gain": taxable, "tax": tax, "cess": cess, "total": tax + cess, "note": note}


def esop_tax(shares: float, exercise_price: float, fmv_at_exercise: float, slab_pct: float, *,
             sale_price: Optional[float] = None, held_months: Optional[float] = None, listed: bool = True) -> dict:
    """Two taxes: the perquisite at exercise (fair value minus exercise price, taxed as salary at your slab) and,
    if you sell, the capital gain over the fair value on the exercise date. Surcharge not included.

    Args:
        shares (float): How many shares.
        exercise_price (float): What you pay your employer for a share.
        fmv_at_exercise (float): What a share was worth on that day.
        slab_pct (float): Your tax rate in percent.
        sale_price (Optional[float]): What it was sold for. Optional.
        held_months (Optional[float]): How many months you held it. Optional.
        listed (bool): Whether the shares are traded at a stock exchange. Defaults to ``True``.

    Returns:
        dict: A dictionary with ``perquisite``, ``perquisite_tax``, ``cost_to_exercise``,
            ``cash_needed_to_exercise`` and ``sold``.

    Raises:
        ValueError: If ``not _ok_money(sale_price) or held_months is None or (not (math.isfi...``.
    """
    if not (math.isfinite(shares) and 0 < shares <= 1e9):
        raise ValueError("shares out of range")
    if not (_ok_money(exercise_price, allow_zero=True) and _ok_money(fmv_at_exercise)):
        raise ValueError("price out of range")
    if not (math.isfinite(slab_pct) and 0 <= slab_pct <= 40):
        raise ValueError("slab rate out of range")
    perq = max(0.0, shares * (fmv_at_exercise - exercise_price))
    perq_tax = perq * slab_pct / 100 * (1 + CESS)
    cost_to_exercise = shares * exercise_price
    out: dict[str, Any] = {"perquisite": perq, "perquisite_tax": perq_tax, "cost_to_exercise": cost_to_exercise,
                           "cash_needed_to_exercise": cost_to_exercise + perq_tax, "sold": sale_price is not None}
    if sale_price is None:
        return out
    if not _ok_money(sale_price) or held_months is None or not (math.isfinite(held_months) and 0 <= held_months <= 600):
        raise ValueError("a sale needs a sale price and the months held after exercise")
    gain = shares * (sale_price - fmv_at_exercise)
    long_term = held_months > (_EQUITY_LT_MONTHS if listed else _OTHER_LT_MONTHS)
    if gain <= 0:
        cg_tax, rate_note = 0.0, "no gain over the exercise-day value, so no capital gains tax"
    elif listed:
        cg_tax = (max(0.0, gain - LTCG_EXEMPT) * LTCG_RATE if long_term else gain * STCG_RATE) * (1 + CESS)
        rate_note = f"{_pct(LTCG_RATE)} above the {indian_money(LTCG_EXEMPT)} exemption" if long_term else _pct(STCG_RATE)
    else:
        cg_tax = gain * (LTCG_RATE if long_term else slab_pct / 100) * (1 + CESS)
        rate_note = _pct(_OTHER_LTCG_RATE) if long_term else "your slab rate"
    proceeds = shares * sale_price
    out.update({"gain": gain, "long_term": long_term, "cg_tax": cg_tax, "cg_rate_note": rate_note,
                "proceeds": proceeds, "total_tax": perq_tax + cg_tax,
                "net_in_hand": proceeds - cost_to_exercise - perq_tax - cg_tax})
    return out


_DATE_PATTERNS = (
    r"\d{4}-\d{2}-\d{2}", r"\d{1,2}/\d{1,2}/\d{4}", r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}",
    r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}",
)
_FLOW_RE = re.compile(
    r"(?P<sign>[-\u2212(]?)\s*[₹$]?\s*(?P<amt>\d[\d,]*(?:\.\d+)?\s*(?:lakhs?|lacs?|crores?|cr|k)?)\s*\)?\s*"
    r"(?:on|at|@|dated|:|-)?\s*(?P<date>" + "|".join(_DATE_PATTERNS) + r")", re.I)


def _parse_date(text: str) -> Optional[date]:
    """Read a date in one of the usual forms.

    Args:
        text (str): The text to work on.

    Returns:
        Optional[date]: The parsed date.
    """
    text = text.strip().replace(",", " ")
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
        try:
            return datetime.strptime(re.sub(r"\s+", " ", text), fmt).date()
        except ValueError:
            continue
    return None


def parse_cashflows(raw: Any) -> tuple[list[tuple[date, float]], bool]:
    """Dated amounts from text such as ``-10000 on 2024-01-01, -10000 on 2024-06-01, 25000 on 2025-01-01``.

    A leading minus (or brackets) marks money you put in. If no amount has a sign, every flow except the latest is
    treated as money put in and the latest as the value you got back; the second return value is True when that
    guess was used. Returns ([], False) when nothing parses.

    Args:
        raw (Any): The value as you said it.

    Returns:
        tuple[list[tuple[date, float]], bool]: The parsed cashflows.
    """
    text = str(raw or "")
    flows: list[tuple[date, float, bool]] = []
    for m in _FLOW_RE.finditer(text):
        amt = parse_amount(m.group("amt").replace(" ", " "))
        d = _parse_date(m.group("date"))
        if amt is None or d is None:
            continue
        neg = bool(m.group("sign"))
        flows.append((d, -amt if neg else amt, neg))
        if len(flows) > 500:
            break
    if not flows:
        return [], False
    guessed = not any(neg for _, _, neg in flows)
    out = [(d, a) for d, a, _ in flows]
    if guessed:
        last = max(range(len(out)), key=lambda i: out[i][0])
        out = [(d, a if i == last else -a) for i, (d, a) in enumerate(out)]
    return out, guessed


def xirr(flows: list[tuple[date, float]]) -> dict:
    """Annualised return of dated cash flows (money in negative, money out positive), actual days / 365.

    Args:
        flows (list[tuple[date, float]]): The payments with their dates; money you paid in is
            negative.

    Returns:
        dict: A dictionary with ``xirr_pct``, ``put_in``, ``received``, ``gain``, ``days`` and
            ``flows``.

    Raises:
        ValueError: If ``f(hi) * flo > 0``.
    """
    if len(flows) < 2 or len(flows) > 500:
        raise ValueError("need between 2 and 500 dated cash flows")
    if not (any(a < 0 for _, a in flows) and any(a > 0 for _, a in flows)):
        raise ValueError("need at least one amount put in and one amount received")
    if any(not math.isfinite(a) for _, a in flows):
        raise ValueError("an amount is not a number")
    d0 = min(d for d, _ in flows)
    t = [((d - d0).days / 365.0, a) for d, a in flows]
    if max(x for x, _ in t) <= 0:
        raise ValueError("the cash flows all fall on one day")

    def f(r: float) -> float:
        """The present value of all payments at a rate.

        Args:
            r (float): The yearly return to try.

        Returns:
            float: The present value of all payments at a rate.
        """
        return sum(a / (1 + r) ** x for x, a in t)

    lo, hi = -0.9999, 1.0
    flo = f(lo)
    while f(hi) * flo > 0 and hi < 1e6:
        hi *= 2
    if f(hi) * flo > 0:
        raise ValueError("the annualised return is too extreme to be meaningful (over 100,000,000%), "
                         "which usually means the period is very short")
    for _ in range(300):                                   # bisection: slow but cannot fail to converge
        mid = (lo + hi) / 2
        fm = f(mid)
        if abs(fm) < 1e-9 or hi - lo < 1e-12:
            break
        if fm * flo > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    rate = (lo + hi) / 2
    put_in = -sum(a for _, a in flows if a < 0)
    got = sum(a for _, a in flows if a > 0)
    return {"xirr_pct": rate * 100, "put_in": put_in, "received": got, "gain": got - put_in,
            "days": max(d for d, _ in flows).toordinal() - d0.toordinal(), "flows": len(flows)}


# ---------------------------------------------------------------------------
# Schemes
# ---------------------------------------------------------------------------

def ppf(annual_deposit: float, years: float = 15, rate_pct: float = PPF_DEFAULT_RATE) -> dict:
    """Deposits at the start of each year, interest compounded yearly. Deposits above 1.5 lakh a year earn nothing.

    Args:
        annual_deposit (float): What is paid in each year.
        years (float): Number of years. Defaults to ``15``.
        rate_pct (float): The yearly rate in percent. Defaults to ``PPF_DEFAULT_RATE``.

    Returns:
        dict: A dictionary with ``deposit_used``, ``capped``, ``years``, ``rate_pct``, ``invested``,
            ``maturity`` and ``interest``.

    Raises:
        ValueError: If ``not (math.isfinite(years) and 1 <= years <= 50 and _rate_ok(rate_pc...``.
    """
    if not _ok_money(annual_deposit):
        raise ValueError("deposit out of range")
    if not (math.isfinite(years) and 1 <= years <= 50 and _rate_ok(rate_pct, lo=0)):
        raise ValueError("years or rate out of range")
    used = min(annual_deposit, PPF_ANNUAL_CAP)
    n = int(round(years))
    r = rate_pct / 100
    maturity = used * (((1 + r) ** n - 1) / r) * (1 + r) if r else used * n
    return {"deposit_used": used, "capped": annual_deposit > PPF_ANNUAL_CAP, "years": n, "rate_pct": rate_pct,
            "invested": used * n, "maturity": maturity, "interest": maturity - used * n}


def nps(monthly: float, years: float, return_pct: float = 10.0, annuity_pct: float = 40.0,
        annuity_rate_pct: float = 6.0) -> dict:
    """Corpus at exit, the lump sum and a monthly pension from the annuity part. Assumes constant returns.

    Args:
        monthly (float): What you put aside each month.
        years (float): Number of years.
        return_pct (float): The return in a year, in percent. Defaults to ``10.0``.
        annuity_pct (float): The share of the pension that buys a monthly income, in percent.
            Defaults to ``40.0``.
        annuity_rate_pct (float): The yearly income from that share, in percent. Defaults to
            ``6.0``.

    Returns:
        dict: A dictionary with ``corpus``, ``invested``, ``lump_sum``, ``annuity_corpus``,
            ``monthly_pension``, ``annuity_pct``, ``return_pct`` and ``annuity_rate_pct``.

    Raises:
        ValueError: If ``not 0 <= annuity_pct <= 100``.
    """
    if not _ok_money(monthly):
        raise ValueError("contribution out of range")
    if not (_years_ok(years) and _rate_ok(return_pct, lo=0) and _rate_ok(annuity_rate_pct, lo=0)):
        raise ValueError("years or rates out of range")
    if not 0 <= annuity_pct <= 100:
        raise ValueError("annuity share must be 0 to 100%")
    n = round(years * 12)
    corpus = fv(return_pct / 100 / 12, n, monthly)
    ann = corpus * annuity_pct / 100
    return {"corpus": corpus, "invested": monthly * n, "lump_sum": corpus - ann, "annuity_corpus": ann,
            "monthly_pension": ann * annuity_rate_pct / 100 / 12, "annuity_pct": annuity_pct,
            "return_pct": return_pct, "annuity_rate_pct": annuity_rate_pct}


# ---------------------------------------------------------------------------
# Property
# ---------------------------------------------------------------------------

def rent_vs_buy(price: float, rent_monthly: float, years: float, *, down_pct: float = 20.0,
                loan_rate_pct: float = 8.5, loan_years: float = 20, rent_rise_pct: float = 5.0,
                appreciation_pct: float = 5.0, upkeep_pct: float = 1.0, invest_pct: float = 10.0,
                buying_costs_pct: float = 0.0, selling_costs_pct: float = 0.0) -> dict:
    """Net wealth after *years* if you buy, against renting and investing what you would have put into the house.

    Each month the cheaper option invests the difference at *invest_pct*. Upkeep covers society charges,
    property tax and repairs as a share of the price each year. Stamp duty and brokerage go in *buying_costs_pct*
    (default 0, so leaving it out favours buying).

    Args:
        price (float): What it costs.
        rent_monthly (float): What the rent is in a month.
        years (float): How many years.
        down_pct (float): What you pay at once, in percent of the price. Defaults to ``20.0``.
        loan_rate_pct (float): The loan's yearly interest in percent. Defaults to ``8.5``.
        loan_years (float): How many years the loan runs. Defaults to ``20``.
        rent_rise_pct (float): How much the rent rises in a year, in percent. Defaults to ``5.0``.
        appreciation_pct (float): How much the property gains in a year, in percent. Defaults to
            ``5.0``.
        upkeep_pct (float): What the upkeep costs in a year, in percent of the price. Defaults to
            ``1.0``.
        invest_pct (float): Each month the cheaper option invests the difference at *invest_pct*. Defaults to
            ``10.0``.
        buying_costs_pct (float): Stamp duty and brokerage go in *buying_costs_pct* (default 0, so leaving it
            out favours buying).
        selling_costs_pct (float): What selling costs, in percent of the price. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``buy_wealth``, ``rent_wealth``, ``house_value``, ``loan_left``,
            ``emi``, ``difference``, ``buy_wins``, ``first_year_rent``, ``first_year_buy_outgo`` and
            ``rental_yield_pct``.

    Raises:
        ValueError: If ``not (math.isfinite(p) and lo <= p <= hi)``.
    """
    if not (_ok_money(price) and _ok_money(rent_monthly)):
        raise ValueError("price or rent out of range")
    if not (_years_ok(years) and _years_ok(loan_years)):
        raise ValueError("years out of range")
    for p, lo, hi in ((down_pct, 0, 100), (loan_rate_pct, 0, MAX_RATE), (rent_rise_pct, -10, MAX_RATE),
                      (appreciation_pct, -20, MAX_RATE), (upkeep_pct, 0, 20), (invest_pct, -20, MAX_RATE),
                      (buying_costs_pct, 0, 30), (selling_costs_pct, 0, 30)):
        if not (math.isfinite(p) and lo <= p <= hi):
            raise ValueError("a percentage is out of range")
    down = price * down_pct / 100
    loan = price - down
    n_loan = round(loan_years * 12)
    pay = emi_calc(loan, loan_rate_pct, loan_years)["emi"] if loan > 0 else 0.0
    ri = invest_pct / 100 / 12
    renter = down + price * buying_costs_pct / 100
    buyer = 0.0
    n = round(years * 12)
    lr = loan_rate_pct / 1200
    bal = loan
    for m in range(1, n + 1):
        rent = rent_monthly * (1 + rent_rise_pct / 100) ** ((m - 1) // 12)
        out_buy = (pay if m <= n_loan else 0.0) + price * upkeep_pct / 100 / 12
        if m <= n_loan and bal > 0:
            bal = max(0.0, bal * (1 + lr) - pay)
        renter *= 1 + ri
        buyer *= 1 + ri
        diff = out_buy - rent
        if diff > 0:
            renter += diff
        else:
            buyer += -diff
    value = price * (1 + appreciation_pct / 100) ** years
    buy_wealth = value * (1 - selling_costs_pct / 100) - bal + buyer
    return {"buy_wealth": buy_wealth, "rent_wealth": renter, "house_value": value, "loan_left": bal,
            "emi": pay, "difference": buy_wealth - renter, "buy_wins": buy_wealth > renter,
            "first_year_rent": rent_monthly * 12, "first_year_buy_outgo": (pay + price * upkeep_pct / 100 / 12) * 12,
            "rental_yield_pct": rent_monthly * 12 / price * 100}


def property_cost(price: float, stamp_pct: float = 0.0, registration_pct: float = 0.0,
                  brokerage_pct: float = 0.0, other: float = 0.0, rent_monthly: float = 0.0) -> dict:
    """Add up what buying a home costs beyond its price.

    Args:
        price (float): What it costs.
        stamp_pct (float): What the stamp duty costs, in percent of the price. Defaults to ``0.0``.
        registration_pct (float): What registering costs, in percent of the price. Defaults to
            ``0.0``.
        brokerage_pct (float): The agent's share in percent. Defaults to ``0.0``.
        other (float): The object to compare with. Defaults to ``0.0``.
        rent_monthly (float): What the rent is in a month. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``price``, ``extras``, ``total``, ``extras_pct``,
            ``gross_yield_pct`` and ``yield_on_total_pct``.

    Raises:
        ValueError: If ``not _ok_money(other, allow_zero=True) or not _ok_money(rent_monthly...``.
    """
    if not _ok_money(price):
        raise ValueError("price out of range")
    for p in (stamp_pct, registration_pct, brokerage_pct):
        if not (math.isfinite(p) and 0 <= p <= 30):
            raise ValueError("a percentage is out of range")
    if not _ok_money(other, allow_zero=True) or not _ok_money(rent_monthly, allow_zero=True):
        raise ValueError("an amount is out of range")
    extras = price * (stamp_pct + registration_pct + brokerage_pct) / 100 + other
    return {"price": price, "extras": extras, "total": price + extras, "extras_pct": extras / price * 100,
            "gross_yield_pct": rent_monthly * 12 / price * 100 if rent_monthly else None,
            "yield_on_total_pct": rent_monthly * 12 / (price + extras) * 100 if rent_monthly else None}


# ---------------------------------------------------------------------------
# Risk profile, budget rule
# ---------------------------------------------------------------------------

_REACTIONS = (("buy", 90), ("invest more", 90), ("hold", 65), ("wait", 65), ("nothing", 65),
              ("reduce", 35), ("some", 35), ("part", 35), ("sell", 10), ("panic", 10), ("exit", 10))
_ALLOCATIONS = {
    "conservative": {"equity": 20, "debt": 60, "gold": 10, "cash": 10},
    "moderate": {"equity": 50, "debt": 30, "gold": 10, "cash": 10},
    "aggressive": {"equity": 75, "debt": 10, "gold": 10, "cash": 5},
}


def parse_reaction(raw: Any) -> Optional[int]:
    """Read how you would react to a fall in the market.

    Args:
        raw (Any): The value as you said it.

    Returns:
        Optional[int]: The parsed reaction.
    """
    text = str(raw or "").lower()
    for key, score in _REACTIONS:
        if key in text:
            return score
    return None


def parse_stability(raw: Any) -> Optional[bool]:
    """Read whether your income is steady.

    Args:
        raw (Any): The value as you said it.

    Returns:
        Optional[bool]: The parsed stability.
    """
    text = str(raw or "").lower()
    if any(w in text for w in ("variable", "irregular", "business", "freelanc", "uncertain", "commission")):
        return False
    if any(w in text for w in ("stable", "salar", "fixed", "secure", "government", "regular")):
        return True
    return None


def risk_profile(age: float, horizon_years: float, dependents: int, stable_income: bool, reaction_score: int) -> dict:
    """Capacity (can you afford a loss) and tolerance (can you stomach it); the lower of the two decides.

    Args:
        age (float): Your age in years.
        horizon_years (float): In how many years you need the money.
        dependents (int): How many people live on your income.
        stable_income (bool): Whether your income is steady.
        reaction_score (int): How calmly you take losses.

    Returns:
        dict: A dictionary with ``capacity``, ``tolerance``, ``score``, ``label``, ``limited_by``
            and ``allocation``.

    Raises:
        ValueError: If ``not (10 <= age <= 100 and 0 < horizon_years <= MAX_YEARS and (0 <= ...``.
    """
    if not (10 <= age <= 100 and 0 < horizon_years <= MAX_YEARS and 0 <= dependents <= 20):
        raise ValueError("age, horizon or dependents out of range")
    age_pts = 30 if age < 30 else 25 if age < 45 else 15 if age < 55 else 5
    hz_pts = 30 if horizon_years > 10 else 20 if horizon_years >= 5 else 5
    dep_pts = 20 if dependents == 0 else 12 if dependents <= 2 else 5
    inc_pts = 20 if stable_income else 8
    capacity = age_pts + hz_pts + dep_pts + inc_pts
    tolerance = reaction_score
    score = min(capacity, tolerance)
    label = "conservative" if score < 35 else "moderate" if score <= 65 else "aggressive"
    return {"capacity": capacity, "tolerance": tolerance, "score": score, "label": label,
            "limited_by": "capacity" if capacity < tolerance else "tolerance" if tolerance < capacity else "both",
            "allocation": dict(_ALLOCATIONS[label])}


_NEEDS = ("rent", "emi", "loan", "grocer", "utilit", "electric", "water", "gas bill", "insur", "medic", "health",
          "pharm", "school", "tuition", "fuel", "petrol", "diesel", "transport", "commute", "metro", "bus",
          "maintenance", "mortgage", "phone", "internet", "broadband", "wifi", "childcare", "bills")
_WANTS = ("dining", "restaurant", "cafe", "coffee", "zomato", "swiggy", "delivery", "entertain", "movie", "netflix",
          "spotify", "subscription", "shopping", "clothes", "fashion", "gadget", "travel", "holiday", "vacation",
          "hobby", "gaming", "game", "alcohol", "bar", "party", "gift", "salon", "luxury", "streaming")


def classify_spend(category: str, description: str = "") -> str:
    """Sort an expense into needs, wants or savings.

    Args:
        category (str): Category name.
        description (str): What the money was spent on. Defaults to ``''``.

    Returns:
        str: The group it belongs to.
    """
    text = f"{category} {description}".lower()
    if any(k in text for k in _NEEDS):
        return "needs"
    if any(k in text for k in _WANTS):
        return "wants"
    return "unsorted"


def budget_rule(income: float, rows: Iterable[dict]) -> dict:
    """50/30/20 on one month's logged spending. Whatever isn't spent counts as savings.

    Args:
        income (float): What you earn in a month.
        rows (Iterable[dict]): Database rows.

    Returns:
        dict: A dictionary with ``income``, ``spent``, ``amounts``, ``share``, ``unsorted_top`` and
            ``overspent``.

    Raises:
        ValueError: If ``not _ok_money(income)``.
    """
    if not _ok_money(income):
        raise ValueError("income out of range")
    t = {"needs": 0.0, "wants": 0.0, "unsorted": 0.0}
    biggest: dict[str, float] = {}
    for r in rows:
        amt = float(r.get("amount") or 0)
        if amt <= 0:
            continue
        k = classify_spend(str(r.get("category") or ""), str(r.get("description") or ""))
        t[k] += amt
        if k == "unsorted":
            c = str(r.get("category") or "other")
            biggest[c] = biggest.get(c, 0.0) + amt
    spent = sum(t.values())
    savings = income - spent
    share = {"needs": t["needs"] / income, "wants": t["wants"] / income,
             "unsorted": t["unsorted"] / income, "savings": savings / income}
    return {"income": income, "spent": spent, "amounts": {**t, "savings": savings}, "share": share,
            "unsorted_top": sorted(biggest.items(), key=lambda kv: -kv[1])[:3],
            "overspent": spent > income}


# ---------------------------------------------------------------------------
# Valuation ratios
# ---------------------------------------------------------------------------

def valuation_ratios(price: float, eps: Optional[float] = None, book_value: Optional[float] = None,
                     dividend: Optional[float] = None, net_income: Optional[float] = None,
                     equity: Optional[float] = None, earnings_growth_pct: Optional[float] = None) -> dict:
    """Work out price ratios of a share.

    Args:
        price (float): The price of a share.
        eps (Optional[float]): The profit for each share. Optional.
        book_value (Optional[float]): What the company is worth on paper for each share. Optional.
        dividend (Optional[float]): What a share pays out in a year. Optional.
        net_income (Optional[float]): The company's profit after tax. Optional.
        equity (Optional[float]): What belongs to the shareholders. Optional.
        earnings_growth_pct (Optional[float]): How fast the profit grows, in percent. Optional.

    Returns:
        dict: A dictionary with ``price``.

    Raises:
        ValueError: If ``not _ok_money(price)``.
    """
    if not _ok_money(price):
        raise ValueError("price out of range")
    out: dict[str, Any] = {"price": price}
    if eps:
        out["pe"] = price / eps if eps > 0 else None
        out["earnings_yield_pct"] = eps / price * 100
        if dividend is not None and eps > 0:
            out["payout_pct"] = dividend / eps * 100
        if earnings_growth_pct and out["pe"] and earnings_growth_pct > 0:
            out["peg"] = out["pe"] / earnings_growth_pct
    if book_value:
        out["pb"] = price / book_value if book_value > 0 else None
    if dividend is not None:
        out["dividend_yield_pct"] = dividend / price * 100
    if net_income is not None and equity:
        out["roe_pct"] = net_income / equity * 100 if equity > 0 else None
    return out


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------

def goal_requirement(g: dict, today: date) -> dict:
    """Cost at the due date and the monthly SIP still needed.

    The target is in the money of the day the goal was added, so it is inflated over the whole
    span from then to the due date, and the SIP covers only the time left.

    Args:
        g (dict): The savings goal.
        today (date): Today's date (injectable for tests).

    Returns:
        dict: A dictionary with ``future_cost``, ``sip``, ``left_years``, ``due`` and ``progress``.
    """
    due = date.fromisoformat(g["due_date"])
    try:
        created = date.fromisoformat(str(g.get("created_at") or today.isoformat())[:10])
    except ValueError:
        created = today
    left = (due - today).days / 365.25
    total = max((due - created).days / 365.25, 0.0)
    future = g["target_today"] * (1 + g["inflation"] / 100) ** total
    months = round(left * 12)
    sip = pmt_for_target(g["return_pct"] / 1200, months, future, g["saved"]) if months >= 1 else 0.0
    return {"future_cost": future, "sip": sip, "left_years": left, "due": due,
            "progress": min(1.0, g["saved"] / future) if future else 0.0}


def review_findings(f: dict) -> list[dict]:
    """Rule-based scorecard from whatever facts are known; each finding has a priority (1 = act first).

    Args:
        f (dict): Open file handle.

    Returns:
        list[dict]: The entries, each a ``dict``.
    """
    out: list[dict] = []
    inc, spend = f.get("income"), f.get("avg_spend")
    if f.get("savings") is not None and spend:
        m = f["savings"] / spend
        if m < EMERGENCY_MONTHS[0]:
            out.append({"priority": 1, "area": "emergency fund", "ok": False,
                        "text": f"Savings cover {m:.1f} months of spending; build towards {EMERGENCY_MONTHS[0]} to {EMERGENCY_MONTHS[1]}."})
        else:
            out.append({"priority": 9, "area": "emergency fund", "ok": True, "text": f"Savings cover {m:.1f} months."})
    else:
        out.append({"priority": 5, "area": "emergency fund", "ok": None,
                    "text": "Unknown. Tell me your liquid savings."})
    if inc and f.get("emi") is not None:
        share = f["emi"] / inc
        if share > EMI_INCOME_CAP:
            out.append({"priority": 2, "area": "debt", "ok": False,
                        "text": f"EMIs take {share:.0%} of income, above the 35% guideline."})
        elif f.get("owed") and f["owed"] > (own := (f.get("savings") or 0) + (f.get("invested") or 0)):
            out.append({"priority": 4, "area": "debt", "ok": False,
                        "text": f"You owe {indian_money(f['owed'])}, more than the {indian_money(own)} of savings and investments I know of. The EMIs, {share:.0%} of income, are bearable; tell me what you own besides (my other assets are ...)."})
        else:
            out.append({"priority": 9, "area": "debt", "ok": True, "text": f"EMIs take {share:.0%} of income."})
    if inc and f.get("life_cover") is not None:
        low = inc * 12 * INCOME_MULTIPLE[0]
        if f["life_cover"] < low:
            out.append({"priority": 3, "area": "insurance", "ok": False,
                        "text": f"Life cover is {indian_money(f['life_cover'])}; 10x income is {indian_money(low)}."})
        else:
            out.append({"priority": 9, "area": "insurance", "ok": True, "text": "Life cover is at least 10x income."})
    elif inc:
        out.append({"priority": 5, "area": "insurance", "ok": None, "text": "Unknown. Tell me your life cover."})
    if inc and spend:
        rate = (inc - spend) / inc
        if rate < 0.20:
            out.append({"priority": 4, "area": "savings rate", "ok": False,
                        "text": f"You keep {max(rate, 0):.0%} of income; 20% or more is the usual target."})
        else:
            out.append({"priority": 9, "area": "savings rate", "ok": True, "text": f"You keep {rate:.0%} of income."})
    if f.get("goal_sip") and inc and spend:
        room = inc - spend
        if f["goal_sip"] > max(room, 0):
            out.append({"priority": 4, "area": "goals", "ok": False,
                        "text": f"Your goals need {indian_money(f['goal_sip'])} a month; you have about {indian_money(max(room, 0))} spare."})
        else:
            out.append({"priority": 9, "area": "goals", "ok": True,
                        "text": f"Your goals need {indian_money(f['goal_sip'])} a month, within your spare income."})
    if f.get("invested") is not None and f["invested"] <= 0:
        out.append({"priority": 6, "area": "investing", "ok": False, "text": "No investments logged yet."})
    return sorted(out, key=lambda x: x["priority"])


# ---------------------------------------------------------------------------
# Reinvestment relief (sections 54 / 54F / 54EC; 82 / 86 / 85 in the Income-tax Act 2025) and loss set-off
# ---------------------------------------------------------------------------

_RE = RULES["reinvestment"]                     # config/india_rules.yaml
HOUSE_RELIEF_CAP = float(_RE["house_cap"])
BONDS_CAP = float(_RE["bonds_cap"])
LOSS_CARRY_YEARS = int(RULES["losses"]["carry_forward_years"])
RELIEF_ASSETS = ("house", "land_building", "other")


def add_months(d: date, months: int) -> date:
    """Same day *months* later, clamped to the month's last day (31 Aug + 6 months -> 28/29 Feb).

    Args:
        d (date): The day.
        months (int): How many months.

    Returns:
        date: Same day *months* later, clamped to the month's last day (31 Aug + 6 months -> 28/29
            Feb).
    """
    import calendar
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def reinvestment_relief(ltcg: float, asset: str, *, net_sale: Optional[float] = None, new_house: float = 0.0,
                        bonds: float = 0.0, sold_on: Optional[date] = None) -> dict:
    """How much of a long-term gain is exempt if it is reinvested.

    asset: "house" (a residential house: section 54 on the gain), "land_building" (other land or building: 54F on the
    net sale proceeds) or "other" (shares, gold, funds...: 54F). 54EC bonds apply to land and buildings only, houses
    included. 54/54F count the new house up to the cap; 54F exempts gain x (invested / net sale proceeds).

    Args:
        ltcg (float): The long-term gain.
        asset (str): "house" (a residential house: section 54 on the gain), "land_building" (other land or
            building: 54F on the.
        net_sale (Optional[float]): What the sale brought after costs. Optional.
        new_house (float): What the new home costs. Defaults to ``0.0``.
        bonds (float): How much of the gain goes into the special bonds. Defaults to ``0.0``.
        sold_on (Optional[date]): When it was sold. Optional.

    Returns:
        dict: A dictionary; the first of its keys are ``ltcg``, ``asset``, ``house_section``,
            ``house_exempt``, ``bonds_exempt``, ``exempt``, ``taxable``, ``tax``, ``tax_without``
            and ``rate``.

    Raises:
        ValueError: If ``net_sale is not None and net_sale < ltcg``.
    """
    if asset not in RELIEF_ASSETS:
        raise ValueError("the asset must be a house, other land or building, or something else")
    for v in (ltcg, new_house, bonds) + ((net_sale,) if net_sale is not None else ()):
        if not (math.isfinite(v) and 0 <= v <= MAX_AMOUNT):
            raise ValueError("an amount is out of range")
    if ltcg <= 0:
        raise ValueError("there is no long-term gain to exempt")
    house_counted = min(new_house, HOUSE_RELIEF_CAP)
    if asset == "house":
        section, house_exempt = "54", min(ltcg, house_counted)
        house_for_full = min(ltcg, HOUSE_RELIEF_CAP)
    else:
        section = "54F"
        if new_house and net_sale is None:
            raise ValueError("section 54F needs the net sale proceeds, not just the gain")
        if net_sale is not None and net_sale < ltcg:
            raise ValueError("the net sale proceeds can't be smaller than the gain")
        house_exempt = min(ltcg, ltcg * house_counted / net_sale) if (new_house and net_sale) else 0.0
        house_for_full = min(net_sale, HOUSE_RELIEF_CAP) if net_sale else None
    bonds_ok = asset in ("house", "land_building")
    bonds_counted = min(bonds, BONDS_CAP) if bonds_ok else 0.0
    bonds_exempt = min(bonds_counted, ltcg - house_exempt)
    exempt = house_exempt + bonds_exempt
    taxable = ltcg - exempt
    rate = _OTHER_LTCG_RATE
    out = {
        "ltcg": ltcg, "asset": asset, "house_section": section, "house_exempt": house_exempt, "bonds_exempt": bonds_exempt,
        "exempt": exempt, "taxable": taxable, "tax": taxable * rate * (1 + CESS), "tax_without": ltcg * rate * (1 + CESS),
        "rate": rate, "bonds_allowed": bonds_ok, "bonds_over_cap": max(0.0, bonds - BONDS_CAP) if bonds_ok else 0.0,
        "house_over_cap": max(0.0, new_house - HOUSE_RELIEF_CAP), "house_for_full_exemption": house_for_full,
        "bonds_unused_room": max(0.0, min(BONDS_CAP, ltcg - house_exempt) - bonds_exempt) if bonds_ok else 0.0,
    }
    out["saving"] = out["tax_without"] - out["tax"]
    if sold_on:
        out["deadlines"] = {
            "bonds_by": add_months(sold_on, int(_RE["bonds_months"])),
            "house_bought_from": add_months(sold_on, -12 * int(_RE["buy_before_years"])),
            "house_bought_by": add_months(sold_on, 12 * int(_RE["buy_after_years"])),
            "house_built_by": add_months(sold_on, 12 * int(_RE["construct_years"])),
        }
    return out


def loss_setoff(*, st_gain: float = 0.0, st_loss: float = 0.0, lt_gain: float = 0.0, lt_loss: float = 0.0,
                bf_st_loss: float = 0.0, bf_lt_loss: float = 0.0, equity: bool = True, slab_pct: float = 30.0) -> dict:
    """Set this year's and brought-forward capital losses against this year's gains, the way that leaves the least tax.

    A short-term loss can absorb short- or long-term gains; a long-term loss only long-term gains. Set-off is not optional
    while gains remain, but the taxpayer chooses which gains a short-term loss absorbs, so it goes first to the
    higher-taxed gains. Equity: short term 20%, long term 12.5% above the yearly exemption. Other assets: short term at
    the slab rate, long term 12.5%, no exemption. What can't be used is carried forward (8 years, return filed on time).

    Args:
        st_gain (float): The short-term gain. Defaults to ``0.0``.
        st_loss (float): The short-term loss. Defaults to ``0.0``.
        lt_gain (float): The long-term gain. Defaults to ``0.0``.
        lt_loss (float): The long-term loss. Defaults to ``0.0``.
        bf_st_loss (float): Short-term losses left from earlier years. Defaults to ``0.0``.
        bf_lt_loss (float): Long-term losses left from earlier years. Defaults to ``0.0``.
        equity (bool): Whether the assets are shares, which have their own tax rules. Defaults to
            ``True``.
        slab_pct (float): Your tax rate in percent. Defaults to ``30.0``.

    Returns:
        dict: A dictionary with ``net_st``, ``net_lt``, ``exemption_used``, ``used``, ``tax``,
            ``tax_without_setoff``, ``carry_forward``, ``carry_years``, ``equity``, ``st_rate`` and
            ``lt_rate``.

    Raises:
        ValueError: If ``not 0 <= slab_pct <= 50``.
    """
    vals = (st_gain, st_loss, lt_gain, lt_loss, bf_st_loss, bf_lt_loss)
    if any(not (math.isfinite(v) and 0 <= v <= MAX_AMOUNT) for v in vals):
        raise ValueError("enter gains and losses as positive amounts within range")
    if not (0 <= slab_pct <= 50):
        raise ValueError("the slab rate must be between 0 and 50%")
    st_rate = STCG_RATE if equity else slab_pct / 100
    lt_rate = LTCG_RATE if equity else _OTHER_LTCG_RATE
    exemption = LTCG_EXEMPT if equity else 0.0

    def tax(st: float, lt: float) -> float:
        """The tax on what is left.

        Args:
            st (float): The short-term gain.
            lt (float): The long-term gain.

        Returns:
            float: The tax on what is left.
        """
        return (st * st_rate + max(0.0, lt - exemption) * lt_rate) * (1 + CESS)

    st, lt = st_gain, lt_gain
    used = {"lt_loss": 0.0, "bf_lt_loss": 0.0, "st_loss_vs_st": 0.0, "st_loss_vs_lt": 0.0, "bf_st_vs_st": 0.0, "bf_st_vs_lt": 0.0}

    # long-term losses: only against long-term gains (this year's first, then brought forward)
    u = min(lt_loss, lt); lt -= u; used["lt_loss"] = u
    u = min(bf_lt_loss, lt); lt -= u; used["bf_lt_loss"] = u

    # short-term losses: dearest gains first. Long-term gain inside the yearly exemption is tax-free, so it comes last.
    steps = ("lt_taxable", "st", "lt") if lt_rate > st_rate else ("st", "lt_taxable", "lt")

    def place_short(avail: float, tag: str) -> float:
        """Set a short-term loss against the gains that are taxed most.

        Args:
            avail (float): How much of the loss is left.
            tag (str): The name of the kind of loss.

        Returns:
            float: The number.
        """
        nonlocal st, lt
        for step in steps:
            room = st if step == "st" else (max(0.0, lt - exemption) if step == "lt_taxable" else lt)
            u = min(avail, room)
            if u <= 0:
                continue
            if step == "st":
                st -= u
                used[f"{tag}_vs_st"] += u
            else:
                lt -= u
                used[f"{tag}_vs_lt"] += u
            avail -= u
        return avail

    st_left = place_short(st_loss, "st_loss")
    bf_st_left = place_short(bf_st_loss, "bf_st")
    lt_left = lt_loss - used["lt_loss"]
    bf_lt_left = bf_lt_loss - used["bf_lt_loss"]
    out = {
        "net_st": st, "net_lt": lt, "exemption_used": min(lt, exemption), "used": used,
        "tax": tax(st, lt), "tax_without_setoff": tax(st_gain, lt_gain),
        "carry_forward": {"short_term": st_left + bf_st_left, "long_term": lt_left + bf_lt_left},
        "carry_years": LOSS_CARRY_YEARS, "equity": equity, "st_rate": st_rate, "lt_rate": lt_rate,
    }
    out["saving"] = out["tax_without_setoff"] - out["tax"]
    return out


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

_NAME_OK = re.compile(r"^[\w .&'()/+-]{1,60}$", re.UNICODE)
_FY_START_MONTH = 4
_80C_WORDS = ("elss", "ppf", "nsc", "sukanya", "tax saver", "tax-saver", "80c")
_NPS_WORDS = ("nps", "national pension")


def _flag(entities: dict, *keys: str) -> Optional[bool]:
    """Read a yes or no; None when it wasn't said.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names to try, in this order.

    Returns:
        Optional[bool]: True for yes, False for no.
    """
    for k in keys:
        v = entities.get(k)
        if v is None:
            continue
        t = str(v).strip().lower()
        if t in ("true", "yes", "y", "1", "metro"):
            return True
        if t in ("false", "no", "n", "0", "non-metro", "non metro", "nonmetro"):
            return False
    return None


class WealthManager:
    """Wealth manager."""
    def __init__(self, db: Any, currency: str = "₹", today_fn: Callable[[], date] = date.today,
                 now_fn: Callable[[], datetime] = datetime.now):
        """Initialise the ``WealthManager``.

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

    @staticmethod
    def _name(entities: dict) -> Optional[str]:
        """Read a name from the request; None when there is none.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            Optional[str]: A name from the request.
        """
        n = str(entities.get("name") or entities.get("loan") or entities.get("goal") or "").strip()
        n = re.sub(r"\s+", " ", n)
        return n if n and _NAME_OK.match(n) else None

    def _years_months(self, entities: dict) -> Optional[float]:
        """Read a length of time in years.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            Optional[float]: A length of time in years.
        """
        y = _num(entities, "years")
        if y is not None:
            return y
        mths = _num(entities, "months")
        return mths / 12 if mths is not None else None

    # -- growth ---------------------------------------------------------------

    def cagr(self, entities: dict) -> dict:
        """Work out the yearly growth between two values.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        start, end = _amt(entities, "start", "initial", "from"), _amt(entities, "end", "final", "to", "amount")
        years = self._years_months(entities)
        if start is None or end is None or years is None:
            return _reply("I need what it was worth at the start, what it is worth now, and how many years. "
                          "For example: 2 lakh grew to 5 lakh in 6 years.", confidence=0.5)
        try:
            r = cagr(start, end, years)
        except ValueError as exc:
            return self._bad(exc)
        d = doubling_time(r["cagr_pct"]) if r["cagr_pct"] > 0 else None
        text = (f"{self._m(start)} to {self._m(end)} over {years:g} years is {r['cagr_pct']:.2f}% a year (CAGR), "
                f"{r['total_return_pct']:.0f}% in total.")
        if d:
            text += f" At that pace money doubles in about {d['exact']:.1f} years."
        return _reply(text + " Past growth does not promise future growth.", r, 0.9)

    def doubling_time(self, entities: dict) -> dict:
        """Say how long money takes to double.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        rate = _num(entities, "rate", "return")
        if rate is None:
            return _reply("At what yearly rate? For example: how long to double at 12 percent.", confidence=0.5)
        try:
            d = doubling_time(rate)
        except ValueError as exc:
            return self._bad(exc)
        infl = _num(entities, "inflation")
        text = (f"At {rate:g}% a year money doubles in about {d['exact']:.1f} years "
                f"(the rule of 72 says {d['rule_of_72']:.1f}).")
        if infl and infl > 0:
            text += f" At {infl:g}% inflation, prices double in about {math.log(2) / math.log(1 + infl / 100):.1f} years."
        return _reply(text, d, 0.92)

    def step_up_sip(self, entities: dict) -> dict:
        """Work out a monthly saving that rises each year.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        monthly = _amt(entities, "amount", "monthly", "sip")
        years = self._years_months(entities)
        if monthly is None or years is None:
            return _reply("What is the starting monthly SIP and for how many years? Add a yearly increase "
                          "(say 10 percent) and a return.", confidence=0.5)
        ret = _num(entities, "rate", "return")
        step = _num(entities, "step", "step_up", "increase")
        ret = 12.0 if ret is None else ret
        step = 10.0 if step is None else step
        try:
            r = step_up_sip(monthly, years, ret, step)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Starting at {self._m(monthly)} a month and raising it {step:g}% every year for {years:g} years at {ret:g}%: "
                f"you put in {self._m(r['invested'])} and end with about {self._m(r['final'])}. "
                f"The same SIP held flat would reach {self._m(r['flat_final'])}, so the step-up adds "
                f"{self._m(r['extra_vs_flat'])}. The last year's SIP is {self._m(r['last_monthly'])} a month.")
        if _num(entities, "step", "step_up", "increase") is None:
            text += " I assumed a 10% yearly step-up."
        if _num(entities, "rate", "return") is None:
            text += " I assumed a 12% return."
        return _reply(text + " Returns are not guaranteed.", r, 0.9)

    def sip_vs_lumpsum(self, entities: dict) -> dict:
        """Compare investing at once with investing monthly.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        total = _amt(entities, "amount", "total")
        years = self._years_months(entities)
        if total is None or years is None:
            return _reply("How much, and over how many years? I'll compare investing it all today with spreading it monthly.",
                          confidence=0.5)
        ret = _num(entities, "rate", "return")
        ret = 12.0 if ret is None else ret
        try:
            r = sip_vs_lumpsum(total, years, ret)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"{self._m(total)} over {years:g} years at {ret:g}%: all at once grows to {self._m(r['lump_final'])}; "
                f"spread evenly month by month it reaches {self._m(r['sip_final'])}. Lump sum is ahead by "
                f"{self._m(r['lump_advantage'])} in a steadily rising market, because it is invested longer. "
                f"A SIP earns its keep by averaging your entry price when markets are volatile, and by matching how "
                f"you are paid, which a constant-return sum cannot show.")
        return _reply(text, r, 0.88)

    # -- drawdown ---------------------------------------------------------------

    def swp_plan(self, entities: dict) -> dict:
        """Say how long a sum lasts when you take some out each month.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        corpus = _amt(entities, "corpus", "amount")
        w = _amt(entities, "withdrawal", "monthly", "monthly_expenses", "expenses")
        if corpus is None or w is None:
            return _reply("What is the corpus and how much do you want to withdraw each month? "
                          "For example: 1 crore, 60000 a month, 8 percent, for 25 years.", confidence=0.5)
        ret = _num(entities, "rate", "return")
        years = self._years_months(entities)
        step = _num(entities, "step", "step_up", "inflation")
        ret = 8.0 if ret is None else ret
        years = 30.0 if years is None else years
        step = 0.0 if step is None else step
        try:
            r = swp(corpus, w, ret, years, step)
        except ValueError as exc:
            return self._bad(exc)
        head = (f"Withdrawing {self._m(w)} a month from {self._m(corpus)} at {ret:g}%"
                + (f", raising it {step:g}% a year," if step else "") + f" for {years:g} years: ")
        if r["lasts"]:
            text = head + f"the money lasts, with about {self._m(r['balance'])} left at the end."
        else:
            y, mth = divmod(r["ends_at_month"], 12)
            text = head + f"the money runs out after {y} years and {mth} months."
        text += f" The first year takes {r['first_year_rate']:.1%} of the corpus."
        if _num(entities, "rate", "return") is None:
            text += " I assumed an 8% return."
        return _reply(text + " Returns are assumptions; real markets are uneven, so leave a margin.", r, 0.88)

    # -- debt ---------------------------------------------------------------

    def loan_balance(self, entities: dict) -> dict:
        """Say what is still owed on a loan.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        p, rate = _amt(entities, "amount", "principal", "loan"), _num(entities, "rate", "interest")
        years = self._years_months(entities if entities.get("years") is not None else {"years": entities.get("tenure")})
        paid = _num(entities, "after_months", "paid_months", "months_paid")
        if paid is None and _num(entities, "after_years", "years_paid") is not None:
            paid = _num(entities, "after_years", "years_paid") * 12
        if p is None or rate is None or years is None or paid is None:
            return _reply("I need the loan amount, rate, full tenure in years, and how many months you have paid. "
                          "For example: 30 lakh at 8.5 percent for 20 years, 5 years paid.", confidence=0.5)
        try:
            r = loan_balance(p, rate, years, paid)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"After {int(paid)} months on {self._m(p)} at {rate:g}%, you have paid {self._m(r['paid'])} "
                f"({self._m(r['principal_paid'])} principal, {self._m(r['interest_paid'])} interest) and "
                f"{self._m(r['balance'])} is still owed, with {r['months_left']} months to go. "
                f"Early on most of each EMI is interest, so the balance falls slowly at first.")
        return _reply(text, r, 0.9)

    def loan_prepayment(self, entities: dict) -> dict:
        """Say what an early repayment saves.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        p, rate, years = _amt(entities, "amount", "principal", "loan"), _num(entities, "rate", "interest"), \
            _num(entities, "years", "tenure")
        extra, lump = _amt(entities, "extra", "extra_monthly") or 0.0, _amt(entities, "lump", "lump_sum", "prepay") or 0.0
        if p is None or rate is None or years is None or (not extra and not lump):
            return _reply("I need the loan, rate, tenure, and either an extra monthly amount or a lump sum. "
                          "For example: 30 lakh at 8.5 percent for 20 years, extra 5000 a month.", confidence=0.5)
        after = _num(entities, "after_months") or 1
        try:
            r = prepayment(p, rate, years, extra_monthly=extra, lump=lump, lump_after=int(after))
        except ValueError as exc:
            return self._bad(exc)
        ys, ms = divmod(r["months_saved"], 12)
        what = " and ".join(x for x in (f"{self._m(extra)} extra a month" if extra else "",
                                       f"a one-off {self._m(lump)}" if lump else "") if x)
        text = (f"With {what}, the loan ends {ys} years and {ms} months early "
                f"({r['new_months']} instead of {r['base_months']} months) and you save {self._m(r['interest_saved'])} "
                f"in interest (EMI stays {self._m(r['emi'])}). Check the lender's prepayment charges first, "
                f"and compare the interest saved with what the same money could earn elsewhere.")
        return _reply(text, r, 0.9)

    def add_loan(self, entities: dict) -> dict:
        """Save a loan.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.

        Raises:
            ValueError: If ``res['never']``.
        """
        name = self._name(entities)
        bal = _amt(entities, "amount", "balance", "outstanding", "principal")
        rate = _num(entities, "rate", "interest")
        emi_amt = _amt(entities, "emi", "monthly")
        years = self._years_months(entities)
        if not name or bal is None or rate is None or (emi_amt is None and years is None):
            return _reply("Tell me the loan's name, what is still owed, the yearly rate, and either the EMI or the years left. "
                          "For example: add loan Home, 25 lakh outstanding at 8.5 percent, EMI 26000.", confidence=0.5)
        if len(self.db.get_loans()) >= MAX_LOANS and not any(l["name"].lower() == name.lower() for l in self.db.get_loans()):
            return _reply(f"That's the limit of {MAX_LOANS} loans. Remove one first.", confidence=0.4)
        try:
            if emi_amt is None:
                emi_amt = emi_calc(bal, rate, years)["emi"]
            if not (_ok_money(bal) and 0 <= rate <= 60 and _ok_money(emi_amt)):
                raise ValueError("an amount or rate is out of range")
            res = amortize(bal, rate, emi_amt)
            if res["never"]:
                raise ValueError("that EMI doesn't cover the monthly interest, so the loan would never end")
        except ValueError as exc:
            return self._bad(exc)
        self.db.upsert_loan(name, bal, rate, emi_amt)
        ys, ms = divmod(res["months"], 12)
        return _reply(f"Saved {name}: {self._m(bal)} owed at {rate:g}%, EMI {self._m(emi_amt)}. At that EMI it ends in "
                      f"{ys} years and {ms} months with {self._m(res['interest'])} more interest. "
                      f"Your total EMIs are now {self._m(self.db.total_loan_emi())} a month.",
                      {"name": name, **res}, 0.93)

    def list_loans(self, entities: Optional[dict] = None) -> dict:
        """List your loans with balance and payment.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        loans = self.db.get_loans()
        if not loans:
            return _reply("You have no loans saved. Add one, for example: add loan Car, 6 lakh at 9 percent, EMI 12000.",
                          {"loans": []}, 0.9)
        tot = sum(l["balance"] for l in loans)
        emi_tot = sum(l["emi"] for l in loans)
        wr = sum(l["balance"] * l["annual_rate"] for l in loans) / tot
        lines = [f"{l['name']}: {self._m(l['balance'])} at {l['annual_rate']:g}%, EMI {self._m(l['emi'])}" for l in loans]
        text = (f"You owe {self._m(tot)} across {len(loans)} loan(s), paying {self._m(emi_tot)} a month at an average "
                f"{wr:.1f}%.\n" + "\n".join(lines))
        inc = self._setting("monthly_income")
        if inc:
            text += f"\nEMIs are {emi_tot / inc:.0%} of your income (35% or less is the guideline)."
        return _reply(text, {"loans": loans, "total": tot, "emi": emi_tot}, 0.92)

    def remove_loan(self, entities: dict) -> dict:
        """Remove a loan.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities)
        if not name:
            return _reply("Which loan should I remove?", confidence=0.5)
        loan = next((l for l in self.db.get_loans() if l["name"].lower() == name.lower()), None)
        if loan and self.db.delete_loan(loan["name"]):
            return _reply(f"Removed {loan['name']}.", {"name": loan["name"]}, 0.95)
        return _reply(f"I don't have a loan called {name}.", confidence=0.6)

    def debt_payoff(self, entities: dict) -> dict:
        """Compare two orders of paying off your loans.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        loans = self.db.get_loans()
        if len(loans) < 1:
            return _reply("Save your loans first (add loan ...), then I can compare paying them off.", confidence=0.5)
        extra = _amt(entities, "extra", "extra_monthly", "amount") or 0.0
        try:
            av, sn = debt_payoff(loans, extra, "avalanche"), debt_payoff(loans, extra, "snowball")
            base = debt_payoff(loans, 0.0, "avalanche")
        except ValueError as exc:
            return self._bad(exc)
        if not (av["paid_off"] and sn["paid_off"]):
            return _reply("At these EMIs at least one loan is never paid off. Raise its EMI or add an extra amount.",
                          {"avalanche": av, "snowball": sn}, 0.7)
        text = (f"Paying {self._m(extra)} extra on top of your EMIs, " if extra else "Paying only your EMIs, ")
        text += (f"highest rate first (avalanche) clears everything in {av['months']} months for {self._m(av['interest'])} interest; "
                 f"smallest balance first (snowball) takes {sn['months']} months and {self._m(sn['interest'])}. ")
        diff = sn["interest"] - av["interest"]
        text += (f"Avalanche saves {self._m(diff)}. " if diff > 1 else "They come out the same. ")
        text += (f"Clearing order, avalanche: {', '.join(av['order'])}. Snowball clears the first loan sooner, which some "
                 f"people find easier to stick with.")
        if extra and base["paid_off"]:
            text += f" Without the extra, it takes {base['months']} months and {self._m(base['interest'])}."
        return _reply(text, {"avalanche": av, "snowball": sn, "base": base}, 0.88)

    # -- tax ---------------------------------------------------------------

    @dated_reply
    def hra_exemption(self, entities: dict) -> dict:
        """Work out how much of the rent allowance is free of tax.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        basic, hra, rent = _amt(entities, "basic", "basic_salary"), _amt(entities, "hra", "hra_received"), \
            _amt(entities, "rent", "rent_paid")
        metro = _flag(entities, "metro")
        if basic is None or hra is None or rent is None:
            return _reply("I need your yearly basic salary (with DA), the HRA you receive in a year, and the rent you pay in a year, "
                          "and whether you live in a metro. Quote monthly figures x 12.", confidence=0.5)
        try:
            r = hra_exemption(basic, hra, rent, bool(metro))
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Your HRA exemption is {self._m(r['exempt'])} a year, limited by {r['limiting']}; "
                f"{self._m(r['taxable_hra'])} of your HRA is taxable. HRA exemption applies only under the old regime.")
        if metro is None:
            text += " I assumed a non-metro (40%); say if you live in a metro city (50%), and check the current list of cities."
        else:
            text += " The metro list is set by the tax rules; check it for your city."
        return _reply(text, r, 0.88)

    @dated_reply
    def capital_gains_tax(self, entities: dict) -> dict:
        """Work out the tax on gains from shares.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        st = _signed(entities, "short_term", "stcg", "short")
        lt = _signed(entities, "long_term", "ltcg", "long")
        if st is None and lt is None:
            return _reply("What are your short-term and long-term gains (or losses) this year on listed shares or equity funds? "
                          "Short term means held 12 months or less.", confidence=0.5)
        try:
            r = capital_gains_tax(st or 0.0, lt or 0.0)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Tax on equity gains: {self._m(r['total'])} including 4% cess. Short-term gains are taxed at 20%; long-term gains at "
                f"12.5% above the {self._m(LTCG_EXEMPT)} yearly exemption (you use {self._m(r['exemption_used'])} of it).")
        if r["exemption_unused"] > 0 and (lt or 0) >= 0:
            text += (f" You have {self._m(r['exemption_unused'])} of exemption unused; selling and rebuying a holding "
                     f"up to that much of long-term gain resets its cost at no tax.")
        if r["loss_carried_forward"]:
            text += f" A long-term loss of {self._m(r['loss_carried_forward'])} can be carried forward for 8 years if you file on time."
        text += " Listed equity and equity funds only, resident individual; debt funds, property and gold are taxed differently."
        return _reply(text, r, 0.88)

    @dated_reply
    def tax_saving_headroom(self, entities: dict) -> dict:
        """Say how much you can still save tax on this year.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        slab = _num(entities, "slab", "tax_rate", "rate")
        if slab is None:
            slab = 30.0
        used = _amt(entities, "used", "used_80c", "invested")
        nps_used = _amt(entities, "nps", "used_nps")
        counted = []
        if used is None or nps_used is None:
            d80, dn = self._logged_tax_saving()
            if used is None:
                used = d80
                if d80:
                    counted.append(f"{self._m(d80)} of 80C-type investments logged this financial year")
            if nps_used is None:
                nps_used = dn
                if dn:
                    counted.append(f"{self._m(dn)} of NPS logged this financial year")
        try:
            r = tax_saving_headroom(used or 0.0, nps_used or 0.0, slab)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Old regime: you have {self._m(r['room_80c'])} of the {self._m(LIMIT_80C)} 80C limit left and "
                f"{self._m(r['room_nps'])} of the extra {self._m(LIMIT_NPS_1B)} for NPS. Filling both at a {slab:g}% slab saves about "
                f"{self._m(r['tax_saved_if_filled'])} in tax. ")
        if counted:
            text += "I counted " + " and ".join(counted) + ". "
        text += ("EPF, life insurance premiums, tuition fees and home-loan principal also count towards 80C but I don't track them; "
                 "add them with 'used'. ")
        text += "None of this applies if you choose the new regime, so compare the two first."
        return _reply(text, r, 0.85)

    def _logged_tax_saving(self) -> tuple[float, float]:
        """What you already put into tax-saving investments this year.

        Returns:
            tuple[float, float]: In this order: ``a`` and ``n``.
        """
        today = self._today()
        fy = today.year if today.month >= _FY_START_MONTH else today.year - 1
        start = f"{fy}-04-01"
        a = n = 0.0
        try:
            for inv in self.db.get_investments():
                if str(inv.get("logged_at") or "")[:10] < start:
                    continue
                text = f"{inv.get('name', '')} {inv.get('type', '')}".lower()
                value = float(inv.get("quantity") or 0) * float(inv.get("buy_price") or 0)
                if any(w in text for w in _NPS_WORDS):
                    n += value
                elif any(w in text for w in _80C_WORDS):
                    a += value
        except Exception:
            logger.exception("could not read investments for the 80C headroom")
        return a, n

    # -- schemes ---------------------------------------------------------------

    def ppf_calc(self, entities: dict) -> dict:
        """Work out what a public provident fund grows to.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        dep = _amt(entities, "amount", "deposit", "yearly")
        mon = _amt(entities, "monthly")
        if dep is None and mon is not None:
            dep = mon * 12
        if dep is None:
            return _reply("How much do you put in a year (or a month)? PPF takes up to 1.5 lakh a year.", confidence=0.5)
        years = _num(entities, "years") or 15
        rate = _num(entities, "rate", "return")
        try:
            r = ppf(dep, years, PPF_DEFAULT_RATE if rate is None else rate)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"{self._m(r['deposit_used'])} a year in PPF for {r['years']} years at {r['rate_pct']:g}% gives about "
                f"{self._m(r['maturity'])} ({self._m(r['invested'])} put in, {self._m(r['interest'])} interest), tax-free.")
        if r["capped"]:
            text += f" I counted only {self._m(PPF_ANNUAL_CAP)} a year, the PPF limit."
        if rate is None:
            text += f" I used {PPF_DEFAULT_RATE:g}%, but the government resets the PPF rate every quarter, so check the current one."
        return _reply(text, r, 0.88)

    def nps_calc(self, entities: dict) -> dict:
        """Work out what a pension account grows to.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        monthly = _amt(entities, "amount", "monthly")
        years = self._years_months(entities)
        if years is None:
            age, ret_age = _num(entities, "age") or self._setting("age"), _num(entities, "retirement_age") or 60.0
            if age and ret_age > age:
                years = ret_age - age
        if monthly is None or years is None:
            return _reply("How much do you put into NPS each month and for how many years (or give your age)?", confidence=0.5)
        ret = _num(entities, "rate", "return")
        ann = _num(entities, "annuity", "annuity_pct")
        try:
            r = nps(monthly, years, 10.0 if ret is None else ret, 40.0 if ann is None else ann)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"{self._m(monthly)} a month in NPS for {years:g} years at {r['return_pct']:g}% builds about {self._m(r['corpus'])} "
                f"({self._m(r['invested'])} put in). At exit, {r['annuity_pct']:g}% must buy an annuity: that pays roughly "
                f"{self._m(r['monthly_pension'])} a month at {r['annuity_rate_pct']:g}%, and the other {self._m(r['lump_sum'])} comes as a lump sum. "
                f"The annuity share and rules for exit are set by the regulator and have changed before, so check them. "
                f"Returns are assumptions.")
        return _reply(text, r, 0.85)

    # -- property ---------------------------------------------------------------

    def rent_vs_buy(self, entities: dict) -> dict:
        """Compare renting with buying a home.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        price, rent = _amt(entities, "price", "amount", "property_price"), _amt(entities, "rent", "rent_monthly")
        years = self._years_months(entities)
        if price is None or rent is None:
            return _reply("What does the home cost and what would you pay in rent each month? Add the years you'd stay "
                          "(I'll assume 15).", confidence=0.5)
        years = 15.0 if years is None else years
        kw: dict[str, float] = {}
        for key, ent in (("down_pct", "down"), ("loan_rate_pct", "rate"), ("loan_years", "loan_years"),
                         ("rent_rise_pct", "rent_rise"), ("appreciation_pct", "appreciation"),
                         ("upkeep_pct", "upkeep"), ("invest_pct", "invest_return"), ("buying_costs_pct", "buying_costs")):
            v = _num(entities, ent)
            if v is not None:
                kw[key] = v
        try:
            r = rent_vs_buy(price, rent, years, **kw)
        except ValueError as exc:
            return self._bad(exc)
        winner = "buying" if r["buy_wins"] else "renting and investing"
        text = (f"After {years:g} years, buying leaves you about {self._m(r['buy_wealth'])} (house worth {self._m(r['house_value'])}, "
                f"{self._m(r['loan_left'])} still owed); renting and investing the difference leaves about {self._m(r['rent_wealth'])}. "
                f"On these numbers, {winner} comes out ahead by {self._m(abs(r['difference']))}. "
                f"The rent is {r['rental_yield_pct']:.1f}% of the price a year, against first-year home outgo of "
                f"{self._m(r['first_year_buy_outgo'])} (EMI plus upkeep) versus {self._m(r['first_year_rent'])} of rent. ")
        text += ("I assumed 20% down, 8.5% loan over 20 years, 5% price growth, 5% yearly rent rise, 1% yearly upkeep and a 10% "
                 "investment return, with no stamp duty or selling costs unless you give them; change any of these and the answer can flip. "
                 "A home is also somewhere to live, which this ignores.")
        return _reply(text, r, 0.82)

    def property_cost(self, entities: dict) -> dict:
        """Say what buying a home costs altogether.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        price = _amt(entities, "price", "amount", "property_price")
        if price is None:
            return _reply("What is the property's price? Add stamp duty, registration and brokerage percentages, "
                          "which depend on your state.", confidence=0.5)
        try:
            r = property_cost(price, _num(entities, "stamp", "stamp_duty") or 0.0,
                              _num(entities, "registration") or 0.0, _num(entities, "brokerage") or 0.0,
                              _amt(entities, "other", "other_costs") or 0.0, _amt(entities, "rent", "rent_monthly") or 0.0)
        except ValueError as exc:
            return self._bad(exc)
        text = f"A {self._m(price)} property costs about {self._m(r['total'])} all in ({self._m(r['extras'])}, {r['extras_pct']:.1f}% extra)."
        if r["extras"] == 0:
            text += " That is just the price; stamp duty, registration and brokerage vary by state, so tell me the percentages."
        if r["gross_yield_pct"] is not None:
            text += (f" Rent of that size is a gross yield of {r['gross_yield_pct']:.1f}% on the price "
                     f"({r['yield_on_total_pct']:.1f}% on the total cost), before maintenance and tax.")
        return _reply(text, r, 0.85)

    # -- profile ---------------------------------------------------------------

    def risk_profile(self, entities: dict) -> dict:
        """Find out how much risk suits you.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        age = _num(entities, "age") or self._setting("age")
        horizon = _num(entities, "horizon", "years")
        dep = _num(entities, "dependents")
        stable = parse_stability(entities.get("income_type") or entities.get("stability") or entities.get("income"))
        react = parse_reaction(entities.get("reaction") or entities.get("drop"))
        missing = [q for q, v in (("your age", age), ("how many years until you need the money", horizon),
                                  ("how many people depend on your income", dep),
                                  ("whether your income is stable (salaried) or variable", stable),
                                  ("what you would do if your investments fell 20% (sell, reduce, hold or buy more)", react))
                   if v is None]
        if missing:
            return _reply("To work out your risk profile I still need: " + "; ".join(missing) + ".", confidence=0.5)
        try:
            r = risk_profile(age, horizon, int(dep), bool(stable), react)
        except ValueError as exc:
            return self._bad(exc)
        a = r["allocation"]
        mix = ", ".join(f"{v}% {k}" for k, v in a.items())
        text = (f"Your risk capacity (what you can afford to lose) scores {r['capacity']} and your tolerance (what you can sit through) "
                f"{r['tolerance']}. The lower one rules, so you are a {r['label']} investor, held back by your {r['limited_by']}. "
                f"An illustrative mix is {mix}; shorter goals need more debt and cash. "
                f"These bands are rules of thumb, not advice, and your own goals matter more.")
        if r["tolerance"] > r["capacity"]:
            text += " You are more willing to take risk than your situation can bear, so don't push beyond the plan."
        return _reply(text, r, 0.82)

    def budget_rule(self, entities: dict) -> dict:
        """Divide your income into needs, wants and savings.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        income = _amt(entities, "income", "amount") or self._setting("monthly_income")
        if not income:
            return _reply("What is your monthly income? Say it once and I'll remember it, e.g. set my income to 80000.",
                          confidence=0.5)
        today = self._today()
        first_this = today.replace(day=1)
        first_last = (first_this - timedelta(days=1)).replace(day=1)
        try:
            rows = self.db.get_expenses_between(first_last.isoformat(), first_this.isoformat())
        except Exception:
            logger.exception("could not read expenses for the budget rule")
            return _reply("I couldn't read your expenses just now.", confidence=0.3)
        if not rows:
            return _reply(f"I have no expenses logged for {first_last.strftime('%B')}, so there is nothing to compare yet.", confidence=0.6)
        try:
            r = budget_rule(income, rows)
        except ValueError as exc:
            return self._bad(exc)
        s = r["share"]
        text = (f"{first_last.strftime('%B')} against the 50/30/20 guide, on income of {self._m(income)}: needs {s['needs']:.0%} "
                f"(target 50), wants {s['wants']:.0%} (target 30), savings {s['savings']:.0%} (target 20)")
        if s["unsorted"] > 0.005:
            text += f", plus {s['unsorted']:.0%} I couldn't sort"
            if r["unsorted_top"]:
                text += " (mostly " + ", ".join(c for c, _ in r["unsorted_top"]) + ")"
        text += ". "
        gaps = {"needs": s["needs"] - 0.5, "wants": s["wants"] - 0.3, "savings": 0.2 - s["savings"]}
        k = max(gaps, key=gaps.get)
        if gaps[k] > 0.02:
            text += f"The biggest gap is {k}, {gaps[k] * 100:.0f} points off target. "
        else:
            text += "You are close to the guide. "
        if r["overspent"]:
            text += "You spent more than you earned that month. "
        text += "Sorting is by keywords in the category and description, so treat it as a rough split."
        return _reply(text, r, 0.82)

    # -- goals ---------------------------------------------------------------

    def add_goal(self, entities: dict) -> dict:
        """Answer requests such as "add savings goal Car 10 lakh in 4 years".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities)
        target = _amt(entities, "amount", "target")
        years = self._years_months(entities)
        if not name or target is None or years is None:
            return _reply("Give the goal a name, its cost in today's money, and how many years away it is. "
                          "For example: add goal Car, 10 lakh in 4 years.", confidence=0.5)
        exists = any(g["name"].lower() == name.lower() for g in self.db.get_goals())
        if not exists and len(self.db.get_goals()) >= MAX_GOALS:
            return _reply(f"That's the limit of {MAX_GOALS} goals. Remove one first.", confidence=0.4)
        infl = _num(entities, "inflation")
        ret = _num(entities, "rate", "return")
        saved = _amt(entities, "saved", "initial") or 0.0
        try:
            g = goal_calc(target, years, 6.0 if infl is None else infl, ret, saved)
        except ValueError as exc:
            return self._bad(exc)
        due = self._today() + timedelta(days=round(years * 365.25))
        self.db.upsert_goal(name, target, due.isoformat(), g["inflation_pct"], g["return_pct"], saved,
                            self._today().isoformat())
        return _reply(f"Saved goal {name}: {self._m(target)} in today's money, due {due.strftime('%b %Y')}. With inflation it costs about "
                      f"{self._m(g['future_cost'])} then, so invest about {self._m(g['monthly_sip'])} a month at {g['return_pct']:g}%. "
                      f"Say 'add 5000 to {name}' as you save, and 'goal status' to see where you stand.",
                      {"name": name, **g}, 0.93)

    def goal_status(self, entities: Optional[dict] = None) -> dict:
        """Say how far your savings goals are.

        Say, for example: "how are my savings goals doing".

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        goals = self.db.get_goals()
        if not goals:
            return _reply("You have no goals saved. Add one, for example: add goal House deposit, 15 lakh in 6 years.",
                          {"goals": []}, 0.9)
        today = self._today()
        lines, rows, total_sip = [], [], 0.0
        for g in goals:
            q = goal_requirement(g, today)
            if q["left_years"] <= 0:
                state = "met" if g["saved"] >= q["future_cost"] else "past its date"
                lines.append(f"{g['name']}: due {q['due'].strftime('%b %Y')} ({state}), saved {self._m(g['saved'])} of about {self._m(q['future_cost'])}.")
                rows.append({**g, "status": state, "sip": 0.0, "future_cost": q["future_cost"]})
                continue
            total_sip += q["sip"]
            lines.append(f"{g['name']}: {q['progress']:.0%} saved ({self._m(g['saved'])} of about {self._m(q['future_cost'])} by "
                         f"{q['due'].strftime('%b %Y')}); needs {self._m(q['sip'])} a month.")
            rows.append({**g, "status": "active", "sip": q["sip"], "future_cost": q["future_cost"]})
        text = f"{len(goals)} goal(s), needing {self._m(total_sip)} a month in all.\n" + "\n".join(lines)
        inc, spend = self._setting("monthly_income"), self._avg_spend()
        if inc and spend is not None and total_sip > max(inc - spend, 0):
            text += f"\nThat is more than your spare income of about {self._m(max(inc - spend, 0))} a month, so something has to give: a later date, a smaller goal or more income."
        return _reply(text, {"goals": rows, "monthly_needed": total_sip}, 0.9)

    def goal_contribute(self, entities: dict) -> dict:
        """Add money to a savings goal.

        Say, for example: "add 5000 to my Car savings goal".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name, amt = self._name(entities), _amt(entities, "amount", "contribution")
        if not name or amt is None:
            return _reply("Which goal, and how much did you add? For example: add 5000 to Car.", confidence=0.5)
        if not _ok_money(amt):
            return self._bad(ValueError("amount out of range"))
        goal = next((g for g in self.db.get_goals() if g["name"].lower() == name.lower()), None)
        if goal is None:
            return _reply(f"I don't have a goal called {name}.", confidence=0.6)
        new = self.db.add_to_goal(goal["name"], amt)
        return _reply(f"Added {self._m(amt)} to {goal['name']}; it now holds {self._m(new)}.", {"name": goal["name"], "saved": new}, 0.93)

    def remove_goal(self, entities: dict) -> dict:
        """Answer requests such as "delete the Car savings goal".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(entities)
        if not name:
            return _reply("Which goal should I remove?", confidence=0.5)
        goal = next((g for g in self.db.get_goals() if g["name"].lower() == name.lower()), None)
        if goal and self.db.delete_goal(goal["name"]):
            return _reply(f"Removed goal {goal['name']}.", {"name": goal["name"]}, 0.95)
        return _reply(f"I don't have a goal called {name}.", confidence=0.6)

    # -- other-asset gains, ESOPs, XIRR ------------------------------------------

    @staticmethod
    def _kind(raw: Any) -> Optional[str]:
        """Read which kind of thing was sold: fund, gold or property.

        Args:
            raw (Any): The value as you said it.

        Returns:
            Optional[str]: Which kind of thing was sold. None when there is nothing to give.
        """
        t = str(raw or "").lower()
        if any(k in t for k in ("debt", "liquid", "bond fund", "gilt")):
            return "debt_fund"
        if "gold" in t:
            return "gold"
        if any(k in t for k in ("property", "house", "flat", "land", "real estate", "apartment", "plot")):
            return "property"
        return None

    @staticmethod
    def _when(entities: dict, *keys: str) -> Optional[date]:
        """Read a date from one of several details.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            *keys (str): The names to try, in this order.

        Returns:
            Optional[date]: A date from one of several details. None when there is nothing to give.
        """
        for k in keys:
            raw = entities.get(k)
            if raw is None:
                continue
            d = _parse_date(str(raw))
            if d:
                return d
            y = _num({k: raw}, k)
            if y is not None and 1980 <= y <= 2100:
                return date(int(y), 6, 30)
        return None

    @dated_reply
    def capital_gains_other(self, entities: dict) -> dict:
        """Work out the tax on gains from funds, gold or property.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        kind = self._kind(entities.get("kind") or entities.get("asset") or entities.get("type"))
        months = _num(entities, "held_months", "months")
        if months is None:
            y = _num(entities, "years", "held_years")
            months = y * 12 if y is not None else None
        if kind is None or months is None:
            return _reply("What did you sell (a debt fund, gold or property), and how long did you hold it? "
                          "Add the gain, or the cost and the sale value.", confidence=0.5)
        gain = _signed(entities, "gain")
        cost, sale = _amt(entities, "cost", "purchase_price"), _amt(entities, "sale", "sale_value", "sale_price")
        slab = _num(entities, "slab", "tax_rate")
        bought = self._when(entities, "bought", "bought_year", "purchase_date", "purchase_year")
        try:
            r = capital_gains_other(kind, months, 30.0 if slab is None else slab, gain=gain, cost=cost, sale=sale,
                                    bought=bought, sale_fy=financial_year(self._today()))
        except ValueError as exc:
            return self._bad(exc)
        label = {"debt_fund": "debt fund", "gold": "gold", "property": "property"}[kind]
        if r["method"] == "loss":
            return _reply(f"That {label} sale is a loss of {self._m(-r['gain'])}, so no tax. {r['note'].capitalize()}.", r, 0.85)
        text = (f"Tax on your {label} gain of {self._m(r['gain'])}: {self._m(r['total'])} including 4% cess, charged as "
                f"{'long term' if r['long_term'] else 'short term'}, {r['method']}.")
        if r["note"]:
            text += f" ({r['note'][0].upper() + r['note'][1:]}.)"
        if r["method"] == "slab" and slab is None:
            text += " I assumed a 30% slab; say your slab rate."
        if kind == "property":
            text += (" For property, reinvesting the gain (sections 54 and 54EC) can cut this, and a sale before 23 Jul 2024 "
                     "purchase lets you choose indexation if you give the cost, sale value and purchase year; the lower tax is used.")
        if kind == "gold":
            text += " Gold ETFs and sovereign gold bonds follow different rules."
        text += " Surcharge is not included; the tax portal or a CA has the final say."
        return _reply(text, r, 0.82)

    @staticmethod
    def _relief_asset(raw: Any) -> Optional[str]:
        """Read what was sold, for the rules on reinvesting.

        Args:
            raw (Any): The value as you said it.

        Returns:
            Optional[str]: What was sold. None when there is nothing to give.
        """
        t = str(raw or "").lower()
        if not t:
            return None
        if any(k in t for k in ("house", "flat", "home", "apartment", "villa", "residential")):
            return "house"
        if any(k in t for k in ("land", "plot", "building", "commercial", "shop", "office", "property")):
            return "land_building"
        if any(k in t for k in ("share", "stock", "equity", "fund", "gold", "bond", "esop", "startup", "other", "asset")):
            return "other"
        return None

    @dated_reply
    def reinvestment_relief(self, entities: dict) -> dict:
        """Say how much tax reinvesting a gain saves.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        gain = _amt(entities, "gain", "ltcg", "capital_gain", "amount")
        asset = self._relief_asset(entities.get("asset") or entities.get("sold") or entities.get("kind") or entities.get("type"))
        if gain is None or asset is None:
            return _reply("What did you sell (a house, other land or building, or something else such as shares or gold), and what is "
                          "the long-term gain? Add what you'll put into a new house or 54EC bonds, and for anything but a house the net "
                          "sale proceeds. For example: 70 lakh gain on a plot sold for 1.2 crore, 50 lakh in bonds.", confidence=0.5)
        try:
            r = reinvestment_relief(gain, asset, net_sale=_amt(entities, "net_sale", "sale", "sale_value", "sale_price"),
                                    new_house=_amt(entities, "new_house", "house_cost", "house", "reinvest") or 0.0,
                                    # "54EC" is what the bonds are called, not 54 rupees
                                    bonds=_amt({k: re.sub(r"\b54\s?-?ec\b", " ", str(v), flags=re.I) for k, v in entities.items() if v is not None}, "bonds", "54ec", "bond") or 0.0,
                                    sold_on=self._when(entities, "sold_on", "sale_date", "date"))
        except ValueError as exc:
            return self._bad(exc)
        sec_new = {"54": "82", "54F": "86"}[r["house_section"]]
        parts = []
        if r["house_exempt"]:
            parts.append(f"{self._m(r['house_exempt'])} through the new house (section {r['house_section']}, {sec_new} in the new Act)")
        if r["bonds_exempt"]:
            parts.append(f"{self._m(r['bonds_exempt'])} through 54EC bonds (section 85)")
        text = (f"Of your {self._m(gain)} long-term gain, {self._m(r['exempt'])} is exempt"
                + (": " + " and ".join(parts) if parts else "") + f". Tax on the remaining {self._m(r['taxable'])} is "
                f"{self._m(r['tax'])} at {_pct(r['rate'])} plus cess, saving {self._m(r['saving'])}.")
        if r["taxable"] > 0:
            hints = []
            if r["bonds_unused_room"] > 0:
                hints.append(f"another {self._m(r['bonds_unused_room'])} in 54EC bonds")
            if r["house_for_full_exemption"]:
                need = r["house_for_full_exemption"]
                hints.append(f"a new house costing {self._m(need)}" + (" (the full net sale proceeds)" if asset != "house" else ""))
            if hints:
                text += " To exempt more: " + " or ".join(hints) + "."
        if not r["bonds_allowed"]:
            text += " 54EC bonds only cover gains on land or buildings, so they don't help here."
        if r["bonds_over_cap"]:
            text += f" Bonds count only up to {self._m(BONDS_CAP)}; {self._m(r['bonds_over_cap'])} of yours earns no relief."
        if r["house_over_cap"]:
            text += f" A new house counts only up to {self._m(HOUSE_RELIEF_CAP)}."
        d = r.get("deadlines")
        if d:
            text += (f" Deadlines: bonds by {d['bonds_by']:%d %b %Y} (locked in {int(_RE['bonds_lockin_years'])} years); a house bought "
                     f"between {d['house_bought_from']:%d %b %Y} and {d['house_bought_by']:%d %b %Y}, or built by {d['house_built_by']:%d %b %Y}.")
        else:
            text += (f" Bonds must be bought within {int(_RE['bonds_months'])} months of the sale; a house bought up to "
                     f"{int(_RE['buy_before_years'])} year before or {int(_RE['buy_after_years'])} years after it, or built within "
                     f"{int(_RE['construct_years'])} years.")
        text += " Money not reinvested by your return's due date must go into the Capital Gains Account Scheme to keep the claim."
        if asset != "house":
            text += " Section 54F also needs you to own no more than one other house on the sale date."
        text += " Resident individual; check with a CA before you commit money."
        return _reply(text, r, 0.85)

    @dated_reply
    def loss_setoff(self, entities: dict) -> dict:
        """Say how losses can be set against gains.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        def amt(*keys):
            """Read a loss as a positive amount.

            Args:
                *keys: The names to try, in this order.

            Returns:
                A loss as a positive amount.
            """
            v = _signed(entities, *keys)
            return abs(v) if v is not None else 0.0
        vals = dict(st_gain=amt("st_gain", "stcg", "short_term_gain"), st_loss=amt("st_loss", "stcl", "short_term_loss"),
                    lt_gain=amt("lt_gain", "ltcg", "long_term_gain"), lt_loss=amt("lt_loss", "ltcl", "long_term_loss"),
                    bf_st_loss=amt("bf_st_loss", "carried_short_loss", "brought_forward_short"),
                    bf_lt_loss=amt("bf_lt_loss", "carried_long_loss", "brought_forward_long"))
        if not any(vals.values()):
            return _reply("Tell me this year's short- and long-term gains and losses, and any losses brought forward. "
                          "For example: short-term gain 1.75 lakh, short-term loss 42,000, long-term gain 85,000, "
                          "96,000 long-term loss brought forward.", confidence=0.5)
        kind = str(entities.get("asset") or entities.get("kind") or "equity").lower()
        equity = not any(k in kind for k in ("debt", "gold", "property", "land", "other", "house"))
        slab = _num(entities, "slab", "tax_rate")
        try:
            r = loss_setoff(**vals, equity=equity, slab_pct=30.0 if slab is None else slab)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"After setting off your losses, taxable gains are {self._m(r['net_st'])} short term and {self._m(r['net_lt'])} long term"
                + (f" (of which {self._m(r['exemption_used'])} falls in the yearly exemption)" if r["exemption_used"] else "")
                + f". Tax: {self._m(r['tax'])} including cess, {self._m(r['saving'])} less than without the set-off.")
        u = r["used"]
        if u["st_loss_vs_lt"] + u["bf_st_vs_lt"]:
            text += f" {self._m(u['st_loss_vs_lt'] + u['bf_st_vs_lt'])} of short-term loss went against long-term gains, which is allowed."
        cf = r["carry_forward"]
        if cf["short_term"] or cf["long_term"]:
            text += (f" Carry forward {self._m(cf['short_term'])} short-term and {self._m(cf['long_term'])} long-term loss for up to "
                     f"{r['carry_years']} years; you must file your return on time to keep it, and a long-term loss can only ever "
                     f"absorb long-term gains.")
        text += " Capital losses can't reduce salary or other income."
        if not equity and slab is None:
            text += " I assumed a 30% slab for short-term gains on non-equity assets."
        return _reply(text, r, 0.86)

    @dated_reply
    def esop_tax(self, entities: dict) -> dict:
        """Work out the tax on shares from your employer.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        shares = _num(entities, "shares", "quantity")
        ex = _amt(entities, "exercise_price", "strike", "exercise")
        fmv = _amt(entities, "fmv", "fair_value", "value_at_exercise")
        if shares is None or fmv is None:
            return _reply("I need the number of shares, the fair market value per share on the day you exercise, and your "
                          "exercise price (the price you pay). Add a sale price and months held to include the sale.", confidence=0.5)
        ex = 0.0 if ex is None else ex
        slab = _num(entities, "slab", "tax_rate")
        sale = _amt(entities, "sale_price", "sell_price", "sale")
        months = _num(entities, "held_months", "months")
        if months is None and _num(entities, "years") is not None:
            months = _num(entities, "years") * 12
        listed = _flag(entities, "listed")
        try:
            r = esop_tax(shares, ex, fmv, 30.0 if slab is None else slab, sale_price=sale,
                         held_months=months if months is not None else (0.0 if sale is not None else None),
                         listed=True if listed is None else listed)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Exercising {shares:g} shares at {self._m(ex)} when they are worth {self._m(fmv)}: the {self._m(r['perquisite'])} "
                f"difference is taxed as salary now, about {self._m(r['perquisite_tax'])} at your slab, even though you hold only shares. "
                f"You need about {self._m(r['cash_needed_to_exercise'])} in cash ({self._m(r['cost_to_exercise'])} to buy plus that tax).")
        if r["sold"]:
            text += (f" Selling at {self._m(sale)}: a gain of {self._m(r['gain'])} over the exercise-day value, taxed as "
                     f"{'long' if r['long_term'] else 'short'} term ({r['cg_rate_note']}), {self._m(r['cg_tax'])}. "
                     f"Total tax {self._m(r['total_tax'])}; you keep about {self._m(r['net_in_hand'])} after paying for the shares.")
        else:
            text += " Add a sale price and months held and I'll work out the sale too."
        if slab is None:
            text += " I assumed a 30% slab."
        if listed is None and r["sold"]:
            text += " I assumed the shares are listed; unlisted shares are long term only after 24 months and short-term gains use your slab."
        text += (" Employees of eligible startups can defer the tax on exercise, and foreign shares are treated differently; "
                 "surcharge is not included. Check with a CA.")
        return _reply(text, r, 0.8)

    def xirr(self, entities: dict) -> dict:
        """Work out the yearly return of irregular payments.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = entities.get("flows") or entities.get("cashflows") or entities.get("cash_flows")
        guessed, source = False, "the cash flows you gave"
        if raw:
            flows, guessed = parse_cashflows(raw)
            if not flows:
                return _reply("I couldn't read those cash flows. Give each as an amount and a date, with money you put in as a "
                              "minus: -10000 on 2024-01-01, -10000 on 2024-06-01, 25000 on 2025-01-01.", confidence=0.4)
        else:
            value = _amt(entities, "value", "current_value", "worth")
            if value is None:
                return _reply("Give me dated cash flows (-10000 on 2024-01-01, 25000 on 2025-01-01), or tell me what your "
                              "logged investments are worth now and I'll use those.", confidence=0.5)
            flows = []
            for inv in self.db.get_investments():
                d = _parse_date(str(inv.get("logged_at") or "")[:10])
                amt = float(inv.get("quantity") or 0) * float(inv.get("buy_price") or 0)
                if d and amt > 0:
                    flows.append((d, -amt))
            if not flows:
                return _reply("You have no investments logged to measure.", confidence=0.5)
            flows.append((self._today(), value))
            source = "your logged investments (dated when you logged them, which may not be when you bought) and today's value"
        try:
            r = xirr(flows)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Your annualised return (XIRR) is {r['xirr_pct']:.1f}% on {source}: {self._m(r['put_in'])} put in, "
                f"{self._m(r['received'])} back or worth now, a {'gain' if r['gain'] >= 0 else 'loss'} of {self._m(abs(r['gain']))} "
                f"over {r['days']} days.")
        if guessed:
            text += " You gave no signs, so I treated every amount except the latest as money put in and the latest as the value."
        if r["days"] < 365:
            text += " Over less than a year, an annualised figure can look far bigger or smaller than the real return."
        return _reply(text, r, 0.85)

    # -- heartbeat ---------------------------------------------------------------

    def check_goal_alerts(self) -> Optional[str]:
        """Text to speak about a savings goal that needs attention, else None.

        Three cases, each announced once: a goal due within 90 days with under 80% saved; a goal past its date and not met;
        and a goal well behind where its timeline says it should be (at most once a month). In quiet hours nothing is returned
        and nothing is recorded, so the alert comes out later.

        Returns:
            Optional[str]: Text to speak about a savings goal that needs attention, else None.
        """
        now = self._now()
        lo, hi = QUIET_HOURS
        if now.hour >= lo or now.hour < hi:
            return None
        goals = self.db.get_goals()
        if not goals:
            return None
        today = now.date()
        month = today.strftime("%Y-%m")
        found: list[tuple[str, str]] = []
        for g in goals:
            q = goal_requirement(g, today)
            name = g["name"]
            key = name.lower()
            days_left = (q["due"] - today).days
            if days_left < 0:
                if q["progress"] < 1.0 and not self.db.alert_already_sent(f"goal:{key}:pastdue"):
                    found.append((f"goal:{key}:pastdue", f"{name} passed its date with {q['progress']:.0%} saved"))
                continue
            if days_left <= 90 and q["progress"] < 0.8:
                # The closing-in nudge replaces the behind-schedule one, so a goal is not nagged twice.
                k = f"goal:{key}:due90"
                if not self.db.alert_already_sent(k):
                    found.append((k, f"{name} is due in {days_left} days and is {q['progress']:.0%} saved"))
                continue
            try:
                created = date.fromisoformat(str(g.get("created_at") or today.isoformat())[:10])
            except ValueError:
                continue
            span = (q["due"] - created).days
            elapsed = (today - created).days / span if span > 0 else 0.0
            if elapsed > 0.25 and q["progress"] < 0.5 * elapsed:
                k = f"goal:{key}:behind:{month}"
                if not self.db.alert_already_sent(k):
                    found.append((k, f"{name} is {q['progress']:.0%} saved but {elapsed:.0%} of the time has passed"))
        if not found:
            return None
        for k, _ in found:
            self.db.mark_alert_sent(k)
        return "Goal check: " + "; ".join(t for _, t in found) + ". Say 'goal status' for what each needs."

    # -- equity ---------------------------------------------------------------

    def valuation_ratios(self, entities: dict) -> dict:
        """Work out price ratios of a share and explain them.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        price = _amt(entities, "price", "amount")
        if price is None:
            return _reply("What is the share price? Add earnings per share, book value per share, dividend per share, "
                          "or net income and shareholders' equity, and I'll work out the ratios.", confidence=0.5)
        eps, bv, div = _signed_or_none(entities, "eps"), _signed_or_none(entities, "book_value"), _signed_or_none(entities, "dividend")
        ni, eq = _signed_or_none(entities, "net_income"), _signed_or_none(entities, "equity")
        growth = _num(entities, "growth")
        try:
            r = valuation_ratios(price, eps, bv, div, ni, eq, growth)
        except ValueError as exc:
            return self._bad(exc)
        parts = []
        if r.get("pe") is not None:
            parts.append(f"P/E {r['pe']:.1f} (you pay {self._m(r['pe'])} per rupee of yearly earnings; earnings yield {r['earnings_yield_pct']:.1f}%)")
        elif "earnings_yield_pct" in r:
            parts.append("the company is loss-making, so there is no P/E")
        if r.get("peg") is not None:
            parts.append(f"PEG {r['peg']:.2f}")
        if r.get("pb") is not None:
            parts.append(f"P/B {r['pb']:.2f}")
        if r.get("roe_pct") is not None:
            parts.append(f"ROE {r['roe_pct']:.1f}%")
        if "dividend_yield_pct" in r:
            parts.append(f"dividend yield {r['dividend_yield_pct']:.2f}%" + (f", payout {r['payout_pct']:.0f}% of earnings" if "payout_pct" in r else ""))
        if not parts:
            return _reply("I need at least one of: earnings per share, book value per share, dividend, or net income with equity.", confidence=0.5)
        return _reply("At " + self._m(price) + ": " + "; ".join(parts) + ". A ratio means little alone: compare it with the same company's "
                      "history, its peers and the growth ahead. This is not a buy or sell signal.", r, 0.85)

    # -- review ---------------------------------------------------------------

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

    def financial_review(self, entities: Optional[dict] = None) -> dict:
        """Look over your finances and name what needs doing first.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        loans = self.db.get_loans()
        goals = self.db.get_goals()
        emi_total = self._setting("monthly_emi")
        loan_emi = sum(l["emi"] for l in loans)
        emi_total = emi_total if emi_total is not None else (loan_emi if loans else None)
        today = self._today()
        goal_sip = sum(q["sip"] for q in (goal_requirement(g, today) for g in goals) if q["left_years"] > 0)
        invested = sum(float(i.get("quantity") or 0) * float(i.get("buy_price") or 0) for i in self.db.get_investments())
        facts = {"income": self._setting("monthly_income"), "avg_spend": self._avg_spend(), "savings": self._setting("liquid_savings"),
                 "emi": emi_total, "life_cover": self._setting("life_cover"), "goal_sip": goal_sip or None, "invested": invested,
                 "owed": max(0.0, sum(l["balance"] for l in loans) - (self._setting("other_assets") or 0))}
        findings = review_findings(facts)
        if not facts["income"] and facts["avg_spend"] is None and facts["savings"] is None:
            return _reply("I don't know enough yet. Tell me your monthly income (set income), your savings and EMIs "
                          "(my savings are ..., my EMIs are ...) and log some expenses, then ask again.", {"findings": []}, 0.5)
        acts = [f for f in findings if f["ok"] is False]
        unknown = [f for f in findings if f["ok"] is None]
        good = [f for f in findings if f["ok"]]
        lines = [f"{k + 1}. {f['text']}" for k, f in enumerate(acts[:3])]
        text = ("Your financial review:\n" + ("Fix first:\n" + "\n".join(lines) if lines else "Nothing urgent stands out.") + "\n")
        if good:
            text += "Going well: " + "; ".join(f["area"] for f in good) + ".\n"
        if unknown:
            text += "Unknown: " + "; ".join(f["area"] for f in unknown) + " (tell me and I'll include them).\n"
        if loans or goals:
            text += f"On file: {len(loans)} loan(s) owing {self._m(sum(l['balance'] for l in loans))}, {len(goals)} goal(s)."
        return _reply(text.strip(), {"findings": findings, "facts": facts}, 0.85)


def _signed(entities: dict, *keys: str, limit: float = 1e9) -> Optional[float]:
    """A signed amount such as a loss. parse_amount rejects negatives, so strip the sign and put it back.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        *keys (str): The names to try, in this order.
        limit (float): The largest amount that can be meant. Defaults to ``1e9``.

    Returns:
        Optional[float]: The amount, below 0 for a loss. None when there is nothing to give.
    """
    from .planning import parse_amount
    for k in keys:
        raw = entities.get(k)
        if raw is None:
            continue
        text = str(raw).strip().replace("\u2212", "-")
        neg = text.startswith("-") or text.startswith("(") or "loss" in text.lower()
        v = parse_amount(re.sub(r"(?i)loss|[()-]", "", text), limit)
        if v is not None:
            return -v if neg else v
    return None


def _signed_or_none(entities: dict, key: str) -> Optional[float]:
    """Read an amount that may be negative; None when it wasn't said.

    Args:
        entities (dict): Entities the NLU extracted for this request.
        key (str): Lookup key.

    Returns:
        Optional[float]: An amount that may be negative.
    """
    return _signed(entities, key)
