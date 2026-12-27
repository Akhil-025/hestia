"""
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
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Optional

import numpy as np

from .logging_config import get_logger
from .risk import CLASS_LABEL, DISCLAIMER, RiskManager, classify, stress

logger = get_logger(__name__)


# =============================================================================
# The digital twin
# =============================================================================

@dataclass
class LifeInputs:
    """Life inputs record."""
    age: float
    wealth: float                       # investable today
    monthly_saving: float               # while working
    monthly_expenses: float             # today's money, now and in retirement (scaled by retirement_spend_ratio)
    retire_age: float = 60
    end_age: float = 90
    salary_growth: float = 0.07         # yearly growth of savings capacity
    expected_return: float = 0.10
    volatility: float = 0.14
    inflation: float = 0.06
    inflation_vol: float = 0.015
    job_loss_rate: float = 0.04         # chance per year of losing income
    job_loss_months: float = 6
    shock_rate: float = 0.10            # chance per year of a surprise expense
    shock_months: float = 3             # its size, in months of expenses
    jump_rate: float = 0.25             # market jumps per year
    jump_mean: float = -0.08
    jump_sd: float = 0.06
    retirement_spend_ratio: float = 1.0
    target: Optional[float] = None      # in today's money
    fi_age: Optional[float] = None
    swr: float = 0.04                   # FI = wealth >= annual expenses / swr
    extra: dict = field(default_factory=dict)


def simulate_life(x: LifeInputs, n: int = 3000, seed: int = 21, saving_override: Optional[float] = None) -> dict:
    """Real (today's money) wealth paths at yearly points, plus depletion and FI flags. Vectorised over n paths.

    Args:
        x (LifeInputs): What is known about your life and money.
        n (int): How many lives or courses to simulate. Defaults to ``3000``.
        seed (int): Random seed. Defaults to ``21``.
        saving_override (Optional[float]): What you would save each month instead. Optional.

    Returns:
        dict: A dictionary with ``yearly_real``, ``depleted_at``, ``fi_at``, ``retire_index`` and
            ``ages``.

    Raises:
        ValueError: If ``x.wealth < 0 or x.monthly_expenses <= 0``.
    """
    if not (0 < x.age < x.retire_age <= x.end_age <= 110):
        raise ValueError("ages must satisfy age < retirement age <= end age")
    if x.wealth < 0 or x.monthly_expenses <= 0:
        raise ValueError("wealth must be non-negative and expenses positive")
    rng = np.random.default_rng(seed)
    months = int(round((x.end_age - x.age) * 12))
    work = int(round((x.retire_age - x.age) * 12))
    save0 = x.monthly_saving if saving_override is None else saving_override
    calm_vol, rough_vol = x.volatility * 0.75, x.volatility * 1.8
    p_cr, p_rc = 0.02, 0.10                                       # monthly regime switch probabilities
    turbulent = rng.random(n) < p_cr / (p_cr + p_rc)
    w = np.full(n, float(x.wealth))
    price_level = np.ones(n)
    unemployed = np.zeros(n)
    depleted_at = np.full(n, np.inf)
    fi_at = np.full(n, np.inf)
    yearly = [w.copy()]
    lam = x.jump_rate / 12
    kappa = math.exp(x.jump_mean + x.jump_sd ** 2 / 2) - 1        # jump compensator keeps the expected return
    for m in range(months):
        switch = rng.random(n)
        turbulent = np.where(turbulent, switch > p_rc, switch < p_cr)
        vol = np.where(turbulent, rough_vol, calm_vol) / math.sqrt(12)
        jumps = rng.poisson(lam, n)
        jsize = np.where(jumps > 0, rng.normal(x.jump_mean * jumps, x.jump_sd * np.sqrt(np.maximum(jumps, 1))), 0.0)
        drift = x.expected_return / 12 - lam * kappa - vol ** 2 / 2
        growth = np.exp(drift + vol * rng.standard_normal(n) + jsize)
        infl = rng.normal(x.inflation / 12, x.inflation_vol / math.sqrt(12), n)
        price_level *= 1 + infl
        w = w * growth
        years_in = m / 12
        if m < work:
            start_loss = (unemployed <= 0) & (rng.random(n) < x.job_loss_rate / 12)
            unemployed = np.where(start_loss, x.job_loss_months, np.maximum(unemployed - 1, 0))
            saving = save0 * (1 + x.salary_growth) ** years_in            # nominal; salary growth includes inflation
            w = w + np.where(unemployed > 0, -x.monthly_expenses * price_level, saving)
        else:
            w = w - x.monthly_expenses * x.retirement_spend_ratio * price_level
        shock = rng.random(n) < x.shock_rate / 12
        w = w - shock * x.shock_months * x.monthly_expenses * price_level
        newly = (w <= 0) & np.isinf(depleted_at)
        depleted_at[newly] = x.age + (m + 1) / 12
        w = np.maximum(w, 0.0)
        real = w / price_level
        newly_fi = (real >= x.monthly_expenses * 12 / x.swr) & np.isinf(fi_at)
        fi_at[newly_fi] = x.age + (m + 1) / 12
        if (m + 1) % 12 == 0:
            yearly.append(real.copy())
    return {"yearly_real": np.array(yearly), "depleted_at": depleted_at, "fi_at": fi_at, "retire_index": work // 12,
            "ages": [x.age + k for k in range(len(yearly))]}


def life_outcomes(x: LifeInputs, sim: dict) -> dict:
    """Sum up many simulated lives: how often the money lasts and what is left.

    Args:
        x (LifeInputs): What is known about your life and money.
        sim (dict): The simulated lives.

    Returns:
        dict: A dictionary with ``paths``, ``median_at_retirement``, ``worst5_at_retirement``,
            ``median_terminal``, ``worst5_terminal``, ``p_depleted``, ``median_depletion_age``,
            ``median_fi_age`` and ``p_fi_ever``.
    """
    Y = sim["yearly_real"]
    ret = min(sim["retire_index"], Y.shape[0] - 1)
    at_ret, terminal = Y[ret], Y[-1]
    out = {
        "paths": int(Y.shape[1]),
        "median_at_retirement": float(np.median(at_ret)), "worst5_at_retirement": float(np.quantile(at_ret, 0.05)),
        "median_terminal": float(np.median(terminal)), "worst5_terminal": float(np.quantile(terminal, 0.05)),
        "p_depleted": float(np.isfinite(sim["depleted_at"]).mean()),
        "median_depletion_age": float(np.median(sim["depleted_at"][np.isfinite(sim["depleted_at"])])) if np.isfinite(sim["depleted_at"]).any() else None,
        "median_fi_age": float(np.median(sim["fi_at"][np.isfinite(sim["fi_at"])])) if np.isfinite(sim["fi_at"]).any() else None,
        "p_fi_ever": float(np.isfinite(sim["fi_at"]).mean()),
    }
    if x.fi_age is not None:
        out["p_fi_by_age"] = float((sim["fi_at"] <= x.fi_age).mean())
    if x.target is not None:
        out["p_target_at_retirement"] = float((at_ret >= x.target).mean())
    return out


def required_saving(x: LifeInputs, prob: float = 0.8, n: int = 1500) -> float:
    """Smallest monthly saving with P(target reached by retirement) >= prob, or with P(never running out) >= prob if no
    target. Same random draws for every trial, so the answer is monotone and stable.

    Args:
        x (LifeInputs): What is known about your life and money.
        prob (float): How sure it should be, from 0 to 1. Defaults to ``0.8``.
        n (int): How many lives or courses to simulate. Defaults to ``1500``.

    Returns:
        float: Smallest monthly saving with P(target reached by retirement) >= prob, or with P(never
            running out) >= prob if no target.

    Raises:
        ValueError: If ``hi > 1000000000.0``.
    """
    def ok(s: float) -> bool:
        """Whether a saving reaches the goal with the wanted certainty.

        Args:
            s (float): The monthly saving to try.

        Returns:
            bool: True if a saving reaches the goal with the wanted certainty, otherwise False.
        """
        o = life_outcomes(x, simulate_life(x, n=n, saving_override=s))
        return (o["p_target_at_retirement"] >= prob) if x.target is not None else (1 - o["p_depleted"] >= prob)
    lo, hi = 0.0, max(x.monthly_saving * 2, x.monthly_expenses)
    while not ok(hi):
        hi *= 2
        if hi > 1e9:
            raise ValueError("no realistic saving reaches that")
    for _ in range(22):
        mid = (lo + hi) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def safe_withdrawal_rate(years: float, expected_return: float, volatility: float, inflation: float = 0.06,
                         success: float = 0.9, n: int = 4000, seed: int = 5, inflation_vol: float = 0.015) -> float:
    """Highest starting withdrawal (% of the corpus, rising with inflation) that lasts *years* with P >= success.

    Args:
        years (float): How many years.
        expected_return (float): The return you expect in a year, as a share.
        volatility (float): How much the value goes up and down in a year.
        inflation (float): How much prices rise in a year. Defaults to ``0.06``.
        success (float): How often the money must last, from 0 to 1. Defaults to ``0.9``.
        n (int): How many lives or courses to simulate. Defaults to ``4000``.
        seed (int): Random seed. Defaults to ``5``.
        inflation_vol (float): How much inflation itself goes up and down. Defaults to ``0.015``.

    Returns:
        float: Highest starting withdrawal (% of the corpus, rising with inflation) that lasts
            *years* with P >= success.

    Raises:
        ValueError: If ``not 1 <= years <= 60``.
    """
    if not (1 <= years <= 60):
        raise ValueError("the horizon should be 1-60 years")
    rng = np.random.default_rng(seed)
    T = int(years)
    g = np.exp(expected_return - volatility ** 2 / 2 + volatility * rng.standard_normal((n, T)))
    infl = np.maximum(rng.normal(inflation, inflation_vol, (n, T)), -0.05)

    def lasts(rate: float) -> float:
        """How often the money lasts when this share is taken out each year.

        Args:
            rate (float): Rate (as a fraction unless noted).

        Returns:
            float: How often the money lasts when this share is taken out each year.
        """
        pot = np.ones(n)
        wd = np.full(n, rate)
        alive = np.ones(n, bool)
        for t in range(T):
            pot = (pot - wd) * g[:, t]
            alive &= pot > 0
            wd *= 1 + infl[:, t]
        return float(alive.mean())
    lo, hi = 0.0, 0.25
    for _ in range(40):
        mid = (lo + hi) / 2
        if lasts(mid) >= success:
            lo = mid
        else:
            hi = mid
    return lo * 100


def human_capital(annual_income: float, years: float, growth: float = 0.07, discount: float = 0.09,
                  risk_premium: float = 0.02) -> float:
    """PV of earnings to retirement, discounted at a rate that includes a premium for income risk.

    Args:
        annual_income (float): What you earn in a year.
        years (float): Number of years.
        growth (float): How much it grows in a year, as a share. Defaults to ``0.07``.
        discount (float): The yearly rate by which later money counts less, as a share. Defaults to
            ``0.09``.
        risk_premium (float): How unsure your income is, as a yearly rate. Defaults to ``0.02``.

    Returns:
        float: PV of earnings to retirement, discounted at a rate that includes a premium for income
            risk.

    Raises:
        ValueError: If ``annual_income <= 0 or years <= 0``.
    """
    if annual_income <= 0 or years <= 0:
        raise ValueError("give a positive income and years of work")
    r = discount + risk_premium
    return float(sum(annual_income * (1 + growth) ** t / (1 + r) ** (t + 1) for t in range(int(math.ceil(years)))))


def runway_months(liquid: float, monthly_expenses: float, monthly_emi: float = 0.0, severance: float = 0.0,
                  cut_pct: float = 0.0) -> float:
    """The months for which money lasts without an income.

    Args:
        liquid (float): What you could use at once.
        monthly_expenses (float): What you spend each month.
        monthly_emi (float): What you pay for loans each month. Defaults to ``0.0``.
        severance (float): What your employer pays you when you leave. Defaults to ``0.0``.
        cut_pct (float): By how much you could cut your spending, in percent. Defaults to ``0.0``.

    Returns:
        float: The months for which money lasts without an income.

    Raises:
        ValueError: If ``burn <= 0``.
    """
    burn = (monthly_expenses * (1 - cut_pct / 100)) + monthly_emi
    if burn <= 0:
        raise ValueError("monthly outgoings must be positive")
    return (liquid + severance) / burn


def prepay_vs_invest(loan_rate: float, years: float, expected_return: float, volatility: float = 0.15,
                     loan_tax_benefit_pct: float = 0.0, return_tax_pct: float = 12.5, n: int = 5000, seed: int = 9) -> dict:
    """Effective loan cost after any interest deduction vs post-tax investment return; P(investing ends ahead).

    Args:
        loan_rate (float): The loan's yearly interest, as a share.
        years (float): Number of years.
        expected_return (float): The return you expect in a year, as a share.
        volatility (float): How much the value goes up and down in a year. Defaults to ``0.15``.
        loan_tax_benefit_pct (float): How much of the interest the tax gives back, in percent.
            Defaults to ``0.0``.
        return_tax_pct (float): The tax on returns, in percent. Defaults to ``12.5``.
        n (int): How many lives or courses to simulate. Defaults to ``5000``.
        seed (int): Random seed. Defaults to ``9``.

    Returns:
        dict: A dictionary with ``loan_effective``, ``invest_median_post_tax``, ``p_invest_wins``,
            ``prepay_multiple`` and ``invest_p10_multiple``.
    """
    loan_eff = loan_rate * (1 - loan_tax_benefit_pct / 100)          # % a year
    rng = np.random.default_rng(seed)
    yrs = max(1, int(round(years)))
    g = np.exp(expected_return - volatility ** 2 / 2 + volatility * rng.standard_normal((n, yrs))).prod(axis=1)
    gain_after_tax = 1 + (g - 1) * np.where(g > 1, 1 - return_tax_pct / 100, 1)
    prepay = (1 + loan_eff / 100) ** yrs
    p_invest_wins = float((gain_after_tax > prepay).mean())
    median_inv = float(np.median(gain_after_tax)) ** (1 / yrs) - 1
    return {"loan_effective": loan_eff, "invest_median_post_tax": median_inv * 100, "p_invest_wins": p_invest_wins,
            "prepay_multiple": prepay, "invest_p10_multiple": float(np.quantile(gain_after_tax, 0.10))}


def opportunity_cost(amount: float, years: float, rate_pct: float, monthly: bool = False, inflation_pct: float = 0.0) -> dict:
    """What an expense would have grown to.

    Args:
        amount (float): Amount of money.
        years (float): Number of years.
        rate_pct (float): The yearly rate in percent.
        monthly (bool): Whether the expense comes every month, not once. Defaults to ``False``.
        inflation_pct (float): How much prices rise in a year, in percent. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``future_value``, ``spent`` and ``real_future_value``.
    """
    r = rate_pct / 100
    if monthly:
        m = r / 12
        fv = amount * (((1 + m) ** (years * 12) - 1) / m) if m else amount * years * 12
        spent = amount * years * 12
    else:
        fv, spent = amount * (1 + r) ** years, amount
    real = fv / (1 + inflation_pct / 100) ** years
    return {"future_value": fv, "spent": spent, "real_future_value": real}


def inflation_drag(balance: float, interest_pct: float, inflation_pct: float, slab_pct: float = 30.0) -> dict:
    """What inflation takes from money that lies in an account.

    Args:
        balance (float): The money in the account.
        interest_pct (float): What the account pays in a year, in percent.
        inflation_pct (float): How much prices rise in a year, in percent.
        slab_pct (float): Your tax rate in percent. Defaults to ``30.0``.

    Returns:
        dict: A dictionary with ``post_tax_rate``, ``real_rate``, ``yearly_real_change`` and
            ``ten_year_real_value``.
    """
    post_tax = interest_pct * (1 - slab_pct / 100 * 1.04)
    real = (1 + post_tax / 100) / (1 + inflation_pct / 100) - 1
    return {"post_tax_rate": post_tax, "real_rate": real * 100, "yearly_real_change": balance * real,
            "ten_year_real_value": balance * (1 + real) ** 10}


def recovery_years(drawdown: float, expected_return_pct: float) -> float:
    """The years until a loss is made up.

    Args:
        drawdown (float): How much was lost, as a share.
        expected_return_pct (float): The return you expect in a year, in percent.

    Returns:
        float: The years until a loss is made up.

    Raises:
        ValueError: If ``not 0 < drawdown < 1``.
    """
    if not 0 < drawdown < 1:
        raise ValueError("the fall must be between 0% and 100%")
    if expected_return_pct <= 0:
        return math.inf
    return math.log(1 / (1 - drawdown)) / math.log(1 + expected_return_pct / 100)


def reverse_stress(positions: list, target_loss_pct: float, debt_duration: float = 4.0) -> Optional[float]:
    """The stock-market fall (%) that, with crypto at 1.5x and property at 0.3x of it, produces target_loss_pct.

    Args:
        positions (list): The holdings.
        target_loss_pct (float): The loss you couldn't bear, in percent.
        debt_duration (float): How strongly bonds react to interest rates, in years. Defaults to
            ``4.0``.

    Returns:
        Optional[float]: The stock-market fall (%) that, with crypto at 1.5x and property at 0.3x of
            it, produces target_loss_pct. None when there is nothing to give.
    """
    total = sum(p.value for p in positions)
    if total <= 0:
        return None
    lo, hi = 0.0, 100.0
    shock = lambda f: {"market": -f, "crypto": -min(100, f * 1.5), "real_estate": -f * 0.3, "other": -f * 0.5}
    if -stress(positions, shock(100), debt_duration)["change_pct"] < target_loss_pct:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if -stress(positions, shock(mid), debt_duration)["change_pct"] >= target_loss_pct:
            hi = mid
        else:
            lo = mid
    return hi


# =============================================================================
# Tax-aware selling (FIFO-correct)
# =============================================================================

def lt_days(months: int) -> int:
    """Turn months into days.

    Args:
        months (int): Number of months.

    Returns:
        int: The number.
    """
    return int(round(months * 365.25 / 12))


def fifo_sale(lots: list[dict], qty: float, price: float, today: date, lt_months: int) -> dict:
    """Sell *qty* units at *price* taking the oldest lots first (mandatory for demat holdings). Splits ST and LT gains.

    Args:
        lots (list[dict]): The purchases, the oldest first.
        qty (float): How many pieces.
        price (float): The price.
        today (date): Today's date (injectable for tests).
        lt_months (int): From how many months a gain counts as long-term.

    Returns:
        dict: A dictionary with ``st_gain``, ``lt_gain``, ``lots`` and ``unfilled``.
    """
    left, st, lt, used = qty, 0.0, 0.0, []
    for lot in sorted(lots, key=lambda l: l["date"]):
        if left <= 1e-12:
            break
        take = min(left, lot["qty"])
        gain = take * (price - lot["price"])
        long_term = (today - lot["date"]).days > lt_days(lt_months)       # "more than 12 (or 24) months"
        if long_term:
            lt += gain
        else:
            st += gain
        used.append({"date": lot["date"], "qty": take, "price": lot["price"], "gain": gain, "long_term": long_term})
        left -= take
    return {"st_gain": st, "lt_gain": lt, "lots": used, "unfilled": max(0.0, left)}


# =============================================================================
# Manager
# =============================================================================

class LifePlanManager:
    """Life plan manager."""
    def __init__(self, db: Any, risk: RiskManager, currency: str = "₹", today_fn: Callable[[], date] = date.today,
                 sims: int = 3000) -> None:
        """Initialise the ``LifePlanManager``.

        Args:
            db (Any): Database handle.
            risk (RiskManager): Your risk manager, who knows the holdings.
            currency (str): Currency code. Defaults to ``'₹'``.
            today_fn (Callable[[], date]): Gives the present day; for tests. Defaults to
                ``date.today``.
            sims (int): How many lives or futures to simulate. Defaults to ``3000``.
        """
        self.db = db
        self.risk = risk
        self.currency = currency
        self._today = today_fn
        self.sims = sims

    def _m(self, v: float) -> str:
        """Write an amount in Indian style.

        Args:
            v (float): The amount.

        Returns:
            str: An amount in Indian style.
        """
        return self.risk._m(v)

    @staticmethod
    def _reply(text: str, data: Optional[dict] = None, confidence: float = 0.84) -> dict:
        """Build an answer.

        Args:
            text (str): The text to work on.
            data (Optional[dict]): Input data. Optional.
            confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.84``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {"response": text, "data": data or {}, "confidence": confidence}

    def _bad(self, exc: Exception) -> dict:
        """Say why something can't be calculated.

        Args:
            exc (Exception): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return self._reply(f"I can't work that out: {exc}.", confidence=0.4)

    @staticmethod
    def _n(e: dict, *k: str) -> Optional[float]:
        """Read the first of several details as a number.

        Args:
            e (dict): The exception that was raised.
            *k (str): The names to try, in this order.

        Returns:
            Optional[float]: The first of several details as a number.
        """
        from .fpwm import _num
        return _num(e, *k)

    @staticmethod
    def _a(e: dict, *k: str) -> Optional[float]:
        """Read the first of several details as an amount.

        Args:
            e (dict): The exception that was raised.
            *k (str): The names to try, in this order.

        Returns:
            Optional[float]: The first of several details as an amount.
        """
        from .fpwm import _amt
        return _amt(e, *k)

    def _d(self, e: dict, default: float, *k: str) -> float:
        """A number from the entities, or *default* only when it is absent (0% inflation or a 0% slab are real answers).

        Args:
            e (dict): The exception that was raised.
            default (float): What to give when nothing fits.
            *k (str): The names to try, in this order.

        Returns:
            float: A number from the entities, or *default* only when it is absent (0% inflation or
                a 0% slab are real answers).
        """
        v = self._n(e, *k)
        return default if v is None else v

    def _setting(self, key: str) -> Optional[float]:
        """Read an amount from the settings.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[float]: An amount from the settings.
        """
        return self.risk._setting(key)

    # ------------------------------------------------------------ digital twin

    def _inputs(self, e: dict) -> tuple[Optional[LifeInputs], list[str]]:
        """Collect what a life plan needs, from your words and your records, and name what is
        missing.

        Args:
            e (dict): The exception that was raised.

        Returns:
            tuple[Optional[LifeInputs], list[str]]: What a life plan needs.
        """
        a = self.risk.analyse(with_market=False)
        wealth = self._a(e, "wealth", "corpus", "savings") or a["total"]
        age = self._n(e, "age") or self._setting("age")
        retire = self._n(e, "retirement_age", "retire_age") or self._setting("retirement_age") or 60
        exp = self._a(e, "monthly_expenses", "expenses") or self.risk._monthly_expenses()
        save = self._a(e, "monthly_saving", "saving", "sip", "monthly")
        if save is None:
            inc = self._setting("monthly_income")
            save = max(0.0, inc - exp - (self._setting("monthly_emi") or 0)) if inc and exp else None
        missing = [k for k, v in (("age", age), ("monthly expenses", exp), ("monthly saving", save)) if v is None]
        if missing:
            return None, missing
        mu, vol = self.risk._blend(a) if a["positions"] else (0.10, 0.14)
        rv, vv = self._n(e, "return", "expected_return"), self._n(e, "volatility")
        x = LifeInputs(age=age, wealth=wealth, monthly_saving=save, monthly_expenses=exp, retire_age=retire,
                       end_age=self._n(e, "end_age", "life_expectancy") or 90,
                       expected_return=rv / 100 if rv is not None else mu, volatility=vv / 100 if vv is not None else vol,
                       inflation=self._d(e, 6.0, "inflation") / 100,
                       salary_growth=self._d(e, 7.0, "salary_growth", "income_growth") / 100,
                       job_loss_rate=self._d(e, 4.0, "job_loss_chance") / 100,
                       target=self._a(e, "target", "goal"), fi_age=self._n(e, "fi_age", "fire_age"),
                       retirement_spend_ratio=self._d(e, 100, "retirement_spending") / 100)
        return x, []

    def wealth_simulation(self, e: dict) -> dict:
        """Simulate your money until old age many times over.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        x, missing = self._inputs(e)
        if x is None:
            return self._reply("For the full simulation I need your " + ", ".join(missing) + ". For example: simulate my financial "
                               "life, age 30, saving 40,000 a month, expenses 50,000, retire at 55, target 5 crore.", confidence=0.5)
        try:
            sim = simulate_life(x, n=self.sims)
        except ValueError as exc:
            return self._bad(exc)
        o = life_outcomes(x, sim)
        text = (f"{o['paths']:,} simulated lives from age {x.age:g} (today's money throughout; salary growth, job loss, surprise "
                f"expenses, market crashes and variable inflation included): at retirement ({x.retire_age:g}) the middle outcome is "
                f"{self._m(o['median_at_retirement'])} and a bad one (worst 5%) {self._m(o['worst5_at_retirement'])}. ")
        if x.target is not None:
            text += f"Chance of having {self._m(x.target)} by then: {o['p_target_at_retirement']:.0%}. "
        text += (f"Chance of running out of money before {x.end_age:g}: {o['p_depleted']:.0%}"
                 + (f" (typically around age {o['median_depletion_age']:.0f})" if o["median_depletion_age"] else "") + ". ")
        if o["median_fi_age"]:
            text += f"Financial independence (25x yearly spending) typically arrives at {o['median_fi_age']:.0f}"
            text += (f"; by {x.fi_age:g} in {o['p_fi_by_age']:.0%} of lives. " if x.fi_age is not None else ". ")
        text += f"At {x.end_age:g} the middle estate is {self._m(o['median_terminal'])}. "
        try:
            need = required_saving(x, 0.8, n=min(1200, self.sims))
            goal = f"reach {self._m(x.target)}" if x.target is not None else "never run out"
            text += f"To {goal} in 8 of 10 lives you'd save about {self._m(need)} a month (now {self._m(x.monthly_saving)}). "
            o["saving_for_80"] = need
        except ValueError:
            pass
        text += (f"Assumptions: {x.expected_return:.1%} return, {x.volatility:.0%} volatility, {x.inflation:.0%} inflation; change any "
                 f"of them by saying so. " + DISCLAIMER)
        return self._reply(text, o | {"inputs": x.__dict__}, 0.82)

    def safe_withdrawal(self, e: dict) -> dict:
        """Say how much you can take out each year without running dry.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        years = self._n(e, "years", "horizon") or 30
        corpus = self._a(e, "corpus", "amount", "wealth")
        a = self.risk.analyse(with_market=False)
        mu, vol = self.risk._blend(a) if a["positions"] else (0.09, 0.12)
        rv, vv = self._n(e, "return"), self._n(e, "volatility")
        mu, vol = (rv / 100 if rv is not None else mu), (vv / 100 if vv is not None else vol)
        infl = self._d(e, 6.0, "inflation") / 100
        try:
            rates = {s: safe_withdrawal_rate(years, mu, vol, infl, s) for s in (0.8, 0.9, 0.95)}
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Over {years:g} years at {mu:.1%} expected return, {vol:.0%} volatility and {infl:.0%} inflation, a starting withdrawal "
                f"(then raised with inflation) of {rates[0.9]:.1f}% of the corpus lasts in 90% of simulations; {rates[0.95]:.1f}% for 95%, "
                f"{rates[0.8]:.1f}% for 80%.")
        if corpus:
            text += f" On {self._m(corpus)} that is about {self._m(corpus * rates[0.9] / 100 / 12)} a month to start."
        text += (" Indian inflation is higher than the US data behind the famous 4% rule, so a lower rate is normal here. The early "
                 "years matter most: a crash right after retiring (sequence-of-returns risk) is what breaks plans. " + DISCLAIMER)
        return self._reply(text, {"rates": rates, "years": years}, 0.82)

    def human_capital(self, e: dict) -> dict:
        """Work out what your future income is worth today.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        inc = self._a(e, "annual_income", "income", "salary")
        if inc is None and self._setting("monthly_income"):
            inc = self._setting("monthly_income") * 12
        age = self._n(e, "age") or self._setting("age")
        retire = self._n(e, "retirement_age") or self._setting("retirement_age") or 60
        if inc is None or age is None:
            return self._reply("Give your yearly income and age, for example: what is my human capital, income 18 lakh a year, age 28.",
                               confidence=0.5)
        try:
            hc = human_capital(inc, retire - age, self._d(e, 7, "growth") / 100, self._d(e, 9, "discount") / 100,
                               self._d(e, 2, "income_risk") / 100)
        except ValueError as exc:
            return self._bad(exc)
        fin = self.risk.analyse(with_market=False)["total"]
        text = (f"Your future earnings to age {retire:g} are worth about {self._m(hc)} today (income {self._m(inc)} a year growing "
                f"{self._d(e, 7, 'growth'):g}%, discounted with a premium for income risk). Your financial assets are "
                f"{self._m(fin)}, so {hc / (hc + fin):.0%} of your total wealth is still your ability to earn. That is what life and "
                f"disability cover protect, and a stable salary behaves like a bond, which is why a young earner can usually hold "
                f"more equity.")
        return self._reply(text, {"human_capital": hc, "financial": fin}, 0.84)

    def job_loss_runway(self, e: dict) -> dict:
        """Say how long you could live without your job.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.risk.analyse(with_market=False)
        liquid = self._a(e, "liquid", "savings") or a["liquidity"]["1 week"]
        exp = self._a(e, "monthly_expenses", "expenses") or self.risk._monthly_expenses()
        if not exp:
            return self._reply("Tell me your monthly expenses so I can work out how long you'd last without income.", confidence=0.5)
        emi = self._a(e, "emi") or self._setting("monthly_emi") or 0.0
        try:
            base = runway_months(liquid, exp, emi, self._a(e, "severance") or 0.0)
            lean = runway_months(liquid, exp, emi, self._a(e, "severance") or 0.0, cut_pct=30)
            slow = runway_months(a["liquidity"]["3 months"], exp, emi)
        except ValueError as exc:
            return self._bad(exc)
        verdict = "comfortable" if base >= 9 else "thin" if base < 4 else "adequate"
        text = (f"If your income stopped today, what you can raise within a week ({self._m(liquid)}) covers {base:.1f} months of spending "
                f"and EMIs ({self._m(exp + emi)} a month), or {lean:.1f} months if you cut spending by 30%. Counting what you could sell "
                f"within three months, {slow:.1f} months. That is {verdict}: typical job searches take 3-6 months, longer in a downturn, "
                f"which is also when markets are down. A 12-month income disruption needs {self._m(12 * (exp + emi))}.")
        return self._reply(text, {"months": base, "lean_months": lean, "with_3_month_assets": slow, "verdict": verdict}, 0.86)

    def prepay_or_invest(self, e: dict) -> dict:
        """Say whether to repay a loan early or to invest.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        rate, years = self._n(e, "loan_rate", "rate", "interest"), self._n(e, "years", "remaining_years")
        if rate is None or years is None:
            return self._reply("Give the loan's interest rate and years left, for example: prepay my 8.6% home loan with 15 years left "
                               "or invest in equity funds?", confidence=0.5)
        ret = self._d(e, 11.0, "expected_return", "return")
        benefit = self._d(e, 0.0, "tax_benefit")
        r = prepay_vs_invest(rate, years, ret / 100, self._d(e, 15, "volatility") / 100, benefit)
        text = (f"Prepaying earns a guaranteed {r['loan_effective']:.2f}% a year after tax (the interest you stop paying"
                + (f", net of a {benefit:g}% tax benefit" if benefit else "") + f"). Investing instead has a middle post-tax return of "
                f"about {r['invest_median_post_tax']:.1f}% at {ret:g}% expected, and ends ahead in {r['p_invest_wins']:.0%} of "
                f"{years:g}-year simulations. ")
        text += ("Investing has the edge on average, but prepaying is the risk-free choice; many people split the surplus."
                 if r["p_invest_wins"] > 0.6 else "Prepaying is the better or equal bet here, and it is guaranteed.")
        text += " Keep an emergency fund before doing either, and check your loan's prepayment charges (floating-rate home loans have none)."
        return self._reply(text, r, 0.84)

    def opportunity_cost(self, e: dict) -> dict:
        """Say what an expense costs you in the long run.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        amt = self._a(e, "amount", "cost", "price")
        if amt is None:
            return self._reply("What is the spend? For example: what does a 2,000 a month subscription really cost over 20 years.",
                               confidence=0.5)
        years = self._n(e, "years") or 20
        rate = self._d(e, 11.0, "rate", "return")
        monthly = str(e.get("monthly") or e.get("frequency") or "").lower() in ("true", "yes", "monthly", "1") or \
            "month" in str(e.get("raw_query") or "").lower()
        r = opportunity_cost(amt, years, rate, monthly, self._d(e, 6.0, "inflation"))
        text = (f"{'Spending ' + self._m(amt) + ' a month' if monthly else 'Spending ' + self._m(amt) + ' once'} instead of investing it at "
                f"{rate:g}% costs you about {self._m(r['future_value'])} in {years:g} years ({self._m(r['real_future_value'])} in today's "
                f"money) - against {self._m(r['spent'])} actually spent. That isn't a reason not to spend; it's the price tag.")
        return self._reply(text, r, 0.86)

    def inflation_drag(self, e: dict) -> dict:
        """Say what inflation takes from your savings.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        bal = self._a(e, "balance", "amount") or self._setting("liquid_savings")
        if not bal:
            return self._reply("How much sits in savings or FDs, and at what interest? For example: 8 lakh in savings at 3%.", confidence=0.5)
        rate = self._d(e, 3.0, "interest", "rate")
        infl = self._d(e, 6.0, "inflation")
        slab = self._n(e, "slab", "tax_rate")
        r = inflation_drag(bal, rate, infl, 30.0 if slab is None else slab)
        text = (f"{self._m(bal)} earning {rate:g}% keeps {r['post_tax_rate']:.2f}% after tax, so against {infl:g}% inflation it "
                f"{'loses' if r['real_rate'] < 0 else 'gains'} {abs(r['real_rate']):.2f}% a year in buying power: about "
                f"{self._m(abs(r['yearly_real_change']))} a year. In ten years it buys what {self._m(r['ten_year_real_value'])} buys today. "
                f"Keep only your emergency fund in cash; liquid or arbitrage funds and sweep FDs usually beat a savings account.")
        return self._reply(text, r, 0.86)

    def lifestyle_inflation(self, e: Optional[dict] = None) -> dict:
        """Say whether your spending grows faster than prices.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        today = self._today()
        try:
            from .planning import monthly_spend_average
            def avg(end: date) -> Optional[float]:
                """The average monthly spending before a day.

                Args:
                    end (date): End of the range.

                Returns:
                    Optional[float]: The average monthly spending before a day.
                """
                rows = self.db.get_expenses_between((end - timedelta(days=125)).isoformat(), (end + timedelta(days=1)).isoformat())
                return monthly_spend_average(rows, end)
            now, then = avg(today), avg(today - timedelta(days=365))
        except Exception:
            logger.debug("lifeplan: no expense history", exc_info=True)
            now = then = None
        if not now or not then:
            return self._reply("I need at least 15 months of logged expenses to compare this year's spending with last year's.",
                               confidence=0.5)
        growth = now / then - 1
        infl = self._d(e or {}, 6.0, "inflation") / 100
        real = (1 + growth) / (1 + infl) - 1
        text = (f"You now spend about {self._m(now)} a month against {self._m(then)} a year ago: {growth:+.1%}, or {real:+.1%} after "
                f"{infl:.0%} inflation. " + ("That is lifestyle inflation: your spending grew faster than prices. Fine if your income grew "
                "faster still; if not, it eats into saving." if real > 0.02 else "Your lifestyle hasn't crept up beyond inflation."))
        return self._reply(text, {"now": now, "year_ago": then, "growth": growth, "real_growth": real}, 0.84)

    # ------------------------------------------------------------ counterfactuals, behaviour, journal

    def _lots(self, name: Optional[str] = None) -> list[dict]:
        """Your purchases, the oldest first.

        Args:
            name (Optional[str]): Name to use. Optional.

        Returns:
            list[dict]: Your purchases, the oldest first.
        """
        out = []
        try:
            rows = self.db.get_investments()
        except Exception:
            rows = []
        for r in rows:
            if name and str(r.get("name") or "").lower() != name.lower():
                continue
            try:
                d = datetime.fromisoformat(str(r.get("logged_at"))[:19].replace(" ", "T")).date()
            except ValueError:
                continue
            out.append({"name": r["name"], "type": r.get("type") or "", "qty": float(r.get("quantity") or 0),
                        "price": float(r.get("buy_price") or 0), "date": d})
        return sorted(out, key=lambda l: l["date"])

    def counterfactual(self, e: dict) -> dict:
        """Work out where you would stand with another choice.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        actual, alt = str(e.get("name") or e.get("actual") or "").strip(), str(e.get("alternative") or e.get("instead") or "").strip()
        if not actual or not alt:
            return self._reply("Which holding, and what instead? For example: what if I had bought NIFTYBEES instead of my TCS.", confidence=0.5)
        lots = [l for l in self._lots(actual) if l["qty"] > 0]
        if not lots:
            return self._reply(f"I don't see purchases of {actual} in your investments.", confidence=0.5)
        ha = self.risk._history(alt)
        if ha is None or ha[0] is None:
            return self._reply(f"I need dated price history for {alt}.", confidence=0.4)
        dates, prices = ha
        idx = {d: i for i, d in enumerate(dates)}

        def price_on(d: date) -> Optional[float]:
            """The price on a day, or shortly before.

            Args:
                d (date): The day.

            Returns:
                Optional[float]: The price on a day, or shortly before. None when there is nothing
                    to give.
            """
            for k in range(7):
                key = (d + timedelta(days=k)).isoformat()
                if key in idx:
                    return float(prices[idx[key]])
            return None
        invested, alt_units, skipped = 0.0, 0.0, 0
        for l in lots:
            p = price_on(l["date"])
            if p is None:
                skipped += 1
                continue
            invested += l["qty"] * l["price"]
            alt_units += l["qty"] * l["price"] / p
        if invested <= 0:
            return self._reply(f"My price history for {alt} doesn't reach back to your {actual} purchase dates.", confidence=0.4)
        alt_value = alt_units * float(prices[-1])
        pos = next((p for p in self.risk.positions() if p.name.lower() == actual.lower()), None)
        act_value = pos.value * (invested / pos.cost) if pos and pos.cost else None
        text = f"The {self._m(invested)} you put into {actual} on those dates would be worth {self._m(alt_value)} today in {alt}"
        if act_value:
            diff = act_value - alt_value
            text += (f"; your {actual} is worth about {self._m(act_value)}, so your choice is {'ahead' if diff >= 0 else 'behind'} by "
                     f"{self._m(abs(diff))}" + ("" if pos.priced else " (at cost, as no live price was available)"))
        text += "." + (f" {skipped} purchase(s) fell outside the price history and were left out." if skipped else "")
        text += " Hindsight comparisons judge outcomes, not decisions: a good decision can still lose."
        return self._reply(text, {"invested": invested, "alternative_value": alt_value, "actual_value": act_value}, 0.82)

    def behaviour_check(self, e: Optional[dict] = None) -> dict:
        """Look for costly habits in your trades, such as selling winners too early.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        lots = self._lots()
        buys = [l for l in lots if l["qty"] > 0]
        sells = [l for l in lots if l["qty"] < 0]
        if len(buys) < 3:
            return self._reply("I need a few more logged investments (at least three purchases) to look for patterns.", confidence=0.5)
        notes, data = [], {}
        span_m = max(1.0, (buys[-1]["date"] - buys[0]["date"]).days / 30.44)
        per_m = len(lots) / span_m
        data["trades_per_month"] = per_m
        if per_m > 6:
            notes.append(f"Frequent trading ({per_m:.0f} transactions a month): costs and short-term tax add up, and trading more "
                         "often tends to lower returns (overconfidence)")
        by: dict[str, list] = {}
        for l in buys:
            by.setdefault(l["name"].lower(), []).append(l)
        chase = down = 0
        for ls in by.values():
            for prev, cur in zip(ls, ls[1:]):
                if cur["price"] > prev["price"] * 1.15:
                    chase += 1
                elif cur["price"] < prev["price"] * 0.85:
                    down += 1
        data |= {"bought_higher": chase, "averaged_down": down}
        if chase >= 2 and chase > down:
            notes.append(f"{chase} times you added to a holding after it had risen 15%+ (performance chasing / recency bias)")
        if down >= 3:
            notes.append(f"{down} times you added after a 15%+ fall: deliberate averaging is fine; doing it to avoid admitting a "
                         "mistake is anchoring")
        if sells:
            avg_cost = {}
            for l in buys:
                k = l["name"].lower()
                q, c = avg_cost.get(k, (0.0, 0.0))
                avg_cost[k] = (q + l["qty"], c + l["qty"] * l["price"])
            winners = sum(1 for s in sells if s["name"].lower() in avg_cost and s["price"] > avg_cost[s["name"].lower()][1] / max(avg_cost[s["name"].lower()][0], 1e-9))
            data["sold_at_gain_share"] = winners / len(sells)
            if winners / len(sells) > 0.75 and len(sells) >= 4:
                notes.append(f"{winners} of {len(sells)} sales were winners: selling gains while holding losers (disposition effect) "
                             "is costly after tax")
        a = self.risk.analyse(with_market=False)
        cw = a["class_weights"]
        if cw.get("crypto", 0) > 0.15:
            notes.append(f"Crypto is {cw['crypto']:.0%} of the portfolio: a lottery-like bet that large is usually overconfidence")
        if a["concentration"]["top1"] > 0.35:
            notes.append(f"{a['concentration']['top'][0][0]} is {a['concentration']['top1']:.0%} of investments (familiarity bias is a "
                         "common reason)")
        months = {}
        for l in buys:
            months[(l["date"].year, l["date"].month)] = months.get((l["date"].year, l["date"].month), 0) + l["qty"] * l["price"]
        if len(months) >= 6:
            vals = np.array(list(months.values()))
            cv = float(vals.std() / vals.mean()) if vals.mean() else 0
            data["investing_regularity"] = cv
            if cv > 1.2:
                notes.append("Investing comes in bursts rather than steadily; an SIP removes the urge to time the market")
        text = ("Patterns in your investment log: " + "; ".join(notes) + "." if notes else
                "No strong behavioural red flags in your investment log: steady, not over-traded, not chasing.")
        text += " This reads only what you logged; it can't see why you did it."
        return self._reply(text, data | {"flags": notes}, 0.8)

    def log_decision(self, e: dict) -> dict:
        """Save a money decision, to look back at it later.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        what = str(e.get("decision") or e.get("what") or "").strip()
        if not what:
            return self._reply("What did you decide? For example: log decision: bought 50 HDFCBANK because the valuation is low, "
                               "expect 15% in a year, review in 12 months.", confidence=0.5)
        if len(what) > 300:
            return self._reply("Keep the decision under 300 characters.", confidence=0.4)
        months = self._n(e, "review_months")
        months = 12 if months is None else max(0.0, months)
        review = date.fromordinal(self._today().toordinal() + int(months * 30.44)).isoformat()
        did = self.db.add_decision(self._today().isoformat(), what, str(e.get("reason") or "")[:500],
                                   str(e.get("expected") or e.get("expectation") or "")[:300], review)
        return self._reply(f"Logged decision #{did}: {what}. I'll bring it up for review on {review}, so you can compare what happened "
                           f"with what you expected.", {"id": did, "review_on": review}, 0.9)

    def review_decisions(self, e: Optional[dict] = None) -> dict:
        """Look back at money decisions, or save how one turned out.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = e or {}
        if e.get("id") and (e.get("outcome") or e.get("verdict")):
            try:
                ok = self.db.review_decision(int(float(e["id"])), str(e.get("outcome") or "")[:500], str(e.get("verdict") or "")[:40])
            except ValueError:
                ok = False
            return self._reply(f"Recorded the outcome for decision #{e['id']}." if ok else f"There's no decision #{e['id']}.",
                               confidence=0.9 if ok else 0.5)
        try:
            rows = self.db.get_decisions()
        except Exception:
            rows = []
        if not rows:
            return self._reply("Your decision journal is empty. Log one with: log decision ... because ..., expect ...", confidence=0.6)
        today = self._today().isoformat()
        due = [r for r in rows if r["review_on"] <= today and not r["verdict"]]
        reviewed = [r for r in rows if r["verdict"]]
        good = sum(1 for r in reviewed if r["verdict"].lower() in ("good", "right", "worked", "yes"))
        text = f"{len(rows)} decisions logged, {len(reviewed)} reviewed"
        text += f" ({good} judged good)." if reviewed else "."
        if due:
            text += " Due for review: " + "; ".join(f"#{r['id']} {r['decision']} (expected: {r['expected'] or 'not stated'})" for r in due[:5])
            text += ". Say, for example: decision 3 outcome up 4%, verdict bad."
        return self._reply(text, {"decisions": rows, "due": due}, 0.86)

    # ------------------------------------------------------------ selling, stress, sensitivity

    def tax_aware_sell(self, e: dict) -> dict:
        """Choose what to sell for the least tax.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        target = self._a(e, "amount", "raise")
        if target is None:
            return self._reply("How much do you need to raise? For example: I need 3 lakh, what should I sell with least tax.", confidence=0.5)
        from .rules import RULES
        cg = RULES["capital_gains"]
        today = self._today()
        slab = self._d(e, 30.0, "slab") / 100
        exemption_left = self._a(e, "exemption_left") or float(cg["equity"]["ltcg_exemption"])
        options, soon = [], []
        for p in self.risk.positions():
            if p.cls in ("cash", "real_estate") or p.type == "bond":
                continue
            lots = [l for l in self._lots(p.name) if l["qty"] > 0]
            if not lots or p.quantity <= 0:
                continue
            price = p.value / p.quantity
            equity = p.cls in ("equity", "equity_fund")
            lt_m = int(cg["equity"]["long_term_months"] if equity else cg["other"]["long_term_months"])
            qty = min(p.quantity, target / price)
            s = fifo_sale(lots, qty, price, today, lt_m)
            st_rate = float(cg["equity"]["stcg_rate"]) if equity else slab
            lt_rate = float(cg["equity"]["ltcg_rate"]) if equity else float(cg["other"]["ltcg_rate"])
            tax = max(0.0, s["st_gain"]) * st_rate + max(0.0, s["lt_gain"] - (exemption_left if equity else 0)) * lt_rate
            raised = qty * price
            options.append({"name": p.name, "raised": raised, "tax": tax * 1.04, "per_rupee": tax * 1.04 / raised if raised else 0,
                            "st_gain": s["st_gain"], "lt_gain": s["lt_gain"], "priced": p.priced})
            for l in s["lots"]:
                if not l["long_term"] and l["gain"] > 0:
                    turns = l["date"] + timedelta(days=lt_days(lt_m) + 1)
                    wait = (turns - today).days
                    if 0 < wait <= 60:
                        saving = l["gain"] * (st_rate - lt_rate) * 1.04
                        soon.append((p.name, wait, saving))
        if not options:
            return self._reply("I don't see sellable holdings with dated purchases.", confidence=0.5)
        options.sort(key=lambda o: o["per_rupee"])
        plan, left = [], target
        for o in options:
            if left <= 0:
                break
            take = min(left, o["raised"])
            plan.append((o["name"], take, o["tax"] * take / o["raised"] if o["raised"] else 0))
            left -= take
        tax_total = sum(t for _, _, t in plan)
        text = (f"To raise {self._m(target)} with the least tax: " + "; ".join(f"sell {self._m(a)} of {n} (tax about {self._m(t)})" for n, a, t in plan)
                + f". Estimated tax {self._m(tax_total)} including cess" + (f"; {self._m(left)} couldn't be raised from sellable holdings" if left > 1 else "")
                + ". Within each holding the oldest units are treated as sold first (FIFO is mandatory for demat shares and fund units), "
                  "so the choice that matters is which holding to sell and when.")
        if soon:
            best = max(soon, key=lambda s: s[2])
            text += f" Waiting {best[1]} days on {best[0]} would turn some units long-term and save about {self._m(best[2])}."
        losers = [o["name"] for o in options if o["st_gain"] + o["lt_gain"] < 0]
        if losers:
            text += " Selling at a loss (" + ", ".join(losers[:3]) + ") also books a loss to set off against gains."
        text += " Values use live prices where available, otherwise cost. Check your broker's capital gains statement before selling."
        return self._reply(text, {"plan": plan, "options": options, "wait": soon}, 0.82)

    def reverse_stress_test(self, e: dict) -> dict:
        """Find out which fall in the market would hurt you.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.risk.analyse(with_market=False)
        if not a["positions"]:
            return self.risk._empty()
        loss = self._n(e, "loss", "loss_pct", "percent")
        if loss is None:
            amt = self._a(e, "amount")
            loss = amt / a["total"] * 100 if amt else 20.0
        f = reverse_stress(a["positions"], loss, self.risk.cfg["debt_duration"])
        if f is None:
            return self._reply(f"Even a total stock-market wipe-out wouldn't cost you {loss:g}% of the portfolio: most of it is in cash, "
                               "debt or property.", {"loss_pct": loss}, 0.82)
        exp = a["monthly_expenses"]
        text = (f"It would take a stock-market fall of about {f:.0f}% (with crypto falling 1.5x as much and property 0.3x) to cut your "
                f"{self._m(a['total'])} portfolio by {loss:g}% ({self._m(a['total'] * loss / 100)}).")
        hist = [("2008 (Nifty fell roughly 60%)", 60), ("2020 Covid (roughly 38%)", 38)]
        worse = [n for n, d in hist if d >= f]
        text += (" Past Indian crashes that deep: " + ", ".join(worse) + "." if worse else " That is deeper than any recent Indian crash.")
        if exp:
            text += f" That loss equals {a['total'] * loss / 100 / exp:.0f} months of your spending."
        return self._reply(text, {"market_fall": f, "loss_pct": loss}, 0.82)

    def recovery_time(self, e: dict) -> dict:
        """Say how long a loss takes to make up.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        fall = self._n(e, "fall", "drawdown", "loss")
        if fall is None:
            return self._reply("How big a fall? For example: how long to recover from a 40% crash.", confidence=0.5)
        a = self.risk.analyse(with_market=False)
        mu = self._n(e, "return")
        mu = mu if mu is not None else (self.risk._blend(a)[0] * 100 if a["positions"] else 10.0)
        try:
            yrs = recovery_years(fall / 100, mu)
        except ValueError as exc:
            return self._bad(exc)
        sip = self._a(e, "monthly", "sip")
        text = (f"After a {fall:g}% fall you need a {(1 / (1 - fall / 100) - 1):.0%} gain to get back. At {mu:.1f}% a year that takes about "
                f"{yrs:.1f} years without adding money.")
        if sip and a["total"]:
            v, m, months = a["total"] * (1 - fall / 100), mu / 1200, 0
            while v < a["total"] and months < 600:
                v = v * (1 + m) + sip
                months += 1
            text += f" Keeping up {self._m(sip)} a month gets your balance back in about {months / 12:.1f} years (new money included)."
        text += " The Nifty took roughly six years to regain its 2008 peak but under a year after the 2020 crash; recoveries vary hugely."
        return self._reply(text, {"years": yrs, "return": mu}, 0.84)

    def sensitivity_analysis(self, e: Optional[dict] = None) -> dict:
        """Show which changes would move your wealth most.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.risk.analyse(with_market=True)
        if not a["positions"]:
            return self.risk._empty()
        dur = self.risk.cfg["debt_duration"]
        mkt = stress(a["positions"], {"market": -1}, dur)["change"]
        rates = stress(a["positions"], {"rates_bps": 100}, dur)["change"]
        gold = stress(a["positions"], {"gold": -10}, dur)["change"]
        crypto = stress(a["positions"], {"crypto": -10}, dur)["change"]
        infl = -a["total"] * 0.01
        text = (f"How {self._m(a['total'])} reacts: stock market -1% -> {self._m(mkt)}; interest rates +1% -> {self._m(rates)} "
                f"(bond and debt prices); gold -10% -> {self._m(gold)}; crypto -10% -> {self._m(crypto)}; one extra point of inflation "
                f"for a year -> {self._m(infl)} of buying power. Equity moves use each holding's measured beta where history exists.")
        return self._reply(text, {"market_1pct": mkt, "rates_100bps": rates, "gold_10pct": gold, "crypto_10pct": crypto,
                                  "inflation_1pt": infl}, 0.84)
