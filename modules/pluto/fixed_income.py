"""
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
"""
from __future__ import annotations

import math
from datetime import date
from typing import Any, Callable, Optional

import numpy as np

from .logging_config import get_logger

logger = get_logger(__name__)

DICGC_LIMIT = 500_000.0          # per depositor per bank, principal + interest
MAX_BONDS = 100
DISCLAIMER = "Bond maths assumes the issuer pays as promised unless a default probability is given; check the offer document."


# =============================================================================
# Core bond maths
# =============================================================================

def _check(face: float, coupon_pct: float, years: float, freq: int) -> None:
    """Refuse impossible values for a bond.

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays.

    Raises:
        ValueError: If ``freq not in (1, 2, 4, 12)``.
    """
    if not (math.isfinite(face) and face > 0):
        raise ValueError("face value must be positive")
    if not (math.isfinite(coupon_pct) and 0 <= coupon_pct <= 50):
        raise ValueError("the coupon must be between 0 and 50%")
    if not (math.isfinite(years) and 0 < years <= 100):
        raise ValueError("years to maturity must be between 0 and 100")
    if freq not in (1, 2, 4, 12):
        raise ValueError("coupons must be paid 1, 2, 4 or 12 times a year")


def cash_flows(face: float, coupon_pct: float, years: float, freq: int = 2, call_price: Optional[float] = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """(times in years, amounts). A part period at the start is allowed (years not a multiple of 1/freq).

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.
        call_price (Optional[float]): What is paid when the bond is called back. Optional.

    Returns:
        tuple[np.ndarray, np.ndarray]: In this order: ``t`` and ``cf``.
    """
    _check(face, coupon_pct, years, freq)
    n = max(1, math.ceil(years * freq - 1e-9))
    t = years - np.arange(n - 1, -1, -1) / freq
    cf = np.full(n, face * coupon_pct / 100 / freq)
    cf[-1] += face if call_price is None else call_price
    return t, cf


def bond_price(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int = 2,
               call_price: Optional[float] = None) -> float:
    """Present value at the yield (compounded freq times a year).

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        ytm_pct (float): The return in a year until the end, in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.
        call_price (Optional[float]): What is paid when the bond is called back. Optional.

    Returns:
        float: Present value at the yield (compounded freq times a year).

    Raises:
        ValueError: If ``y <= -1``.
    """
    t, cf = cash_flows(face, coupon_pct, years, freq, call_price)
    y = ytm_pct / 100 / freq
    if y <= -1:
        raise ValueError("yield too negative")
    return float(np.sum(cf / (1 + y) ** (t * freq)))


def ytm(price: float, face: float, coupon_pct: float, years: float, freq: int = 2,
        call_price: Optional[float] = None) -> float:
    """Yield (% a year) that prices the bond at *price*, by bisection (robust for any sane bond).

    Args:
        price (float): The price.
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.
        call_price (Optional[float]): What is paid when the bond is called back. Optional.

    Returns:
        float: Yield (% a year) that prices the bond at *price*, by bisection (robust for any sane
            bond).

    Raises:
        ValueError: If ``flo * fhi > 0``.
    """
    if not (math.isfinite(price) and price > 0):
        raise ValueError("price must be positive")
    t, cf = cash_flows(face, coupon_pct, years, freq, call_price)
    if np.any(cf < 0) or not np.any(cf > 0):
        raise ValueError("Expected nonnegative bond cash flows")
    keep = cf > 0
    periods = t[keep] * freq
    log_cf = np.log(cf[keep])
    target = math.log(price)
    def gap(rate):
        """How far a rate's present value is from the price, as a difference of logarithms so that it can't overflow.

        Args:
            rate (float): The yearly rate in percent.

        Returns:
            float: Zero at the bond's yield, negative above it.
        """
        terms = log_cf - periods * math.log1p(rate / (100 * freq))
        peak = float(terms.max())
        return peak + math.log(math.fsum(math.exp(float(v)-peak) for v in terms)) - target
    lo, hi = -99.0 * freq + 1e-6, 200.0
    if gap(lo) < 0 or gap(hi) > 0:
        raise ValueError("Price outside supported yield interval")
    for _ in range(200):
        mid = (lo + hi) / 2
        if hi - lo < 1e-10:
            break
        if gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def yield_to_call(price: float, face: float, coupon_pct: float, years_to_call: float, call_price: float,
                  freq: int = 2) -> float:
    """The yield if a bond is called back early.

    Args:
        price (float): The price.
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        years_to_call (float): In how many years the bond can be called back.
        call_price (float): What is paid when the bond is called back.
        freq (int): How often a year the bond pays. Defaults to ``2``.

    Returns:
        float: The yield if a bond is called back early.
    """
    return ytm(price, face, coupon_pct, years_to_call, freq, call_price=call_price)


def yield_to_worst(price: float, face: float, coupon_pct: float, years: float, calls: list[tuple[float, float]],
                   freq: int = 2) -> dict:
    """Lowest of the yield to maturity and every yield to call. calls: [(years_to_call, call_price), ...].

    Args:
        price (float): The price.
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        years (float): Number of years.
        calls (list[tuple[float, float]]): The dates in years at which the bond can be called back,
            each with its price.
        freq (int): How often a year the bond pays. Defaults to ``2``.

    Returns:
        dict: A dictionary with ``worst``, ``scenario`` and ``all``.
    """
    rows = [("maturity", years, ytm(price, face, coupon_pct, years, freq))]
    for yc, cp in calls:
        if 0 < yc < years:
            rows.append((f"call in {yc:g} years at {cp:g}", yc, yield_to_call(price, face, coupon_pct, yc, cp, freq)))
    worst = min(rows, key=lambda r: r[2])
    return {"worst": worst[2], "scenario": worst[0], "all": rows}


def macaulay_duration(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int = 2) -> float:
    """The average time until a bond's money is back, in years.

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        ytm_pct (float): The return in a year until the end, in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.

    Returns:
        float: The average time until a bond's money is back, in years.
    """
    t, cf = cash_flows(face, coupon_pct, years, freq)
    disc = cf / (1 + ytm_pct / 100 / freq) ** (t * freq)
    return float(np.sum(t * disc) / np.sum(disc))


def modified_duration(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int = 2) -> float:
    """How much a bond's price moves when yields change by one point, in percent.

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        ytm_pct (float): The return in a year until the end, in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.

    Returns:
        float: How much a bond's price moves when yields change by one point, in percent.
    """
    return macaulay_duration(face, coupon_pct, ytm_pct, years, freq) / (1 + ytm_pct / 100 / freq)


def convexity(face: float, coupon_pct: float, ytm_pct: float, years: float, freq: int = 2) -> float:
    """Annual convexity (the C in dP/P = -D dy + C/2 dy^2, with dy as a decimal).

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        ytm_pct (float): The return in a year until the end, in percent.
        years (float): Number of years.
        freq (int): How often a year the bond pays. Defaults to ``2``.

    Returns:
        float: Annual convexity (the C in dP/P = -D dy + C/2 dy^2, with dy as a decimal).
    """
    t, cf = cash_flows(face, coupon_pct, years, freq)
    y = ytm_pct / 100 / freq
    k = t * freq
    p = np.sum(cf / (1 + y) ** k)
    return float(np.sum(cf * k * (k + 1) / (1 + y) ** (k + 2)) / p / freq ** 2)


def price_change(mod_dur: float, conv: float, dy_bps: float) -> float:
    """Fractional price change for a yield move of dy_bps basis points.

    Args:
        mod_dur (float): How much the price reacts to the yield.
        conv (float): How much the yield's effect itself changes.
        dy_bps (float): The change of the yield, in hundredths of a point.

    Returns:
        float: Fractional price change for a yield move of dy_bps basis points.
    """
    dy = dy_bps / 10_000
    return -mod_dur * dy + 0.5 * conv * dy ** 2


def accrued_interest(face: float, coupon_pct: float, freq: int, days_since_coupon: int, days_in_period: int) -> float:
    """The interest that has gathered since the last coupon.

    Args:
        face (float): What the bond pays back at the end.
        coupon_pct (float): The bond's yearly interest in percent.
        freq (int): How often a year the bond pays.
        days_since_coupon (int): The days since the last coupon.
        days_in_period (int): The days between two coupons.

    Returns:
        float: The interest that has gathered since the last coupon.

    Raises:
        ValueError: If ``not (0 <= days_since_coupon <= days_in_period and days_in_period > 0)``.
    """
    if not (0 <= days_since_coupon <= days_in_period and days_in_period > 0):
        raise ValueError("days since the last coupon must be within the coupon period")
    return face * coupon_pct / 100 / freq * days_since_coupon / days_in_period


def tbill_yield(price: float, face: float, days: int) -> dict:
    """RBI convention: yield = (face - price) / price x 365 / days. Also the discount yield and the effective annual.

    Args:
        price (float): The price.
        face (float): What the bond pays back at the end.
        days (int): Number of days.

    Returns:
        dict: A dictionary with ``yield``, ``discount_yield`` and ``effective_annual``.

    Raises:
        ValueError: If ``not (0 < price < face and 0 < days <= 366)``.
    """
    if not (0 < price < face and 0 < days <= 366):
        raise ValueError("price must be below face and the tenor at most 366 days")
    y = (face - price) / price * 365 / days
    return {"yield": y * 100, "discount_yield": (face - price) / face * 365 / days * 100,
            "effective_annual": ((face / price) ** (365 / days) - 1) * 100}


def expected_credit_loss(exposure: float, pd_pct: float, lgd_pct: float, years: float = 1.0) -> dict:
    """ECL = PD x LGD x EAD, with PD compounded over *years* (pd_pct is a one-year default probability).

    Args:
        exposure (float): How much the borrower would owe.
        pd_pct (float): How likely it is that the borrower can't pay, in percent.
        lgd_pct (float): How much is lost if the borrower can't pay, in percent.
        years (float): How many years. Defaults to ``1.0``.

    Returns:
        dict: A dictionary with ``pd_cumulative``, ``ecl``, ``ecl_pct`` and ``spread_needed_pct``.

    Raises:
        ValueError: If ``not (exposure > 0 and 0 <= pd_pct <= 100 and (0 <= lgd_pct <= 100) ...``.
    """
    if not (exposure > 0 and 0 <= pd_pct <= 100 and 0 <= lgd_pct <= 100 and years > 0):
        raise ValueError("check the exposure, default probability and loss given default")
    pd_cum = 1 - (1 - pd_pct / 100) ** years
    ecl = exposure * pd_cum * lgd_pct / 100
    return {"pd_cumulative": pd_cum, "ecl": ecl, "ecl_pct": ecl / exposure * 100,
            "spread_needed_pct": pd_pct * lgd_pct / 100}      # yearly spread that compensates expected loss


def post_tax_yield(yield_pct: float, slab_pct: float, kind: str = "taxable") -> float:
    """After-tax yield. 'taxable' (bond interest, FD, T-bill gain: slab + 4% cess), 'tax_free' (tax-free bonds).

    Args:
        yield_pct (float): The return in a year, in percent.
        slab_pct (float): Your tax rate in percent.
        kind (str): Kind of item. Defaults to ``'taxable'``.

    Returns:
        float: The number.
    """
    if kind == "tax_free":
        return yield_pct
    return yield_pct * (1 - slab_pct / 100 * 1.04)


def build_ladder(amount: float, years: int, yields: Optional[dict[int, float]] = None) -> list[dict]:
    """Equal amounts maturing each year for *years* years; with yields per maturity, the income each rung earns.

    Args:
        amount (float): Amount of money.
        years (int): How many years.
        yields (Optional[dict[int, float]]): The return for each term, in percent. Optional.

    Returns:
        list[dict]: Equal amounts maturing each year for *years* years; with yields per maturity,
            the income each rung earns.

    Raises:
        ValueError: If ``not (amount > 0 and 1 <= years <= 30)``.
    """
    if not (amount > 0 and 1 <= years <= 30):
        raise ValueError("give a positive amount and 1-30 years")
    per = amount / years
    out = []
    for y in range(1, years + 1):
        yl = (yields or {}).get(y)
        out.append({"maturity_years": y, "amount": per, "yield": yl, "annual_income": per * yl / 100 if yl is not None else None})
    return out


def nelson_siegel(t: np.ndarray, b0: float, b1: float, b2: float, tau: float) -> np.ndarray:
    """The yield for each term on a smooth curve.

    Args:
        t (np.ndarray): The terms in years.
        b0 (float): The level of the yields in the long run.
        b1 (float): How far short terms lie from that level.
        b2 (float): How strongly the curve bends in the middle.
        tau (float): How fast the curve bends.

    Returns:
        np.ndarray: The yield for each term on a smooth curve.
    """
    t = np.maximum(np.asarray(t, float), 1e-6)
    x = t / tau
    f1 = (1 - np.exp(-x)) / x
    return b0 + b1 * f1 + b2 * (f1 - np.exp(-x))


def fit_nelson_siegel(maturities: list[float], yields: list[float]) -> dict:
    """Least squares for (b0, b1, b2) on a grid of tau; returns the parameters, fitted curve and RMSE (pp).

    Args:
        maturities (list[float]): The terms in years.
        yields (list[float]): The return for each term, in percent.

    Returns:
        dict: A dictionary with ``b0``, ``b1``, ``b2``, ``tau``, ``rmse``, ``curve`` and ``shape``.

    Raises:
        ValueError: If ``m.size < 3 or m.size != y.size or np.any(m <= 0)``.
    """
    m, y = np.asarray(maturities, float), np.asarray(yields, float)
    if m.size < 3 or m.size != y.size or np.any(m <= 0):
        raise ValueError("give at least three maturities with their yields")
    best = None
    for tau in np.linspace(0.3, 10, 98):
        x = m / tau
        f1 = (1 - np.exp(-x)) / x
        A = np.column_stack([np.ones_like(m), f1, f1 - np.exp(-x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
        if best is None or rmse < best[0]:
            best = (rmse, coef, tau)
    rmse, (b0, b1, b2), tau = best
    grid = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
    return {"b0": float(b0), "b1": float(b1), "b2": float(b2), "tau": float(tau), "rmse": rmse,
            "curve": {g: float(nelson_siegel(np.array([g]), b0, b1, b2, tau)[0]) for g in grid},
            "shape": "inverted" if b1 > 0.25 else "flat" if abs(b1) <= 0.25 else "upward sloping"}


def deposit_insurance(deposits: dict[str, float], limit: float = DICGC_LIMIT) -> dict:
    """Per bank: insured and uninsured amounts against the per-depositor-per-bank cover.

    Args:
        deposits (dict[str, float]): What lies at each bank.
        limit (float): Up to which sum each bank's deposits are insured. Defaults to
            ``DICGC_LIMIT``.

    Returns:
        dict: A dictionary with ``rows``, ``uninsured_total`` and ``limit``.
    """
    rows = []
    for bank, amt in sorted(deposits.items(), key=lambda kv: -kv[1]):
        rows.append({"bank": bank, "amount": amt, "insured": min(amt, limit), "uninsured": max(0.0, amt - limit)})
    return {"rows": rows, "uninsured_total": sum(r["uninsured"] for r in rows), "limit": limit}


# =============================================================================
# Manager
# =============================================================================

def _bank_of(name: str) -> str:
    """The bank in the name of a deposit.

    Args:
        name (str): Name to use.

    Returns:
        str: The bank in the name of a deposit.
    """
    words = [w for w in str(name).replace("-", " ").split() if w.lower() not in ("fd", "rd", "fixed", "deposit", "savings", "account", "bank")]
    return (words[0] if words else str(name)).upper()


class FixedIncomeManager:
    """Fixed income manager."""
    def __init__(self, db: Any, currency: str = "₹", today_fn: Callable[[], date] = date.today) -> None:
        """Initialise the ``FixedIncomeManager``.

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
        from .fpwm import indian_money
        return indian_money(v, self.currency)

    @staticmethod
    def _reply(text: str, data: Optional[dict] = None, confidence: float = 0.86) -> dict:
        """Build an answer.

        Args:
            text (str): The text to work on.
            data (Optional[dict]): Input data. Optional.
            confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.86``.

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
    def _n(e: dict, *keys: str) -> Optional[float]:
        """Read the first of several details as a number.

        Args:
            e (dict): The exception that was raised.
            *keys (str): The names to try, in this order.

        Returns:
            Optional[float]: The first of several details as a number.
        """
        from .fpwm import _num
        return _num(e, *keys)

    @staticmethod
    def _a(e: dict, *keys: str) -> Optional[float]:
        """Read the first of several details as an amount.

        Args:
            e (dict): The exception that was raised.
            *keys (str): The names to try, in this order.

        Returns:
            Optional[float]: The first of several details as an amount.
        """
        from .fpwm import _amt
        return _amt(e, *keys)

    def _freq(self, e: dict) -> int:
        """Read how often a year a bond pays; twice without a word about it.

        Args:
            e (dict): The exception that was raised.

        Returns:
            int: How often a year a bond pays.
        """
        raw = str(e.get("frequency") or e.get("freq") or "").lower()
        return {"annual": 1, "yearly": 1, "1": 1, "semi": 2, "half": 2, "2": 2, "quarter": 4, "4": 4, "month": 12, "12": 12}.get(
            next((k for k in ("annual", "yearly", "semi", "half", "quarter", "month", "12", "4", "2", "1") if k in raw), ""), 2)

    def _years(self, e: dict) -> Optional[float]:
        """Read the years to maturity, also from a date.

        Args:
            e (dict): The exception that was raised.

        Returns:
            Optional[float]: The years to maturity.
        """
        y = self._n(e, "years", "maturity_years", "tenor")
        if y is None and e.get("maturity"):
            try:
                d = date.fromisoformat(str(e["maturity"])[:10])
                y = (d - self._today()).days / 365.25
            except ValueError:
                y = None
        return y

    # ------------------------------------------------------------ one bond

    def bond_calc(self, e: dict) -> dict:
        """Work out yield, duration and risk of a bond.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        face = self._a(e, "face", "face_value") or 100.0
        coupon = self._n(e, "coupon", "coupon_rate")
        years = self._years(e)
        price = self._a(e, "price", "clean_price")
        y_in = self._n(e, "ytm", "yield")
        if coupon is None or years is None or (price is None and y_in is None):
            return self._reply("Give the coupon, years to maturity and either the price or the yield, for example: a 7.18% G-Sec "
                               "maturing in 2033 priced at 101.5 (face 100, half-yearly coupons).", confidence=0.5)
        freq = self._freq(e)
        try:
            y = ytm(price, face, coupon, years, freq) if price is not None else y_in
            p = price if price is not None else bond_price(face, coupon, y, years, freq)
            mac, mod, cv = macaulay_duration(face, coupon, y, years, freq), modified_duration(face, coupon, y, years, freq), \
                convexity(face, coupon, y, years, freq)
            calls = []
            if self._n(e, "call_years") is not None:
                calls = [(self._n(e, "call_years"), self._a(e, "call_price") or face)]
            ytw = yield_to_worst(p, face, coupon, years, calls, freq) if calls else None
        except ValueError as exc:
            return self._bad(exc)
        up, down = price_change(mod, cv, 100), price_change(mod, cv, -100)
        text = (f"At {p:.2f} per {face:g} face, the bond yields {y:.2f}% to maturity (coupon {coupon:g}%, {years:.1f} years, "
                f"{freq}x a year). Macaulay duration {mac:.2f} years, modified {mod:.2f}, convexity {cv:.1f}: a 1% rise in yields "
                f"cuts the price about {abs(up):.1%}; a 1% fall lifts it about {down:.1%}.")
        if ytw:
            text += f" Yield to worst: {ytw['worst']:.2f}% ({ytw['scenario']})."
        current = face * coupon / 100 / p * 100
        text += f" Current yield {current:.2f}%. " + DISCLAIMER
        return self._reply(text, {"price": p, "ytm": y, "macaulay": mac, "modified": mod, "convexity": cv,
                                  "current_yield": current, "ytw": ytw, "plus_100bps": up, "minus_100bps": down}, 0.9)

    def tbill_yield(self, e: dict) -> dict:
        """Work out the yield of a treasury bill.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        price, days = self._a(e, "price"), self._n(e, "days", "tenor_days")
        face = self._a(e, "face") or 100.0
        if price is None or days is None:
            return self._reply("Give the T-bill's price and days to maturity, for example: 91-day T-bill at 98.6.", confidence=0.5)
        try:
            r = tbill_yield(price, face, int(days))
        except ValueError as exc:
            return self._bad(exc)
        return self._reply(f"A {int(days)}-day T-bill at {price:g} (face {face:g}) yields {r['yield']:.2f}% a year "
                           f"(effective annual {r['effective_annual']:.2f}%; discount yield {r['discount_yield']:.2f}%). "
                           f"The gain is taxed at your slab rate.", r, 0.9)

    # ------------------------------------------------------------ book

    def _book(self) -> list[dict]:
        """The bonds in your book.

        Returns:
            list[dict]: The bonds in your book.
        """
        try:
            return list(self.db.get_bonds())
        except Exception:
            logger.debug("fixed_income: no bonds table", exc_info=True)
            return []

    def add_bond(self, e: dict) -> dict:
        """Save a bond in your book.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.

        Raises:
            ValueError: If ``len(self._book()) >= MAX_BONDS and name.lower() not in {b['name'].l...``.
        """
        name = str(e.get("name") or e.get("bond") or "").strip()
        coupon, years = self._n(e, "coupon", "coupon_rate"), self._years(e)
        qty = self._n(e, "quantity", "units") or 1.0
        face = self._a(e, "face", "face_value") or 100.0
        price = self._a(e, "price") or face
        if not name or coupon is None or years is None:
            return self._reply("Give the bond's name, coupon and maturity, for example: add bond 7.18% GS 2033, coupon 7.18, maturing "
                               "2033-08-14, 50 units at 101.5.", confidence=0.5)
        if not (0 < len(name) <= 60):
            return self._reply("Use a shorter name (up to 60 characters).", confidence=0.4)
        try:
            _check(face, coupon, years, self._freq(e))
            if len(self._book()) >= MAX_BONDS and name.lower() not in {b["name"].lower() for b in self._book()}:
                raise ValueError(f"the book holds at most {MAX_BONDS} bonds")
            maturity = (str(e.get("maturity"))[:10] if e.get("maturity") else
                        date.fromordinal(self._today().toordinal() + int(years * 365.25)).isoformat())
            self.db.upsert_bond(name, face, coupon, maturity, self._freq(e), price, qty,
                                str(e.get("rating") or "").upper()[:10], str(e.get("kind") or "bond")[:20])
        except ValueError as exc:
            return self._bad(exc)
        return self._reply(f"Saved {name}: {qty:g} x {face:g} face, {coupon:g}% coupon, maturing {maturity}, price {price:g}.",
                           {"name": name}, 0.9)

    def remove_bond(self, e: dict) -> dict:
        """Remove a bond from your book.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = str(e.get("name") or e.get("bond") or "").strip()
        if not name:
            return self._reply("Which bond should I remove?", confidence=0.5)
        ok = self.db.delete_bond(name)
        return self._reply(f"Removed {name}." if ok else f"There's no bond called {name!r} in your book.", confidence=0.9 if ok else 0.5)

    def _analyse_book(self) -> dict:
        """Work out every bond in your book and their totals.

        Returns:
            dict: A dictionary with ``rows``, ``live`` and ``agg``.
        """
        rows, today = [], self._today()
        for b in self._book():
            years = (date.fromisoformat(b["maturity"]) - today).days / 365.25
            if years <= 0:
                rows.append({**b, "matured": True})
                continue
            y = ytm(b["price"], b["face"], b["coupon"], years, int(b["freq"]))
            value = b["price"] * b["quantity"]
            rows.append({**b, "matured": False, "years": years, "ytm": y, "value": value,
                         "mod": modified_duration(b["face"], b["coupon"], y, years, int(b["freq"])),
                         "conv": convexity(b["face"], b["coupon"], y, years, int(b["freq"])),
                         "income": b["face"] * b["coupon"] / 100 * b["quantity"]})
        live = [r for r in rows if not r["matured"]]
        tot = sum(r["value"] for r in live)
        agg = {"value": tot, "income": sum(r["income"] for r in live)}
        if tot:
            for k in ("ytm", "mod", "conv", "years"):
                agg[k] = sum(r[k] * r["value"] for r in live) / tot
        return {"rows": rows, "live": live, "agg": agg}

    def list_bonds(self, e: Optional[dict] = None) -> dict:
        """List your bonds with yield and risk.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        b = self._analyse_book()
        if not b["rows"]:
            return self._reply("Your bond book is empty. Add one with, for example: add bond 7.18% GS 2033, coupon 7.18, maturing "
                               "2033-08-14, 50 units at 101.5.", confidence=0.6)
        a = b["agg"]
        lines = [f"{r['name']}: {self._m(r['value'])}, yield {r['ytm']:.2f}%, duration {r['mod']:.1f}, matures {r['maturity']}"
                 for r in b["live"]]
        text = (f"Bond book {self._m(a['value'])}, {self._m(a['income'])} a year in coupons; weighted yield {a.get('ytm', 0):.2f}%, "
                f"modified duration {a.get('mod', 0):.2f} (a 1% rise in rates costs about {self._m(a['value'] * a.get('mod', 0) / 100)}). "
                + "; ".join(lines) + ".")
        matured = [r["name"] for r in b["rows"] if r["matured"]]
        if matured:
            text += " Already matured (remove or reinvest): " + ", ".join(matured) + "."
        return self._reply(text, {"bonds": b["rows"], "aggregate": a}, 0.88)

    def rate_shock(self, e: dict) -> dict:
        """Show what a change of interest rates would do to your bonds.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        bps = self._n(e, "bps", "basis_points")
        if bps is None:
            pct = self._n(e, "change", "rate_change", "percent")
            if pct is not None:
                bps = pct * 100
        if bps is None:
            return self._reply("By how much do rates move? For example: what happens to my bonds if RBI cuts rates by 1%.",
                               confidence=0.5)
        direction = str(e.get("direction") or "").lower()
        if direction in ("cut", "down", "fall", "reduce") and bps > 0:
            bps = -bps
        b = self._analyse_book()
        if not b["live"]:
            return self._reply("Add your bonds first (add bond ...) and I'll show what a rate move does to them.", confidence=0.6)
        rows = []
        for r in b["live"]:
            chg = price_change(r["mod"], r["conv"], bps) * r["value"]
            rows.append((r["name"], chg))
        total = sum(c for _, c in rows)
        text = (f"If yields move {bps:+.0f} bps across the curve, your {self._m(b['agg']['value'])} bond book changes by about "
                f"{self._m(total)} ({total / b['agg']['value']:+.1%}): " + "; ".join(f"{n} {self._m(c)}" for n, c in sorted(rows, key=lambda x: x[1]))
                + ". A repo-rate change rarely moves every maturity equally; long bonds react most to expectations."
                + (" Held to maturity, the coupons and principal don't change; only the price before maturity does." if total < 0 else ""))
        return self._reply(text, {"bps": bps, "change": total, "rows": rows}, 0.86)

    def bond_ladder(self, e: dict) -> dict:
        """Spread an amount over bonds that mature year after year.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        amount, years = self._a(e, "amount", "corpus"), self._n(e, "years", "rungs")
        if amount is None or years is None:
            return self._reply("How much to ladder, and over how many years? For example: ladder 10 lakh over 5 years.", confidence=0.5)
        yields = {}
        for k, v in (e.get("yields") or {}).items() if isinstance(e.get("yields"), dict) else []:
            try:
                yields[int(k)] = float(v)
            except (TypeError, ValueError):
                pass
        try:
            rungs = build_ladder(amount, int(years), yields or None)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Split {self._m(amount)} into {int(years)} rungs of {self._m(rungs[0]['amount'])}, maturing one a year. Each year one "
                f"rung returns its money: spend it or roll it into a new {int(years)}-year bond at the far end, so you are never "
                f"forced to sell at a bad price and you average out interest-rate cycles. G-Secs, SDLs and T-bills via RBI Retail "
                f"Direct, or high-rated corporate bonds and FDs, all work as rungs.")
        if yields:
            inc = sum(r["annual_income"] or 0 for r in rungs)
            text += f" With the yields you gave, the ladder earns about {self._m(inc)} a year."
        return self._reply(text, {"rungs": rungs}, 0.86)

    def credit_loss(self, e: dict) -> dict:
        """Work out the loss to expect from a borrower.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        exp_, pd_ = self._a(e, "exposure", "amount"), self._n(e, "pd", "default_probability")
        lgd = self._n(e, "lgd", "loss_given_default")
        lgd = 60.0 if lgd is None else lgd
        years = self._n(e, "years") or 1.0
        if exp_ is None or pd_ is None:
            return self._reply("Give the amount and the one-year default probability (from the rating), for example: 5 lakh in a bond "
                               "with 2% default probability for 3 years. I assume 60% loss given default unless you say otherwise.",
                               confidence=0.5)
        try:
            r = expected_credit_loss(exp_, pd_, lgd, years)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Expected credit loss on {self._m(exp_)} over {years:g} years: {self._m(r['ecl'])} ({r['ecl_pct']:.2f}%), from a "
                f"{r['pd_cumulative']:.1%} chance of default and {lgd:g}% loss if it happens. To be paid for that risk the bond should "
                f"yield at least {r['spread_needed_pct']:.2f}% a year more than a G-Sec of the same maturity, before any reward for "
                f"illiquidity. The real loss is all-or-nothing, not this average.")
        return self._reply(text, r, 0.86)

    def compare_post_tax_yield(self, e: dict) -> dict:
        """Compare what interest from different sources leaves after tax.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        slab = self._n(e, "slab", "tax_rate")
        slab = 30.0 if slab is None else slab
        opts = []
        for key, label, kind in (("fd", "Fixed deposit", "taxable"), ("bond", "Taxable bond / G-Sec", "taxable"),
                                 ("tbill", "T-bill", "taxable"), ("tax_free", "Tax-free bond", "tax_free"),
                                 ("debt_fund", "Debt fund (bought after Mar 2023: slab rate)", "taxable")):
            v = self._n(e, key, f"{key}_yield")
            if v is not None:
                opts.append((label, v, post_tax_yield(v, slab, kind)))
        infl = self._n(e, "inflation")
        if not opts:
            return self._reply("Give the yields to compare, for example: FD 7.5%, tax-free bond 5.8%, G-Sec 7.1%, at a 30% slab.",
                               confidence=0.5)
        opts.sort(key=lambda o: -o[2])
        text = f"After tax at a {slab:g}% slab (plus cess): " + "; ".join(f"{l} {v:g}% -> {p:.2f}%" for l, v, p in opts) + "."
        if infl is not None:
            text += " After " + f"{infl:g}% inflation: " + "; ".join(f"{l} {p - infl:+.2f}%" for l, _, p in opts) + "."
        text += f" Best after tax: {opts[0][0]}. Interest is taxed yearly as it accrues; also compare liquidity and credit risk."
        return self._reply(text, {"options": opts, "slab": slab}, 0.88)

    def yield_curve(self, e: dict) -> dict:
        """Judge the shape of the yield curve.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        pts = e.get("points") or e.get("yields")
        mats, ys = [], []
        if isinstance(pts, dict):
            for k, v in pts.items():
                try:
                    mats.append(float(str(k).rstrip("yY"))); ys.append(float(str(v).rstrip("%")))
                except ValueError:
                    continue
        if len(mats) < 3:
            return self._reply("Give at least three points of the curve, for example: 3 months 5.6%, 1 year 5.8%, 5 years 6.4%, "
                               "10 years 6.6%, 30 years 7.1%.", confidence=0.5)
        try:
            r = fit_nelson_siegel(mats, ys)
        except ValueError as exc:
            return self._bad(exc)
        c = r["curve"]
        text = (f"The curve you gave is {r['shape']}: fitted yields 1 year {c[1]:.2f}%, 2 years {c[2]:.2f}%, 5 years {c[5]:.2f}%, "
                f"10 years {c[10]:.2f}%, 30 years {c[30]:.2f}% (Nelson-Siegel, error {r['rmse']:.2f} percentage points). "
                f"Long-run level about {r['b0']:.2f}%. An inverted curve has often come before slowdowns; an upward slope pays you "
                f"to lock in longer maturities.")
        return self._reply(text, r, 0.85)

    def deposit_insurance_check(self, e: Optional[dict] = None) -> dict:
        """Check whether your deposits at each bank are within the insured limit.

        Args:
            e (Optional[dict]): The exception that was raised. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from .risk import classify
        deps: dict[str, float] = {}
        try:
            rows = self.db.get_investments()
        except Exception:
            rows = []
        for r in rows:
            cls = classify(str(r.get("type") or ""), str(r.get("name") or ""))
            t = str(r.get("type") or "").lower()
            if cls in ("debt", "cash") and any(w in t for w in ("fd", "fixed", "deposit", "rd", "savings", "bank", "cash")):
                deps[_bank_of(r["name"])] = deps.get(_bank_of(r["name"]), 0.0) + float(r.get("quantity") or 0) * float(r.get("buy_price") or 0)
        if not deps:
            return self._reply("I don't see any bank deposits in your investments. Log FDs with the bank's name, for example: "
                               "track investment SBI FD, type fixed deposit, 1 unit at 6 lakh.", confidence=0.6)
        r = deposit_insurance(deps)
        over = [x for x in r["rows"] if x["uninsured"] > 0]
        text = "Deposits per bank against the DICGC cover of " + self._m(DICGC_LIMIT) + " per depositor per bank (principal and interest): " \
            + "; ".join(f"{x['bank']} {self._m(x['amount'])}" for x in r["rows"]) + "."
        if over:
            text += (" Not insured: " + "; ".join(f"{x['bank']} {self._m(x['uninsured'])}" for x in over)
                     + ". Spreading it across banks, or holding the excess in G-Secs or T-bills, removes that bank risk.")
        else:
            text += " Everything is within the cover."
        text += " Cooperative credit societies are not covered at all. I group by the first word of each name, so name deposits by bank."
        return self._reply(text, r, 0.86)
