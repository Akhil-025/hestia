"""
modules/pluto/fundamentals.py  -  company analysis from financial-statement figures

Pure functions (published formulas, tested against worked examples):
    dcf, reverse_dcf, comparables, dupont, altman_z, piotroski_f, beneish_m, wacc, roic_vs_wacc,
    fcf_analysis, earnings_quality, debt_sustainability

FundamentalsManager: one intent per analysis. Figures come from what you tell Pluto (in any unit, as long as one
analysis uses one unit). For the two-year tests (Piotroski, Beneish) give last year's figure with a `_prev` suffix, e.g.
net_income and net_income_prev. Economic moat and management quality are judgements, not formulas, so they are not scored;
ROIC staying above WACC for years is the measurable sign of a moat and is reported as such.
"""
from __future__ import annotations

from core.money import money as _money

import math
import statistics
from typing import Any, Optional

from .logging_config import get_logger

logger = get_logger(__name__)

DISCLAIMER = "Scores and valuations are only as good as the figures and assumptions behind them; this is analysis, not a recommendation."


def _pos(*vals: float) -> None:
    """Refuse values that aren't numbers.

    Args:
        *vals (float): The figures to check.

    Raises:
        ValueError: If ``not (isinstance(v, (int, float)) and math.isfinite(v))``.
    """
    for v in vals:
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            raise ValueError("every figure must be a number")


# =============================================================================
# Valuation
# =============================================================================

def dcf(fcf: float, growth_pct: float, years: int, discount_pct: float, terminal_pct: float,
        net_debt: float = 0.0, shares: Optional[float] = None) -> dict:
    """Two-stage DCF: FCF grows at growth_pct for *years*, then at terminal_pct forever (Gordon growth).

    Args:
        fcf (float): The cash that is left to the company in a year.
        growth_pct (float): How much it grows in a year, in percent.
        years (int): How many years.
        discount_pct (float): The yearly rate by which later money counts less, in percent.
        terminal_pct (float): How much it grows for ever after, in percent.
        net_debt (float): What the company owes, less its cash. Defaults to ``0.0``.
        shares (Optional[float]): How many shares there are. Optional.

    Returns:
        dict: A dictionary with ``pv_forecast``, ``terminal_value``, ``pv_terminal``,
            ``enterprise_value``, ``equity_value``, ``per_share`` and ``terminal_share``.

    Raises:
        ValueError: If ``r <= gt``.
    """
    _pos(fcf, growth_pct, discount_pct, terminal_pct, net_debt)
    if not 1 <= years <= 30:
        raise ValueError("the explicit forecast should be 1-30 years")
    r, g, gt = discount_pct / 100, growth_pct / 100, terminal_pct / 100
    if r <= gt:
        raise ValueError("the discount rate must be above the terminal growth rate")
    flows, cf = [], fcf
    for t in range(1, years + 1):
        cf *= 1 + g
        flows.append(cf / (1 + r) ** t)
    tv = cf * (1 + gt) / (r - gt)
    pv_tv = tv / (1 + r) ** years
    ev = sum(flows) + pv_tv
    equity = ev - net_debt
    return {"pv_forecast": sum(flows), "terminal_value": tv, "pv_terminal": pv_tv, "enterprise_value": ev,
            "equity_value": equity, "per_share": equity / shares if shares else None,
            "terminal_share": pv_tv / ev if ev else None}


def dcf_sensitivity(fcf: float, growth_pct: float, years: int, discount_pct: float, terminal_pct: float,
                    net_debt: float, shares: Optional[float]) -> dict:
    """Show how a company's value changes with the assumptions.

    Args:
        fcf (float): The cash that is left to the company in a year.
        growth_pct (float): How much it grows in a year, in percent.
        years (int): Number of years.
        discount_pct (float): The yearly rate by which later money counts less, in percent.
        terminal_pct (float): How much it grows for ever after, in percent.
        net_debt (float): What the company owes, less its cash.
        shares (Optional[float]): How many shares there are.

    Returns:
        dict: How a company's value changes with the assumptions.
    """
    out = {}
    for dr in (-1, 0, 1):
        for dg in (-0.5, 0, 0.5):
            try:
                v = dcf(fcf, growth_pct, years, discount_pct + dr, terminal_pct + dg, net_debt, shares)
                out[(discount_pct + dr, terminal_pct + dg)] = v["per_share"] if shares else v["equity_value"]
            except ValueError:
                out[(discount_pct + dr, terminal_pct + dg)] = None
    return out


def reverse_dcf(price: float, shares: float, fcf: float, years: int, discount_pct: float, terminal_pct: float,
                net_debt: float = 0.0) -> float:
    """Growth (% a year over *years*) the market price implies, by bisection.

    Args:
        price (float): The price of a share.
        shares (float): How many shares there are.
        fcf (float): The cash that is left to the company in a year.
        years (int): How many years.
        discount_pct (float): The yearly rate by which later money counts less, in percent.
        terminal_pct (float): How much it grows for ever after, in percent.
        net_debt (float): What the company owes, less its cash. Defaults to ``0.0``.

    Returns:
        float: Growth (% a year over *years*) the market price implies, by bisection.

    Raises:
        ValueError: If ``f(hi) < 0``.
    """
    _pos(price, shares, fcf)
    if price <= 0 or shares <= 0 or fcf <= 0:
        raise ValueError("price, shares and free cash flow must be positive")
    target = price * shares + net_debt
    f = lambda g: dcf(fcf, g, years, discount_pct, terminal_pct, 0.0)["enterprise_value"] - target
    lo, hi = -50.0, 200.0
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        raise ValueError("the price implies growth above 200% a year")
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def comparables(metric_value: float, peer_multiples: list[float], net_debt: float = 0.0, shares: Optional[float] = None,
                enterprise: bool = False) -> dict:
    """Value from the median peer multiple (P/E on EPS or earnings, or EV/EBITDA on EBITDA when enterprise=True).

    Args:
        metric_value (float): The company's figure that is compared, such as its profit.
        peer_multiples (list[float]): How many times this figure similar companies cost.
        net_debt (float): What the company owes, less its cash. Defaults to ``0.0``.
        shares (Optional[float]): How many shares there are. Optional.
        enterprise (bool): Whether the figure is about the whole company with its debts, not only
            the shares. Defaults to ``False``.

    Returns:
        dict: A dictionary with ``median``, ``low``, ``high``, ``implied``, ``equity_value``,
            ``per_share`` and ``range``.

    Raises:
        ValueError: If ``len(peers) < 2``.
    """
    peers = [float(x) for x in peer_multiples if isinstance(x, (int, float)) and math.isfinite(x) and x > 0]
    if len(peers) < 2:
        raise ValueError("give at least two peer multiples")
    med = statistics.median(peers)
    implied = metric_value * med
    equity = implied - net_debt if enterprise else implied
    return {"median": med, "low": min(peers), "high": max(peers), "implied": implied, "equity_value": equity,
            "per_share": equity / shares if shares and enterprise else None,
            "range": (metric_value * statistics.quantiles(peers, n=4)[0], metric_value * statistics.quantiles(peers, n=4)[2])
            if len(peers) >= 4 else (metric_value * min(peers), metric_value * max(peers))}


# =============================================================================
# Quality and distress scores
# =============================================================================

def dupont(net_income: float, revenue: float, assets: float, equity: float, ebt: Optional[float] = None,
           ebit: Optional[float] = None) -> dict:
    """Take the return on equity apart into its causes.

    Args:
        net_income (float): The company's profit after tax.
        revenue (float): What the company sold for.
        assets (float): Everything the company owns.
        equity (float): What belongs to the shareholders.
        ebt (Optional[float]): The profit before tax. Optional.
        ebit (Optional[float]): The profit before interest and tax. Optional.

    Returns:
        dict: A dictionary with ``roe``, ``net_margin``, ``asset_turnover`` and
            ``equity_multiplier``.

    Raises:
        ValueError: If ``revenue <= 0 or assets <= 0 or equity <= 0``.
    """
    _pos(net_income, revenue, assets, equity)
    if revenue <= 0 or assets <= 0 or equity <= 0:
        raise ValueError("revenue, assets and equity must be positive")
    margin, turnover, leverage = net_income / revenue, revenue / assets, assets / equity
    out = {"roe": margin * turnover * leverage, "net_margin": margin, "asset_turnover": turnover, "equity_multiplier": leverage}
    if ebt and ebit:
        out |= {"tax_burden": net_income / ebt, "interest_burden": ebt / ebit, "operating_margin": ebit / revenue}
    return out


def altman_z(working_capital: float, retained_earnings: float, ebit: float, market_equity: float, sales: float,
             total_assets: float, total_liabilities: float, model: str = "public") -> dict:
    """'public' (manufacturers, 1968): zones 2.99 / 1.81. 'emerging' (Z'', non-manufacturers and emerging markets, with
    book equity in place of market equity): zones 2.60 / 1.10.

    Args:
        working_capital (float): What the company can use at short notice.
        retained_earnings (float): The profits that stayed in the company.
        ebit (float): The profit before interest and tax.
        market_equity (float): What all shares together cost.
        sales (float): What the company sold for.
        total_assets (float): Everything the company owns.
        total_liabilities (float): Everything the company owes.
        model (str): Name of the model to use. Defaults to ``'public'``.

    Returns:
        dict: A dictionary with ``z``, ``zone``, ``model`` and ``ratios``.

    Raises:
        ValueError: If ``total_assets <= 0 or total_liabilities <= 0``.
    """
    _pos(working_capital, retained_earnings, ebit, market_equity, sales, total_assets, total_liabilities)
    if total_assets <= 0 or total_liabilities <= 0:
        raise ValueError("total assets and liabilities must be positive")
    x1, x2, x3 = working_capital / total_assets, retained_earnings / total_assets, ebit / total_assets
    x4, x5 = market_equity / total_liabilities, sales / total_assets
    if model == "emerging":
        z = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
        safe, grey = 2.60, 1.10
    else:
        z = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * x4 + 1.0 * x5
        safe, grey = 2.99, 1.81
    zone = "safe" if z > safe else "grey" if z >= grey else "distress"
    return {"z": z, "zone": zone, "model": model, "ratios": {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5}}


PIOTROSKI_KEYS = ("net_income", "cfo", "total_assets", "long_term_debt", "current_assets", "current_liabilities",
                  "shares", "gross_profit", "revenue")


def piotroski_f(cur: dict, prev: dict) -> dict:
    """Nine pass/fail tests on profitability, leverage/liquidity and efficiency (Piotroski 2000).

    Args:
        cur (dict): Database cursor.
        prev (dict): The figures of the year before.

    Returns:
        dict: A dictionary with ``score``, ``tests`` and ``verdict``.

    Raises:
        ValueError: If ``k not in d``.
    """
    for d in (cur, prev):
        for k in PIOTROSKI_KEYS:
            if k not in d:
                raise ValueError(f"missing {k}")
            _pos(d[k])
    roa = lambda d: d["net_income"] / d["total_assets"]
    tests = {
        "positive net income": cur["net_income"] > 0,
        "positive operating cash flow": cur["cfo"] > 0,
        "return on assets improved": roa(cur) > roa(prev),
        "cash flow above net income": cur["cfo"] > cur["net_income"],
        "long-term debt ratio fell": cur["long_term_debt"] / cur["total_assets"] < prev["long_term_debt"] / prev["total_assets"],
        "current ratio improved": cur["current_assets"] / cur["current_liabilities"] > prev["current_assets"] / prev["current_liabilities"],
        "no new shares issued": cur["shares"] <= prev["shares"],
        "gross margin improved": cur["gross_profit"] / cur["revenue"] > prev["gross_profit"] / prev["revenue"],
        "asset turnover improved": cur["revenue"] / cur["total_assets"] > prev["revenue"] / prev["total_assets"],
    }
    score = sum(tests.values())
    return {"score": score, "tests": tests, "verdict": "strong" if score >= 7 else "weak" if score <= 3 else "middling"}


BENEISH_KEYS = ("receivables", "revenue", "cogs", "current_assets", "ppe", "total_assets", "depreciation", "sga",
                "net_income", "cfo", "current_liabilities", "long_term_debt")


def beneish_m(cur: dict, prev: dict) -> dict:
    """Eight-variable M-score (Beneish 1999). Above -1.78 the pattern resembles past manipulators; -2.22 is a stricter cut.

    Args:
        cur (dict): Database cursor.
        prev (dict): The figures of the year before.

    Returns:
        dict: A dictionary with ``m``, ``indices`` and ``manipulation``.

    Raises:
        ValueError: If ``k not in d``.
    """
    for d in (cur, prev):
        for k in BENEISH_KEYS:
            if k not in d:
                raise ValueError(f"missing {k}")
            _pos(d[k])
    gm = lambda d: (d["revenue"] - d["cogs"]) / d["revenue"]
    aq = lambda d: 1 - (d["current_assets"] + d["ppe"]) / d["total_assets"]
    dep = lambda d: d["depreciation"] / (d["depreciation"] + d["ppe"])
    lev = lambda d: (d["current_liabilities"] + d["long_term_debt"]) / d["total_assets"]
    idx = {
        "DSRI": (cur["receivables"] / cur["revenue"]) / (prev["receivables"] / prev["revenue"]),
        "GMI": gm(prev) / gm(cur),
        "AQI": aq(cur) / aq(prev),
        "SGI": cur["revenue"] / prev["revenue"],
        "DEPI": dep(prev) / dep(cur),
        "SGAI": (cur["sga"] / cur["revenue"]) / (prev["sga"] / prev["revenue"]),
        "TATA": (cur["net_income"] - cur["cfo"]) / cur["total_assets"],
        "LVGI": lev(cur) / lev(prev),
    }
    m = (-4.84 + 0.920 * idx["DSRI"] + 0.528 * idx["GMI"] + 0.404 * idx["AQI"] + 0.892 * idx["SGI"] + 0.115 * idx["DEPI"]
         - 0.172 * idx["SGAI"] + 4.679 * idx["TATA"] - 0.327 * idx["LVGI"])
    flag = "likely" if m > -1.78 else "possible" if m > -2.22 else "unlikely"
    return {"m": m, "indices": idx, "manipulation": flag}


def wacc(equity_value: float, debt_value: float, cost_equity_pct: float, cost_debt_pct: float, tax_pct: float) -> float:
    """The average cost of a company's capital, in percent.

    Args:
        equity_value (float): What all shares together are worth.
        debt_value (float): What the company owes.
        cost_equity_pct (float): The return that shareholders ask for, in percent.
        cost_debt_pct (float): The interest on the company's debt in percent.
        tax_pct (float): The tax rate in percent.

    Returns:
        float: The average cost of a company's capital, in percent.

    Raises:
        ValueError: If ``v <= 0``.
    """
    _pos(equity_value, debt_value, cost_equity_pct, cost_debt_pct, tax_pct)
    v = equity_value + debt_value
    if v <= 0:
        raise ValueError("equity plus debt must be positive")
    return equity_value / v * cost_equity_pct + debt_value / v * cost_debt_pct * (1 - tax_pct / 100)


def capm(rf_pct: float, beta: float, erp_pct: float) -> float:
    """The return that investors ask for a risk, in percent.

    Args:
        rf_pct (float): What safe money brings in a year, in percent.
        beta (float): How strongly the share moves with the market.
        erp_pct (float): How much more shares bring than safe money, in percent.

    Returns:
        float: The return that investors ask for a risk, in percent.
    """
    return rf_pct + beta * erp_pct


def roic_vs_wacc(ebit: float, tax_pct: float, invested_capital: float, wacc_pct: float) -> dict:
    """Whether a company earns more than its capital costs.

    Args:
        ebit (float): The profit before interest and tax.
        tax_pct (float): The tax rate in percent.
        invested_capital (float): The money that works in the company.
        wacc_pct (float): What the company's money costs, in percent.

    Returns:
        dict: A dictionary with ``nopat``, ``roic``, ``spread`` and ``economic_profit``.

    Raises:
        ValueError: If ``invested_capital <= 0``.
    """
    _pos(ebit, tax_pct, invested_capital, wacc_pct)
    if invested_capital <= 0:
        raise ValueError("invested capital must be positive")
    nopat = ebit * (1 - tax_pct / 100)
    roic = nopat / invested_capital * 100
    return {"nopat": nopat, "roic": roic, "spread": roic - wacc_pct,
            "economic_profit": (roic - wacc_pct) / 100 * invested_capital}


def fcf_analysis(cfo: float, capex: float, revenue: float, net_income: float, market_cap: Optional[float] = None) -> dict:
    """Judge a company's free cash flow.

    Args:
        cfo (float): The cash from the company's daily business.
        capex (float): What the company spent on buildings and machines.
        revenue (float): What the company sold for.
        net_income (float): The company's profit after tax.
        market_cap (Optional[float]): What all shares together cost. Optional.

    Returns:
        dict: A dictionary with ``fcf``, ``margin``, ``conversion``, ``yield`` and
            ``capex_intensity``.

    Raises:
        ValueError: If ``revenue <= 0``.
    """
    _pos(cfo, capex, revenue, net_income)
    if revenue <= 0:
        raise ValueError("revenue must be positive")
    fcf = cfo - abs(capex)
    return {"fcf": fcf, "margin": fcf / revenue, "conversion": fcf / net_income if net_income > 0 else None,
            "yield": fcf / market_cap if market_cap else None, "capex_intensity": abs(capex) / revenue}


def earnings_quality(net_income: float, cfo: float, total_assets: float, total_assets_prev: Optional[float] = None) -> dict:
    """Judge whether a company's profit arrives as cash.

    Args:
        net_income (float): The company's profit after tax.
        cfo (float): The cash from the company's daily business.
        total_assets (float): Everything the company owns.
        total_assets_prev (Optional[float]): The same a year earlier. Optional.

    Returns:
        dict: A dictionary with ``accruals_ratio``, ``cash_to_profit`` and ``quality``.

    Raises:
        ValueError: If ``avg <= 0``.
    """
    _pos(net_income, cfo, total_assets)
    avg = (total_assets + total_assets_prev) / 2 if total_assets_prev else total_assets
    if avg <= 0:
        raise ValueError("total assets must be positive")
    accruals = (net_income - cfo) / avg
    ratio = cfo / net_income if net_income > 0 else None
    grade = "high" if accruals < 0 and (ratio or 0) >= 1 else "low" if accruals > 0.10 or (ratio is not None and ratio < 0.5) else "fair"
    return {"accruals_ratio": accruals, "cash_to_profit": ratio, "quality": grade}


def debt_sustainability(ebit: float, interest: float, net_debt: float, ebitda: float, equity: float,
                        cfo: Optional[float] = None, principal_due: float = 0.0) -> dict:
    """Judge whether a company can carry its debt.

    Args:
        ebit (float): The profit before interest and tax.
        interest (float): What the company pays for its debts in a year.
        net_debt (float): What the company owes, less its cash.
        ebitda (float): The profit before interest, tax and wear.
        equity (float): What belongs to the shareholders.
        cfo (Optional[float]): The cash from the company's daily business. Optional.
        principal_due (float): What the company must pay back this year. Defaults to ``0.0``.

    Returns:
        dict: A dictionary with ``interest_cover``, ``net_debt_to_ebitda``, ``debt_to_equity``,
            ``dscr`` and ``risk``.
    """
    _pos(ebit, interest, net_debt, ebitda, equity)
    cover = ebit / interest if interest > 0 else math.inf
    lev = net_debt / ebitda if ebitda > 0 else math.inf
    dscr = (cfo / (interest + principal_due)) if cfo is not None and (interest + principal_due) > 0 else None
    risk = "low" if cover >= 5 and lev <= 2 else "high" if cover < 1.5 or lev > 4 else "moderate"
    return {"interest_cover": cover, "net_debt_to_ebitda": lev, "debt_to_equity": net_debt / equity if equity > 0 else None,
            "dscr": dscr, "risk": risk}


# =============================================================================
# Manager
# =============================================================================

class FundamentalsManager:
    """Fundamentals manager."""
    def __init__(self, currency: str = "₹") -> None:
        """Initialise the ``FundamentalsManager``.

        Args:
            currency (str): Currency code. Defaults to ``'₹'``.
        """
        self.currency = currency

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

    def _ask(self, what: str, example: str) -> dict:
        """Ask for a missing figure, with an example.

        Args:
            what (str): What is missing.
            example (str): A request that would work.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return self._reply(f"I need {what}. For example: {example}.", confidence=0.5)

    def _bad(self, exc: Exception) -> dict:
        """Say why something can't be calculated.

        Args:
            exc (Exception): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return self._reply(f"I can't work that out: {exc}.", confidence=0.4)

    @staticmethod
    def _v(e: dict, *keys: str) -> Optional[float]:
        """A signed number (losses allowed) from the first key present.

        Args:
            e (dict): The exception that was raised.
            *keys (str): The names to try, in this order.

        Returns:
            Optional[float]: A signed number (losses allowed) from the first key present.
        """
        from .wealth import _signed
        return _signed(e, *keys, limit=1e15)                   # a company's cash flow is more than anybody's expense: 500 crore is 5e9

    def _two_years(self, e: dict, keys: tuple) -> tuple[dict, dict, list[str]]:
        """Read the figures of two years, and name those that are missing.

        Args:
            e (dict): The exception that was raised.
            keys (tuple): The names of the details to try, in this order.

        Returns:
            tuple[dict, dict, list[str]]: In this order: ``cur``, ``prev`` and ``missing``.
        """
        cur, prev, missing = {}, {}, []
        for k in keys:
            c = self._v(e, k)
            p = self._v(e, f"{k}_prev", f"prev_{k}", f"prior_{k}", f"{k}_prior", f"{k}_last_year")
            if c is None:
                missing.append(k)
            else:
                cur[k] = c
            if p is None:
                missing.append(f"{k}_prev")
            else:
                prev[k] = p
        return cur, prev, missing

    def dcf_valuation(self, e: dict) -> dict:
        """Value a company by its future cash.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        fcf, g = self._v(e, "fcf", "free_cash_flow"), self._v(e, "growth", "growth_rate")
        r = self._v(e, "discount", "discount_rate", "wacc")
        if fcf is None or g is None or r is None:
            return self._ask("this year's free cash flow, the growth rate and the discount rate (WACC)",
                             "DCF with free cash flow 500 crore growing 12% for 10 years, 11% discount rate, 5% terminal growth, "
                             "net debt 200 crore, 100 crore shares")
        years = int(self._v(e, "years") or 10)
        gt = self._v(e, "terminal", "terminal_growth")
        gt = 5.0 if gt is None else gt
        nd, sh = self._v(e, "net_debt") or 0.0, self._v(e, "shares")
        price = self._v(e, "price", "market_price")
        try:
            v = dcf(fcf, g, years, r, gt, nd, sh)
            sens = dcf_sensitivity(fcf, g, years, r, gt, nd, sh)
        except ValueError as exc:
            return self._bad(exc)
        per = v["per_share"]
        text = (f"DCF: {years} years of free cash flow growing {g:g}% from {_money(fcf, '₹')[1:] if fcf >= 0 else '-' + _money(-fcf, '₹')[1:]}, then {gt:g}% forever, discounted at {r:g}%: "
                f"enterprise value {_money(v['enterprise_value'], '₹')[1:] if v['enterprise_value'] >= 0 else '-' + _money(-v['enterprise_value'], '₹')[1:]}, equity {_money(v['equity_value'], '₹')[1:] if v['equity_value'] >= 0 else '-' + _money(-v['equity_value'], '₹')[1:]}"
                + (f", or {per:,.2f} a share" if per else "") + f". The terminal value is {v['terminal_share']:.0%} of it, so the "
                f"long-run assumptions dominate.")
        if per and price:
            mos = (per - price) / per
            text += f" At {price:,.2f} the price is {'below' if price < per else 'above'} this value by {abs(mos):.0%}."
        lo, hi = min(x for x in sens.values() if x is not None), max(x for x in sens.values() if x is not None)
        text += f" With the discount rate +/-1% and terminal growth +/-0.5% the value ranges {lo:,.2f} to {hi:,.2f}. " + DISCLAIMER
        return self._reply(text, v | {"sensitivity": {f"{a:g}/{b:g}": x for (a, b), x in sens.items()}}, 0.86)

    def reverse_dcf(self, e: dict) -> dict:
        """Work out what growth a share price expects.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        price, sh, fcf = self._v(e, "price"), self._v(e, "shares"), self._v(e, "fcf", "free_cash_flow")
        r = self._v(e, "discount", "discount_rate", "wacc")
        if None in (price, sh, fcf, r):
            return self._ask("the share price, shares outstanding, free cash flow and discount rate",
                             "reverse DCF at price 1500, 100 crore shares, free cash flow 4000 crore, 11% discount rate")
        years = int(self._v(e, "years") or 10)
        gt = self._v(e, "terminal", "terminal_growth")
        gt = 5.0 if gt is None else gt
        try:
            g = reverse_dcf(price, sh, fcf, years, r, gt, self._v(e, "net_debt") or 0.0)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"At {price:,.2f} a share, the market is pricing free cash flow growth of about {g:.1f}% a year for {years} years "
                f"(then {gt:g}%, discounted at {r:g}%). Ask whether the business can really do that: if you expect less, the price "
                f"already assumes too much. " + DISCLAIMER)
        return self._reply(text, {"implied_growth": g}, 0.86)

    def comparable_valuation(self, e: dict) -> dict:
        """Value a company by comparing it with similar ones.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        peers = e.get("peers") or e.get("peer_multiples")
        if isinstance(peers, str):
            peers = [float(x) for x in peers.replace(";", ",").split(",") if x.strip()]
        ev_mode = "ebitda" in str(e.get("multiple") or "").lower() or self._v(e, "ebitda") is not None
        metric = self._v(e, "ebitda") if ev_mode else self._v(e, "eps", "earnings", "net_income")
        if not peers or metric is None:
            return self._ask("the company's EPS (or EBITDA) and the peers' P/E (or EV/EBITDA) multiples",
                             "value it on EPS 50 against peer P/Es 22, 28, 31, 25")
        try:
            r = comparables(metric, list(peers), self._v(e, "net_debt") or 0.0, self._v(e, "shares"), ev_mode)
        except (ValueError, TypeError) as exc:
            return self._bad(exc)
        name = "EV/EBITDA" if ev_mode else "P/E"
        text = (f"Peers trade at a median {name} of {r['median']:.1f} (range {r['low']:.1f}-{r['high']:.1f}). Applied to "
                f"{metric:,.2f}, that implies {r['implied']:,.2f}" + (f" of enterprise value, {r['equity_value']:,.2f} of equity" if ev_mode else "")
                + (f", {r['per_share']:,.2f} a share" if r["per_share"] else "")
                + f"; the middle half of peers gives {r['range'][0]:,.2f} to {r['range'][1]:,.2f}. Relative value only tells you it is "
                f"cheap or dear against peers, which can all be mispriced together. " + DISCLAIMER)
        return self._reply(text, r, 0.86)

    def dupont_analysis(self, e: dict) -> dict:
        """Say what drives a company's return on equity.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ni, rev, ta, eq = (self._v(e, k) for k in ("net_income", "revenue", "total_assets", "equity"))
        if None in (ni, rev, ta, eq):
            return self._ask("net income, revenue, total assets and shareholders' equity",
                             "DuPont with net income 120, revenue 1000, total assets 800, equity 400")
        try:
            r = dupont(ni, rev, ta, eq, self._v(e, "ebt"), self._v(e, "ebit"))
        except ValueError as exc:
            return self._bad(exc)
        drivers = {"margin": r["net_margin"], "turnover": r["asset_turnover"], "leverage": r["equity_multiplier"]}
        text = (f"Return on equity {r['roe']:.1%} = net margin {r['net_margin']:.1%} x asset turnover {r['asset_turnover']:.2f} x "
                f"equity multiplier {r['equity_multiplier']:.2f}.")
        if "tax_burden" in r:
            text += (f" Five-way: tax burden {r['tax_burden']:.2f}, interest burden {r['interest_burden']:.2f}, operating margin "
                     f"{r['operating_margin']:.1%}.")
        text += (" ROE built on leverage (multiplier above 3) is riskier than ROE from margins or turnover."
                 if r["equity_multiplier"] > 3 else " The ROE does not lean heavily on borrowing.")
        return self._reply(text, r | {"drivers": drivers}, 0.88)

    def altman_z(self, e: dict) -> dict:
        """Rate how close a company is to bankruptcy.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        keys = ("working_capital", "retained_earnings", "ebit", "market_equity", "sales", "total_assets", "total_liabilities")
        vals = {k: self._v(e, k) for k in keys}
        if vals["market_equity"] is None:
            vals["market_equity"] = self._v(e, "market_cap", "book_equity", "equity")
        if vals["sales"] is None:
            vals["sales"] = self._v(e, "revenue")
        missing = [k for k, v in vals.items() if v is None]
        if missing:
            return self._ask("working capital, retained earnings, EBIT, market value of equity, sales, total assets and total "
                             "liabilities", "Altman Z with working capital 50, retained earnings 200, EBIT 80, market cap 900, "
                             "sales 1100, total assets 1000, total liabilities 500")
        model = "emerging" if any(w in str(e.get("model") or e.get("sector") or "").lower()
                                  for w in ("emerging", "service", "non-manufacturing", "nonmanufacturing", "india")) else "public"
        try:
            r = altman_z(*(vals[k] for k in keys), model=model)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Altman Z-score {r['z']:.2f} ({'Z-double-prime, for non-manufacturers and emerging markets' if model == 'emerging' else 'original model for listed manufacturers'}): "
                f"the {r['zone']} zone." + {"safe": " Bankruptcy risk looks low.", "grey": " Not clearly safe; watch the trend.",
                                            "distress": " The pattern resembles companies that failed within two years."}[r["zone"]]
                + " It was built on manufacturers; banks and financial companies should not be scored with it.")
        return self._reply(text, r, 0.86)

    def piotroski_f(self, e: dict) -> dict:
        """Rate a company's strength by nine signs.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        cur, prev, missing = self._two_years(e, PIOTROSKI_KEYS)
        if missing:
            return self._ask("this year's and last year's (suffix _prev) net income, operating cash flow, total assets, long-term "
                             "debt, current assets, current liabilities, shares outstanding, gross profit and revenue",
                             f"net_income 120 and net_income_prev 100, ... (still missing: {', '.join(missing[:6])})")
        try:
            r = piotroski_f(cur, prev)
        except (ValueError, ZeroDivisionError) as exc:
            return self._bad(exc if isinstance(exc, ValueError) else ValueError("a figure is zero where it can't be"))
        failed = [k for k, ok in r["tests"].items() if not ok]
        text = (f"Piotroski F-score {r['score']}/9 ({r['verdict']}). "
                + ("Failed: " + ", ".join(failed) + "." if failed else "It passes all nine tests.")
                + " Scores of 8-9 have historically marked financially improving companies; 0-2 deteriorating ones.")
        return self._reply(text, r, 0.86)

    def beneish_m(self, e: dict) -> dict:
        """Rate how likely it is that a company dresses up its figures.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        cur, prev, missing = self._two_years(e, BENEISH_KEYS)
        if missing:
            return self._ask("this year's and last year's (suffix _prev) receivables, revenue, cost of goods sold, current assets, "
                             "net PP&E, total assets, depreciation, SG&A, net income, operating cash flow, current liabilities and "
                             "long-term debt", f"receivables 120, receivables_prev 90, ... (still missing: {', '.join(missing[:6])})")
        try:
            r = beneish_m(cur, prev)
        except (ValueError, ZeroDivisionError) as exc:
            return self._bad(exc if isinstance(exc, ValueError) else ValueError("a figure is zero where it can't be"))
        idx = r["indices"]
        loud = [k for k, v in idx.items() if (k == "TATA" and v > 0.05) or (k not in ("TATA", "SGAI", "LVGI") and v > 1.2)]
        text = (f"Beneish M-score {r['m']:.2f}: earnings manipulation is {r['manipulation']} (above -1.78 looks like past manipulators; "
                f"below -2.22 does not)." + (" Indices that stand out: " + ", ".join(f"{k} {idx[k]:.2f}" for k in loud) + "." if loud else "")
                + " A high score is a reason to read the notes to the accounts, not proof of fraud. " + DISCLAIMER)
        return self._reply(text, r, 0.85)

    def roic_wacc(self, e: dict) -> dict:
        """Say whether a company creates value.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ebit, ic = self._v(e, "ebit"), self._v(e, "invested_capital", "capital_employed")
        tax = self._v(e, "tax", "tax_rate")
        tax = 25.17 if tax is None else tax
        w = self._v(e, "wacc")
        if w is None:
            eq, debt = self._v(e, "equity_value", "market_cap"), self._v(e, "debt", "debt_value")
            re_ = self._v(e, "cost_of_equity")
            if re_ is None and self._v(e, "beta") is not None:
                re_ = capm(self._v(e, "risk_free") or 7.0, self._v(e, "beta"), self._v(e, "equity_risk_premium") or 6.0)
            rd = self._v(e, "cost_of_debt")
            if None not in (eq, debt, re_, rd):
                try:
                    w = wacc(eq, debt, re_, rd, tax)
                except ValueError as exc:
                    return self._bad(exc)
        if ebit is None or ic is None or w is None:
            return self._ask("EBIT, invested capital and either the WACC or what builds it (equity and debt values, cost of debt, "
                             "and beta or cost of equity)", "ROIC with EBIT 300, invested capital 1500, WACC 11%")
        try:
            r = roic_vs_wacc(ebit, tax, ic, w)
        except ValueError as exc:
            return self._bad(exc)
        text = (f"ROIC {r['roic']:.1f}% against a WACC of {w:.1f}% (tax {tax:g}%): a spread of {r['spread']:+.1f} points, "
                f"economic profit {_money(r['economic_profit'], '₹')[1:] if r['economic_profit'] >= 0 else '-' + _money(-r['economic_profit'], '₹')[1:]} a year. "
                + ("It creates value on every rupee it reinvests; if that holds for many years, that is the measurable sign of a moat."
                   if r["spread"] > 0 else "It earns less than its capital costs, so growth destroys value until returns improve."))
        return self._reply(text, r | {"wacc": w}, 0.86)

    def fcf_analysis(self, e: dict) -> dict:
        """Say how much free cash a company makes.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        cfo, capex, rev, ni = (self._v(e, k) for k in ("cfo", "capex", "revenue", "net_income"))
        if None in (cfo, capex, rev, ni):
            return self._ask("operating cash flow, capital expenditure, revenue and net income",
                             "free cash flow with CFO 250, capex 90, revenue 1200, net income 140, market cap 3000")
        try:
            r = fcf_analysis(cfo, capex, rev, ni, self._v(e, "market_cap"))
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Free cash flow {_money(r['fcf'], '₹')[1:] if r['fcf'] >= 0 else '-' + _money(-r['fcf'], '₹')[1:]} ({r['margin']:.1%} of revenue; capex is {r['capex_intensity']:.1%} of revenue)."
                + (f" It converts {r['conversion']:.0%} of reported profit into free cash." if r["conversion"] is not None else "")
                + (f" FCF yield {r['yield']:.1%} on the market value." if r["yield"] is not None else "")
                + (" Below 70% conversion for several years deserves a look at working capital and capex."
                   if r["conversion"] is not None and r["conversion"] < 0.7 else ""))
        return self._reply(text, r, 0.86)

    def earnings_quality(self, e: dict) -> dict:
        """Say how far a company's profit can be trusted.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ni, cfo, ta = self._v(e, "net_income"), self._v(e, "cfo"), self._v(e, "total_assets")
        if None in (ni, cfo, ta):
            return self._ask("net income, operating cash flow and total assets (and last year's assets if you have them)",
                             "earnings quality with net income 140, CFO 190, total assets 1500")
        try:
            r = earnings_quality(ni, cfo, ta, self._v(e, "total_assets_prev"))
        except ValueError as exc:
            return self._bad(exc)
        text = (f"Accruals ratio {r['accruals_ratio']:+.1%} of assets"
                + (f"; operating cash is {r['cash_to_profit']:.2f}x reported profit" if r["cash_to_profit"] is not None else "")
                + f". Earnings quality looks {r['quality']}: " + {"high": "profits are backed by more cash than they report.",
                                                                    "fair": "profits and cash broadly agree.",
                                                                    "low": "profits run well ahead of cash; that gap tends to reverse."}[r["quality"]])
        return self._reply(text, r, 0.86)

    def debt_sustainability(self, e: dict) -> dict:
        """Say whether a company's debt is safe.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        ebit, intr, nd, ebitda, eq = (self._v(e, k) for k in ("ebit", "interest", "net_debt", "ebitda", "equity"))
        if None in (ebit, intr, nd, ebitda, eq):
            return self._ask("EBIT, interest expense, net debt, EBITDA and equity",
                             "debt check with EBIT 200, interest 40, net debt 600, EBITDA 260, equity 900")
        try:
            r = debt_sustainability(ebit, intr, nd, ebitda, eq, self._v(e, "cfo"), self._v(e, "principal_due") or 0.0)
        except ValueError as exc:
            return self._bad(exc)
        cover = "no interest" if math.isinf(r["interest_cover"]) else f"{r['interest_cover']:.1f}x"
        text = (f"Interest cover {cover}, net debt {r['net_debt_to_ebitda']:.1f}x EBITDA"
                + (f", debt to equity {r['debt_to_equity']:.2f}" if r["debt_to_equity"] is not None else "")
                + (f", debt service cover {r['dscr']:.2f}" if r["dscr"] is not None else "")
                + f". Repayment risk looks {r['risk']} (comfortable: cover 5x or more and net debt under 2x EBITDA; "
                  f"strained: cover under 1.5x or over 4x EBITDA).")
        return self._reply(text, r, 0.86)
