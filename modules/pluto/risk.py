"""
modules/pluto/risk.py  -  Pluto Risk: an Aladdin-style risk view of your own portfolio

BlackRock's Aladdin puts every holding in one place and answers "how much could I lose, where is the risk coming from,
what happens in a crisis, and am I inside my limits?". This module does the same for a personal portfolio, locally:

    risk_dashboard          one page: value, mix, volatility, VaR, beta, concentration, liquidity, limit breaches
    value_at_risk           historical and parametric VaR and CVaR (expected shortfall), 1 and 10 days, 95% and 99%
    stress_test             instant shocks from config/pluto_risk.yaml scenarios (2008, Covid, rates +2%, rupee -15% ...)
    monte_carlo             bootstrapped one-year paths: the range of outcomes and the odds of a big loss
    goal_probability        the chance a savings goal is reached, and the SIP that gets it to 80% / 90%
    correlation_check       pairs that move together, so "diversified" holdings that aren't
    concentration_check     largest holdings, effective number of holdings (1/HHI), asset-class mix
    risk_contribution       which holdings the portfolio's volatility actually comes from (component risk)
    performance_attribution each holding's return and its contribution to the portfolio's
    liquidity_check         what you could raise in a day / week / month / quarter, against months of expenses
    set_risk_limits         your own limits (single holding, asset class, crypto, VaR, liquidity)
    risk_limits_check       every limit with its current value; the heartbeat speaks a breach once a day
    risk_report             all of the above as a standalone HTML file in Pluto's exports folder

Inputs: your logged investments (aggregated by name), live prices where Pluto can get them (cost otherwise, and the
reply says so), liquid savings and other assets from your profile, and daily price history from Pluto's existing
market-data fetcher. Everything degrades: a holding with no history is left out of VaR (and named), and stress tests,
concentration and liquidity still work with no network at all.

The maths is plain numpy so it is fast and testable; every reply ends by saying it is a risk estimate from past data,
not a forecast or advice.
"""
from __future__ import annotations

from core.money import money as _money

import copy
import html
import math
import os
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Callable, Iterable, Optional

import numpy as np

from .logging_config import get_logger

logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "pluto_risk.yaml"
ENV_VAR = "HESTIA_PLUTO_RISK"
TRADING_DAYS = 252
MIN_POINTS = 30
CLASSES = ("equity", "equity_fund", "debt", "gold", "crypto", "real_estate", "cash", "other")
CLASS_LABEL = {"equity": "stocks", "equity_fund": "equity funds", "debt": "debt", "gold": "gold", "crypto": "crypto",
               "real_estate": "property", "cash": "cash", "other": "other"}
DISCLAIMER = ("These are risk estimates from past prices and simple assumptions, not a forecast or investment advice; "
              "markets can fall further and faster than history shows.")

DEFAULT_CONFIG: dict[str, Any] = {
    "asset_classes": {
        "crypto": ["crypto", "bitcoin", "btc", "eth", "coin", "token"],
        "gold": ["gold", "sgb", "sovereign gold", "silver"],
        "debt": ["bond", "debt", "fd", "fixed deposit", "gilt", "g-sec", "liquid fund", "ppf", "epf", "nsc", "rd",
                 "recurring deposit"],
        "real_estate": ["property", "real estate", "reit", "land", "flat", "house"],
        "equity_fund": ["mutual fund", "mf", "fund", "etf", "index", "elss", "sip"],
        "equity": ["stock", "share", "equity"],
        "cash": ["cash", "savings", "bank"],
    },
    "default_beta": {"equity": 1.0, "equity_fund": 0.95, "debt": 0.05, "gold": -0.05, "crypto": 1.5,
                     "real_estate": 0.4, "cash": 0.0, "other": 0.6},
    "benchmark": "^NSEI",
    "risk_free_rate": 6.5,
    "history_range": "1y",
    "scenarios": {
        "gfc_2008": {"name": "2008 global financial crisis",
                     "shocks": {"market": -55, "debt": 4, "gold": 15, "crypto": -75, "real_estate": -30, "other": -30}},
        "covid_2020": {"name": "2020 Covid crash (Feb-Mar)",
                       "shocks": {"market": -38, "debt": 2, "gold": 3, "crypto": -50, "real_estate": -10, "other": -20}},
        "market_minus_20": {"name": "Stock market falls 20%", "shocks": {"market": -20, "crypto": -30, "other": -10}},
        "rates_up_2pct": {"name": "Interest rates rise 2 percentage points",
                          "shocks": {"market": -10, "debt": -8, "gold": -5, "real_estate": -8, "other": -5}},
        "rupee_minus_15": {"name": "Rupee falls 15% against the dollar",
                           "shocks": {"market": -5, "gold": 12, "crypto": 15, "other": 0}},
        "crypto_winter": {"name": "Crypto winter", "shocks": {"crypto": -75, "market": -3}},
        "equity_crash_40": {"name": "Equity market crash of 40%", "shocks": {"market": -40, "crypto": -60, "real_estate": -10, "other": -20}},
        "rates_up_300bps": {"name": "Interest rates up 3 percentage points", "shocks": {"rates_bps": 300, "market": -15, "gold": -5, "real_estate": -12, "other": -5}},
        "inflation_10": {"name": "Inflation shock to 10%", "shocks": {"rates_bps": 200, "market": -15, "gold": 10, "real_estate": 0, "other": -5}},
        "currency_minus_20": {"name": "Rupee falls 20%", "shocks": {"market": -8, "gold": 16, "crypto": 20, "other": 0}},
        "real_estate_minus_30": {"name": "Real estate correction of 30%", "shocks": {"real_estate": -30, "market": -8, "other": -5}},
        "oil_plus_80": {"name": "Oil price up 80%", "shocks": {"market": -12, "rates_bps": 75, "gold": 6, "crypto": -15, "other": -5}},
    },
    "debt_duration": 4.0,
    "liquidity_days": {"cash": 0, "debt": 3, "equity": 1, "equity_fund": 3, "gold": 2, "crypto": 1,
                       "real_estate": 120, "other": 30},
    "default_limits": {"max_single_holding_pct": 25, "max_asset_class_pct": 70, "max_crypto_pct": 10,
                       "max_var_95_pct": 5, "min_liquid_months": 6},
    "assumptions": {"equity": {"return": 12, "vol": 18}, "equity_fund": {"return": 11, "vol": 16},
                    "debt": {"return": 7, "vol": 3}, "gold": {"return": 8, "vol": 15},
                    "crypto": {"return": 15, "vol": 70}, "real_estate": {"return": 7, "vol": 10},
                    "cash": {"return": 4, "vol": 0.5}, "other": {"return": 8, "vol": 15}},
}
LIMIT_KEYS = tuple(DEFAULT_CONFIG["default_limits"])


# =============================================================================
# Config
# =============================================================================

def _num(v: Any, lo: float = -1e12, hi: float = 1e12) -> bool:
    """Whether a value is a number within limits.

    Args:
        v (Any): The value.
        lo (float): The least allowed value. Defaults to ``-1000000000000.0``.
        hi (float): The greatest allowed value. Defaults to ``1000000000000.0``.

    Returns:
        bool: True if a value is a number within limits, otherwise False.
    """
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi


def _valid(name: str, v: Any) -> bool:
    """Whether a setting from the config makes sense.

    Args:
        name (str): Name to use.
        v (Any): The value.

    Returns:
        bool: True if a setting from the config makes sense, otherwise False.
    """
    if name == "asset_classes":
        return isinstance(v, dict) and all(k in CLASSES and isinstance(ws, list) and all(isinstance(w, str) for w in ws)
                                           for k, ws in v.items())
    if name in ("default_beta", "liquidity_days"):
        return isinstance(v, dict) and all(k in CLASSES and _num(x, -5 if name == "default_beta" else 0, 10000)
                                           for k, x in v.items())
    if name == "benchmark":
        return isinstance(v, str)
    if name == "risk_free_rate":
        return _num(v, -5, 50)
    if name == "debt_duration":
        return _num(v, 0, 40)
    if name == "history_range":
        return isinstance(v, str) and bool(v)
    if name == "scenarios":
        return isinstance(v, dict) and bool(v) and all(
            isinstance(s, dict) and isinstance(s.get("name"), str) and isinstance(s.get("shocks"), dict)
            and all((k in ("market", "rates_bps") or k in CLASSES) and _num(x, -100 if k != "rates_bps" else -1000, 1000)
                    for k, x in s["shocks"].items())
            for s in v.values())
    if name == "default_limits":
        return isinstance(v, dict) and all(k in LIMIT_KEYS and _num(x, 0, 1000) for k, x in v.items())
    if name == "assumptions":
        return isinstance(v, dict) and all(k in CLASSES and isinstance(a, dict) and _num(a.get("return"), -50, 100)
                                           and _num(a.get("vol"), 0, 300) for k, a in v.items())
    return False


def load_risk_config(path: Optional[os.PathLike] = None) -> tuple[dict, list[str]]:
    """(config, problems). Each section falls back to its built-in default if missing or invalid; dict sections are
    merged over the defaults, so a file that sets only a few classes or limits keeps the rest.

    Args:
        path (Optional[os.PathLike]): Filesystem path to work on. Optional.

    Returns:
        tuple[dict, list[str]]: In this order: ``cfg`` and ``problems``.

    Raises:
        ValueError: If ``not isinstance(raw, dict)``.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    p = Path(path) if path else Path(os.environ.get(ENV_VAR) or CONFIG_PATH)
    if not p.exists():
        return cfg, [f"{p} not found; using built-in defaults"]
    try:
        import yaml
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("top level is not a mapping")
    except Exception as exc:
        return cfg, [f"{p} could not be read ({exc}); using built-in defaults"]
    problems = []
    for name in DEFAULT_CONFIG:
        if name not in raw:
            continue
        v = raw[name]
        if not _valid(name, v):
            problems.append(f"section '{name}' is invalid; using the built-in default")
        elif name in ("default_beta", "liquidity_days", "default_limits", "assumptions"):
            cfg[name].update(v)
        else:
            cfg[name] = v
    return cfg, problems


def classify(type_: str, name: str = "", cfg: Optional[dict] = None) -> str:
    """Asset class from the logged type (then the name). First match in config order wins; default 'other'.

    Args:
        type_ (str): Which kind it is.
        name (str): Name to use. Defaults to ``''``.
        cfg (Optional[dict]): Configuration mapping. Optional.

    Returns:
        str: Asset class from the logged type (then the name).
    """
    cfg = cfg or DEFAULT_CONFIG
    for text in (str(type_ or "").lower(), str(name or "").lower()):
        if not text:
            continue
        for cls, words in cfg["asset_classes"].items():
            if any(w in text for w in words):
                return cls
    return "other"


# =============================================================================
# Price history: accept whatever shape the fetcher returns
# =============================================================================

def series_from(obj: Any) -> tuple[Optional[list[str]], np.ndarray]:
    """(dates or None, prices) from a pandas Series/DataFrame, a {date: price} dict, a list of numbers, or a list of
    {"date": ..., "close": ...} rows. Non-positive and non-finite prices are dropped. Raises ValueError if unusable.

    Args:
        obj (Any): The value to turn into something simple.

    Returns:
        tuple[Optional[list[str]], np.ndarray]: (dates or None, prices) from a pandas
            Series/DataFrame, a {date: price} dict, a list of numbers, or a list of {"date": ...,
            "close": ...} rows.

    Raises:
        ValueError: If ``len(keep) < MIN_POINTS``.
    """
    dates: Optional[list] = None
    vals: list = []
    try:
        import pandas as pd
        if isinstance(obj, pd.DataFrame):
            col = next((c for c in obj.columns if str(c).lower().replace(" ", "_") in ("close", "adj_close", "price")), None)
            if col is None and obj.shape[1] == 1:
                col = obj.columns[0]
            if col is None:
                raise ValueError("no close/price column")
            obj = obj[col]
        if isinstance(obj, pd.Series):
            dates = [str(d)[:10] for d in obj.index] if not isinstance(obj.index, pd.RangeIndex) else None
            vals = list(obj.values)
    except ImportError:
        pass
    if not vals:
        if isinstance(obj, dict):
            keys = sorted(obj)
            dates, vals = [str(k)[:10] for k in keys], [obj[k] for k in keys]
        elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], dict):
            rows = [r for r in obj if isinstance(r, dict)]
            key = next((k for k in ("close", "Close", "adj_close", "price") if k in rows[0]), None)
            if key is None:
                raise ValueError("rows have no close/price")
            vals = [r.get(key) for r in rows]
            dates = [str(r.get("date") or r.get("Date") or "")[:10] for r in rows] if any("date" in r or "Date" in r for r in rows) else None
        elif isinstance(obj, (list, tuple, np.ndarray)):
            vals = list(obj)
    keep, out_d = [], []
    for k, v in enumerate(vals):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f > 0:
            keep.append(f)
            if dates is not None:
                out_d.append(dates[k])
    if len(keep) < MIN_POINTS:
        raise ValueError(f"only {len(keep)} usable prices (need {MIN_POINTS})")
    return (out_d if dates is not None else None), np.asarray(keep, dtype=float)


def align(series: dict[str, tuple[Optional[list[str]], np.ndarray]]) -> tuple[list[str], np.ndarray]:
    """Names and a (T x N) price matrix. Dated series are joined on common dates; otherwise the last common length.

    Args:
        series (dict[str, tuple[Optional[list[str]], np.ndarray]]): The past prices.

    Returns:
        tuple[list[str], np.ndarray]: Names and a (T x N) price matrix.
    """
    names = list(series)
    if not names:
        return [], np.empty((0, 0))
    if all(series[n][0] is not None for n in names):
        common = set(series[names[0]][0])
        for n in names[1:]:
            common &= set(series[n][0])
        days = sorted(common)
        if len(days) >= MIN_POINTS:
            cols = []
            for n in names:
                idx = {d: i for i, d in enumerate(series[n][0])}
                cols.append(series[n][1][[idx[d] for d in days]])
            return names, np.column_stack(cols)
    t = min(len(series[n][1]) for n in names)
    return names, np.column_stack([series[n][1][-t:] for n in names])


# =============================================================================
# Risk maths (pure)
# =============================================================================

def daily_returns(prices: np.ndarray) -> np.ndarray:
    """The change from each day to the next.

    Args:
        prices (np.ndarray): Price series.

    Returns:
        np.ndarray: The change from each day to the next.
    """
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1.0


def historical_var(returns: np.ndarray, conf: float = 0.95) -> float:
    """Loss (positive fraction) not exceeded with probability *conf*, from the empirical distribution.

    Args:
        returns (np.ndarray): The daily returns.
        conf (float): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

    Returns:
        float: Loss (positive fraction) not exceeded with probability *conf*, from the empirical
            distribution.
    """
    r = np.asarray(returns, dtype=float)
    return max(0.0, -float(np.quantile(r, 1 - conf)))


def historical_cvar(returns: np.ndarray, conf: float = 0.95) -> float:
    """Expected shortfall: the average loss on the days worse than the VaR.

    Args:
        returns (np.ndarray): The daily returns.
        conf (float): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

    Returns:
        float: Expected shortfall: the average loss on the days worse than the VaR.
    """
    r = np.asarray(returns, dtype=float)
    cut = np.quantile(r, 1 - conf)
    tail = r[r <= cut]
    return max(0.0, -float(tail.mean())) if tail.size else 0.0


def parametric_var(mu: float, sigma: float, conf: float = 0.95) -> float:
    """The loss that is only exceeded on bad days, if changes follow the bell curve.

    Args:
        mu (float): The return to expect.
        sigma (float): How much the values go up and down.
        conf (float): How sure the figure should be, such as 0.95. Defaults to ``0.95``.

    Returns:
        float: The loss that is only exceeded on bad days, if changes follow the bell curve.
    """
    return max(0.0, -(mu + NormalDist().inv_cdf(1 - conf) * sigma))


def scale_horizon(one_day: float, days: int) -> float:
    """Square-root-of-time scaling (assumes independent days; real crashes cluster, so treat as a floor).

    Args:
        one_day (float): The loss for one day.
        days (int): Number of days.

    Returns:
        float: The number.
    """
    return min(1.0, one_day * math.sqrt(days))


def max_drawdown(values: np.ndarray) -> float:
    """The deepest fall from a peak.

    Args:
        values (np.ndarray): The values.

    Returns:
        float: The deepest fall from a peak.
    """
    v = np.asarray(values, dtype=float)
    peak = np.maximum.accumulate(v)
    return float(np.max(1 - v / peak)) if v.size else 0.0


def beta(asset_r: np.ndarray, market_r: np.ndarray) -> Optional[float]:
    """How strongly a holding moves with the market.

    Args:
        asset_r (np.ndarray): The daily returns of the holding.
        market_r (np.ndarray): The daily returns of the market.

    Returns:
        Optional[float]: How strongly a holding moves with the market. None if ``n < MIN_POINTS``.
    """
    a, m = np.asarray(asset_r, float), np.asarray(market_r, float)
    n = min(a.size, m.size)
    if n < MIN_POINTS:
        return None
    a, m = a[-n:], m[-n:]
    var = float(np.var(m, ddof=1))
    return float(np.cov(a, m, ddof=1)[0, 1] / var) if var > 0 else None


def sharpe_sortino(r: np.ndarray, rf_annual_pct: float) -> tuple[Optional[float], Optional[float]]:
    """Rate the return for the risk that was taken.

    Args:
        r (np.ndarray): The daily returns.
        rf_annual_pct (float): What safe money brings in a year, in percent.

    Returns:
        tuple[Optional[float], Optional[float]]: The rating.
    """
    r = np.asarray(r, float)
    if r.size < MIN_POINTS:
        return None, None
    ex = r - rf_annual_pct / 100 / TRADING_DAYS
    sd = float(np.std(r, ddof=1))
    down = r[r < 0]
    dd = float(np.sqrt(np.mean(down ** 2))) if down.size else 0.0
    ann = math.sqrt(TRADING_DAYS)
    return (float(ex.mean()) / sd * ann if sd > 0 else None), (float(ex.mean()) / dd * ann if dd > 0 else None)


def component_risk(cov: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Each holding's share of portfolio variance (sums to 1). Negative = it is reducing risk.

    Args:
        cov (np.ndarray): How the holdings move together.
        w (np.ndarray): The share of each holding.

    Returns:
        np.ndarray: Each holding's share of portfolio variance (sums to 1).
    """
    w = np.asarray(w, float)
    total = float(w @ cov @ w)
    if total <= 0:
        return np.zeros_like(w)
    return w * (cov @ w) / total


def correlated_pairs(names: list[str], returns: np.ndarray, threshold: float = 0.8) -> list[tuple[str, str, float]]:
    """Find holdings that move almost alike.

    Args:
        names (list[str]): The names.
        returns (np.ndarray): The daily returns.
        threshold (float): Threshold to compare against. Defaults to ``0.8``.

    Returns:
        list[tuple[str, str, float]]: The entries, each a ``tuple``.
    """
    if returns.shape[1] < 2:
        return []
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(returns, rowvar=False)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = float(c[i, j])
            if math.isfinite(v) and v >= threshold:
                out.append((names[i], names[j], v))
    return sorted(out, key=lambda x: -x[2])


def concentration(weights: dict[str, float]) -> dict:
    """Measure how much depends on the largest holdings.

    Args:
        weights (dict[str, float]): How much each part counts.

    Returns:
        dict: A dictionary with ``hhi``, ``effective_n``, ``top``, ``top1`` and ``top3``.
    """
    w = {k: v for k, v in weights.items() if v > 0}
    tot = sum(w.values())
    if tot <= 0:
        return {"hhi": 0.0, "effective_n": 0.0, "top": [], "top1": 0.0, "top3": 0.0}
    s = sorted(((k, v / tot) for k, v in w.items()), key=lambda kv: -kv[1])
    hhi = sum(v * v for _, v in s)
    return {"hhi": hhi, "effective_n": 1 / hhi, "top": s[:5], "top1": s[0][1], "top3": sum(v for _, v in s[:3])}


def stress(positions: list["Position"], shocks: dict, debt_duration: float = 4.0) -> dict:
    """Instant shock. 'market' hits equity classes scaled by beta; class keys hit that class; 'rates_bps' moves debt by
    -duration x change (a holding's own duration when known); anything unlisted falls back to 'other' when given, else 0.

    Args:
        positions (list['Position']): The holdings.
        shocks (dict): How far each kind of investment falls.
        debt_duration (float): How strongly bonds react to interest rates, in years. Defaults to
            ``4.0``.

    Returns:
        dict: A dictionary with ``before``, ``after``, ``change``, ``change_pct`` and ``rows``.
    """
    rows, total_before, total_after = [], 0.0, 0.0
    for p in positions:
        if p.cls == "debt" and "rates_bps" in shocks and "debt" not in shocks:
            dur = p.duration if p.duration is not None else debt_duration
            pct = -dur * shocks["rates_bps"] / 100
            after = p.value * (1 + max(-100.0, pct) / 100)
            rows.append({"name": p.name, "class": p.cls, "value": p.value, "shock_pct": max(-100.0, pct), "change": after - p.value})
            total_before += p.value
            total_after += after
            continue
        if p.cls in ("equity", "equity_fund") and "market" in shocks:
            pct = shocks["market"] * (p.beta if p.beta is not None else 1.0)
            pct += shocks.get(p.cls, 0)
        elif p.cls in shocks:
            pct = shocks[p.cls]
        elif p.cls == "cash":
            pct = 0.0
        else:
            pct = shocks.get("other", 0.0)
        pct = max(-100.0, pct)
        after = p.value * (1 + pct / 100)
        rows.append({"name": p.name, "class": p.cls, "value": p.value, "shock_pct": pct, "change": after - p.value})
        total_before += p.value
        total_after += after
    rows.sort(key=lambda r: r["change"])
    return {"before": total_before, "after": total_after, "change": total_after - total_before,
            "change_pct": (total_after / total_before - 1) * 100 if total_before else 0.0, "rows": rows}


def bootstrap_paths(daily: np.ndarray, days: int, n: int, seed: int = 7, block: int = 5) -> np.ndarray:
    """Growth multipliers after *days*, from n block-bootstrapped paths of past daily returns (blocks keep some of the
    clustering of bad days).

    Args:
        daily (np.ndarray): The daily returns.
        days (int): How many days ahead.
        n (int): How many lives or courses to simulate.
        seed (int): Random seed. Defaults to ``7``.
        block (int): How many days are drawn together, so that bad days stay together. Defaults to
            ``5``.

    Returns:
        np.ndarray: Growth multipliers after *days*, from n block-bootstrapped paths of past daily
            returns (blocks keep some of the clustering of bad days).
    """
    r = np.asarray(daily, float)
    rng = np.random.default_rng(seed)
    blocks = math.ceil(days / block)
    starts = rng.integers(0, max(1, r.size - block), size=(n, blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :days]
    return np.prod(1 + r[np.clip(idx, 0, r.size - 1)], axis=1)


def parametric_paths(mu_annual: float, vol_annual: float, days: int, n: int, seed: int = 7) -> np.ndarray:
    """Simulate many possible courses of a value.

    Args:
        mu_annual (float): The return expected in a year.
        vol_annual (float): How much the value goes up and down in a year.
        days (int): Number of days.
        n (int): How many lives or courses to simulate.
        seed (int): Random seed. Defaults to ``7``.

    Returns:
        np.ndarray: The values, as an array.
    """
    rng = np.random.default_rng(seed)
    t = days / TRADING_DAYS
    z = rng.standard_normal(n)
    return np.exp((mu_annual - vol_annual ** 2 / 2) * t + vol_annual * math.sqrt(t) * z)


def goal_odds(current: float, monthly: float, months: int, target: float, mu_annual: float, vol_annual: float,
              n: int = 4000, seed: int = 11) -> dict:
    """Monthly lognormal simulation of a pot with a fixed monthly contribution. Probability of ending >= target.

    Args:
        current (float): What you have now.
        monthly (float): What you put aside each month.
        months (int): Number of months.
        target (float): The target to act on.
        mu_annual (float): The return expected in a year.
        vol_annual (float): How much the value goes up and down in a year.
        n (int): How many lives or courses to simulate. Defaults to ``4000``.
        seed (int): Random seed. Defaults to ``11``.

    Returns:
        dict: A dictionary with ``probability``, ``median``, ``p10``, ``p90``, ``sip_for_80`` and
            ``sip_for_90``.

    Raises:
        ValueError: If ``not all((math.isfinite(x) and x >= 0 for x in (current, monthly, ta...``.
    """
    if months <= 0:
        raise ValueError("the goal date must be in the future")
    if not all(math.isfinite(x) and x >= 0 for x in (current, monthly, target)) or target <= 0:
        raise ValueError("amounts must be positive")
    rng = np.random.default_rng(seed)
    m_mu, m_vol = mu_annual / 12, vol_annual / math.sqrt(12)
    growth = np.exp((m_mu - m_vol ** 2 / 2) + m_vol * rng.standard_normal((n, months)))

    def finals(sip: float) -> np.ndarray:
        """What each simulated life ends with.

        Args:
            sip (float): What is put aside each month.

        Returns:
            np.ndarray: What each simulated life ends with.
        """
        pot = np.full(n, float(current))
        for k in range(months):
            pot = pot * growth[:, k] + sip
        return pot

    f = finals(monthly)

    def sip_for(prob: float) -> float:
        """The monthly saving that reaches the goal with this certainty.

        Args:
            prob (float): How sure it should be, from 0 to 1.

        Returns:
            float: The monthly saving that reaches the goal with this certainty.
        """
        lo, hi = 0.0, max(target / months * 2, monthly * 4, 1.0)
        while (finals(hi) >= target).mean() < prob and hi < 1e10:
            hi *= 2
        for _ in range(40):
            mid = (lo + hi) / 2
            if (finals(mid) >= target).mean() >= prob:
                hi = mid
            else:
                lo = mid
        return hi

    return {"probability": float((f >= target).mean()), "median": float(np.median(f)),
            "p10": float(np.quantile(f, 0.10)), "p90": float(np.quantile(f, 0.90)),
            "sip_for_80": sip_for(0.80), "sip_for_90": sip_for(0.90)}


def liquidity_ladder(positions: list["Position"], days_by_class: dict) -> dict:
    """Work out how much could be turned into money within a day, a week, a month and longer.

    Args:
        positions (list['Position']): The holdings.
        days_by_class (dict): How many days it takes to sell each kind of investment.

    Returns:
        dict: How much could be turned into money within a day.
    """
    buckets = {"1 day": 1, "1 week": 7, "1 month": 30, "3 months": 90}
    out = {}
    for label, d in buckets.items():
        out[label] = sum(p.value for p in positions if days_by_class.get(p.cls, 30) <= d)
    out["longer"] = sum(p.value for p in positions) - out["3 months"]
    return out


def check_limits(snapshot: dict, limits: dict) -> list[dict]:
    """[{limit, value, threshold, breached, text}] for every limit that can be evaluated.

    Args:
        snapshot (dict): The state of your portfolio.
        limits (dict): Your limits.

    Returns:
        list[dict]: The entries, each a ``dict``.
    """
    rows = []

    def row(key, value, threshold, breached, text):
        """Add a line to the check of your limits.

        Args:
            key: Lookup key.
            value: The value to work on.
            threshold: Threshold to compare against.
            breached: Whether the limit is broken.
            text: The text to work on.
        """
        rows.append({"limit": key, "value": value, "threshold": threshold, "breached": breached, "text": text})

    conc_top = (snapshot.get("concentration") or {}).get("top") or []     # investments only: cash is not a "holding" risk
    if "max_single_holding_pct" in limits and conc_top:
        name, top = conc_top[0]
        lim = limits["max_single_holding_pct"]
        row("max_single_holding_pct", top * 100, lim, top * 100 > lim, f"largest holding {name} is {top:.0%} (limit {lim:g}%)")
    cw = snapshot.get("class_weights") or {}
    if "max_asset_class_pct" in limits and cw:
        cls, top = max(((c, v) for c, v in cw.items() if c != "cash"), key=lambda kv: kv[1], default=(None, 0.0))
        if cls:
            lim = limits["max_asset_class_pct"]
            row("max_asset_class_pct", top * 100, lim, top * 100 > lim,
                f"{CLASS_LABEL.get(cls, cls)} is {top:.0%} of the portfolio (limit {lim:g}%)")
    if "max_crypto_pct" in limits and cw:
        c = cw.get("crypto", 0.0)
        lim = limits["max_crypto_pct"]
        row("max_crypto_pct", c * 100, lim, c * 100 > lim, f"crypto is {c:.0%} (limit {lim:g}%)")
    var = snapshot.get("var_95_pct")
    if "max_var_95_pct" in limits and var is not None:
        lim = limits["max_var_95_pct"]
        row("max_var_95_pct", var, lim, var > lim, f"one-day 95% VaR is {var:.1f}% (limit {lim:g}%)")
    lm = snapshot.get("liquid_months")
    if "min_liquid_months" in limits and lm is not None:
        lim = limits["min_liquid_months"]
        row("min_liquid_months", lm, lim, lm < lim, f"you could raise {lm:.1f} months of expenses within a week (minimum {lim:g})")
    return rows


# =============================================================================
# Positions
# =============================================================================

@dataclass
class Position:
    """Position record."""
    name: str
    type: str
    cls: str
    quantity: float
    cost: float
    value: float
    priced: bool                 # value from a live price (else cost)
    beta: Optional[float] = None
    has_history: bool = False
    duration: Optional[float] = None      # modified duration, for bonds (from the bond book)


class RiskManager:
    """Risk manager."""
    def __init__(self, db: Any, currency: str = "₹", *, history_fn: Optional[Callable[..., Any]] = None,
                 price_fn: Optional[Callable[[str, str], Optional[float]]] = None,
                 today_fn: Callable[[], date] = date.today, now_fn: Callable[[], datetime] = datetime.now,
                 export_dir: Optional[Path] = None, config_path: Optional[os.PathLike] = None,
                 cache_seconds: float = 3600.0, sims: int = 4000) -> None:
        """Initialise the ``RiskManager``.

        Args:
            db (Any): Database handle.
            currency (str): Currency code. Defaults to ``'₹'``.
            history_fn (Optional[Callable[..., Any]]): Fetches past prices. Optional.
            price_fn (Optional[Callable[[str, str], Optional[float]]]): Fetches a price. Optional.
            today_fn (Callable[[], date]): Gives the present day; for tests. Defaults to
                ``date.today``.
            now_fn (Callable[[], datetime]): Gives the present time; for tests. Defaults to
                ``datetime.now``.
            export_dir (Optional[Path]): Path of the export folder. Optional.
            config_path (Optional[os.PathLike]): The settings file. Optional.
            cache_seconds (float): How many seconds a result is kept. Defaults to ``3600.0``.
            sims (int): How many lives or futures to simulate. Defaults to ``4000``.
        """
        self.db = db
        self.currency = currency
        self.history_fn = history_fn
        self.price_fn = price_fn
        self._today = today_fn
        self._now = now_fn
        self.export_dir = Path(export_dir) if export_dir else None
        self.cfg, problems = load_risk_config(config_path)
        for msg in problems:
            logger.warning("pluto_risk: %s", msg)
        self.cache_seconds = cache_seconds
        self.sims = int(sims)
        self._cache: dict[tuple[str, str], tuple[float, Any]] = {}

    # ------------------------------------------------------------ small helpers

    def _m(self, v: float) -> str:
        """Write an amount in Indian style.

        Args:
            v (float): The amount.

        Returns:
            str: An amount in Indian style.
        """
        try:
            from .fpwm import indian_money
            return indian_money(v, self.currency)
        except Exception:
            return _money(v, self.currency)

    @staticmethod
    def _reply(text: str, data: Optional[dict] = None, confidence: float = 0.85) -> dict:
        """Build an answer.

        Args:
            text (str): The text to work on.
            data (Optional[dict]): Input data. Optional.
            confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.85``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {"response": text, "data": data or {}, "confidence": confidence}

    def _setting(self, key: str) -> Optional[float]:
        """Read an amount from the settings.

        Args:
            key (str): Lookup key.

        Returns:
            Optional[float]: An amount from the settings. None if ``(TypeError, ValueError,
                AttributeError)`` is caught or ``Exception`` is caught.
        """
        try:
            v = self.db.get_setting(key) if self.db is not None else None
            f = float(v) if v is not None else None
            return f if f is not None and math.isfinite(f) else None
        except (TypeError, ValueError, AttributeError):
            return None
        except Exception:
            logger.debug("pluto_risk: setting %s unreadable", key, exc_info=True)
            return None

    def limits(self) -> dict:
        """Your limits for risk.

        Returns:
            dict: Your limits for risk.
        """
        out = dict(self.cfg["default_limits"])
        for k in LIMIT_KEYS:
            v = self._setting(f"risk_limit_{k}")
            if v is not None:
                out[k] = v
        return out

    def _monthly_expenses(self) -> Optional[float]:
        """What you spend in a month, from the settings or your records.

        Returns:
            Optional[float]: What you spend in a month, from the settings or your records. None if
                ``Exception`` is caught.
        """
        v = self._setting("monthly_expenses")
        if v:
            return v
        try:
            from datetime import timedelta
            from .planning import monthly_spend_average
            today = self._today()
            rows = self.db.get_expenses_between((today - timedelta(days=125)).isoformat(),
                                                (today + timedelta(days=1)).isoformat())
            avg = monthly_spend_average(rows, today)
            return float(avg) if avg else None
        except Exception:
            logger.debug("pluto_risk: no spending average", exc_info=True)
            return None

    # ------------------------------------------------------------ positions and prices

    def positions(self) -> list[Position]:
        """Your holdings at today's value.

        Returns:
            list[Position]: Your holdings at today's value.
        """
        rows = []
        try:
            rows = list(self.db.get_investments()) if self.db is not None else []
        except Exception:
            logger.warning("pluto_risk: could not read investments", exc_info=True)
        agg: dict[str, dict] = {}
        for r in rows:
            name = str(r.get("name") or "").strip()
            if not name:
                continue
            q, bp = float(r.get("quantity") or 0), float(r.get("buy_price") or 0)
            a = agg.setdefault(name.lower(), {"name": name, "type": str(r.get("type") or ""), "q": 0.0, "cost": 0.0})
            a["q"] += q
            a["cost"] += q * bp
        out: list[Position] = []
        for a in agg.values():
            if a["q"] <= 0:
                continue
            cls = classify(a["type"], a["name"], self.cfg)
            price = None
            if self.price_fn is not None:
                try:
                    price = self.price_fn(a["name"], a["type"])
                except Exception:
                    price = None
            priced = isinstance(price, (int, float)) and math.isfinite(price) and price > 0
            value = a["q"] * price if priced else a["cost"]
            if value <= 0:
                continue
            out.append(Position(a["name"], a["type"], cls, a["q"], a["cost"], value, priced,
                                beta=self.cfg["default_beta"].get(cls)))
        out += self._bond_positions()
        cash = self._setting("liquid_savings")
        if cash and cash > 0:
            out.append(Position("Savings (cash)", "cash", "cash", 1, cash, cash, True, beta=0.0))
        other = self._setting("other_assets")
        if other and other > 0:
            out.append(Position("Other assets (property etc.)", "property", "real_estate", 1, other, other, False,
                                beta=self.cfg["default_beta"].get("real_estate")))
        return sorted(out, key=lambda p: -p.value)

    def _bond_positions(self) -> list[Position]:
        """Bonds from the bond book (modules/pluto/fixed_income.py), valued at their recorded price, with duration.

        Returns:
            list[Position]: Bonds from the bond book (modules/pluto/fixed_income.py), valued at
                their recorded price, with duration.
        """
        try:
            bonds = list(self.db.get_bonds()) if self.db is not None and hasattr(self.db, "get_bonds") else []
        except Exception:
            logger.debug("pluto_risk: no bond book", exc_info=True)
            return []
        out = []
        today = self._today()
        for b in bonds:
            try:
                years = (date.fromisoformat(str(b["maturity"])[:10]) - today).days / 365.25
                value = float(b["price"]) * float(b["quantity"])
                if years <= 0 or value <= 0:
                    continue
                from .fixed_income import modified_duration, ytm
                y = ytm(float(b["price"]), float(b["face"]), float(b["coupon"]), years, int(b["freq"]))
                dur = modified_duration(float(b["face"]), float(b["coupon"]), y, years, int(b["freq"]))
            except Exception:
                continue
            out.append(Position(f"{b['name']} (bond)", "bond", "debt", float(b["quantity"]), value, value, False,
                                beta=self.cfg["default_beta"].get("debt"), duration=dur))
        return out

    def _history(self, name: str) -> Optional[tuple[Optional[list[str]], np.ndarray]]:
        """The past prices of a holding, fetched once a while.

        Args:
            name (str): Name to use.

        Returns:
            Optional[tuple[Optional[list[str]], np.ndarray]]: The past prices of a holding, fetched
                once a while. None if ``self.history_fn is None`` or ``Exception`` is caught.
        """
        if self.history_fn is None:
            return None
        rng = str(self.cfg["history_range"])
        key = (name.lower(), rng)
        hit = self._cache.get(key)
        if hit and time.monotonic() - hit[0] < self.cache_seconds:
            return hit[1]
        try:
            raw = self.history_fn(name, rng)
        except TypeError:
            raw = self.history_fn(name)
        except Exception as exc:
            logger.info("pluto_risk: no history for %r: %s", name, exc)
            self._cache[key] = (time.monotonic(), None)
            return None
        try:
            val = series_from(raw)
        except Exception as exc:
            logger.info("pluto_risk: unusable history for %r: %s", name, exc)
            val = None
        self._cache[key] = (time.monotonic(), val)
        return val

    # ------------------------------------------------------------ the analysis everything uses

    def analyse(self, with_market: bool = True) -> dict:
        """Work out everything about your portfolio's risk in one go.

        Args:
            with_market (bool): Whether to fetch prices too. Defaults to ``True``.

        Returns:
            dict: A dictionary with ``positions``, ``total``, ``weights``, ``class_weights``,
                ``priced_share``, ``concentration``, ``market`` and ``gaps``.
        """
        pos = self.positions()
        total = sum(p.value for p in pos)
        weights = {p.name: p.value / total for p in pos} if total else {}
        class_w: dict[str, float] = {}
        for p in pos:
            class_w[p.cls] = class_w.get(p.cls, 0.0) + (p.value / total if total else 0.0)
        out: dict[str, Any] = {
            "positions": pos, "total": total, "weights": weights, "class_weights": dict(sorted(class_w.items(), key=lambda kv: -kv[1])),
            "priced_share": (sum(p.value for p in pos if p.priced) / total) if total else 0.0,
            "concentration": concentration({p.name: p.value for p in pos if p.cls != "cash"}),
            "market": None, "gaps": [],
        }
        ladder = liquidity_ladder(pos, self.cfg["liquidity_days"])
        out["liquidity"] = ladder
        exp = self._monthly_expenses()
        out["monthly_expenses"] = exp
        out["liquid_months"] = ladder["1 week"] / exp if exp else None
        if with_market and pos:
            out["market"] = self._market(pos, out)
        out["var_95_pct"] = (out["market"]["var"]["hist_95_1d"] * 100) if out["market"] else None
        out["limits"] = check_limits(out, self.limits())
        return out

    def _market(self, pos: list[Position], snap: dict) -> Optional[dict]:
        """Bring the prices of all holdings to the same days.

        Args:
            pos (list[Position]): The holdings.
            snap (dict): What is known about the holdings.

        Returns:
            Optional[dict]: A dictionary; the first of its keys are ``names``, ``days``,
                ``covered_value``, ``covered_share``, ``returns``, ``asset_returns``, ``weights``,
                ``vol_annual``, ``return_annual`` and ``var``. None if ``not series``.
        """
        series, gaps = {}, []
        for p in pos:
            if (p.cls in ("cash", "real_estate") and p.type in ("cash", "property")) or p.type == "bond":
                continue
            h = self._history(p.name)
            if h is None:
                gaps.append(p.name)
            else:
                series[p.name] = h
                p.has_history = True
        snap["gaps"] = gaps
        if not series:
            return None
        names, P = align(series)
        R = daily_returns(P)
        bench = None
        bname = str(self.cfg.get("benchmark") or "")
        if bname:
            bh = self._history(bname)
            if bh is not None:
                bench = daily_returns(bh[1])
        by = {p.name: p for p in pos}
        cash_val = sum(p.value for p in pos if p.cls == "cash")
        covered = sum(by[n].value for n in names) + cash_val
        w = np.array([by[n].value / covered for n in names])          # cash is in the denominator at zero risk
        port = R @ w
        cov = np.cov(R, rowvar=False, ddof=1) if R.shape[1] > 1 else np.array([[float(np.var(R[:, 0], ddof=1))]])
        for k, n in enumerate(names):
            b = beta(R[:, k], bench) if bench is not None else None
            if b is not None:
                by[n].beta = b
        mu, sd = float(port.mean()), float(port.std(ddof=1))
        sharpe, sortino = sharpe_sortino(port, float(self.cfg["risk_free_rate"]))
        comp = component_risk(cov, w)
        vols = np.sqrt(np.diag(cov)) * math.sqrt(TRADING_DAYS)
        growth = np.cumprod(1 + port)
        var = {
            "hist_95_1d": historical_var(port, 0.95), "hist_99_1d": historical_var(port, 0.99),
            "cvar_95_1d": historical_cvar(port, 0.95), "cvar_99_1d": historical_cvar(port, 0.99),
            "param_95_1d": parametric_var(mu, sd, 0.95), "param_99_1d": parametric_var(mu, sd, 0.99),
        }
        var["hist_95_10d"] = scale_horizon(var["hist_95_1d"], 10)
        var["hist_99_10d"] = scale_horizon(var["hist_99_1d"], 10)
        port_beta = beta(port, bench) if bench is not None else None
        return {
            "names": names, "days": int(R.shape[0]), "covered_value": covered,
            "covered_share": covered / snap["total"] if snap["total"] else 0.0,
            "returns": port, "asset_returns": R, "weights": w,
            "vol_annual": sd * math.sqrt(TRADING_DAYS), "return_annual": (float(growth[-1]) ** (TRADING_DAYS / max(1, port.size)) - 1),
            "var": var, "beta": port_beta, "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_drawdown(growth),
            "contributions": sorted(((n, float(c), float(v)) for n, c, v in zip(names, comp, vols)), key=lambda x: -x[1]),
            "pairs": correlated_pairs(names, R),
            "period_returns": {n: float(P[-1, k] / P[0, k] - 1) for k, n in enumerate(names)},
        }

    # ------------------------------------------------------------ replies

    def _empty(self) -> dict:
        """Say that there are no investments yet, and how to add one.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return self._reply("You have no investments logged yet, so there's no portfolio to analyse. Log holdings with "
                           "\"track investment\" (for example: bought 10 TCS at 3800), and add your savings with your profile.",
                           confidence=0.5)

    def _coverage_note(self, a: dict) -> str:
        """Say for which part of your money prices were missing.

        Args:
            a (dict): The analysis of the portfolio.

        Returns:
            str: The finished text.
        """
        notes = []
        if a["priced_share"] < 0.999:
            notes.append(f"{1 - a['priced_share']:.0%} of the value is at cost because no live price was available")
        if a["gaps"]:
            notes.append("no price history for " + ", ".join(a["gaps"][:5]) + (" and others" if len(a["gaps"]) > 5 else "")
                         + ", so they are left out of the market-risk figures")
        return (" Note: " + "; ".join(notes) + ".") if notes else ""

    def risk_dashboard(self, entities: Optional[dict] = None) -> dict:
        """Give an overview of your portfolio's risk.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        mix = ", ".join(f"{CLASS_LABEL.get(c, c)} {w:.0%}" for c, w in a["class_weights"].items())
        lines = [f"Portfolio {self._m(a['total'])} across {len(a['positions'])} holdings: {mix}."]
        m = a["market"]
        if m:
            v = m["var"]
            lines.append(f"Risk: volatility {m['vol_annual']:.1%} a year; on a bad day (1 in 20) you could lose about "
                         f"{self._m(v['hist_95_1d'] * m['covered_value'])} ({v['hist_95_1d']:.1%}), and the average of the worst 5% of "
                         f"days is {v['cvar_95_1d']:.1%}. Worst fall in the period: {m['max_drawdown']:.1%}.")
            extra = []
            if m["beta"] is not None:
                extra.append(f"beta {m['beta']:.2f} to the market")
            if m["sharpe"] is not None:
                extra.append(f"Sharpe {m['sharpe']:.2f}")
            if extra:
                lines.append("It moved with " + " and ".join(extra) + ".")
            if m["contributions"]:
                n, c, _ = m["contributions"][0]
                lines.append(f"Most of the risk comes from {n} ({c:.0%} of the portfolio's variance).")
        else:
            lines.append("I couldn't get price history, so volatility and VaR are missing; the mix, stress tests and liquidity still work.")
        cc = a["concentration"]
        if cc["top"]:
            lines.append(f"Largest holding {cc['top'][0][0]} at {cc['top1']:.0%} of investments; effectively {cc['effective_n']:.1f} "
                         f"equal-sized holdings.")
        worst = min((stress(a["positions"], s["shocks"], self.cfg["debt_duration"]) | {"name": s["name"]} for s in self.cfg["scenarios"].values()),
                    key=lambda r: r["change"])
        lines.append(f"Worst stress scenario: {worst['name']}, {self._m(worst['change'])} ({worst['change_pct']:.0f}%).")
        if a["liquid_months"] is not None:
            lines.append(f"You could raise {self._m(a['liquidity']['1 week'])} within a week, {a['liquid_months']:.1f} months of expenses.")
        breaches = [r for r in a["limits"] if r["breached"]]
        lines.append(("Limits breached: " + "; ".join(r["text"] for r in breaches) + ".") if breaches
                     else "Every risk limit is within bounds.")
        text = " ".join(lines) + self._coverage_note(a) + " " + DISCLAIMER
        return self._reply(text, self._public(a), 0.85)

    def value_at_risk(self, entities: Optional[dict] = None) -> dict:
        """Say how much you could lose on a bad day and in a bad month.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        m = a["market"]
        if not m:
            return self._reply("I couldn't get price history for any of your holdings, so I can't measure value at risk. "
                               "Check your internet connection or the data source status." + self._coverage_note(a), confidence=0.4)
        v, base = m["var"], m["covered_value"]
        text = (f"Value at risk on {self._m(base)} ({m['covered_share']:.0%} of your portfolio), from {m['days']} days of prices: "
                f"one day, 95%: {self._m(v['hist_95_1d'] * base)} ({v['hist_95_1d']:.2%}); 99%: {self._m(v['hist_99_1d'] * base)} "
                f"({v['hist_99_1d']:.2%}). When it is worse than that, the average loss (expected shortfall) is "
                f"{self._m(v['cvar_95_1d'] * base)} and {self._m(v['cvar_99_1d'] * base)}. Over 10 trading days the 95% and 99% "
                f"figures scale to about {self._m(v['hist_95_10d'] * base)} and {self._m(v['hist_99_10d'] * base)}. "
                f"The normal-distribution estimate gives {v['param_95_1d']:.2%} and {v['param_99_1d']:.2%} a day; if the historical "
                f"figure is higher, your returns have fatter tails than a bell curve.")
        return self._reply(text + self._coverage_note(a) + " " + DISCLAIMER, self._public(a), 0.85)

    def _scenario_key(self, raw: Any) -> Optional[str]:
        """Find the crisis that a request names.

        Args:
            raw (Any): The value as you said it.

        Returns:
            Optional[str]: The crisis that a request names. None when there is nothing to give.
        """
        t = str(raw or "").lower()
        if not t:
            return None
        for k, s in self.cfg["scenarios"].items():
            if t == k or t in s["name"].lower() or k.replace("_", " ") in t:
                return k
        words = {"2008": "gfc_2008", "financial crisis": "gfc_2008", "lehman": "gfc_2008", "covid": "covid_2020",
                 "pandemic": "covid_2020", "rate": "rates_up_2pct", "rupee": "rupee_minus_15", "dollar": "rupee_minus_15",
                 "crypto": "crypto_winter", "20%": "market_minus_20", "market fall": "market_minus_20", "crash": "covid_2020"}
        for w, k in words.items():
            if w in t and k in self.cfg["scenarios"]:
                return k
        return None

    def stress_test(self, entities: Optional[dict] = None) -> dict:
        """Show what past crises would do to your holdings.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = entities or {}
        a = self.analyse(with_market=bool(self.cfg.get("benchmark")))       # betas sharpen the equity shocks
        if not a["positions"]:
            return self._empty()
        custom = e.get("market_fall") or e.get("fall") or e.get("drop") or e.get("shock")
        if custom is not None:
            try:
                pct = -abs(float(str(custom).strip().rstrip("%")))
            except ValueError:
                return self._reply("Give the fall as a percentage, for example: stress test a 30% market fall.", confidence=0.5)
            scen = {"name": f"Stock market falls {abs(pct):g}%", "shocks": {"market": pct, "crypto": pct * 1.5}}
            runs = {"custom": scen}
        else:
            key = self._scenario_key(e.get("scenario") or e.get("name"))
            runs = {key: self.cfg["scenarios"][key]} if key else self.cfg["scenarios"]
        results = {k: stress(a["positions"], s["shocks"], self.cfg["debt_duration"]) | {"name": s["name"]} for k, s in runs.items()}
        ordered = sorted(results.values(), key=lambda r: r["change"])
        if len(ordered) == 1:
            r = ordered[0]
            hit = [f"{x['name']} {self._m(x['change'])} ({x['shock_pct']:+.0f}%)" for x in r["rows"] if x["change"] < 0][:4]
            text = (f"{r['name']}: your {self._m(r['before'])} would become {self._m(r['after'])}, {self._m(r['change'])} "
                    f"({r['change_pct']:+.1f}%).") + (" Hardest hit: " + "; ".join(hit) + "." if hit else "")
        else:
            text = "Stress tests on " + self._m(a["total"]) + ": " + "; ".join(
                f"{r['name']} {self._m(r['change'])} ({r['change_pct']:+.0f}%)" for r in ordered) + "."
        text += (" Stocks and equity funds move by the market shock times their beta"
                 + (" measured against the index." if a["market"] and a["market"].get("beta") is not None else " (a default when no history).")
                 + " Scenarios are rounded versions of past crises, editable in config/pluto_risk.yaml. " + DISCLAIMER)
        return self._reply(text, {"scenarios": results}, 0.85)

    def monte_carlo(self, entities: Optional[dict] = None) -> dict:
        """Simulate many futures of your portfolio.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = entities or {}
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        try:
            years = float(e.get("years") or 1)
        except ValueError:
            years = 1.0
        years = min(max(years, 0.1), 30)
        days = int(round(years * TRADING_DAYS))
        m = a["market"]
        if m and years <= 3:
            mult = bootstrap_paths(m["returns"], days, self.sims)
            method = f"resampling {m['days']} days of your portfolio's own returns"
        else:
            mu, vol = self._blend(a)
            mult = parametric_paths(mu, vol, days, self.sims)
            method = f"long-run assumptions ({mu:.1%} return, {vol:.1%} volatility a year for your mix)"
        v = a["total"]
        q = {p: float(np.quantile(mult, p)) * v for p in (0.05, 0.25, 0.5, 0.75, 0.95)}
        loss10, loss20 = float((mult < 0.9).mean()), float((mult < 0.8).mean())
        label = f"{years:g} year" + ("s" if years != 1 else "")
        text = (f"{self.sims:,} simulated paths over {label} ({method}): your {self._m(v)} ends between {self._m(q[0.05])} and "
                f"{self._m(q[0.95])} in 90% of them, with a middle outcome of {self._m(q[0.5])}. Chance of being down more than "
                f"10%: {loss10:.0%}; more than 20%: {loss20:.0%}. No new money is added in this view. " + DISCLAIMER)
        return self._reply(text, {"percentiles": q, "p_loss_10": loss10, "p_loss_20": loss20, "years": years}, 0.82)

    def _blend(self, a: dict) -> tuple[float, float]:
        """Value-weighted long-run return and volatility of the current mix (volatilities combined as if correlated 0.5).

        Args:
            a (dict): The analysis of the portfolio.

        Returns:
            tuple[float, float]: The values, in a fixed order: ``float``, ``float``.
        """
        ass = self.cfg["assumptions"]
        ws = a["class_weights"]
        mu = sum(w * ass.get(c, ass["other"])["return"] / 100 for c, w in ws.items())
        s = np.array([w * ass.get(c, ass["other"])["vol"] / 100 for c, w in ws.items()])
        corr = np.full((len(s), len(s)), 0.5)
        np.fill_diagonal(corr, 1.0)
        return mu, float(math.sqrt(max(0.0, s @ corr @ s)))

    def goal_probability(self, entities: Optional[dict] = None) -> dict:
        """Say how likely you are to reach a goal.

        Say, for example: "what is the chance I reach 50 lakh in 10 years with 20000 a month" or
        "what are the odds my house goal gets funded if I put 25000 a month".

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = entities or {}
        from .fpwm import _amt, _num
        name = str(e.get("goal") or e.get("name") or "").strip()
        goal = None
        if self.db is not None:
            try:
                goals = self.db.get_goals()
            except Exception:
                goals = []
            if name:
                goal = next((g for g in goals if g["name"].lower() == name.lower()), None)
            elif len(goals) == 1 and _amt(e, "target", "amount") is None:
                goal = goals[0]
        today = self._today()
        if goal:
            due = date.fromisoformat(str(goal["due_date"])[:10])
            created = date.fromisoformat(str(goal.get("created_at") or today)[:10])
            target = goal["target_today"] * (1 + goal["inflation"] / 100) ** max(0.0, (due - created).days / 365.25)
            current, months = float(goal["saved"]), (due.year - today.year) * 12 + due.month - today.month
            ret = float(goal["return_pct"])
            label = f"your goal '{goal['name']}'"
        else:
            target = _amt(e, "target", "amount", "goal_amount")
            years = _num(e, "years", "horizon")
            if target is None or years is None:
                return self._reply("Which goal? Name a saved goal, or give a target and years, for example: chance of reaching "
                                   "50 lakh in 10 years with 20,000 a month and 5 lakh saved.", confidence=0.5)
            infl = _num(e, "inflation")
            if infl:
                target *= (1 + infl / 100) ** years
            current = _amt(e, "saved", "current", "corpus") or 0.0
            months = int(round(years * 12))
            ret = _num(e, "return", "rate")
            label = f"{self._m(target)} in {years:g} years"
        monthly = _amt(e, "monthly", "sip", "contribution") or 0.0
        if ret is None:
            mu, vol = self._blend(self.analyse(with_market=False)) if self.positions() else (0.10, 0.14)
        else:
            mu = ret / 100
            vol = 0.16 if ret >= 11 else 0.09 if ret >= 8 else 0.04
        vol_in = _num(e, "volatility", "vol")
        if vol_in is not None:
            vol = vol_in / 100
        try:
            r = goal_odds(current, monthly, months, target, mu, vol, n=self.sims)
        except ValueError as exc:
            return self._reply(f"I can't work that out: {exc}.", confidence=0.4)
        text = (f"For {label} (target {self._m(target)} in {months} months), with {self._m(current)} saved and {self._m(monthly)} a month "
                f"at {mu:.1%} expected return and {vol:.0%} volatility: about a {r['probability']:.0%} chance of getting there. "
                f"Middle outcome {self._m(r['median'])}; a poor run (1 in 10) ends near {self._m(r['p10'])}. "
                f"For an 80% chance put in about {self._m(r['sip_for_80'])} a month; for 90%, {self._m(r['sip_for_90'])}. " + DISCLAIMER)
        return self._reply(text, r | {"target": target, "months": months}, 0.82)

    def correlation_check(self, entities: Optional[dict] = None) -> dict:
        """Say which of your holdings move together.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        m = a["market"]
        if not m or len(m["names"]) < 2:
            return self._reply("I need price history for at least two holdings to compare how they move." + self._coverage_note(a),
                               confidence=0.4)
        pairs = m["pairs"]
        if pairs:
            text = ("These move closely together (correlation 0.8 or more), so they diversify each other less than it looks: "
                    + "; ".join(f"{x} and {y} ({c:.2f})" for x, y, c in pairs[:6]) + ".")
        else:
            text = "No pair of your holdings moves in lockstep (no correlation of 0.8 or more), which is good diversification."
        R = m["asset_returns"]
        with np.errstate(invalid="ignore"):
            c = np.corrcoef(R, rowvar=False)
        iu = np.triu_indices(len(m["names"]), 1)
        avg = float(np.nanmean(c[iu])) if iu[0].size else 0.0
        text += f" Average correlation between holdings: {avg:.2f}." + self._coverage_note(a)
        return self._reply(text, {"pairs": pairs, "average": avg, "names": m["names"],
                                  "matrix": np.round(c, 3).tolist()}, 0.85)

    def concentration_check(self, entities: Optional[dict] = None) -> dict:
        """Say how much depends on single holdings.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse(with_market=False)
        if not a["positions"]:
            return self._empty()
        cc = a["concentration"]
        if not cc["top"]:
            return self._reply("You have only cash so far, so no single investment can weigh too much. Log holdings with \"track investment\" and ask again.", {"top": []}, 0.8)
        top = "; ".join(f"{n} {w:.0%}" for n, w in cc["top"])
        mix = ", ".join(f"{CLASS_LABEL.get(c, c)} {w:.0%}" for c, w in a["class_weights"].items())
        text = (f"Largest investments: {top}. The top 3 are {cc['top3']:.0%} of investments, and the portfolio behaves like "
                f"{cc['effective_n']:.1f} equal holdings (HHI {cc['hhi']:.2f}). Mix: {mix}.")
        lim = self.limits()
        over = [r["text"] for r in check_limits(a, lim) if r["breached"] and r["limit"] in ("max_single_holding_pct", "max_asset_class_pct", "max_crypto_pct")]
        text += (" Over your limits: " + "; ".join(over) + ".") if over else " Within your concentration limits."
        return self._reply(text + self._coverage_note(a), self._public(a), 0.86)

    def risk_contribution(self, entities: Optional[dict] = None) -> dict:
        """Say which holdings bring the most risk.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        m = a["market"]
        if not m:
            return self._reply("I need price history to split the risk by holding." + self._coverage_note(a), confidence=0.4)
        rows = [f"{n}: {a['weights'][n]:.0%} of value, {c:.0%} of risk (volatility {v:.0%})" for n, c, v in m["contributions"][:8]]
        hedges = [n for n, c, _ in m["contributions"] if c < 0]
        text = "Where the portfolio's risk comes from: " + "; ".join(rows) + "."
        big = [n for n, c, _ in m["contributions"] if c > a["weights"][n] * 1.5 and c > 0.15]
        if big:
            text += " Out of proportion to their size: " + ", ".join(big) + "."
        if hedges:
            text += " These reduce risk overall: " + ", ".join(hedges) + "."
        return self._reply(text + self._coverage_note(a) + " " + DISCLAIMER,
                           {"contributions": m["contributions"]}, 0.85)

    def performance_attribution(self, entities: Optional[dict] = None) -> dict:
        """Say which holdings brought the gain or loss.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        m = a["market"]
        if not m:
            return self._reply("I need price history to attribute performance." + self._coverage_note(a), confidence=0.4)
        cov_w = {n: a["weights"][n] / m["covered_share"] for n in m["names"]} if m["covered_share"] else {}
        rows = sorted(((n, r, r * cov_w.get(n, 0)) for n, r in m["period_returns"].items()), key=lambda x: -x[2])
        total = sum(c for _, _, c in rows)
        text = (f"Over the last {m['days']} trading days, at today's weights, the covered holdings returned {total:+.1%}. "
                "Contribution: " + "; ".join(f"{n} {c:+.1%} (it moved {r:+.0%})" for n, r, c in rows[:8]) + ".")
        text += " This uses current weights, not your actual buying and selling; for your real return use XIRR." + self._coverage_note(a)
        return self._reply(text, {"rows": rows, "total": total}, 0.82)

    def liquidity_check(self, entities: Optional[dict] = None) -> dict:
        """Say how fast your holdings could be turned into money.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse(with_market=False)
        if not a["positions"]:
            return self._empty()
        lad = a["liquidity"]
        text = ("What you could turn into cash: within a day " + self._m(lad["1 day"]) + ", a week " + self._m(lad["1 week"])
                + ", a month " + self._m(lad["1 month"]) + ", three months " + self._m(lad["3 months"])
                + (f"; {self._m(lad['longer'])} takes longer (property and similar)." if lad["longer"] else "."))
        exp = a["monthly_expenses"]
        if exp:
            months = a["liquid_months"]
            need = self.limits().get("min_liquid_months", 6)
            text += f" A week's worth covers {months:.1f} months of your spending ({self._m(exp)} a month)."
            text += (f" That is short of your {need:g}-month minimum." if months < need else " That meets your minimum.")
        else:
            text += " Tell me your monthly expenses (or log some) and I'll compare it with them."
        text += " Selling equity in a hurry can mean selling low, so the emergency part belongs in cash or liquid funds."
        return self._reply(text + self._coverage_note(a), {"ladder": lad, "liquid_months": a["liquid_months"]}, 0.86)

    def set_risk_limits(self, entities: Optional[dict] = None) -> dict:
        """Set your limits for risk.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        e = entities or {}
        aliases = {"max_single_holding_pct": ("single", "holding", "max_single_holding", "max_holding"),
                   "max_asset_class_pct": ("asset_class", "class", "max_asset_class"),
                   "max_crypto_pct": ("crypto", "max_crypto"),
                   "max_var_95_pct": ("var", "max_var", "value_at_risk"),
                   "min_liquid_months": ("liquid_months", "liquidity", "emergency_months")}
        changed = {}
        for key, names in aliases.items():
            for n in (key,) + names:
                if n in e and e[n] not in (None, ""):
                    try:
                        v = float(str(e[n]).strip().rstrip("%"))
                    except ValueError:
                        return self._reply(f"I couldn't read {e[n]!r} as a number.", confidence=0.4)
                    hi = 120 if key == "min_liquid_months" else 100
                    if not (0 < v <= hi):
                        return self._reply(f"{key.replace('_', ' ')} must be between 0 and {hi}.", confidence=0.4)
                    changed[key] = v
                    break
        if e.get("reset"):
            for k in LIMIT_KEYS:
                try:
                    self.db.delete_setting(f"risk_limit_{k}")
                except Exception:
                    logger.warning("pluto_risk: could not reset limit %s", k, exc_info=True)
            return self._reply("Risk limits reset to the defaults: " + self._limits_text(self.limits()) + ".", self.limits(), 0.9)
        if not changed:
            return self._reply("Your risk limits: " + self._limits_text(self.limits()) + ". Change one by saying, for example: "
                               "set my max single holding to 20%, or max crypto 5%.", self.limits(), 0.8)
        for k, v in changed.items():
            self.db.set_setting(f"risk_limit_{k}", repr(v))
        return self._reply("Saved. Your risk limits: " + self._limits_text(self.limits())
                           + ". I'll warn you once a day if one is breached.", self.limits(), 0.9)

    @staticmethod
    def _limits_text(lim: dict) -> str:
        """Write the limits as a sentence.

        Args:
            lim (dict): Your limits.

        Returns:
            str: The limits as a sentence.
        """
        return (f"single holding at most {lim['max_single_holding_pct']:g}%, any asset class at most {lim['max_asset_class_pct']:g}%, "
                f"crypto at most {lim['max_crypto_pct']:g}%, one-day 95% VaR at most {lim['max_var_95_pct']:g}%, "
                f"at least {lim['min_liquid_months']:g} months of expenses raisable within a week")

    def risk_limits_check(self, entities: Optional[dict] = None) -> dict:
        """Check your portfolio against your limits.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        rows = a["limits"]
        bad = [r for r in rows if r["breached"]]
        ok = [r for r in rows if not r["breached"]]
        text = (("Breached: " + "; ".join(r["text"] for r in bad) + ". ") if bad else "No limit is breached. ") \
            + ("Within limits: " + "; ".join(r["text"] for r in ok) + "." if ok else "")
        return self._reply(text + self._coverage_note(a), {"limits": rows}, 0.88)

    def check_alerts(self) -> Optional[str]:
        """Heartbeat hook: one sentence when a concentration/crypto/liquidity limit is breached, once a day per breach set.
        Uses no network (no VaR) and stays silent until the user has positions. Never raises.

        Returns:
            Optional[str]: The text. None when there is nothing to give.
        """
        try:
            now = self._now()
            if now.hour >= 22 or now.hour < 7:
                return None
            a = self.analyse(with_market=False)
            if not a["positions"]:
                return None
            bad = [r for r in a["limits"] if r["breached"]]
            if not bad:
                return None
            key = f"risk_limits:{now.date().isoformat()}:" + ",".join(sorted(r["limit"] for r in bad))
            if self.db.alert_already_sent(key):
                return None
            self.db.mark_alert_sent(key)
            return "Portfolio risk check: " + "; ".join(r["text"] for r in bad) + "."
        except Exception:
            logger.exception("pluto_risk: alert check failed")
            return None

    # ------------------------------------------------------------ report

    def risk_report(self, entities: Optional[dict] = None) -> dict:
        """Save a risk report as a page.

        Args:
            entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.analyse()
        if not a["positions"]:
            return self._empty()
        if self.export_dir is None:
            return self._reply("I don't know where Pluto's exports folder is, so I can't write the report.", confidence=0.4)
        scen = {k: stress(a["positions"], s["shocks"], self.cfg["debt_duration"]) | {"name": s["name"]} for k, s in self.cfg["scenarios"].items()}
        mc = None
        if a["market"]:
            mult = bootstrap_paths(a["market"]["returns"], TRADING_DAYS, self.sims)
            mc = {p: float(np.quantile(mult, p)) * a["total"] for p in (0.05, 0.5, 0.95)}
        doc = render_html(a, scen, mc, self.limits(), self._m, self._now())
        self.export_dir.mkdir(parents=True, exist_ok=True)
        path = self.export_dir / f"pluto-risk-report-{self._now():%Y%m%d-%H%M}.html"
        path.write_text(doc, encoding="utf-8")
        return self._reply(f"Risk report written to {path}. Open it in a browser; it has the dashboard, VaR, every stress "
                           f"scenario, risk contributions, correlations, liquidity and your limits.", {"path": str(path)}, 0.9)

    # ------------------------------------------------------------ data for the UI / replies

    def _public(self, a: dict) -> dict:
        """Keep the figures of an analysis that matter outside.

        Args:
            a (dict): The analysis of the portfolio.

        Returns:
            dict: A dictionary with ``total``, ``class_weights``, ``weights``, ``priced_share``,
                ``concentration``, ``liquidity``, ``liquid_months``, ``limits``, ``gaps``,
                ``positions`` and ``market``.
        """
        m = a["market"]
        return {
            "total": a["total"], "class_weights": a["class_weights"], "weights": a["weights"],
            "priced_share": a["priced_share"], "concentration": {k: v for k, v in a["concentration"].items()},
            "liquidity": a["liquidity"], "liquid_months": a["liquid_months"], "limits": a["limits"], "gaps": a["gaps"],
            "positions": [p.__dict__.copy() for p in a["positions"]],
            "market": None if not m else {k: m[k] for k in ("names", "days", "covered_value", "covered_share", "vol_annual",
                                                            "return_annual", "var", "beta", "sharpe", "sortino",
                                                            "max_drawdown", "contributions", "pairs")},
        }


# =============================================================================
# HTML report
# =============================================================================

def render_html(a: dict, scen: dict, mc: Optional[dict], limits: dict, money: Callable[[float], str], when: datetime) -> str:
    """Write the risk report as a page.

    Args:
        a (dict): The analysis of the portfolio.
        scen (dict): The results for each crisis.
        mc (Optional[dict]): The simulated futures.
        limits (dict): Your limits.
        money (Callable[[float], str]): Writes an amount of money.
        when (datetime): When it should happen.

    Returns:
        str: The risk report as a page.
    """
    e = html.escape

    def table(head: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
        """Write a table for the page.

        Args:
            head (Iterable[str]): The titles of the columns.
            rows (Iterable[Iterable[Any]]): Database rows.

        Returns:
            str: A table for the page.
        """
        h = "".join(f"<th>{e(str(x))}</th>" for x in head)
        b = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in r) + "</tr>" for r in rows)
        return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

    m = a["market"]
    parts = [f"<h1>Portfolio risk report</h1><p class='muted'>{e(when.strftime('%d %b %Y %H:%M'))} &middot; "
             f"{e(money(a['total']))} across {len(a['positions'])} holdings</p>"]
    cards = [("Value", money(a["total"]))]
    if m:
        cards += [("Volatility (yr)", f"{m['vol_annual']:.1%}"), ("1-day VaR 95%", f"{m['var']['hist_95_1d']:.2%}"),
                  ("Expected shortfall 95%", f"{m['var']['cvar_95_1d']:.2%}"), ("Max drawdown", f"{m['max_drawdown']:.1%}")]
        if m["beta"] is not None:
            cards.append(("Beta", f"{m['beta']:.2f}"))
    cards.append(("Effective holdings", f"{a['concentration']['effective_n']:.1f}"))
    parts.append("<div class='cards'>" + "".join(f"<div class='card'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div></div>"
                                                for k, v in cards) + "</div>")
    breaches = [r for r in a["limits"] if r["breached"]]
    parts.append("<h2>Limits</h2>" + table(("Limit", "Now", "Threshold", "Status"),
                 [(r["limit"].replace("_", " "), f"{r['value']:.1f}", f"{r['threshold']:g}", "BREACHED" if r["breached"] else "ok")
                  for r in a["limits"]]))
    if breaches:
        parts.append("<p class='bad'>" + e("; ".join(r["text"] for r in breaches)) + "</p>")
    parts.append("<h2>Holdings</h2>" + table(("Holding", "Class", "Value", "Weight", "Priced", "Beta"),
                 [(p.name, CLASS_LABEL.get(p.cls, p.cls), money(p.value), f"{a['weights'].get(p.name, 0):.1%}",
                   "live" if p.priced else "cost", "" if p.beta is None else f"{p.beta:.2f}") for p in a["positions"]]))
    parts.append("<h2>Asset mix</h2>" + table(("Class", "Weight"), [(CLASS_LABEL.get(c, c), f"{w:.1%}") for c, w in a["class_weights"].items()]))
    if m:
        v = m["var"]
        parts.append("<h2>Value at risk</h2>" + table(("Measure", "1 day", "10 days"), [
            ("Historical VaR 95%", money(v["hist_95_1d"] * m["covered_value"]), money(v["hist_95_10d"] * m["covered_value"])),
            ("Historical VaR 99%", money(v["hist_99_1d"] * m["covered_value"]), money(v["hist_99_10d"] * m["covered_value"])),
            ("Expected shortfall 95%", money(v["cvar_95_1d"] * m["covered_value"]), ""),
            ("Expected shortfall 99%", money(v["cvar_99_1d"] * m["covered_value"]), "")]))
        parts.append("<h2>Risk contribution</h2>" + table(("Holding", "Share of risk", "Volatility"),
                     [(n, f"{c:.1%}", f"{vol:.1%}") for n, c, vol in m["contributions"]]))
        if m["pairs"]:
            parts.append("<h2>Highly correlated pairs</h2>" + table(("Holding", "Holding", "Correlation"),
                         [(x, y, f"{c:.2f}") for x, y, c in m["pairs"]]))
    parts.append("<h2>Stress tests</h2>" + table(("Scenario", "Change", "Change %", "After"),
                 [(r["name"], money(r["change"]), f"{r['change_pct']:+.1f}%", money(r["after"]))
                  for r in sorted(scen.values(), key=lambda r: r["change"])]))
    if mc:
        parts.append("<h2>One year ahead (simulated)</h2>" + table(("Bad (5%)", "Middle", "Good (95%)"),
                     [(money(mc[0.05]), money(mc[0.5]), money(mc[0.95]))]))
    lad = a["liquidity"]
    parts.append("<h2>Liquidity</h2>" + table(("Within", "Amount"), [(k, money(v)) for k, v in lad.items()]))
    if a["gaps"]:
        parts.append("<p class='muted'>No price history for: " + e(", ".join(a["gaps"])) + " (left out of VaR and correlations).</p>")
    parts.append(f"<p class='muted'>{e(DISCLAIMER)}</p>")
    css = ("body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:32px auto;padding:0 16px;color:#1d2433}"
           "h1{margin-bottom:4px}h2{margin-top:32px;border-bottom:1px solid #e3e6ec;padding-bottom:4px}"
           ".muted{color:#6b7385}.bad{color:#b42318;font-weight:600}"
           ".cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin:20px 0}"
           ".card{border:1px solid #e3e6ec;border-radius:10px;padding:12px}.k{color:#6b7385;font-size:12px}.v{font-size:20px;font-weight:600}"
           "table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #eef0f4}"
           "th{font-size:12px;color:#6b7385;text-transform:uppercase}")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Pluto risk report</title>"
            f"<style>{css}</style></head><body>{''.join(parts)}</body></html>")
