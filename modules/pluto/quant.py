"""
modules/pluto/quant.py  -  forecasting, regimes and portfolio construction on your own holdings

Forecasting (outputs a distribution, and says honestly whether it beats a random walk):
    forecast_models / walk_forward      drift, AR(1), Holt exponential smoothing, Kalman local level; rolling-origin
                                        validation picks weights by out-of-sample error; intervals from those errors
    fit_garch / garch_forecast          GARCH(1,1) volatility by maximum likelihood
    fit_hmm                             two-state Gaussian hidden Markov model of returns (calm / turbulent regimes)
    engle_granger                       cointegration of two prices, half-life and current spread z-score

Portfolio construction (long-only, with per-holding bounds):
    min_variance, max_sharpe, mean_variance (risk aversion + turnover cost), risk_parity (equal risk contribution),
    hrp (hierarchical risk parity), black_litterman (your views blended with market-implied returns), efficient_frontier
    Expected returns are shrunk toward long-run class assumptions (Bayesian update) because one year of prices says
    little about future returns; the covariance is shrunk toward its diagonal.

Tail metrics: skewness, kurtosis, Cornish-Fisher VaR, Calmar, tracking error, information ratio, up/down capture.

QuantManager wraps these for Pluto intents, reading positions and history through RiskManager.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from .logging_config import get_logger
from .risk import CLASS_LABEL, DISCLAIMER, MIN_POINTS, TRADING_DAYS, RiskManager, align, daily_returns, max_drawdown

logger = get_logger(__name__)


# =============================================================================
# Forecasting
# =============================================================================

def _ar1(r: np.ndarray) -> tuple[float, float]:
    """How much one day's return carries over to the next.

    Args:
        r (np.ndarray): The daily returns.

    Returns:
        tuple[float, float]: In this order: ``c`` and ``phi``.
    """
    x, y = r[:-1], r[1:]
    if x.size < 5 or np.var(x) == 0:
        return float(r.mean()), 0.0
    phi = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    phi = max(-0.95, min(0.95, phi))
    c = float(y.mean() - phi * x.mean())
    return c, phi


def _holt(y: np.ndarray) -> tuple[float, float]:
    """Best (alpha, beta) for Holt's linear method on a small grid, by one-step squared error.

    Args:
        y (np.ndarray): The values.

    Returns:
        tuple[float, float]: Best (alpha, beta) for Holt's linear method on a small grid, by
            one-step squared error.
    """
    best = (1e18, 0.5, 0.1)
    for a in (0.1, 0.3, 0.5, 0.7, 0.9):
        for b in (0.01, 0.05, 0.1, 0.3):
            lvl, tr, err = y[0], y[1] - y[0], 0.0
            for v in y[1:]:
                f = lvl + tr
                err += (v - f) ** 2
                new = a * v + (1 - a) * f
                tr = b * (new - lvl) + (1 - b) * tr
                lvl = new
            if err < best[0]:
                best = (err, a, b)
    return best[1], best[2]


def _kalman_level(y: np.ndarray, ratio: float) -> float:
    """Filtered level of a local-level model (signal/noise variance ratio *ratio*).

    Args:
        y (np.ndarray): The values.
        ratio (float): How fast the level moves against the noise.

    Returns:
        float: Filtered level of a local-level model (signal/noise variance ratio *ratio*).
    """
    r = float(np.var(np.diff(y))) or 1e-8
    q, rr = r * ratio / (1 + ratio), r / (1 + ratio)
    x, p = y[0], rr
    for v in y[1:]:
        p += q
        k = p / (p + rr)
        x += k * (v - x)
        p *= 1 - k
    return float(x)


def forecast_models(logp: np.ndarray, h: int, holt: Optional[tuple[float, float]] = None) -> dict[str, float]:
    """h-step-ahead forecasts of the log price from each model (Holt parameters fitted here unless given).

    Args:
        logp (np.ndarray): The prices as logarithms.
        h (int): How many days ahead.
        holt (Optional[tuple[float, float]]): The settings of the trend method; worked out when left
            out.

    Returns:
        dict[str, float]: A dictionary with ``random walk`` and ``drift``.
    """
    r = np.diff(logp)
    last = float(logp[-1])
    out = {"random walk": last, "drift": last + float(r.mean()) * h}
    c, phi = _ar1(r)
    s, rt = last, r[-1]
    for _ in range(h):
        rt = c + phi * rt
        s += rt
    out["AR(1)"] = s
    a, b = holt or _holt(logp[-min(len(logp), 250):])
    lvl, tr = logp[0], logp[1] - logp[0]
    for v in logp[1:]:
        f = lvl + tr
        new = a * v + (1 - a) * f
        tr = b * (new - lvl) + (1 - b) * tr
        lvl = new
    out["Holt"] = float(lvl + tr * h)
    out["Kalman level"] = _kalman_level(logp, 10.0) + float(r[-60:].mean()) * h
    return out


def walk_forward(logp: np.ndarray, h: int, origins: int = 40) -> dict:
    """Rolling-origin test: from each of the last *origins* dates, forecast h days ahead with data up to that date only.

    Args:
        logp (np.ndarray): The prices as logarithms.
        h (int): How many days ahead.
        origins (int): From how many past days to test the forecast. Defaults to ``40``.

    Returns:
        dict: A dictionary with the details.

    Raises:
        ValueError: If ``not errs``.
    """
    n = logp.size
    start = max(MIN_POINTS * 2, n - h - origins)
    errs: dict[str, list[float]] = {}
    holt = _holt(logp[: max(start, 3)][-250:])            # fitted once, on data before the first test date (no look-ahead)
    for t in range(start, n - h):
        f = forecast_models(logp[: t + 1], h, holt)
        for k, v in f.items():
            errs.setdefault(k, []).append(logp[t + h] - v)
    if not errs:
        raise ValueError("not enough history to test the models")
    return {k: np.asarray(v) for k, v in errs.items()}


def ensemble_forecast(prices: np.ndarray, h: int) -> dict:
    """Forecast a price with several simple methods, and test them on the past.

    Args:
        prices (np.ndarray): Price series.
        h (int): How many days ahead.

    Returns:
        dict: A dictionary with ``horizon``, ``last``, ``median``, ``p10``, ``p90``, ``p2_5``,
            ``p97_5``, ``models``, ``weights``, ``rmse``, ``ensemble_rmse``,
            ``skill_vs_random_walk`` and ``origins``.

    Raises:
        ValueError: If ``p.size < MIN_POINTS * 3``.
    """
    p = np.asarray(prices, float)
    if p.size < MIN_POINTS * 3:
        raise ValueError(f"need at least {MIN_POINTS * 3} days of prices")
    logp = np.log(p)
    errs = walk_forward(logp, h)
    rmse = {k: float(np.sqrt(np.mean(e ** 2))) for k, e in errs.items()}
    inv = {k: 1 / max(v, 1e-9) ** 2 for k, v in rmse.items()}
    tot = sum(inv.values())
    weights = {k: v / tot for k, v in inv.items()}
    now = forecast_models(logp, h)
    point = sum(weights[k] * now[k] for k in now)
    # ensemble errors on the same origins -> empirical, calibrated interval
    ens_err = sum(weights[k] * errs[k] for k in errs)
    lo80, hi80 = np.quantile(ens_err, [0.10, 0.90])
    lo95, hi95 = np.quantile(ens_err, [0.025, 0.975])
    ens_rmse = float(np.sqrt(np.mean(ens_err ** 2)))
    return {
        "horizon": h, "last": float(p[-1]), "median": float(math.exp(point)),
        "p10": float(math.exp(point + lo80)), "p90": float(math.exp(point + hi80)),
        "p2_5": float(math.exp(point + lo95)), "p97_5": float(math.exp(point + hi95)),
        "models": {k: float(math.exp(v)) for k, v in now.items()}, "weights": weights, "rmse": rmse,
        "ensemble_rmse": ens_rmse, "skill_vs_random_walk": 1 - ens_rmse / rmse["random walk"] if rmse["random walk"] else 0.0,
        "origins": int(len(ens_err)),
    }


def fit_garch(r: np.ndarray) -> dict:
    """GARCH(1,1) on daily returns by maximum likelihood (Gaussian). Returns omega, alpha, beta and the last variance.

    Args:
        r (np.ndarray): The daily returns.

    Returns:
        dict: A dictionary with ``omega``, ``alpha``, ``beta``, ``persistence``, ``next_var``,
            ``long_run_var`` and ``half_life_days``.

    Raises:
        ValueError: If ``x.size < 100``.
    """
    x = np.asarray(r, float) - float(np.mean(r))
    if x.size < 100:
        raise ValueError("GARCH needs at least 100 daily returns")
    v0 = float(np.var(x))

    def nll(params: np.ndarray) -> float:
        """How badly some settings explain the fluctuations.

        Args:
            params (np.ndarray): The details to send along.

        Returns:
            float: How badly some settings explain the fluctuations.
        """
        w, a, b = params
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e12
        s2 = np.empty_like(x)
        s2[0] = v0
        for t in range(1, x.size):
            s2[t] = w + a * x[t - 1] ** 2 + b * s2[t - 1]
        return float(0.5 * np.sum(np.log(s2) + x ** 2 / s2))

    best = None
    for a in (0.03, 0.06, 0.10, 0.15):
        for b in (0.80, 0.88, 0.93):
            if a + b < 0.999:
                w = v0 * (1 - a - b)
                val = nll(np.array([w, a, b]))
                if best is None or val < best[0]:
                    best = (val, np.array([w, a, b]))
    params = best[1]
    try:
        from scipy.optimize import minimize
        res = minimize(nll, params, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-10, "fatol": 1e-8})
        if res.fun < best[0]:
            params = res.x
    except Exception:
        logger.debug("quant: scipy unavailable, GARCH uses the grid fit", exc_info=True)
    w, a, b = (float(v) for v in params)
    s2 = v0
    for t in range(1, x.size):
        s2 = w + a * x[t - 1] ** 2 + b * s2
    next_var = w + a * x[-1] ** 2 + b * s2
    return {"omega": w, "alpha": a, "beta": b, "persistence": a + b, "next_var": next_var,
            "long_run_var": w / (1 - a - b), "half_life_days": math.log(0.5) / math.log(a + b) if 0 < a + b < 1 else math.inf}


def garch_forecast(g: dict, days: int) -> float:
    """Average daily variance over the next *days*, then annualised volatility.

    Args:
        g (dict): The model of the fluctuations.
        days (int): How many days.

    Returns:
        float: Average daily variance over the next *days*, then annualised volatility.
    """
    vl, p, v1 = g["long_run_var"], g["persistence"], g["next_var"]
    path = [vl + p ** k * (v1 - vl) for k in range(days)]
    return math.sqrt(float(np.mean(path)) * TRADING_DAYS)


def fit_hmm(r: np.ndarray, iters: int = 150, seed: int = 3) -> dict:
    """Two-state Gaussian HMM by Baum-Welch (scaled). State 0 = calmer (lower volatility).

    Args:
        r (np.ndarray): The daily returns.
        iters (int): How many steps to calculate. Defaults to ``150``.
        seed (int): Random seed. Defaults to ``3``.

    Returns:
        dict: A dictionary with ``mu``, ``sd``, ``A``, ``current``, ``share_of_time``,
            ``expected_days``, ``loglik`` and ``path``.

    Raises:
        ValueError: If ``n < 120``.
    """
    x = np.asarray(r, float)
    n = x.size
    if n < 120:
        raise ValueError("need at least 120 daily returns")
    mu = np.array([np.mean(x) + 0.5 * np.std(x) * 0.1, np.mean(x) - 0.5 * np.std(x) * 0.1])
    sd = np.array([np.std(x) * 0.6, np.std(x) * 1.6])
    A = np.array([[0.97, 0.03], [0.05, 0.95]])
    pi = np.array([0.5, 0.5])
    ll_prev = -np.inf
    for _ in range(iters):
        B = np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) + 1e-300
        alpha = np.empty((n, 2)); c = np.empty(n)
        alpha[0] = pi * B[0]; c[0] = alpha[0].sum(); alpha[0] /= c[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ A) * B[t]
            c[t] = alpha[t].sum(); alpha[t] /= c[t]
        beta = np.empty((n, 2)); beta[-1] = 1
        for t in range(n - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((2, 2))
        for t in range(n - 1):
            m = np.outer(alpha[t], B[t + 1] * beta[t + 1]) * A / c[t + 1]
            xi += m / m.sum()
        pi = gamma[0]
        A = xi / xi.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0)
        mu = (gamma * x[:, None]).sum(axis=0) / w
        sd = np.sqrt(np.maximum((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / w, 1e-12))
        ll = float(np.sum(np.log(c)))
        if abs(ll - ll_prev) < 1e-7:
            break
        ll_prev = ll
    order = np.argsort(sd)
    mu, sd, A, gamma = mu[order], sd[order], A[np.ix_(order, order)], gamma[:, order]
    return {"mu": mu, "sd": sd, "A": A, "current": gamma[-1], "share_of_time": gamma.mean(axis=0),
            "expected_days": 1 / np.maximum(1 - np.diag(A), 1e-9), "loglik": ll_prev, "path": gamma[:, 1]}


ADF_CRIT = {"1%": -3.90, "5%": -3.34, "10%": -3.04}     # Engle-Granger, two variables, constant (MacKinnon)


def engle_granger(y: np.ndarray, x: np.ndarray) -> dict:
    """log y = a + b log x + e; ADF (one lag) on e. Cointegrated if the t-stat is below the 5% critical value.

    Args:
        y (np.ndarray): The logarithm of the second price.
        x (np.ndarray): The logarithm of the first price.

    Returns:
        dict: A dictionary with ``hedge_ratio``, ``t_stat``, ``cointegrated``, ``significance``,
            ``half_life_days`` and ``spread_z``.

    Raises:
        ValueError: If ``n < 60``.
    """
    ly, lx = np.log(np.asarray(y, float)), np.log(np.asarray(x, float))
    n = min(ly.size, lx.size)
    if n < 60:
        raise ValueError("need at least 60 common prices")
    ly, lx = ly[-n:], lx[-n:]
    X = np.column_stack([np.ones(n), lx])
    (a, b), *_ = np.linalg.lstsq(X, ly, rcond=None)
    e = ly - (a + b * lx)
    de = np.diff(e)
    Z = np.column_stack([e[1:-1], de[:-1]])
    yy = de[1:]
    coef, *_ = np.linalg.lstsq(Z, yy, rcond=None)
    resid = yy - Z @ coef
    s2 = float(resid @ resid / (yy.size - 2))
    se = math.sqrt(s2 * np.linalg.inv(Z.T @ Z)[0, 0])
    t = float(coef[0] / se)
    phi = float(coef[0])
    half = math.log(0.5) / math.log(1 + phi) if -1 < phi < 0 else math.inf
    z = float((e[-1] - e.mean()) / e.std()) if e.std() > 0 else 0.0
    level = next((k for k in ("1%", "5%", "10%") if t < ADF_CRIT[k]), None)
    return {"hedge_ratio": float(b), "t_stat": t, "cointegrated": t < ADF_CRIT["5%"], "significance": level,
            "half_life_days": half, "spread_z": z}


# =============================================================================
# Portfolio construction
# =============================================================================

def shrink_cov(R: np.ndarray, intensity: float = 0.2) -> np.ndarray:
    """Estimate how holdings move together, held back where the data are thin.

    Args:
        R (np.ndarray): The daily returns, one column for each holding.
        intensity (float): How strongly to correct the figures, from 0 to 1. Defaults to ``0.2``.

    Returns:
        np.ndarray: How holdings move together.
    """
    S = np.cov(R, rowvar=False, ddof=1) if R.shape[1] > 1 else np.array([[float(np.var(R[:, 0], ddof=1))]])
    return (1 - intensity) * S + intensity * np.diag(np.diag(S))


def bayes_mean(sample_annual: np.ndarray, vol_annual: np.ndarray, years: float, prior_annual: np.ndarray,
               prior_sd: float = 0.05) -> np.ndarray:
    """Posterior mean of each asset's return: precision-weighted blend of a prior and the sample mean.

    Args:
        sample_annual (np.ndarray): The returns in the data.
        vol_annual (np.ndarray): How much the value goes up and down in a year.
        years (float): Number of years.
        prior_annual (np.ndarray): The return that was assumed before looking at the data.
        prior_sd (float): How unsure that assumption is. Defaults to ``0.05``.

    Returns:
        np.ndarray: Posterior mean of each asset's return: precision-weighted blend of a prior and
            the sample mean.
    """
    se2 = (vol_annual ** 2) / max(years, 1e-6)
    w = (1 / prior_sd ** 2) / (1 / prior_sd ** 2 + 1 / np.maximum(se2, 1e-12))
    return w * prior_annual + (1 - w) * sample_annual


def project_box_simplex(v: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {sum w = 1, lo <= w <= hi} (bisection on the shift).

    Args:
        v (np.ndarray): The shares that aren't within their limits yet.
        lo (np.ndarray): The smallest share a holding may have.
        hi (np.ndarray): The largest share a holding may have.

    Returns:
        np.ndarray: Euclidean projection onto {sum w = 1, lo <= w <= hi} (bisection on the shift).
    """
    a, b = float(np.min(v - hi)) - 1, float(np.max(v - lo)) + 1
    for _ in range(100):
        m = (a + b) / 2
        if np.clip(v - m, lo, hi).sum() > 1:
            a = m
        else:
            b = m
    return np.clip(v - (a + b) / 2, lo, hi)


def _bounds(n: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Limits for the share of each holding that can be kept.

    Args:
        n (int): How many lives or courses to simulate.
        lo (float): The smallest share a holding may have.
        hi (float): The largest share a holding may have.

    Returns:
        tuple[np.ndarray, np.ndarray]: Limits for the share of each holding that can be kept.
    """
    hi = max(hi, 1 / n + 1e-9)
    lo = min(lo, 1 / n - 1e-9)
    return np.full(n, max(0.0, lo)), np.full(n, min(1.0, hi))


def _solve(obj: Callable[[np.ndarray], float], grad: Callable[[np.ndarray], np.ndarray], n: int, lo: float, hi: float,
           w0: Optional[np.ndarray] = None, iters: int = 3000) -> np.ndarray:
    """Projected gradient descent with backtracking, from equal weights (or w0).

    Args:
        obj (Callable[[np.ndarray], float]): The function whose value should become small.
        grad (Callable[[np.ndarray], np.ndarray]): Gives the direction in which the value grows
            fastest.
        n (int): How many holdings there are.
        lo (float): The smallest share a holding may have.
        hi (float): The largest share a holding may have.
        w0 (Optional[np.ndarray]): The mix to start from. Optional.
        iters (int): How many steps to calculate. Defaults to ``3000``.

    Returns:
        np.ndarray: Projected gradient descent with backtracking, from equal weights (or w0).
    """
    L, H = _bounds(n, lo, hi)
    w = project_box_simplex(np.full(n, 1 / n) if w0 is None else np.asarray(w0, float), L, H)
    step = 1.0
    f = obj(w)
    for _ in range(iters):
        g = grad(w)
        while step > 1e-12:
            cand = project_box_simplex(w - step * g, L, H)
            fc = obj(cand)
            if fc <= f - 1e-12 * float(g @ (w - cand)) or fc < f:
                break
            step /= 2
        if step <= 1e-12 or np.max(np.abs(cand - w)) < 1e-10:
            break
        w, f = cand, fc
        step *= 1.5
    return w


def min_variance(S: np.ndarray, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """The mix with the least fluctuation.

    Args:
        S (np.ndarray): How the holdings move together.
        lo (float): The smallest share a holding may have. Defaults to ``0.0``.
        hi (float): The largest share a holding may have. Defaults to ``1.0``.

    Returns:
        np.ndarray: The mix with the least fluctuation.
    """
    return _solve(lambda w: float(w @ S @ w), lambda w: 2 * S @ w, S.shape[0], lo, hi)


def mean_variance(mu: np.ndarray, S: np.ndarray, risk_aversion: float = 3.0, lo: float = 0.0, hi: float = 1.0,
                  w0: Optional[np.ndarray] = None, cost: float = 0.0) -> np.ndarray:
    """max w'mu - (lambda/2) w'Sw - cost * sum|w - w0|, the cost term smoothed so gradient steps work.

    Args:
        mu (np.ndarray): The return to expect.
        S (np.ndarray): How the holdings move together.
        risk_aversion (float): How much you dislike risk; higher is more careful. Defaults to
            ``3.0``.
        lo (float): The smallest share a holding may have. Defaults to ``0.0``.
        hi (float): The largest share a holding may have. Defaults to ``1.0``.
        w0 (Optional[np.ndarray]): The mix to start from. Optional.
        cost (float): What trading costs, as a share. Defaults to ``0.0``.

    Returns:
        np.ndarray: max w'mu - (lambda/2) w'Sw - cost * sum|w - w0|, the cost term smoothed so
            gradient steps work.
    """
    w_ref = np.zeros_like(mu) if w0 is None else np.asarray(w0, float)
    eps = 1e-4
    sm = lambda d: np.sqrt(d * d + eps * eps)
    obj = lambda w: float(-(w @ mu) + risk_aversion / 2 * w @ S @ w + cost * np.sum(sm(w - w_ref)))
    grad = lambda w: -mu + risk_aversion * S @ w + cost * (w - w_ref) / sm(w - w_ref)
    return _solve(obj, grad, mu.size, lo, hi, w0=w0)


def max_sharpe(mu: np.ndarray, S: np.ndarray, rf: float, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Search over risk aversion for the mean-variance portfolio with the best Sharpe ratio (robust to bounds).

    Args:
        mu (np.ndarray): The return to expect.
        S (np.ndarray): How the holdings move together.
        rf (float): What safe money brings in a year, as a share.
        lo (float): The smallest share a holding may have. Defaults to ``0.0``.
        hi (float): The largest share a holding may have. Defaults to ``1.0``.

    Returns:
        np.ndarray: The values, as an array.
    """
    best = None
    previous = None
    for ra in np.geomspace(0.25, 200, 40):
        w = mean_variance(mu, S, ra, lo, hi, w0=previous, cost=0.0)
        if not np.isfinite(w).all() or abs(w.sum()-1) > 1e-7 or np.any(w < lo-1e-7) or np.any(w > hi+1e-7):
            raise ValueError("Infeasible allocation")
        previous = w.copy()
        vol = math.sqrt(max(float(w @ S @ w), 1e-18))
        s = (float(w @ mu) - rf) / vol
        if best is None or s > best[0]:
            best = (s, w)
    return best[1]


def risk_parity(S: np.ndarray, iters: int = 5000) -> np.ndarray:
    """Equal risk contribution (each holding adds the same share of variance), by multiplicative updates.

    Args:
        S (np.ndarray): How the holdings move together.
        iters (int): How many steps to calculate. Defaults to ``5000``.

    Returns:
        np.ndarray: Equal risk contribution (each holding adds the same share of variance), by
            multiplicative updates.
    """
    n = S.shape[0]
    w = 1 / np.sqrt(np.maximum(np.diag(S), 1e-18))
    w /= w.sum()
    for _ in range(iters):
        rc = w * (S @ w)
        target = rc.sum() / n
        w_new = w * (target / np.maximum(rc, 1e-18)) ** 0.5
        w_new /= w_new.sum()
        if np.max(np.abs(w_new - w)) < 1e-12:
            break
        w = w_new
    return w


def hrp(R: np.ndarray) -> np.ndarray:
    """Hierarchical risk parity (Lopez de Prado 2016): cluster by correlation, order, split variance recursively.

    Args:
        R (np.ndarray): The daily returns, one column for each holding.

    Returns:
        np.ndarray: Hierarchical risk parity (Lopez de Prado 2016): cluster by correlation, order,
            split variance recursively.
    """
    n = R.shape[1]
    if n == 1:
        return np.array([1.0])
    C = np.corrcoef(R, rowvar=False)
    S = np.cov(R, rowvar=False, ddof=1)
    D = np.sqrt(np.clip((1 - C) / 2, 0, 1))
    # single-linkage agglomerative clustering -> leaf order
    clusters = {i: [i] for i in range(n)}
    dist = {(i, j): D[i, j] for i in range(n) for j in range(i + 1, n)}
    while len(clusters) > 1:
        (i, j) = min(dist, key=dist.get)
        new = max(clusters) + 1
        clusters[new] = clusters.pop(i) + clusters.pop(j)
        dist = {k: v for k, v in dist.items() if i not in k and j not in k}
        for k in clusters:
            if k != new:
                dist[(min(k, new), max(k, new))] = min(D[a, b] for a in clusters[k] for b in clusters[new])
    order = next(iter(clusters.values()))

    def cvar(idx: list[int]) -> float:
        """The risk of a group of holdings.

        Args:
            idx (list[int]): Which figures count.

        Returns:
            float: The risk of a group of holdings.
        """
        sub = S[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    w = np.ones(n)
    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        a, b = items[: len(items) // 2], items[len(items) // 2:]
        va, vb = cvar(a), cvar(b)
        alpha = 1 - va / (va + vb)
        w[a] *= alpha
        w[b] *= 1 - alpha
        stack += [a, b]
    return w / w.sum()


def black_litterman(S: np.ndarray, w_mkt: np.ndarray, views: dict[int, float], delta: float = 2.5, tau: float = 0.05,
                    confidence: float = 0.5) -> np.ndarray:
    """Posterior expected returns from equilibrium (pi = delta S w_mkt) and absolute views {asset index: return}.

    Args:
        S (np.ndarray): How the holdings move together.
        w_mkt (np.ndarray): The mix that the market itself holds.
        views (dict[int, float]): What you expect of single holdings, as a yearly return.
        delta (float): How much the market itself is trusted. Defaults to ``2.5``.
        tau (float): How unsure the market's own view is. Defaults to ``0.05``.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.5``.

    Returns:
        np.ndarray: Posterior expected returns from equilibrium (pi = delta S w_mkt) and absolute
            views {asset index: return}.
    """
    pi = delta * S @ w_mkt
    if not views:
        return pi
    idx = sorted(views)
    P = np.zeros((len(idx), S.shape[0]))
    for r, i in enumerate(idx):
        P[r, i] = 1.0
    Q = np.array([views[i] for i in idx])
    conf = min(max(confidence, 0.05), 0.95)
    omega = np.diag(np.diag(P @ (tau * S) @ P.T)) * (1 - conf) / conf
    ts_inv = np.linalg.inv(tau * S)
    M = np.linalg.inv(ts_inv + P.T @ np.linalg.inv(omega) @ P)
    return M @ (ts_inv @ pi + P.T @ np.linalg.inv(omega) @ Q)


def efficient_frontier(mu: np.ndarray, S: np.ndarray, points: int = 12, lo: float = 0.0, hi: float = 1.0) -> list[dict]:
    """The best mixes for each level of risk.

    Args:
        mu (np.ndarray): The return to expect.
        S (np.ndarray): How the holdings move together.
        points (int): How many mixes to work out. Defaults to ``12``.
        lo (float): The smallest share a holding may have. Defaults to ``0.0``.
        hi (float): The largest share a holding may have. Defaults to ``1.0``.

    Returns:
        list[dict]: The best mixes for each level of risk.
    """
    out = []
    for ra in np.geomspace(0.5, 300, points)[::-1]:
        w = mean_variance(mu, S, ra, lo, hi)
        out.append({"return": float(w @ mu), "vol": math.sqrt(max(float(w @ S @ w), 0)), "weights": w})
    out.sort(key=lambda p: p["vol"])
    return out


# =============================================================================
# Tail and benchmark metrics
# =============================================================================

def tail_metrics(r: np.ndarray, bench: Optional[np.ndarray] = None) -> dict:
    """Measure how bad the worst days are.

    Args:
        r (np.ndarray): The daily returns.
        bench (Optional[np.ndarray]): The returns of the market. Optional.

    Returns:
        dict: A dictionary with ``skew`` and ``excess_kurtosis``.
    """
    x = np.asarray(r, float)
    m, s = float(x.mean()), float(x.std(ddof=1))
    skew = float(np.mean(((x - m) / s) ** 3)) if s > 0 else 0.0
    kurt = float(np.mean(((x - m) / s) ** 4) - 3) if s > 0 else 0.0
    out = {"skew": skew, "excess_kurtosis": kurt}
    for conf, z in ((0.95, -1.6448536), (0.99, -2.3263479)):
        zcf = z + (z * z - 1) * skew / 6 + (z ** 3 - 3 * z) * kurt / 24 - (2 * z ** 3 - 5 * z) * skew ** 2 / 36
        out[f"cf_var_{int(conf * 100)}"] = max(0.0, -(m + zcf * s))
    growth = np.cumprod(1 + x)
    ann = float(growth[-1]) ** (TRADING_DAYS / x.size) - 1
    mdd = max_drawdown(growth)
    out |= {"annual_return": ann, "max_drawdown": mdd, "calmar": ann / mdd if mdd > 0 else None}
    if bench is not None:
        b = np.asarray(bench, float)
        k = min(b.size, x.size)
        xa, ba = x[-k:], b[-k:]
        active = xa - ba
        te = float(active.std(ddof=1)) * math.sqrt(TRADING_DAYS)
        out |= {"tracking_error": te,
                "information_ratio": float(active.mean()) * TRADING_DAYS / te if te > 0 else None,
                "up_capture": float(xa[ba > 0].mean() / ba[ba > 0].mean()) if (ba > 0).any() else None,
                "down_capture": float(xa[ba < 0].mean() / ba[ba < 0].mean()) if (ba < 0).any() else None}
    return out


# =============================================================================
# Manager
# =============================================================================

METHODS = {"min_variance": "minimum variance", "max_sharpe": "maximum Sharpe ratio", "risk_parity": "equal risk contribution",
           "hrp": "hierarchical risk parity", "black_litterman": "Black-Litterman", "mean_variance": "mean-variance with trading costs"}


class QuantManager:
    """Quant manager."""
    def __init__(self, risk: RiskManager) -> None:
        """Initialise the ``QuantManager``.

        Args:
            risk (RiskManager): Your risk manager, who knows the holdings.
        """
        self.risk = risk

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

    def _series(self, name: str) -> Optional[np.ndarray]:
        """The prices of a holding.

        Args:
            name (str): Name to use.

        Returns:
            Optional[np.ndarray]: The prices of a holding.
        """
        h = self.risk._history(name)
        return None if h is None else h[1]

    def _name(self, e: dict) -> Optional[str]:
        """Read a name from the request; None when there is none.

        Args:
            e (dict): The exception that was raised.

        Returns:
            Optional[str]: A name from the request.
        """
        n = str(e.get("name") or e.get("symbol") or e.get("ticker") or e.get("asset") or "").strip()
        return n or None

    # ------------------------------------------------------------ forecasting

    def price_forecast(self, e: dict) -> dict:
        """Forecast a price as a range.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(e)
        if not name:
            return self._reply("Which holding or ticker should I forecast, and how far ahead? For example: forecast TCS for 20 days.",
                               confidence=0.5)
        try:
            days = int(float(e.get("days") or e.get("horizon") or 20))
        except ValueError:
            days = 20
        days = min(max(days, 1), 120)
        p = self._series(name)
        if p is None:
            return self._reply(f"I couldn't get price history for {name}.", confidence=0.4)
        try:
            f = ensemble_forecast(p, days)
        except ValueError as exc:
            return self._reply(f"I can't forecast {name}: {exc}.", confidence=0.4)
        best = max(f["weights"], key=f["weights"].get)
        skill = f["skill_vs_random_walk"]
        text = (f"{name} in {days} trading days: middle estimate {f['median']:,.2f} (now {f['last']:,.2f}); 80% range "
                f"{f['p10']:,.2f}-{f['p90']:,.2f}, 95% range {f['p2_5']:,.2f}-{f['p97_5']:,.2f}. The ranges come from how wrong "
                f"the models actually were on {f['origins']} past test dates, not from a formula. ")
        text += (f"The blend beat a plain random walk by {skill:.0%} on those tests (leaning on {best})." if skill > 0.02 else
                 "It did not beat a plain random walk on those tests, which is normal for prices: treat the range as the useful part, "
                 "not the middle number.")
        return self._reply(text + " " + DISCLAIMER, f, 0.8)

    def volatility_forecast(self, e: dict) -> dict:
        """Forecast how much a price or your portfolio will fluctuate.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(e)
        if name:
            p = self._series(name)
            label = name
            r = None if p is None else daily_returns(p)
        else:
            a = self.risk.analyse()
            label = "your portfolio"
            r = a["market"]["returns"] if a["market"] else None
        if r is None:
            return self._reply(f"I couldn't get price history for {label}.", confidence=0.4)
        try:
            g = fit_garch(r)
        except ValueError as exc:
            return self._reply(f"I can't fit a volatility model: {exc}.", confidence=0.4)
        f5, f21, lr = garch_forecast(g, 5), garch_forecast(g, 21), math.sqrt(g["long_run_var"] * TRADING_DAYS)
        trend = "higher than" if f21 > lr * 1.05 else "lower than" if f21 < lr * 0.95 else "close to"
        text = (f"Volatility forecast for {label} (GARCH(1,1)): about {f5:.1%} a year over the next week and {f21:.1%} over the next "
                f"month, {trend} its long-run {lr:.1%}. Shocks fade with a half-life of {g['half_life_days']:.0f} days "
                f"(persistence {g['persistence']:.3f}). Higher forecast volatility means wider daily swings and a larger VaR.")
        return self._reply(text, g | {"week": f5, "month": f21, "long_run": lr}, 0.82)

    def market_regime(self, e: dict) -> dict:
        """Say whether the market is calm or nervous.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = self._name(e) or str(self.risk.cfg.get("benchmark") or "")
        p = self._series(name) if name else None
        if p is None:
            return self._reply("I couldn't get index history to detect the regime.", confidence=0.4)
        try:
            h = fit_hmm(daily_returns(p))
        except ValueError as exc:
            return self._reply(f"I can't detect a regime: {exc}.", confidence=0.4)
        cur = int(np.argmax(h["current"]))
        lab = ["calm", "turbulent"]
        desc = lambda k: (f"{lab[k]} (average {h['mu'][k] * TRADING_DAYS:+.0%} a year, volatility {h['sd'][k] * math.sqrt(TRADING_DAYS):.0%}, "
                          f"usually lasts about {h['expected_days'][k]:.0f} trading days)")
        text = (f"{name} is most likely in its {desc(cur)}, with {h['current'][cur]:.0%} confidence. The other regime is "
                f"{desc(1 - cur)}. Over the period it spent {h['share_of_time'][1]:.0%} of the time turbulent. Regimes are found "
                f"in the returns themselves (a hidden Markov model), so they describe the recent past; they don't predict a turn.")
        return self._reply(text, {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items() if k != "path"}
                           | {"current_regime": lab[cur]}, 0.8)

    def cointegration_check(self, e: dict) -> dict:
        """Check whether two prices belong together in the long run.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a, b = str(e.get("first") or e.get("a") or "").strip(), str(e.get("second") or e.get("b") or "").strip()
        if not a or not b:
            return self._reply("Which two holdings or tickers? For example: are HDFCBANK and ICICIBANK cointegrated.", confidence=0.5)
        ha, hb = self.risk._history(a), self.risk._history(b)
        if ha is None or hb is None:
            return self._reply("I couldn't get price history for both.", confidence=0.4)
        _, P = align({a: ha, b: hb})
        try:
            r = engle_granger(P[:, 0], P[:, 1])
        except ValueError as exc:
            return self._reply(f"I can't test that: {exc}.", confidence=0.4)
        if r["cointegrated"]:
            text = (f"{a} and {b} look cointegrated (test statistic {r['t_stat']:.2f}, significant at {r['significance']}): their prices "
                    f"have tended to drift back together, with gaps halving in about {r['half_life_days']:.0f} days. The gap is now "
                    f"{r['spread_z']:+.1f} standard deviations from normal.")
        else:
            text = (f"No evidence that {a} and {b} are cointegrated (test statistic {r['t_stat']:.2f}; it would need to be below "
                    f"{ADF_CRIT['5%']}). They may be correlated day to day, but nothing pulls their prices back together.")
        return self._reply(text + " Relationships like this can break without warning.", r, 0.8)

    # ------------------------------------------------------------ construction

    def _universe(self, e: dict) -> Optional[dict]:
        """Collect returns and risks of your holdings.

        Args:
            e (dict): The exception that was raised.

        Returns:
            Optional[dict]: A dictionary with ``a``, ``names``, ``R``, ``S``, ``mu``, ``w0``,
                ``invested``, ``rf``, ``prior`` and ``sample``. None if ``not m or len(m['names']) <
                2``.
        """
        a = self.risk.analyse()
        m = a["market"]
        if not m or len(m["names"]) < 2:
            return None
        names, R = m["names"], m["asset_returns"]
        S = shrink_cov(R) * TRADING_DAYS
        vol = np.sqrt(np.diag(S))
        sample = np.array([(1 + float(np.mean(R[:, k]))) ** TRADING_DAYS - 1 for k in range(len(names))])
        by = {p.name: p for p in a["positions"]}
        ass = self.risk.cfg["assumptions"]
        prior = np.array([ass.get(by[n].cls, ass["other"])["return"] / 100 for n in names])
        mu = bayes_mean(sample, vol, R.shape[0] / TRADING_DAYS, prior)
        cur = np.array([by[n].value for n in names])
        return {"a": a, "names": names, "R": R, "S": S, "mu": mu, "w0": cur / cur.sum(), "invested": float(cur.sum()),
                "rf": float(self.risk.cfg["risk_free_rate"]) / 100, "prior": prior, "sample": sample}

    def optimize_allocation(self, e: dict) -> dict:
        """Suggest a better mix of what you hold.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(e.get("method") or "max_sharpe").lower().replace(" ", "_").replace("-", "_")
        method = next((k for k in METHODS if k in raw or raw in k), None) or (
            "hrp" if "hierarch" in raw else "risk_parity" if "parity" in raw or "equal_risk" in raw else
            "min_variance" if "min" in raw or "low" in raw else "black_litterman" if "black" in raw or "view" in raw else "max_sharpe")
        u = self._universe(e)
        if u is None:
            return self._reply("I need price history for at least two of your holdings to build an allocation.", confidence=0.4)
        from .fpwm import _num
        lo, hi = (_num(e, "min_weight") or 0.0) / 100, (_num(e, "max_weight") or 100.0) / 100
        names, S, mu, w0, rf = u["names"], u["S"], u["mu"], u["w0"], u["rf"]
        note = ""
        if method == "min_variance":
            w = min_variance(S, lo, hi)
        elif method == "risk_parity":
            w = risk_parity(S)
        elif method == "hrp":
            w = hrp(u["R"])
        elif method == "black_litterman":
            views = {}
            for k, v in (e.get("views") or {}).items() if isinstance(e.get("views"), dict) else []:
                hit = next((i for i, n in enumerate(names) if n.lower() == str(k).lower()), None)
                try:
                    if hit is not None:
                        views[hit] = float(str(v).rstrip("%")) / 100
                except ValueError:
                    pass
            mu = black_litterman(S, w0, views, confidence=(_num(e, "confidence") or 50) / 100)
            w = max_sharpe(mu, S, rf, lo, hi)
            note = (f" Your views on {', '.join(names[i] for i in views)} were blended with market-implied returns." if views
                    else " With no views given, it starts from what your current weights imply, so it stays close to them.")
        elif method == "mean_variance":
            c_in = _num(e, "cost", "transaction_cost")
            cost = (0.5 if c_in is None else c_in) / 100                 # 0 is a valid answer: no trading cost
            w = mean_variance(mu, S, _num(e, "risk_aversion") or 3.0, lo, hi, w0=w0, cost=cost)
            note = f" Trading costs of {cost:.1%} per rupee moved discourage small changes."
        else:
            w = max_sharpe(mu, S, rf, lo, hi)
        er, vol = float(w @ mu), math.sqrt(float(w @ S @ w))
        er0, vol0 = float(w0 @ mu), math.sqrt(float(w0 @ S @ w0))
        trades = [(n, (w[k] - w0[k]) * u["invested"]) for k, n in enumerate(names)]
        turnover = float(np.abs(w - w0).sum() / 2)
        rows = "; ".join(f"{n} {w0[k]:.0%} -> {w[k]:.0%}" for k, n in sorted(enumerate(names), key=lambda kv: -w[kv[0]]))
        moves = "; ".join(f"{'buy' if t > 0 else 'sell'} {self._m(abs(t))} of {n}" for n, t in sorted(trades, key=lambda x: x[1]) if abs(t) >= 1)
        text = (f"{METHODS[method].capitalize()} allocation of the {self._m(u['invested'])} that has price history: {rows}. Expected "
                f"return {er:.1%} with volatility {vol:.1%} (now {er0:.1%} and {vol0:.1%}); about {turnover:.0%} of it would change "
                f"hands: {moves}.{note} Expected returns are blended with long-run assumptions because one year of prices is a weak "
                f"guide. Before selling, ask for a tax-aware sale to see which lots to sell. " + DISCLAIMER)
        return self._reply(text, {"method": method, "names": names, "weights": w.tolist(), "current": w0.tolist(),
                                  "expected_return": er, "volatility": vol, "turnover": turnover, "trades": trades}, 0.8)

    def efficient_frontier(self, e: dict) -> dict:
        """Show the best possible mixes beside yours.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        u = self._universe(e)
        if u is None:
            return self._reply("I need price history for at least two of your holdings to draw the frontier.", confidence=0.4)
        pts = efficient_frontier(u["mu"], u["S"])
        er0, vol0 = float(u["w0"] @ u["mu"]), math.sqrt(float(u["w0"] @ u["S"] @ u["w0"]))
        same_vol = min(pts, key=lambda p: abs(p["vol"] - vol0))
        same_ret = min((p for p in pts if p["return"] >= er0 - 1e-6), key=lambda p: p["vol"], default=pts[-1])
        text = (f"The efficient frontier for your holdings runs from {pts[0]['vol']:.1%} volatility ({pts[0]['return']:.1%} expected) to "
                f"{pts[-1]['vol']:.1%} ({pts[-1]['return']:.1%}). You sit at {vol0:.1%} and {er0:.1%}. At your current risk the frontier "
                f"offers about {same_vol['return']:.1%}; your current return is available at about {same_ret['vol']:.1%} volatility. "
                f"Ask for a max Sharpe or minimum variance allocation to see the weights. " + DISCLAIMER)
        return self._reply(text, {"points": [{"return": p["return"], "vol": p["vol"], "weights": p["weights"].tolist()} for p in pts],
                                  "names": u["names"], "current": {"return": er0, "vol": vol0}}, 0.8)

    def tail_risk(self, e: dict) -> dict:
        """Say how bad a very bad day would be for you.

        Args:
            e (dict): The exception that was raised.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        a = self.risk.analyse()
        m = a["market"]
        if not m:
            return self._reply("I need price history to measure tail risk.", confidence=0.4)
        bench = None
        bn = str(self.risk.cfg.get("benchmark") or "")
        if bn:
            bh = self.risk._history(bn)
            bench = daily_returns(bh[1]) if bh else None
        t = tail_metrics(m["returns"], bench)
        text = (f"Tail risk of your portfolio: skew {t['skew']:+.2f} ({'more big down days than up' if t['skew'] < -0.2 else 'fairly balanced'}), "
                f"excess kurtosis {t['excess_kurtosis']:.1f} ({'fat tails: extreme days happen more than a bell curve says' if t['excess_kurtosis'] > 1 else 'near-normal tails'}). "
                f"Tail-adjusted one-day VaR: {t['cf_var_95']:.2%} at 95%, {t['cf_var_99']:.2%} at 99% (Cornish-Fisher). "
                + (f"Calmar ratio {t['calmar']:.2f} (return {t['annual_return']:.1%} over a worst fall of {t['max_drawdown']:.1%}). " if t["calmar"] is not None else ""))
        if bench is not None and "tracking_error" in t:
            text += (f"Against {bn}: tracking error {t['tracking_error']:.1%}, information ratio "
                     + (f"{t['information_ratio']:.2f}" if t["information_ratio"] is not None else "n/a")
                     + (f", it captured {t['up_capture']:.0%} of up days and {t['down_capture']:.0%} of down days." if t.get("up_capture") is not None and t.get("down_capture") is not None else "."))
        return self._reply(text + " " + DISCLAIMER, t, 0.82)
