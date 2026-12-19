# tests/test_pluto_quant.py
"""modules/pluto/quant.py: models recover known parameters from simulated data, optimisers satisfy their own optimality
conditions and bounds, forecast intervals are roughly calibrated, and the replies work on the shared fake portfolio."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from modules.pluto import quant as Q
from test_pluto_risk import mgr as risk_mgr


def random_walk(n=400, vol=0.015, seed=0, drift=0.0003):
    """Return the random walk.

    Args:
        n (int): How many items to return. Defaults to ``400``.
        vol (float): The vol. Defaults to ``0.015``.
        seed (int): Random seed. Defaults to ``0``.
        drift (float): The drift. Defaults to ``0.0003``.

    Returns:
        The random walk.
    """
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(drift + vol * rng.standard_normal(n)))


class TestForecast:
    """Tests for forecast."""
    def test_intervals_are_ordered_and_models_reported(self):
        """Check that intervals are ordered and models reported."""
        f = Q.ensemble_forecast(random_walk(), 10)
        assert f["p2_5"] < f["p10"] < f["median"] < f["p90"] < f["p97_5"]
        assert set(f["models"]) == {"random walk", "drift", "AR(1)", "Holt", "Kalman level"}
        assert sum(f["weights"].values()) == pytest.approx(1)

    def test_80pct_interval_is_roughly_calibrated(self):
        """Check that 80pct interval is roughly calibrated."""
        hits, n = 0, 0
        for s in range(30):
            p = random_walk(460, seed=100 + s)
            f = Q.ensemble_forecast(p[:-10], 10)
            hits += f["p10"] <= p[-1] <= f["p90"]
            n += 1
        assert 0.6 <= hits / n <= 0.97

    def test_no_look_ahead_in_walk_forward(self):
        """Check behaviour with no look ahead in walk forward."""
        p = random_walk(300)
        e1 = Q.walk_forward(np.log(p), 5)
        p2 = p.copy()
        p2[-1] *= 10                                          # changing the last price can only change the last error
        e2 = Q.walk_forward(np.log(p2), 5)
        for k in e1:
            assert np.allclose(e1[k][:-1], e2[k][:-1])

    def test_too_short(self):
        """Test too short."""
        with pytest.raises(ValueError):
            Q.ensemble_forecast(random_walk(50), 5)


class TestGarchHmmCoint:
    """Tests for garch hmm coint."""
    def test_garch_recovers_persistence(self):
        """Test garch recovers persistence."""
        rng = np.random.default_rng(1)
        w, a, b, n = 2e-6, 0.08, 0.90, 3000
        s2, x = w / (1 - a - b), np.empty(n)
        for t in range(n):
            x[t] = math.sqrt(s2) * rng.standard_normal()
            s2 = w + a * x[t] ** 2 + b * s2
        g = Q.fit_garch(x)
        assert g["persistence"] == pytest.approx(0.98, abs=0.03) and g["alpha"] == pytest.approx(0.08, abs=0.04)
        assert Q.garch_forecast(g, 21) > 0
        with pytest.raises(ValueError):
            Q.fit_garch(x[:50])

    def test_hmm_finds_two_volatility_regimes(self):
        """Check that hmm finds two volatility regimes."""
        rng = np.random.default_rng(2)
        calm, rough = rng.normal(0.0008, 0.006, 300), rng.normal(-0.002, 0.025, 120)
        r = np.concatenate([calm, rough, calm[:200], rough[:80]])
        h = Q.fit_hmm(r)
        assert h["sd"][1] / h["sd"][0] > 2.5 and h["current"][1] > 0.7          # it ends in the rough spell
        assert 0.15 < h["share_of_time"][1] < 0.45

    def test_engle_granger(self):
        """Test engle granger."""
        rng = np.random.default_rng(3)
        x = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(500)))
        spread = np.zeros(500)
        for t in range(1, 500):
            spread[t] = 0.8 * spread[t - 1] + 0.01 * rng.standard_normal()
        y = 1.5 * x ** 1.0 * np.exp(spread)
        assert Q.engle_granger(y, x)["cointegrated"]
        z = 100 * np.exp(np.cumsum(0.01 * np.random.default_rng(4).standard_normal(500)))
        assert not Q.engle_granger(z, x)["cointegrated"]


class TestOptimisers:
    """Tests for optimisers."""
    S = np.diag([0.04, 0.01, 0.09])

    def test_min_variance_diagonal_is_inverse_variance(self):
        """Check that min variance diagonal is inverse variance."""
        w = Q.min_variance(self.S)
        iv = 1 / np.diag(self.S)
        assert np.allclose(w, iv / iv.sum(), atol=1e-4)

    def test_bounds_are_respected(self):
        """Check that bounds are respected."""
        w = Q.min_variance(self.S, lo=0.1, hi=0.5)
        assert w.min() >= 0.1 - 1e-9 and w.max() <= 0.5 + 1e-9 and w.sum() == pytest.approx(1)

    def test_risk_parity_equalises_contributions(self):
        """Test risk parity equalises contributions."""
        S = np.array([[0.04, 0.006, 0.0], [0.006, 0.01, 0.002], [0.0, 0.002, 0.09]])
        w = Q.risk_parity(S)
        rc = w * (S @ w)
        assert np.allclose(rc / rc.sum(), 1 / 3, atol=1e-4)

    def test_hrp(self):
        """Test hrp."""
        rng = np.random.default_rng(5)
        base = rng.standard_normal((500, 1))
        R = np.hstack([base + 0.1 * rng.standard_normal((500, 1)), base + 0.1 * rng.standard_normal((500, 1)),
                       0.5 * rng.standard_normal((500, 1))]) * 0.01
        w = Q.hrp(R)
        assert w.sum() == pytest.approx(1) and (w > 0).all() and w[2] > w[0]       # the low-vol diversifier gets more

    def test_max_sharpe_matches_the_analytic_tangency(self):
        """Check that max sharpe matches the analytic tangency."""
        mu, S, rf = np.array([0.12, 0.08]), np.array([[0.04, 0.006], [0.006, 0.01]]), 0.04
        tan = np.linalg.solve(S, mu - rf)
        tan /= tan.sum()
        assert np.allclose(Q.max_sharpe(mu, S, rf), tan, atol=0.03)

    def test_turnover_cost_keeps_weights_closer_to_current(self):
        """Check that turnover cost keeps weights closer to current."""
        mu, S = np.array([0.12, 0.08, 0.10]), np.diag([0.04, 0.01, 0.02])
        w0 = np.array([0.6, 0.2, 0.2])
        free, costly = Q.mean_variance(mu, S, 3, w0=w0), Q.mean_variance(mu, S, 3, w0=w0, cost=0.05)
        assert np.abs(costly - w0).sum() < np.abs(free - w0).sum()

    def test_black_litterman(self):
        """Test black litterman."""
        S, w = np.diag([0.04, 0.02]), np.array([0.5, 0.5])
        pi = Q.black_litterman(S, w, {})
        assert np.allclose(pi, 2.5 * S @ w)
        post = Q.black_litterman(S, w, {0: 0.20}, confidence=0.8)
        assert pi[0] < post[0] < 0.20

    def test_frontier_and_shrinkage(self):
        """Test frontier and shrinkage."""
        pts = Q.efficient_frontier(np.array([0.12, 0.08, 0.10]), np.diag([0.04, 0.01, 0.02]), points=8)
        assert all(a["vol"] <= b["vol"] + 1e-12 for a, b in zip(pts, pts[1:]))
        post = Q.bayes_mean(np.array([0.60]), np.array([0.3]), 1.0, np.array([0.12]))
        assert 0.12 < post[0] < 0.2                                               # one hot year barely moves the prior


class TestTails:
    """Tests for tails."""
    def test_normal_sample(self):
        """Test normal sample."""
        r = np.random.default_rng(6).normal(0.0004, 0.01, 50_000)
        t = Q.tail_metrics(r, r)
        assert abs(t["skew"]) < 0.05 and abs(t["excess_kurtosis"]) < 0.1
        assert t["cf_var_95"] == pytest.approx(0.01645 - 0.0004, rel=0.05) and t["tracking_error"] == pytest.approx(0)


@pytest.fixture
def qm():
    """Provide qm for the tests.

    Returns:
        The qm.
    """
    m, _ = risk_mgr()
    return Q.QuantManager(m)


class TestReplies:
    """Tests for replies."""
    def test_forecast_vol_regime(self, qm):
        """Test forecast vol regime.

        Args:
            qm: The qm.
        """
        f = qm.price_forecast({"name": "TCS", "days": "10"})
        assert f["data"]["p10"] < f["data"]["p90"] and "random walk" in f["response"]
        assert qm.price_forecast({})["confidence"] == 0.5 and qm.price_forecast({"name": "NOPE"})["confidence"] < 0.5
        v = qm.volatility_forecast({"name": "BTC"})
        assert "GARCH" in v["response"] and v["data"]["month"] > 0.2
        assert "portfolio" in qm.volatility_forecast({})["response"]
        assert "regime" in qm.market_regime({})["response"]

    def test_cointegration_reply(self, qm):
        """Check that cointegration reply.

        Args:
            qm: The qm.
        """
        assert "cointegrated" in qm.cointegration_check({"first": "TCS", "second": "INFY"})["response"]
        assert qm.cointegration_check({"first": "TCS"})["confidence"] == 0.5

    @pytest.mark.parametrize("method", ["max_sharpe", "min variance", "risk parity", "hrp", "black litterman", "mean_variance"])
    def test_allocations(self, qm, method):
        """Test allocations.

        Args:
            qm: The qm.
            method: The method.
        """
        r = qm.optimize_allocation({"method": method, "views": {"TCS": "15%"}, "max_weight": "60"})
        w = np.array(r["data"]["weights"])
        assert w.sum() == pytest.approx(1, abs=1e-6) and (w >= -1e-9).all() and "allocation" in r["response"]
        if method in ("max_sharpe", "min variance", "mean_variance", "black litterman"):
            assert w.max() <= 0.6 + 1e-6

    def test_frontier_and_tail(self, qm):
        """Test frontier and tail.

        Args:
            qm: The qm.
        """
        assert "efficient frontier" in qm.efficient_frontier({})["response"]
        t = qm.tail_risk({})
        assert "Cornish-Fisher" in t["response"] and "tracking error" in t["response"]
