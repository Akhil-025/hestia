# tests/test_pluto_risk.py
"""
modules/pluto/risk.py: the Aladdin-style risk layer. Pure maths is checked against known values (a normal sample's VaR,
a hand-computed component risk, the 2008 scenario on a two-asset book), the history adapter against every shape the
fetcher might return, and the replies against a fake database and a deterministic price feed. No network, no models.
"""
from __future__ import annotations

import math
import os
import sys
from datetime import date, datetime, timedelta

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto import risk as R

TODAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 10, 0)


# ------------------------------------------------------------ fakes

class FakeDB:
    """Fake DB used in place of the real one."""
    def __init__(self, investments=(), settings=None, goals=(), expenses=()):
        """Initialise the instance.

        Args:
            investments: The investments. Defaults to ``()``.
            settings: Settings mapping. Optional.
            goals: The goals. Defaults to ``()``.
            expenses: The expenses. Defaults to ``()``.
        """
        self.inv = [dict(r) for r in investments]
        self.settings = dict(settings or {})
        self.goals = [dict(g) for g in goals]
        self.expenses = list(expenses)
        self.sent = set()

    def get_investments(self):
        """Return the investments.

        Returns:
            The investments.
        """
        return list(self.inv)

    def get_setting(self, k):
        """Return the setting.

        Args:
            k: How many items to return.

        Returns:
            The setting.
        """
        return self.settings.get(k)

    def set_setting(self, k, v):
        """Set setting.

        Args:
            k: How many items to return.
            v: The v.
        """
        self.settings[k] = v

    def delete_setting(self, k):
        """Delete setting.

        Args:
            k: How many items to return.

        Returns:
            The result of delete setting.
        """
        return self.settings.pop(k, None) is not None

    def get_goals(self):
        """Return the goals.

        Returns:
            The goals.
        """
        return list(self.goals)

    def get_expenses_between(self, start, end):
        """Return the expenses between.

        Args:
            start: Start of the range.
            end: End of the range.

        Returns:
            The expenses between.
        """
        return [e for e in self.expenses if start <= e["logged_at"] < end]

    def alert_already_sent(self, k):
        """Return the alert already sent.

        Args:
            k: How many items to return.

        Returns:
            The alert already sent.
        """
        return k in self.sent

    def mark_alert_sent(self, k):
        """Mark alert sent.

        Args:
            k: How many items to return.
        """
        self.sent.add(k)

    # bond book and decision journal (fixed_income.py, lifeplan.py)
    bonds: dict = None
    decisions: list = None

    def upsert_bond(self, name, face, coupon, maturity, freq, price, quantity, rating="", kind="bond"):
        """Upsert bond.

        Args:
            name: Name to use.
            face: The face.
            coupon: The coupon.
            maturity: The maturity.
            freq: The freq.
            price: Price.
            quantity: Quantity.
            rating (str): The rating. Defaults to ``''``.
            kind (str): Kind of item. Defaults to ``'bond'``.
        """
        self.bonds = self.bonds or {}
        self.bonds[name.lower()] = dict(name=name, face=face, coupon=coupon, maturity=maturity, freq=freq, price=price,
                                        quantity=quantity, rating=rating, kind=kind)

    def get_bonds(self):
        """Return the bonds.

        Returns:
            The bonds.
        """
        return sorted((self.bonds or {}).values(), key=lambda b: b["maturity"])

    def delete_bond(self, name):
        """Delete bond.

        Args:
            name: Name to use.

        Returns:
            The result of delete bond.
        """
        return (self.bonds or {}).pop(name.lower(), None) is not None

    def add_decision(self, decided_on, decision, reason, expected, review_on):
        """Add decision.

        Args:
            decided_on: The decided on.
            decision: The decision.
            reason: The reason.
            expected: The expected.
            review_on: The review on.

        Returns:
            The result of add decision.
        """
        self.decisions = self.decisions or []
        self.decisions.append(dict(id=len(self.decisions) + 1, decided_on=decided_on, decision=decision, reason=reason,
                                   expected=expected, review_on=review_on, outcome="", verdict=""))
        return len(self.decisions)

    def get_decisions(self):
        """Return the decisions.

        Returns:
            The decisions.
        """
        return list(reversed(self.decisions or []))

    def review_decision(self, i, outcome, verdict):
        """Review decision.

        Args:
            i: The i.
            outcome: The outcome.
            verdict: The verdict.

        Returns:
            The result of review decision.
        """
        for d in self.decisions or []:
            if d["id"] == i:
                d.update(outcome=outcome, verdict=verdict)
                return True
        return False


def gbm(n=260, mu=0.10, vol=0.20, seed=1, start=100.0, market=None, b=1.0):
    """Return the gbm.

    Args:
        n (int): How many items to return. Defaults to ``260``.
        mu (float): The mu. Defaults to ``0.1``.
        vol (float): The vol. Defaults to ``0.2``.
        seed (int): Random seed. Defaults to ``1``.
        start (float): Start of the range. Defaults to ``100.0``.
        market: The market. Optional.
        b (float): The b. Defaults to ``1.0``.

    Returns:
        The gbm.
    """
    rng = np.random.default_rng(seed)
    if market is None:
        r = mu / 252 + vol / math.sqrt(252) * rng.standard_normal(n)
    else:
        r = b * market + (vol / math.sqrt(252)) * rng.standard_normal(n)
    return start * np.cumprod(1 + r), r


MKT_P, MKT_R = gbm(seed=99, vol=0.15)
HIST = {
    "TCS": gbm(market=MKT_R, b=0.8, vol=0.04, seed=2)[0],
    "INFY": gbm(market=MKT_R, b=0.9, vol=0.03, seed=3)[0],      # moves almost with TCS: high correlation
    "BTC": gbm(mu=0.3, vol=0.70, seed=4)[0],
    "GOLDBEES": gbm(mu=0.08, vol=0.12, seed=5)[0],
    "^NSEI": MKT_P,
}


def dated(prices):
    """Return the dated.

    Args:
        prices: Price series.

    Returns:
        The dated.
    """
    import pandas as pd
    idx = pd.bdate_range("2025-12-01", periods=len(prices))
    return pd.Series(prices, index=idx)


def history_fn(name, range_="1y"):
    """Return the history fn.

    Args:
        name: Name to use.
        range_ (str): The range. Defaults to ``'1y'``.

    Returns:
        The history fn.

    Raises:
        RuntimeError: If ``key not in HIST``.
    """
    key = name.upper()
    if key not in HIST:
        raise RuntimeError("no data")
    return dated(HIST[key])


INV = [
    {"name": "TCS", "type": "stock", "quantity": 10, "buy_price": 3500},
    {"name": "TCS", "type": "stock", "quantity": 5, "buy_price": 3800},
    {"name": "INFY", "type": "stock", "quantity": 20, "buy_price": 1500},
    {"name": "BTC", "type": "crypto", "quantity": 0.01, "buy_price": 5_000_000},
    {"name": "GOLDBEES", "type": "gold etf", "quantity": 100, "buy_price": 60},
    {"name": "Local Co-op FD", "type": "fixed deposit", "quantity": 1, "buy_price": 100_000},
]


def mgr(inv=INV, settings=None, price=None, hist=history_fn, tmp_path=None, **kw):
    """Return the mgr.

    Args:
        inv: The inv. Defaults to ``INV``.
        settings: Settings mapping. Optional.
        price: Price. Optional.
        hist: The hist. Defaults to ``history_fn``.
        tmp_path: Pytest fixture giving a temporary directory. Optional.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The mgr.
    """
    db = FakeDB(inv, {"liquid_savings": "200000", "monthly_expenses": "50000", **(settings or {})}, **kw)
    return R.RiskManager(db, history_fn=hist, price_fn=price, today_fn=lambda: TODAY, now_fn=lambda: NOW,
                         export_dir=tmp_path, config_path=os.path.join(os.path.dirname(__file__), "..", "config", "pluto_risk.yaml"),
                         sims=800), db


# ------------------------------------------------------------ config

class TestConfig:
    """Tests for config."""
    def test_shipped_file_matches_defaults(self):
        """Check that shipped file matches defaults."""
        cfg, problems = R.load_risk_config(os.path.join(os.path.dirname(__file__), "..", "config", "pluto_risk.yaml"))
        assert problems == [] and cfg == R.DEFAULT_CONFIG

    def test_bad_sections_fall_back_and_partial_dicts_merge(self, tmp_path):
        """Check behaviour with bad sections fall back and partial dicts merge.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "r.yaml"
        p.write_text("risk_free_rate: lots\ndefault_limits:\n  max_crypto_pct: 3\nscenarios: {}\n", encoding="utf-8")
        cfg, problems = R.load_risk_config(p)
        assert cfg["risk_free_rate"] == 6.5 and cfg["default_limits"]["max_crypto_pct"] == 3
        assert cfg["default_limits"]["max_single_holding_pct"] == 25
        assert len(problems) == 2

    def test_missing_file(self, tmp_path):
        """Check behaviour with missing file.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert R.load_risk_config(tmp_path / "nope.yaml")[0] == R.DEFAULT_CONFIG

    @pytest.mark.parametrize("t,cls", [("stock", "equity"), ("Mutual Fund", "equity_fund"), ("crypto", "crypto"),
                                       ("gold etf", "gold"), ("fixed deposit", "debt"), ("REIT", "real_estate"),
                                       ("collectible", "other"), ("", "other")])
    def test_classify(self, t, cls):
        """Test classify.

        Args:
            t: The t.
            cls: The cls.
        """
        assert R.classify(t) == cls

    def test_classify_uses_the_name_when_the_type_is_vague(self):
        """Check that classify uses the name when the type is vague."""
        assert R.classify("asset", "Bitcoin") == "crypto"


# ------------------------------------------------------------ history adapter

class TestSeries:
    """Tests for series."""
    def test_pandas_series_with_dates(self):
        """Test pandas series with dates."""
        d, p = R.series_from(dated(HIST["TCS"]))
        assert len(d) == len(p) == 260 and d[0] == "2025-12-01"

    def test_dataframe_close_column(self):
        """Test dataframe close column."""
        import pandas as pd
        df = pd.DataFrame({"Open": HIST["TCS"], "Close": HIST["TCS"] * 1.01})
        assert R.series_from(df)[1][0] == pytest.approx(HIST["TCS"][0] * 1.01)

    def test_dict_list_and_rows(self):
        """Check that dict list and rows."""
        n = 40
        assert len(R.series_from({f"2026-01-{i:02d}": 100 + i for i in range(1, 32)} | {f"2026-02-{i:02d}": 200 for i in range(1, 10)})[1]) == n
        assert R.series_from(list(range(1, 50)))[0] is None
        rows = [{"date": f"d{i:03d}", "close": 10 + i} for i in range(40)]
        d, p = R.series_from(rows)
        assert d[0] == "d000" and p[-1] == 49

    def test_bad_values_are_dropped_and_too_short_is_refused(self):
        """Check behaviour with bad values are dropped and too short is refused."""
        vals = [100, float("nan"), -5, "x", None] + list(range(1, 40))
        assert len(R.series_from(vals)[1]) == 40
        with pytest.raises(ValueError):
            R.series_from([1, 2, 3])
        with pytest.raises(ValueError):
            R.series_from({"a": 1})

    def test_align_on_dates_and_on_length(self):
        """Check that align on dates and on length."""
        a = (["2026-01-%02d" % i for i in range(1, 41)], np.arange(1, 41, dtype=float))
        b = (["2026-01-%02d" % i for i in range(5, 45)], np.arange(5, 45, dtype=float))
        names, P = R.align({"a": a, "b": b})
        assert P.shape == (36, 2) and P[0, 0] == P[0, 1] == 5
        names, P = R.align({"a": (None, np.arange(50.0)), "b": (None, np.arange(40.0))})
        assert P.shape == (40, 2)


# ------------------------------------------------------------ maths

class TestMaths:
    """Tests for maths."""
    def test_var_of_a_normal_sample(self):
        """Check that var of a normal sample."""
        r = np.random.default_rng(0).normal(0, 0.01, 200_000)
        assert R.historical_var(r, 0.95) == pytest.approx(0.01645, rel=0.02)
        assert R.historical_var(r, 0.99) == pytest.approx(0.02326, rel=0.02)
        assert R.historical_cvar(r, 0.95) == pytest.approx(0.02063, rel=0.02)    # phi(1.645)/0.05 * sigma
        assert R.parametric_var(0, 0.01, 0.95) == pytest.approx(0.01645, rel=1e-3)

    def test_cvar_is_never_below_var(self):
        """Check that cvar is never below var."""
        r = np.random.default_rng(1).standard_t(3, 5000) / 100
        assert R.historical_cvar(r, 0.95) >= R.historical_var(r, 0.95)

    def test_horizon_scaling_and_cap(self):
        """Test horizon scaling and cap."""
        assert R.scale_horizon(0.02, 10) == pytest.approx(0.02 * math.sqrt(10))
        assert R.scale_horizon(0.5, 100) == 1.0

    def test_max_drawdown(self):
        """Test max drawdown."""
        assert R.max_drawdown(np.array([100, 120, 60, 90, 130])) == pytest.approx(0.5)

    def test_beta_recovers_the_true_value(self):
        """Check that beta recovers the true value."""
        m = np.random.default_rng(2).normal(0, 0.01, 5000)
        a = 1.3 * m + np.random.default_rng(3).normal(0, 0.002, 5000)
        assert R.beta(a, m) == pytest.approx(1.3, abs=0.02)
        assert R.beta(a[:5], m[:5]) is None

    def test_component_risk_sums_to_one_and_matches_hand_calculation(self):
        """Check that component risk sums to one and matches hand calculation."""
        cov = np.array([[0.04, 0.0], [0.0, 0.01]])
        w = np.array([0.5, 0.5])
        c = R.component_risk(cov, w)
        assert c.sum() == pytest.approx(1.0) and c[0] == pytest.approx(0.8)
        assert R.component_risk(np.zeros((2, 2)), w).tolist() == [0, 0]

    def test_concentration(self):
        """Test concentration."""
        c = R.concentration({"a": 50, "b": 50})
        assert c["hhi"] == pytest.approx(0.5) and c["effective_n"] == pytest.approx(2)
        assert R.concentration({})["effective_n"] == 0

    def test_correlated_pairs(self):
        """Test correlated pairs."""
        x = np.random.default_rng(4).normal(size=(500, 1))
        rets = np.hstack([x, x * 1.01 + 0.0001, np.random.default_rng(5).normal(size=(500, 1))])
        pairs = R.correlated_pairs(["a", "b", "c"], rets)
        assert [(p[0], p[1]) for p in pairs] == [("a", "b")]

    def test_stress_uses_beta_for_equity_and_class_shocks_elsewhere(self):
        """Check that stress uses beta for equity and class shocks elsewhere."""
        pos = [R.Position("S", "stock", "equity", 1, 100, 100, True, beta=1.2),
               R.Position("D", "debt", "debt", 1, 100, 100, True, beta=0.0),
               R.Position("C", "cash", "cash", 1, 100, 100, True, beta=0.0),
               R.Position("X", "art", "other", 1, 100, 100, False, beta=0.6)]
        r = R.stress(pos, {"market": -50, "debt": 4, "other": -30})
        by = {x["name"]: x["shock_pct"] for x in r["rows"]}
        assert by == {"S": -60, "D": 4, "C": 0, "X": -30}
        assert r["change"] == pytest.approx(-86) and r["rows"][0]["name"] == "S"

    def test_stress_cannot_lose_more_than_everything(self):
        """Check that stress cannot lose more than everything."""
        pos = [R.Position("S", "stock", "equity", 1, 100, 100, True, beta=3.0)]
        assert R.stress(pos, {"market": -60})["after"] == 0

    def test_bootstrap_is_deterministic_and_sensible(self):
        """Check that bootstrap is deterministic and sensible."""
        r = np.full(300, 0.001)
        m = R.bootstrap_paths(r, 252, 100)
        assert np.allclose(m, 1.001 ** 252) and np.array_equal(m, R.bootstrap_paths(r, 252, 100))

    def test_parametric_paths_median(self):
        """Test parametric paths median."""
        m = R.parametric_paths(0.10, 0.20, 252, 20000)
        assert float(np.median(m)) == pytest.approx(math.exp(0.10 - 0.02), rel=0.02)

    def test_goal_odds(self):
        """Test goal odds."""
        sure = R.goal_odds(1_000_000, 0, 12, 500_000, 0.06, 0.01, n=500)
        assert sure["probability"] == 1.0
        hard = R.goal_odds(0, 1000, 12, 10_000_000, 0.10, 0.15, n=500)
        assert hard["probability"] == 0.0 and hard["sip_for_80"] > 500_000
        mid = R.goal_odds(0, 10_000, 120, 2_000_000, 0.10, 0.15, n=1500)
        assert 0.3 < mid["probability"] < 0.95 and mid["sip_for_90"] > mid["sip_for_80"] > 0
        assert mid["p10"] < mid["median"] < mid["p90"]
        with pytest.raises(ValueError):
            R.goal_odds(0, 0, 0, 1, 0.1, 0.1)

    def test_liquidity_ladder(self):
        """Test liquidity ladder."""
        pos = [R.Position("C", "cash", "cash", 1, 10, 10, True), R.Position("S", "stock", "equity", 1, 20, 20, True),
               R.Position("F", "mf", "equity_fund", 1, 30, 30, True), R.Position("H", "property", "real_estate", 1, 40, 40, False)]
        lad = R.liquidity_ladder(pos, R.DEFAULT_CONFIG["liquidity_days"])
        assert lad == {"1 day": 30, "1 week": 60, "1 month": 60, "3 months": 60, "longer": 40}

    def test_limits(self):
        """Check that it limits."""
        snap = {"concentration": {"top": [("TCS", 0.4)]}, "class_weights": {"equity": 0.8, "cash": 0.2, "crypto": 0.0},
                "var_95_pct": 2.0, "liquid_months": 3.0}
        rows = {r["limit"]: r["breached"] for r in R.check_limits(snap, R.DEFAULT_CONFIG["default_limits"])}
        assert rows == {"max_single_holding_pct": True, "max_asset_class_pct": True, "max_crypto_pct": False,
                        "max_var_95_pct": False, "min_liquid_months": True}


# ------------------------------------------------------------ manager

class TestPositions:
    """Tests for positions."""
    def test_lots_are_aggregated_and_cash_and_other_assets_included(self):
        """Check that lots are aggregated and cash and other assets included."""
        m, _ = mgr(settings={"other_assets": "5000000"})
        pos = {p.name: p for p in m.positions()}
        assert pos["TCS"].quantity == 15 and pos["TCS"].cost == 10 * 3500 + 5 * 3800 and not pos["TCS"].priced
        assert pos["Savings (cash)"].value == 200_000 and pos["Other assets (property etc.)"].cls == "real_estate"
        assert pos["Local Co-op FD"].cls == "debt" and pos["GOLDBEES"].cls == "gold"

    def test_live_prices_are_used_when_available(self):
        """Check that live prices are used when available."""
        m, _ = mgr(price=lambda n, t: 4000.0 if n == "TCS" else None)
        tcs = next(p for p in m.positions() if p.name == "TCS")
        assert tcs.priced and tcs.value == 60_000

    def test_a_price_function_that_raises_falls_back_to_cost(self):
        """Check that a price function that raises falls back to cost."""
        def boom(n, t):
            """Stand-in for ``boom`` used by this test.

            Args:
                n: How many items to return.
                t: The t.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("offline")
        m, _ = mgr(price=boom)
        assert all(not p.priced for p in m.positions() if p.cls != "cash")

    def test_sold_out_holdings_are_skipped(self):
        """Check that sold out holdings are skipped."""
        m, _ = mgr(inv=INV + [{"name": "XYZ", "type": "stock", "quantity": 5, "buy_price": 10},
                              {"name": "xyz", "type": "stock", "quantity": -5, "buy_price": 12}])
        assert "XYZ" not in {p.name for p in m.positions()}


class TestAnalysis:
    """Tests for analysis."""
    def test_market_figures_and_gaps(self):
        """Test market figures and gaps."""
        m, _ = mgr()
        a = m.analyse()
        mk = a["market"]
        assert set(mk["names"]) == {"TCS", "INFY", "BTC", "GOLDBEES"} and a["gaps"] == ["Local Co-op FD"]
        assert 0 < mk["var"]["hist_95_1d"] < mk["var"]["hist_99_1d"] < 0.5
        assert mk["var"]["cvar_95_1d"] >= mk["var"]["hist_95_1d"]
        assert sum(c for _, c, _ in mk["contributions"]) == pytest.approx(1.0)
        assert mk["contributions"][0][0] == "BTC"                       # 70% vol dominates
        assert any({x, y} == {"TCS", "INFY"} for x, y, _ in mk["pairs"])
        tcs = next(p for p in a["positions"] if p.name == "TCS")
        assert tcs.beta == pytest.approx(0.8, abs=0.25)                  # measured against ^NSEI

    def test_history_is_cached(self):
        """Check that history is cached."""
        calls = []

        def counting(name, range_="1y"):
            """Stand-in for ``counting`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The counting.
            """
            calls.append(name)
            return history_fn(name, range_)
        m, _ = mgr(hist=counting)
        m.analyse()
        n = len(calls)
        m.analyse()
        assert len(calls) == n

    def test_works_with_no_history_at_all(self):
        """Check that it works with no history at all."""
        m, _ = mgr(hist=None)
        a = m.analyse()
        assert a["market"] is None and a["var_95_pct"] is None and a["liquidity"]["1 day"] > 0

    def test_undated_lists_are_fine_too(self):
        """Check that undated lists are fine too."""
        m, _ = mgr(hist=lambda n, r="1y": list(HIST[n.upper()]) if n.upper() in HIST else (_ for _ in ()).throw(KeyError(n)))
        assert m.analyse()["market"]["days"] == 259


class TestReplies:
    """Tests for replies."""
    def test_dashboard(self):
        """Test dashboard."""
        m, _ = mgr()
        r = m.risk_dashboard({})
        t = r["response"]
        assert r["confidence"] >= 0.8 and "volatility" in t and "Worst stress scenario" in t and "not a forecast" in t
        assert "no price history for Local Co-op FD" in t
        assert r["data"]["market"]["var"]["hist_95_1d"] > 0 and "positions" in r["data"]

    def test_empty_portfolio(self):
        """Check behaviour with empty portfolio."""
        m, _ = mgr(inv=[], settings={"liquid_savings": None})
        assert m.risk_dashboard({})["confidence"] == 0.5

    def test_var_reply_and_no_history_reply(self):
        """Check that var reply and no history reply."""
        m, _ = mgr()
        t = m.value_at_risk({})["response"]
        assert "95%" in t and "99%" in t and "expected shortfall" in t and "10 trading days" in t
        m2, _ = mgr(hist=None)
        assert m2.value_at_risk({})["confidence"] < 0.5

    def test_stress_all_one_and_custom(self):
        """Check that stress all one and custom."""
        m, _ = mgr()
        allr = m.stress_test({})
        assert len(allr["data"]["scenarios"]) == len(R.DEFAULT_CONFIG["scenarios"])
        one = m.stress_test({"scenario": "covid"})
        assert list(one["data"]["scenarios"]) == ["covid_2020"] and "Hardest hit" in one["response"]
        custom = m.stress_test({"market_fall": "30%"})
        assert "falls 30%" in custom["response"]
        assert m.stress_test({"market_fall": "lots"})["confidence"] == 0.5

    def test_scenario_name_matching(self):
        """Check that scenario name matching."""
        m, _ = mgr()
        assert m._scenario_key("2008 crisis") == "gfc_2008" and m._scenario_key("rupee crash") == "rupee_minus_15"
        assert m._scenario_key("rates_up_2pct") == "rates_up_2pct" and m._scenario_key("") is None

    def test_monte_carlo_bootstrap_and_parametric(self):
        """Check that monte carlo bootstrap and parametric."""
        m, _ = mgr()
        r = m.monte_carlo({})
        q = r["data"]["percentiles"]
        assert q[0.05] < q[0.5] < q[0.95] and "resampling" in r["response"]
        long = m.monte_carlo({"years": "10"})
        assert "long-run assumptions" in long["response"]

    def test_goal_probability_for_a_saved_goal_and_ad_hoc(self):
        """Check that goal probability for a saved goal and ad hoc."""
        goal = {"name": "House", "target_today": 2_000_000, "due_date": "2031-12-15", "inflation": 6.0, "return_pct": 10.0,
                "saved": 300_000, "created_at": "2026-12-15"}
        m, _ = mgr(goals=[goal])
        r = m.goal_probability({"goal": "house", "monthly": "25000"})
        assert 0 <= r["data"]["probability"] <= 1 and "House" in r["response"] and r["data"]["months"] == 60
        assert r["data"]["target"] == pytest.approx(2_000_000 * 1.06 ** 5, rel=0.01)
        r2 = m.goal_probability({"target": "50 lakh", "years": "10", "monthly": "20000", "saved": "5 lakh"})
        assert "50" in r2["response"] and r2["data"]["sip_for_90"] >= r2["data"]["sip_for_80"]
        assert m.goal_probability({"monthly": "100"})["data"]["months"] == 60     # the only saved goal is used
        none, _ = mgr()
        assert none.goal_probability({"monthly": "100"})["confidence"] == 0.5    # no goal, no target: ask

    def test_correlation_concentration_contribution_attribution_liquidity(self):
        """Check that correlation concentration contribution attribution liquidity."""
        m, _ = mgr()
        assert "TCS and INFY" in m.correlation_check({})["response"] or "INFY and TCS" in m.correlation_check({})["response"]
        assert "effectively" in m.risk_dashboard({})["response"]
        c = m.concentration_check({})
        assert "behaves like" in c["response"] and "Mix:" in c["response"]
        rc = m.risk_contribution({})
        assert "BTC" in rc["response"] and "of risk" in rc["response"]
        pa = m.performance_attribution({})
        assert "Contribution" in pa["response"] and "XIRR" in pa["response"]
        lq = m.liquidity_check({})
        assert "within a day" in lq["response"] and "months of your spending" in lq["response"]

    def test_limits_set_show_reset_and_check(self):
        """Check that it limits set show reset and check."""
        m, db = mgr()
        assert "single holding at most 25%" in m.set_risk_limits({})["response"]
        r = m.set_risk_limits({"max_crypto": "5%", "single": "20"})
        assert db.settings["risk_limit_max_crypto_pct"] == "5.0" and m.limits()["max_single_holding_pct"] == 20
        assert m.set_risk_limits({"crypto": "500"})["confidence"] < 0.5
        assert m.set_risk_limits({"crypto": "abc"})["confidence"] < 0.5
        chk = m.risk_limits_check({})
        assert {row["limit"] for row in chk["data"]["limits"]} >= {"max_single_holding_pct", "max_var_95_pct"}
        m.set_risk_limits({"reset": True})
        assert m.limits() == R.DEFAULT_CONFIG["default_limits"]

    def test_heartbeat_alert_once_a_day_and_quiet_at_night(self):
        """Check that heartbeat alert once a day and quiet at night."""
        m, db = mgr(settings={"risk_limit_max_single_holding_pct": "5"})
        first = m.check_alerts()
        assert first and "largest holding" in first
        assert m.check_alerts() is None                                   # already said today
        m._now = lambda: NOW.replace(hour=23)
        db.sent.clear()
        assert m.check_alerts() is None
        empty, _ = mgr(inv=[], settings={"liquid_savings": None})
        assert empty.check_alerts() is None

    def test_alert_never_raises(self):
        """Check that alert never raises."""
        m, db = mgr()
        db.get_investments = lambda: (_ for _ in ()).throw(RuntimeError("disk"))
        out = m.check_alerts()                                         # falls back to cash only: liquidity is a lower bound
        assert out is None or "months of expenses" in out
        m.analyse = lambda **k: (_ for _ in ()).throw(RuntimeError("boom"))
        db.sent.clear()
        assert m.check_alerts() is None

    def test_html_report(self, tmp_path):
        """Check that html report.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        m, _ = mgr(tmp_path=tmp_path)
        r = m.risk_report({})
        path = r["data"]["path"]
        text = open(path, encoding="utf-8").read()
        assert text.startswith("<!DOCTYPE html>") and "Value at risk" in text and "Stress tests" in text and "<script" not in text
        m2, _ = mgr()
        assert m2.risk_report({})["confidence"] < 0.5                     # no exports folder known

    def test_report_escapes_names(self, tmp_path):
        """Check that it report escapes names.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        m, _ = mgr(inv=[{"name": "<b>Evil</b>", "type": "stock", "quantity": 1, "buy_price": 10}], tmp_path=tmp_path)
        text = open(m.risk_report({})["data"]["path"], encoding="utf-8").read()
        assert "<b>Evil</b>" not in text and "&lt;b&gt;Evil&lt;/b&gt;" in text


def test_engine_knows_every_risk_intent():
    """Check that engine knows every risk intent."""
    from modules.pluto.engine import PlutoEngine
    assert set(PlutoEngine._RISK_INTENTS) == {
        "risk_dashboard", "value_at_risk", "stress_test", "monte_carlo", "goal_probability", "correlation_check",
        "concentration_check", "risk_contribution", "performance_attribution", "liquidity_check", "set_risk_limits",
        "risk_limits_check", "risk_report"}
    for name in PlutoEngine._RISK_INTENTS:
        assert callable(getattr(R.RiskManager, name))


def test_engine_routes_every_analytics_intent_to_a_real_method():
    """Check that engine routes every analytics intent to a real method."""
    from modules.pluto import fixed_income, fundamentals, lifeplan, quant
    from modules.pluto.engine import PlutoEngine
    owners = {"fixed_income": fixed_income.FixedIncomeManager, "fundamentals": fundamentals.FundamentalsManager,
              "quant": quant.QuantManager, "lifeplan": lifeplan.LifePlanManager}
    assert len(PlutoEngine._ANALYTICS_INTENTS) == 45
    for intent, owner in PlutoEngine._ANALYTICS_OWNERS.items():
        assert callable(getattr(owners[owner], intent)), intent
    for alias, target in PlutoEngine._ANALYTICS_INTENT_ALIASES.items():
        assert target in PlutoEngine._ANALYTICS_INTENTS, alias


def test_engine_class_never_assigns_the_same_attribute_twice():
    """A second ``_X_INTENTS = ...`` in the class body silently replaces the first and un-routes its intents
    (this happened once with _QUANT_INTENTS). Every class-level name must be assigned exactly once."""
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "modules" / "pluto" / "engine.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "PlutoEngine")
    seen, dupes = set(), []
    for st in cls.body:
        targets = st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name):
                if t.id in seen:
                    dupes.append(t.id)
                seen.add(t.id)
    assert dupes == [], dupes
