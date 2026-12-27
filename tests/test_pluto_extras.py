# tests/test_pluto_extras.py
"""
Tests for these Pluto features:

  Forecast ranges          modules/pluto/forecasting.py
  explain this holding     modules/pluto/holding_explainer.py
  receipt photo ingestion  modules/pluto/receipts.py
  rebalancing              modules/pluto/rebalance.py
  backtest sweeps          modules/pluto/backtest.py
  throttle visibility      modules/pluto/throttle.py, market_data.py, retry.py
  quant score breakdown    modules/pluto/explain.py, market_intelligence.py

No network: Yahoo/SEC responses are fixtures, OCR is a fake function.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto import backtest as bt
from modules.pluto import forecasting as fc
from modules.pluto import holding_explainer as he
from modules.pluto import market_data as md
from modules.pluto import rebalance as rb
from modules.pluto import receipts as rc
from modules.pluto.db import PlutoDB
from modules.pluto.explain import heuristic_breakdown, render_score_breakdown
from modules.pluto.retry import retry
from modules.pluto.throttle import ThrottleMonitor, parse_retry_after


@pytest.fixture
def db(tmp_path):
    """Provide db for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The db.
    """
    return PlutoDB(str(tmp_path / "pluto.db"))


@pytest.fixture(autouse=True)
def _fresh_monitor():
    """Provide fresh monitor for the tests.

    Yields:
        The prepared fresh monitor.
    """
    md.MONITOR.reset()
    saved = dict(md.RETRY_SETTINGS)
    yield
    md.MONITOR.reset()
    md.RETRY_SETTINGS.update(saved)


# ===========================================================================
# Throttle monitor, retry hooks, market_data wiring
# ===========================================================================

class Clock:
    """Clock."""
    def __init__(self): 
        """Initialise the instance."""
        self.t = 1000.0
    def __call__(self): 
        """Call the object.

        Returns:
            The result.
        """
        return self.t


class TestThrottleMonitor:
    """Tests for throttle monitor."""
    def test_parse_retry_after(self):
        """Check that it parse retry after."""
        assert parse_retry_after("30") == 30.0
        assert parse_retry_after(" 2.5 ") == 2.5
        assert parse_retry_after(None) is None
        assert parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None
        assert parse_retry_after("-5") is None
        assert parse_retry_after("nan") is None
        assert parse_retry_after("inf") is None
        assert parse_retry_after("99999") == 900.0

    def test_throttle_sets_cooldown_and_expires(self):
        """Check that throttle sets cooldown and expires."""
        clock = Clock(); m = ThrottleMonitor(clock=clock)
        m.record_throttled("y", retry_after=30)
        assert m.is_throttled("y") and m.cooldown_remaining("y") == 30
        clock.t += 31
        assert not m.is_throttled("y") and m.cooldown_remaining("y") == 0

    def test_default_cooldown_without_retry_after(self):
        """Check that default cooldown without retry after."""
        clock = Clock(); m = ThrottleMonitor(cooldown_s=60, clock=clock)
        m.record_throttled("y")
        assert m.cooldown_remaining("y") == 60

    def test_success_clears_cooldown(self):
        """Check that success clears cooldown."""
        m = ThrottleMonitor(clock=Clock())
        m.record_throttled("y", 30); m.record_success("y")
        assert m.cooldown_remaining("y") == 0 and not m.is_throttled("y")

    def test_counts(self):
        """Check that it counts."""
        m = ThrottleMonitor(clock=Clock())
        m.record_success("y"); m.record_error("y", "boom"); m.record_throttled("y", 1); m.record_retry("y")
        s = m.snapshot()["y"]
        assert (s["requests"], s["successes"], s["errors"], s["throttled"], s["retries"]) == (3, 1, 1, 1, 1)

    def test_unknown_source_is_quiet(self):
        """Check behaviour with unknown source is quiet."""
        m = ThrottleMonitor(clock=Clock())
        assert m.cooldown_remaining("nope") == 0 and not m.is_throttled("nope")

    def test_note_http_only_true_for_real_429(self):
        """Check that it note http only true for real 429."""
        m = ThrottleMonitor(clock=Clock())
        assert m.note_http("y", 200, {}) is False
        assert m.note_http("y", MagicMock(), {}) is False       # a Mock status is not a 429
        assert m.note_http("y", 429, {"Retry-After": "12"}) is True
        assert m.cooldown_remaining("y") == 12

    def test_note_http_survives_bad_headers(self):
        """Check that it note http survives bad headers."""
        m = ThrottleMonitor(clock=Clock())
        assert m.note_http("y", 429, object()) is True
        assert m.cooldown_remaining("y") == m.cooldown_s

    def test_event_buffer_is_bounded(self):
        """Check that event buffer is bounded."""
        m = ThrottleMonitor(clock=Clock())
        for _ in range(500):
            m.record_success("y")
        assert len(m._sources["y"].events) <= 50

    def test_describe(self):
        """Test describe."""
        m = ThrottleMonitor(clock=Clock())
        assert "nothing to report" in m.describe()
        m.record_throttled("yahoo_chart", 40)
        text = m.describe({"max_retries": 2})
        assert "THROTTLED" in text and "40s" in text and "max_retries=2" in text


class TestRetryHooks:
    """Tests for retry hooks."""
    def test_give_up_on_propagates_immediately(self):
        """Check that it give up on propagates immediately."""
        calls = []
        @retry(max_retries=3, exceptions=(ValueError,), delay=0, give_up_on=(KeyError,))
        def f():
            """Stand-in for ``f`` used by this test.

            Raises:
                KeyError: When this point is reached.
            """
            calls.append(1); raise KeyError("x")
        with pytest.raises(KeyError):
            f()
        assert len(calls) == 1

    def test_give_up_on_wins_for_a_subclass(self):
        """Check that it give up on wins for a subclass."""
        class Sub(ValueError): 
            """Sub."""
            pass
        calls = []
        @retry(max_retries=3, exceptions=(ValueError,), delay=0, give_up_on=(Sub,))
        def f():
            """Stand-in for ``f`` used by this test.

            Raises:
                Sub: When this point is reached.
            """
            calls.append(1); raise Sub()
        with pytest.raises(Sub):
            f()
        assert len(calls) == 1

    def test_on_retry_called_per_retry(self):
        """Check that on retry called per retry."""
        seen = []
        @retry(max_retries=3, exceptions=(ValueError,), delay=0, jitter=0,
               on_retry=lambda n, e, w: seen.append(n))
        def f(): 
            """Stand-in for ``f`` used by this test.

            Raises:
                ValueError: When this point is reached.
            """
            raise ValueError()
        with patch("time.sleep"):
            with pytest.raises(ValueError):
                f()
        assert seen == [1, 2]

    def test_broken_hook_does_not_break_retry(self):
        """Check that broken hook does not break retry."""
        n = {"c": 0}
        def boom(*a): 
            """Stand-in for ``boom`` used by this test.

            Args:
                *a: Extra positional arguments, passed through.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("hook")
        @retry(max_retries=3, exceptions=(ValueError,), delay=0, on_retry=boom)
        def f():
            """Stand-in for ``f`` used by this test.

            Returns:
                The f.

            Raises:
                ValueError: If ``n['c'] < 3``.
            """
            n["c"] += 1
            if n["c"] < 3: raise ValueError()
            return "ok"
        with patch("time.sleep"):
            assert f() == "ok"

    def test_defaults_unchanged(self):
        """Test defaults unchanged."""
        n = {"c": 0}
        @retry(max_retries=2, exceptions=(ValueError,), delay=0)
        def f():
            """Stand-in for ``f`` used by this test.

            Returns:
                The f.

            Raises:
                ValueError: If ``n['c'] == 1``.
            """
            n["c"] += 1
            if n["c"] == 1: raise ValueError()
            return 5
        with patch("time.sleep"):
            assert f() == 5


def _resp(status=200, payload=None, headers=None):
    """Return the resp.

    Args:
        status (int): Status value. Defaults to ``200``.
        payload: Request or event payload. Optional.
        headers: The headers. Optional.

    Returns:
        The resp.
    """
    r = MagicMock()
    r.status_code = status
    r.headers = headers or {}
    r.json.return_value = payload
    if status >= 400:
        r.raise_for_status.side_effect = Exception(f"HTTP {status}")
    return r


_GOOD = {"chart": {"result": [{"timestamp": [1700000000 + 86400 * i for i in range(5)],
                               "indicators": {"quote": [{"close": [1, 2, 3, 4, 5]}]}}]}}


class TestMarketDataThrottling:
    """Tests for market data throttling."""
    def test_429_raises_throttled_without_retrying(self):
        """Check that 429 raises throttled without retrying."""
        with patch("modules.pluto.market_data.requests.get",
                   return_value=_resp(429, headers={"Retry-After": "20"})) as g, patch("time.sleep"):
            with pytest.raises(md.MarketDataThrottled) as ei:
                md.fetch_price_history("X")
        assert g.call_count == 1
        assert 0 < ei.value.retry_after <= 20
        assert md.MONITOR.is_throttled(md.SOURCE)

    def test_throttled_is_a_marketdataerror(self):
        """Check that throttled is a marketdataerror."""
        assert issubclass(md.MarketDataThrottled, md.MarketDataError)

    def test_cooldown_makes_next_call_fail_fast_with_no_request(self):
        """Check that cooldown makes next call fail fast with no request."""
        md.MONITOR.record_throttled(md.SOURCE, 30)
        with patch("modules.pluto.market_data.requests.get") as g:
            with pytest.raises(md.MarketDataThrottled):
                md.fetch_price_history("X")
        g.assert_not_called()

    def test_success_is_recorded_and_clears(self):
        """Check that success is recorded and clears."""
        with patch("modules.pluto.market_data.requests.get", return_value=_resp(200, _GOOD)):
            s = md.fetch_price_history("X")
        assert s.closes == [1, 2, 3, 4, 5]
        snap = md.MONITOR.snapshot()[md.SOURCE]
        assert snap["successes"] == 1 and not snap["is_throttled"]

    def test_other_failures_still_retry_and_are_counted(self):
        """Check that other failures still retry and are counted."""
        with patch("modules.pluto.market_data.requests.get", side_effect=ConnectionError("down")) as g, \
                patch("time.sleep"):
            with pytest.raises(md.MarketDataError):
                md.fetch_price_history("X")
        assert g.call_count == md.RETRY_SETTINGS["max_retries"]
        snap = md.MONITOR.snapshot()[md.SOURCE]
        assert snap["errors"] == md.RETRY_SETTINGS["max_retries"] and snap["retries"] == 1

    def test_http_error_carrying_429_response_is_treated_as_throttle(self):
        """Check that http error carrying 429 response is treated as throttle."""
        r = _resp(200, _GOOD)
        err = Exception("boom"); err.response = MagicMock(status_code=429, headers={})
        r.raise_for_status.side_effect = err
        with patch("modules.pluto.market_data.requests.get", return_value=r):
            with pytest.raises(md.MarketDataThrottled):
                md.fetch_price_history("X")

    def test_throttle_hint(self):
        """Test throttle hint."""
        assert md.throttle_hint(ValueError("x")) == ""
        assert "about 20s" in md.throttle_hint(md.MarketDataThrottled("t", 19.2))
        assert "shortly" in md.throttle_hint(md.MarketDataThrottled("t"))

    def test_configure_retry(self):
        """Check that configure retry."""
        new = md.configure_retry(max_retries=4, delay=0)
        assert new["max_retries"] == 4 and new["delay"] == 0.0
        with patch("modules.pluto.market_data.requests.get", side_effect=ConnectionError("d")) as g, patch("time.sleep"):
            with pytest.raises(md.MarketDataError):
                md.fetch_price_history("X")
        assert g.call_count == 4

    @pytest.mark.parametrize("kw", [{"bogus": 1}, {"max_retries": 0}, {"max_retries": 1.5},
                                    {"delay": -1}, {"delay": float("nan")}, {"jitter": "x"}, {"delay": True}])
    def test_configure_retry_rejects_bad_values(self, kw):
        """Check that configure retry rejects bad values.

        Args:
            kw: The kw.
        """
        before = md.retry_settings()
        with pytest.raises(ValueError):
            md.configure_retry(**kw)
        assert md.retry_settings() == before


class TestOptimizerStopsWhenThrottled:
    """Tests for optimizer stops when throttled."""
    def test_remaining_tickers_not_requested(self, db):
        """Check that remaining tickers not requested.

        Args:
            db: Database handle.
        """
        from modules.pluto.portfolio import PortfolioOptimizer
        for n in ("A", "B", "C"):
            db.log_investment(n, "stock", 1, 10)
        calls = []
        def fake(name, range_="1y"):
            """Stand-in for ``fake`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Raises:
                md.MarketDataThrottled: When this point is reached.
            """
            calls.append(name); raise md.MarketDataThrottled("slow down", 30)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake):
            r = PortfolioOptimizer(db).optimize()
        assert len(calls) == 1
        assert r["confidence"] == 0.0 and "rate-limiting" in r["response"]


class TestEngineDataSourceStatus:
    """Tests for engine data source status."""
    def _engine(self):
        """Return the engine.

        Returns:
            The engine.
        """
        from tests.test_pluto import _make_quant_engine
        return _make_quant_engine()

    def test_status_reports_and_alias(self):
        """Check that status reports and alias."""
        e = self._engine()
        md.MONITOR.record_throttled("yahoo_chart", 30)
        r = e.handle("throttle_status", {}, {})
        assert "THROTTLED" in r["response"] and r["data"]["sources"]["yahoo_chart"]["is_throttled"]

    def test_status_can_change_retry_settings(self):
        """Check that status can change retry settings."""
        e = self._engine()
        r = e.handle("data_source_status", {"max_retries": "5"}, {})
        assert "updated" in r["response"] and md.RETRY_SETTINGS["max_retries"] == 5

    def test_bad_setting_refused_and_unchanged(self):
        """Check behaviour with bad setting refused and unchanged."""
        e = self._engine()
        r = e.handle("data_source_status", {"max_retries": "0"}, {})
        assert r["confidence"] == 0.0 and md.RETRY_SETTINGS["max_retries"] == 2


# ===========================================================================
# Forecast intervals
# ===========================================================================

def _seed_expenses(db, days=60, seed=1, p=0.8):
    """Seed expenses.

    Args:
        db: Database handle.
        days (int): Number of days. Defaults to ``60``.
        seed (int): Random seed. Defaults to ``1``.
        p (float): The p. Defaults to ``0.8``.
    """
    random.seed(seed)
    start = date(2026, 6, 1)
    for i in range(days):
        if random.random() < p:
            db.log_expense(round(random.uniform(100, 900), 2), "x", "food",
                           logged_at=f"{start + timedelta(days=i)} 12:00:00")


class TestForecastIntervals:
    """Tests for forecast intervals."""
    def test_build_interval_math(self):
        """Check that it build interval math."""
        iv = fc.SpendForecaster._build_interval([100.0, 100.0, 100.0], sigma=10.0)
        z = fc.Z_80
        assert iv["daily_upper"][0] == pytest.approx(100 + z * 10)
        assert iv["daily_upper"][2] == pytest.approx(100 + z * 10 * 1.2)      # widens 10% a day
        assert iv["daily_lower"][0] == pytest.approx(100 - z * 10)
        var = sum((10 * (1 + 0.1 * k)) ** 2 for k in range(3))
        assert iv["total_upper"] == pytest.approx(300 + z * math.sqrt(var))

    def test_lower_bound_never_negative(self):
        """Check that lower bound never negative."""
        iv = fc.SpendForecaster._build_interval([5.0, 5.0], sigma=1000.0)
        assert min(iv["daily_lower"]) == 0.0 and iv["total_lower"] == 0.0

    def test_zero_sigma_gives_zero_width(self):
        """Check that zero sigma gives zero width."""
        iv = fc.SpendForecaster._build_interval([50.0], sigma=0.0)
        assert iv["daily_lower"] == iv["daily_upper"] == [50.0]

    def test_sigma_from_residuals(self):
        """Test sigma from residuals."""
        sigma, basis = fc.SpendForecaster._interval_sigma([3.0, -3.0, 3.0, -3.0], [1.0] * 30)
        assert sigma == pytest.approx(3.0) and "backtest" in basis

    def test_sigma_falls_back_when_few_residuals(self):
        """Check that sigma falls back when few residuals."""
        sigma, basis = fc.SpendForecaster._interval_sigma([1.0], [0.0, 10.0] * 15)
        assert sigma == pytest.approx(5.0) and "too little history" in basis

    def test_forecast_includes_ordered_range(self, db):
        """Check that forecast includes ordered range.

        Args:
            db: Database handle.
        """
        _seed_expenses(db)
        r = fc.SpendForecaster(db).forecast(7)
        d = r["data"]
        assert "80% range" in r["response"]
        assert len(d["daily_lower"]) == len(d["daily_upper"]) == 7
        for lo, p, hi in zip(d["daily_lower"], d["daily_predictions"], d["daily_upper"]):
            assert 0 <= lo <= p <= hi
        assert d["total_lower"] <= d["total_forecast"] <= d["total_upper"]
        assert d["interval_level"] == 0.8

    def test_walk_forward_never_trains_on_the_scored_row(self):
        """Check that walk forward never trains on the scored row."""
        seen = []
        class F(fc.SpendForecaster):
            """F."""
            @staticmethod
            def _fit_model(X, y):
                """Stand-in for ``_fit_model`` used by this test.

                Args:
                    X: The x.
                    y: The y.

                Returns:
                    The result of fit model.
                """
                seen.append(len(X))
                m = MagicMock(); m.predict.return_value = [0.0]; return m
        X = [[0.0] * 6 for _ in range(30)]; y = [1.0] * 30
        res = F(None)._walk_forward_residuals(X, y)
        assert len(res) == fc.MAX_BACKTEST_POINTS
        assert seen == list(range(30 - fc.MAX_BACKTEST_POINTS, 30))   # fit on rows [:i], score row i

    def test_interval_failure_does_not_lose_the_forecast(self, db):
        """Check that interval failure does not lose the forecast.

        Args:
            db: Database handle.
        """
        _seed_expenses(db)
        with patch.object(fc.SpendForecaster, "_walk_forward_residuals", side_effect=RuntimeError("x")):
            r = fc.SpendForecaster(db).forecast(7)
        assert r["confidence"] > 0 and r["data"]["daily_predictions"] and "total_lower" not in r["data"]
        assert "range" not in r["response"].split("\n")[1]

    def test_too_little_data_still_errors_as_before(self, db):
        """Check that too little data still errors as before.

        Args:
            db: Database handle.
        """
        r = fc.SpendForecaster(db).forecast(7)
        assert r["confidence"] == 0.0


# ===========================================================================
# quant-score breakdown
# ===========================================================================

class TestScoreBreakdown:
    """Tests for score breakdown."""
    def test_components_sum_to_score(self):
        """Check that components sum to score."""
        b = heuristic_breakdown(0.5, 0.4, 3.0, 0.3, 60.0, -0.33, (0.40, 0.35, 0.25), 0.0)
        assert b["score_unclipped"] == pytest.approx(0.5 + 0.5 * (0.40 * 0.4 + 0.35 * 0.3 + 0.25 * -0.33))
        assert not b["clipped"]

    def test_clipping_flagged(self):
        """Test clipping flagged."""
        b = heuristic_breakdown(9, 1.0, 9, 1.0, 5, 1.0, (0.40, 0.35, 0.25), 1.0)
        assert b["score_unclipped"] == pytest.approx(1.0) and all(c["capped"] for c in b["components"])
        b2 = heuristic_breakdown(9, 1.0, 9, 1.0, 5, 1.0, (0.5, 0.5, 0.5), 1.0)
        assert b2["clipped"]

    def test_none_raw_values_render(self):
        """Check that none raw values render."""
        b = heuristic_breakdown(None, 0.0, None, 0.0, None, 0.0, (0.40, 0.35, 0.25), 0.5)
        text = render_score_breakdown("T", {"score": 0.5, "method": "technical_heuristic",
                                            "reliability": 0.3, "breakdown": b})
        assert "n/a" in text

    def test_render_no_data_and_missing_breakdown(self):
        """Check that it render no data and missing breakdown."""
        assert "enough price history" in render_score_breakdown("T", {"score": 0.5, "method": "no_data", "reliability": 0})
        assert "No breakdown" in render_score_breakdown("T", {"score": 0.7, "method": "ml_model", "reliability": 1})

    def test_real_generate_quant_score_matches_its_breakdown(self):
        """Check that real generate quant score matches its breakdown."""
        pl = pytest.importorskip("polars"); np = pytest.importorskip("numpy")
        pytest.importorskip("xgboost")
        from modules.pluto.market_intelligence import MarketIntelligenceManager
        from modules.pluto.config import PlutoConfig
        m = MarketIntelligenceManager(PlutoConfig(), db_manager=MagicMock(), llm_client=MagicMock())
        rng = np.random.default_rng(0)
        close = 100 * np.cumprod(1 + rng.normal(0.002, 0.01, 80))
        df = pl.DataFrame({"bucket": range(80), "open_price": close / (1 + rng.normal(0.001, 0.005, 80)),
                           "close_price": close, "high": close * 1.01, "low": close * 0.99,
                           "volume": rng.integers(1000, 5000, 80).astype(float)})
        q = m.generate_quant_score(df)
        assert q["method"] == "technical_heuristic"
        assert q["breakdown"]["score_unclipped"] == pytest.approx(q["score"])
        assert [c["key"] for c in q["breakdown"]["components"]] == ["momentum", "trend", "rsi"]

    def test_real_xgboost_contributions_reproduce_the_score(self, tmp_path):
        """Check that real xgboost contributions reproduce the score.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        pl = pytest.importorskip("polars"); np = pytest.importorskip("numpy"); xgb = pytest.importorskip("xgboost")
        from modules.pluto.market_intelligence import MarketIntelligenceManager
        from modules.pluto.config import PlutoConfig
        rng = np.random.default_rng(0)
        Xtr = rng.normal(size=(200, 6)); ytr = (Xtr[:, 0] > 0).astype(int)
        booster = xgb.train({"objective": "binary:logistic", "max_depth": 2}, xgb.DMatrix(Xtr, label=ytr), 10)
        path = tmp_path / "m.json"; booster.save_model(str(path))
        m = MarketIntelligenceManager(PlutoConfig(stock_model_path=path), db_manager=MagicMock(), llm_client=MagicMock())
        close = 100 * np.cumprod(1 + rng.normal(0.002, 0.01, 80))
        df = pl.DataFrame({"bucket": range(80), "open_price": close * 0.999, "close_price": close,
                           "high": close * 1.01, "low": close * 0.99,
                           "volume": rng.integers(1000, 5000, 80).astype(float)})
        q = m.generate_quant_score(df)
        b = q["breakdown"]
        logit = b["base"] + sum(c["contribution"] for c in b["components"])
        assert 1 / (1 + math.exp(-logit)) == pytest.approx(q["score"], abs=1e-4)

    def test_explain_quant_score_on_manager(self):
        """Check that explain quant score on manager."""
        pytest.importorskip("polars"); pytest.importorskip("xgboost")
        from modules.pluto.market_intelligence import MarketIntelligenceManager
        from modules.pluto.config import PlutoConfig
        m = MarketIntelligenceManager(PlutoConfig(), db_manager=MagicMock(), llm_client=MagicMock())
        import polars as pl
        with patch.object(m, "fetch_market_data", return_value=pl.DataFrame()):
            r = m.explain_quant_score(" tcs ")
        assert r["data"]["ticker"] == "TCS" and r["confidence"] == 0.0 and "enough price history" in r["response"]


# ===========================================================================
# Sweep
# ===========================================================================

def _walk(n=260, seed=3, drift=0.0005):
    """Walk.

    Args:
        n (int): How many items to return. Defaults to ``260``.
        seed (int): Random seed. Defaults to ``3``.
        drift (float): The drift. Defaults to ``0.0005``.

    Returns:
        The result of walk.
    """
    random.seed(seed)
    c = [100.0]
    for _ in range(n): c.append(c[-1] * (1 + random.gauss(drift, 0.012)))
    return c


class TestSimulator:
    """Tests for simulator."""
    def test_equity_starts_at_cash_and_has_one_point_per_bar(self):
        """Check that equity starts at cash and has one point per bar."""
        c = _walk(100)
        r = bt.simulate_sma_crossover(c, 5, 20)
        assert len(r["equity"]) == len(c) and r["equity"][0] == 100_000.0

    def test_flat_prices_never_trade(self):
        """Check that flat prices never trade."""
        r = bt.simulate_sma_crossover([50.0] * 100, 5, 20)
        assert r["num_trades"] == 0 and r["total_return_pct"] == 0 and r["sharpe_ratio"] is None

    def test_steady_uptrend_enters_once_and_holds(self):
        """Check that steady uptrend enters once and holds."""
        c = [100.0] * 30 + [100 + i for i in range(1, 80)]
        r = bt.simulate_sma_crossover(c, 5, 20)
        assert r["num_trades"] == 1 and r["in_market_at_end"] and r["total_return_pct"] > 0

    def test_fee_is_charged(self):
        """Check that fee is charged."""
        c = [100.0] * 30 + [100 + i for i in range(1, 40)]
        free = bt.simulate_sma_crossover(c, 5, 20, fee=0.0)["total_return_pct"]
        paid = bt.simulate_sma_crossover(c, 5, 20, fee=0.01)["total_return_pct"]
        assert paid < free

    def test_exit_on_cross_down_returns_to_cash(self):
        """Check that exit on cross down returns to cash."""
        c = [100.0] * 30 + [100 + i for i in range(1, 30)] + [130 - 3 * i for i in range(1, 40)]
        r = bt.simulate_sma_crossover(c, 5, 20)
        assert r["num_trades"] >= 1 and not r["in_market_at_end"]

    def test_drawdown_in_range(self):
        """Test drawdown in range."""
        r = bt.simulate_sma_crossover(_walk(), 5, 30)
        assert 0 <= r["max_drawdown_pct"] <= 100

    def test_sma_warmup(self):
        """Test sma warmup."""
        out = bt._sma([1, 2, 3, 4], 3)
        assert out[:2] == [None, None] and out[2:] == [2.0, 3.0]

    def test_thin_keeps_ends(self):
        """Check that thin keeps ends."""
        idx = bt._thin_index(1000)
        assert idx[0] == 0 and idx[-1] == 999 and len(idx) <= bt.CURVE_POINTS + 1
        assert bt._thin_index(10) == list(range(10))


class TestParseWindows:
    """Tests for parse windows."""
    def test_forms(self):
        """Test forms."""
        assert bt.parse_window_list("20, 5 10", "fast") == [5, 10, 20]
        assert bt.parse_window_list([10, "10", 5], "fast") == [5, 10]

    @pytest.mark.parametrize("bad", ["", "a b", "0", "-3", "2.5", "401", "nan", None, "1 2 3 4 5 6 7 8 9"])
    def test_rejects(self, bad):
        """Check that it rejects.

        Args:
            bad: The bad.
        """
        with pytest.raises(ValueError):
            bt.parse_window_list(bad, "fast")


class TestSweep:
    """Tests for sweep."""
    def _run(self, closes, fast="5 10", slow="30 50", **kw):
        """Run the ``TestSweep``.

        Args:
            closes: The closes.
            fast (str): The fast. Defaults to ``'5 10'``.
            slow (str): The slow. Defaults to ``'30 50'``.
            **kw: Extra keyword arguments, passed through.

        Returns:
            The result of run.
        """
        dates = [(date(2025, 1, 1) + timedelta(days=i)).isoformat() for i in range(len(closes))]
        series = md.PriceSeries("X.NS", dates, closes)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=series):
            return bt.StrategyBacktester().sweep_sma_crossover("X", fast, slow, **kw)

    def test_grid_and_curves(self):
        """Test grid and curves."""
        r = self._run(_walk())
        d = r["data"]
        assert d["cells"] == 4 and len(d["grid"]) == 4
        assert all("equity" not in g for g in d["grid"])
        c = d["curves"]
        n = len(c["dates"])
        assert n == len(c["buy_and_hold"]) == len(c["best_by_return"]["equity"]) <= bt.CURVE_POINTS + 1
        best = max(g["total_return_pct"] for g in d["grid"])
        assert d["best_by_return"]["total_return_pct"] == best
        assert c["buy_and_hold"][0] == pytest.approx(100_000, rel=1e-6)

    def test_pairs_with_fast_not_below_slow_are_dropped(self):
        """Check that pairs with fast not below slow are dropped."""
        r = self._run(_walk(), fast="40 60", slow="50")
        assert r["data"]["cells"] == 1            # only 40/50

    def test_no_valid_pair(self):
        """Check behaviour with no valid pair."""
        r = self._run(_walk(), fast="60", slow="50")
        assert r["confidence"] == 0.0 and "nothing to test" in r["response"]

    def test_too_many_cells(self):
        """8 values per axis can reach exactly 64 cells, the cap; lower it to test the guard."""
        with patch.object(bt, "MAX_SWEEP_CELLS", 3):
            r = self._run(_walk(), fast="5 10", slow="30 50")
        assert r["confidence"] == 0.0 and "limit" in r["response"]
        assert self._run(_walk(), fast="1 2 3 4 5 6 7 8", slow="20 30 40 50 60 70 80 90")["data"]["cells"] == 64

    def test_short_history_drops_slow_windows_and_says_so(self):
        """Check that short history drops slow windows and says so."""
        r = self._run(_walk(70), fast="5", slow="30 100")
        assert r["data"]["cells"] == 1 and r["data"]["skipped"] == [{"fast": 5, "slow": 100}]
        assert "Skipped" in r["response"]

    def test_too_little_history_for_all(self):
        """Check that too little history for all."""
        r = self._run(_walk(20), fast="5", slow="30")
        assert r["confidence"] == 0.0

    def test_bad_windows_are_a_clean_error(self):
        """Check behaviour with bad windows are a clean error."""
        r = self._run(_walk(), fast="abc")
        assert r["confidence"] == 0.0 and "whole numbers" in r["response"]

    def test_fetch_failure_and_throttle(self):
        """Test fetch failure and throttle."""
        with patch("modules.pluto.backtest.fetch_price_history", side_effect=md.MarketDataThrottled("t", 30)):
            r = bt.StrategyBacktester().sweep_sma_crossover("X", "5", "30")
        assert r["confidence"] == 0.0 and "rate-limiting" in r["response"]

    def test_never_raises(self):
        """Check behaviour with never raises."""
        with patch("modules.pluto.backtest.fetch_price_history", side_effect=RuntimeError("weird")):
            r = bt.StrategyBacktester().sweep_sma_crossover("X", "5", "30")
        assert r["confidence"] == 0.0

    def test_response_warns_about_in_sample_fit(self):
        """Check that response warns about in sample fit."""
        assert "flattering" in self._run(_walk())["response"]

    def test_engine_route_and_defaults(self):
        """Check that engine route and defaults."""
        from tests.test_pluto import _make_quant_engine
        calls = []
        class B:
            """B."""
            def sweep_sma_crossover(self, t, f, s, range_="1y"):
                """Stand-in for ``sweep_sma_crossover`` used by this test.

                Args:
                    t: The t.
                    f: Open file handle.
                    s: The s.
                    range_ (str): The range. Defaults to ``'1y'``.

                Returns:
                    Response dict with the reply text under ``response``.
                """
                calls.append((t, f, s, range_)); return {"response": "ok", "data": {}, "confidence": 1}
        e = _make_quant_engine(backtester=B())
        assert e.handle("sweep_backtest", {"ticker": "TCS"}, {})["response"] == "ok"
        assert calls == [("TCS", "5 10 20", "30 50 100", "1y")]
        assert e.handle("backtest_sweep", {}, {})["confidence"] == 0.0


# ===========================================================================
# Rebalancing
# ===========================================================================

class TestParseTargets:
    """Tests for parse targets."""
    @pytest.mark.parametrize("text,expected", [
        ("60 stocks, 30 mutual funds, 10 crypto", {"stock": 60, "mutual_fund": 30, "crypto": 10}),
        ("set my target allocation to 60 stocks 30 funds 10 crypto", {"stock": 60, "mutual_fund": 30, "crypto": 10}),
        ("stocks 60 funds 30 crypto 10", {"stock": 60, "mutual_fund": 30, "crypto": 10}),
        ("stocks: 70%, crypto: 30%", {"stock": 70, "crypto": 30}),
        ("60% equity and 40% index funds", {"stock": 60, "mutual_fund": 40}),
        ("60 RELIANCE.NS, 40 TCS", {"RELIANCE.NS": 60, "TCS": 40}),
    ])
    def test_forms(self, text, expected):
        """Test forms.

        Args:
            text: The text to work on.
            expected: The expected.
        """
        assert rb.parse_targets(text) == pytest.approx(expected)

    def test_dict_input(self):
        """Test dict input."""
        assert rb.parse_targets({"stocks": "70%", "crypto": 30}) == {"stock": 70.0, "crypto": 30.0}

    @pytest.mark.parametrize("text", ["50 stocks, 40 funds", "60 stocks, 60 funds", "", "stocks", "60 stocks, 40",
                                      "120 stocks", "60 stocks, 40 stocks", "-10 stocks, 110 crypto"])
    def test_rejects(self, text):
        """Check that it rejects.

        Args:
            text: The text to work on.
        """
        with pytest.raises(rb.RebalanceError):
            rb.parse_targets(text)

    def test_small_rounding_error_is_scaled(self):
        """Check that small rounding error is scaled."""
        t = rb.parse_targets("33.3 stocks, 33.3 funds, 33.3 crypto")
        assert sum(t.values()) == pytest.approx(100.0)

    def test_nan_rejected(self):
        """Test nan rejected."""
        with pytest.raises(rb.RebalanceError):
            rb.parse_targets({"stocks": float("nan")})

    def test_mode(self):
        """Test mode."""
        assert rb.target_mode({"stock": 50, "crypto": 50}) == "type"
        assert rb.target_mode({"TCS": 50, "INFY": 50}) == "holding"
        with pytest.raises(rb.RebalanceError):
            rb.target_mode({"stock": 50, "TCS": 50})


def _portfolio(db):
    """Portfolio.

    Args:
        db: Database handle.
    """
    db.log_investment("Reliance", "stock", 10, 2500)
    db.log_investment("HDFC Bank", "stock", 20, 1500)
    db.log_investment("Nifty Index Fund", "mutual_fund", 100, 100)
    db.log_investment("Bitcoin", "crypto", 0.01, 3_000_000)


PRICES = {"Reliance": 3000, "HDFC Bank": 1600, "Nifty Index Fund": 120, "Bitcoin": None}   # BTC at cost = 30,000


class TestRebalance:
    """Tests for rebalance."""
    def _adv(self, db, prices=PRICES):
        """Return the adv.

        Args:
            db: Database handle.
            prices: Price series. Defaults to ``PRICES``.

        Returns:
            The adv.
        """
        return rb.RebalanceAdvisor(db, price_fn=lambda n, t: prices[n])

    def test_needs_targets_first(self, db):
        """Check that it needs targets first.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        r = self._adv(db).suggest({})
        assert r["confidence"] == 0 and "target" in r["response"]

    def test_drift_and_moves_arithmetic(self, db):
        """Check that drift and moves arithmetic.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db)
        a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        r = a.suggest({})
        d = r["data"]
        assert d["total_value"] == pytest.approx(30000 + 32000 + 12000 + 30000)   # 104,000
        rows = {x["bucket"]: x for x in d["rows"]}
        assert rows["crypto"]["actual_pct"] == pytest.approx(30000 / 104000 * 100)
        assert rows["crypto"]["to_target"] == pytest.approx(10400 - 30000)
        assert rows["mutual_fund"]["to_target"] == pytest.approx(31200 - 12000)
        assert d["needs_rebalance"] and d["valued_at_cost"] == ["Bitcoin"]
        # a full rebalance is value-neutral
        assert sum(m["amount"] for m in d["moves"]) == pytest.approx(0, abs=1.0 + 0.005 * 104000)

    def test_within_threshold_says_no_moves(self, db):
        """Check that within threshold says no moves.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db)
        a.set_targets({"raw_query": "60 stocks, 11 funds, 29 crypto"})
        r = a.suggest({})
        assert not r["data"]["needs_rebalance"] and r["data"]["moves"] == [] and "no moves" in r["response"]

    def test_threshold_is_respected_and_clamped(self, db):
        """Check that threshold is respected and clamped.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db); a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        assert a.suggest({"threshold": "25"})["data"]["needs_rebalance"] is False
        assert a.suggest({"threshold": "0"})["data"]["threshold_pts"] == rb.MIN_THRESHOLD_PTS
        assert a.suggest({"threshold": "abc"})["confidence"] == 0
        assert a.suggest({"threshold": "nan"})["confidence"] == 0

    def test_new_money_only_buys_underweight(self, db):
        """Check that new money only buys underweight.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db); a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        r = a.suggest({"contribution": "20000"})
        moves = {m["bucket"]: m["amount"] for m in r["data"]["moves"]}
        assert "crypto" not in moves and all(v > 0 for v in moves.values())
        assert sum(moves.values()) == pytest.approx(20000)
        assert "no selling" in r["response"]

    def test_new_money_bad_amount(self, db):
        """Test new money bad amount.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db); a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        assert a.suggest({"contribution": "lots"})["confidence"] == 0
        assert a.suggest({"contribution": "-5"})["confidence"] == 0

    def test_held_class_without_target_is_an_error_not_a_sell_off(self, db):
        """Check that held class without target is an error not a sell off.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db); a.set_targets({"raw_query": "70 stocks, 30 funds"})
        r = a.suggest({})
        assert r["confidence"] == 0 and "crypto" in r["response"]

    def test_holding_mode_gives_units(self, db):
        """Check that holding mode gives units.

        Args:
            db: Database handle.
        """
        db.log_investment("Reliance", "stock", 10, 2500); db.log_investment("TCS", "stock", 10, 3000)
        a = rb.RebalanceAdvisor(db, price_fn=lambda n, t: {"Reliance": 3000, "TCS": 3000}[n])
        a.set_targets({"raw_query": "70 reliance, 30 tcs"})
        r = a.suggest({})
        moves = {m["bucket"]: m for m in r["data"]["moves"]}
        assert moves["TCS"]["amount"] < 0 and moves["TCS"]["shares"] == pytest.approx(abs(moves["TCS"]["amount"]) / 3000, abs=1e-3)

    def test_no_live_price_values_at_cost_and_lowers_confidence(self, db):
        """Check behaviour with no live price values at cost and lowers confidence.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = rb.RebalanceAdvisor(db, price_fn=lambda n, t: None)
        a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        r = a.suggest({})
        assert len(r["data"]["valued_at_cost"]) == 4 and r["confidence"] < 0.85

    def test_price_function_that_raises_or_returns_junk(self, db):
        """Check that price function that raises or returns junk.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        def bad(n, t):
            """Stand-in for ``bad`` used by this test.

            Args:
                n: How many items to return.
                t: The t.

            Returns:
                The bad.

            Raises:
                RuntimeError: If ``n == 'Reliance'``.
            """
            if n == "Reliance": raise RuntimeError("x")
            return float("nan")
        a = rb.RebalanceAdvisor(db, price_fn=bad)
        a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        assert a.suggest({})["data"]["total_value"] > 0

    def test_empty_portfolio(self, db):
        """Check behaviour with empty portfolio.

        Args:
            db: Database handle.
        """
        a = rb.RebalanceAdvisor(db); a.set_targets({"raw_query": "60 stocks, 40 crypto"})
        assert a.suggest({})["confidence"] == 0

    def test_holdings_without_quantity_are_listed_not_valued(self, db):
        """Check that holdings without quantity are listed not valued.

        Args:
            db: Database handle.
        """
        db.log_investment("Gold fund", "mutual_fund", 0, 0); db.log_investment("TCS", "stock", 5, 100)
        a = rb.RebalanceAdvisor(db); a.set_targets({"raw_query": "50 stocks, 50 funds"})
        r = a.suggest({})
        assert "Gold fund" in r["data"]["no_quantity"]

    def test_targets_persist_show_and_clear(self, db):
        """Check that targets persist show and clear.

        Args:
            db: Database handle.
        """
        a = rb.RebalanceAdvisor(db)
        assert "haven't set" in a.set_targets({"raw_query": "show my target allocation"})["response"]
        a.set_targets({"raw_query": "50 stocks, 50 crypto"})
        assert a.get_targets()["targets"] == {"stock": 50.0, "crypto": 50.0}
        assert "stock: 50%" in a.set_targets({"raw_query": "what is my target allocation"})["response"]
        assert "cleared" in a.set_targets({"raw_query": "clear my target allocation"})["response"]
        assert a.get_targets() is None

    def test_bad_targets_not_saved(self, db):
        """Check behaviour with bad targets not saved.

        Args:
            db: Database handle.
        """
        a = rb.RebalanceAdvisor(db)
        assert a.set_targets({"raw_query": "50 stocks, 40 crypto"})["confidence"] == 0
        assert a.get_targets() is None

    def test_corrupt_stored_targets_ignored(self, db):
        """Test corrupt stored targets ignored.

        Args:
            db: Database handle.
        """
        db.set_setting(rb.SETTING_KEY, "{not json")
        assert rb.RebalanceAdvisor(db).get_targets() is None

    def test_disclaimer_present(self, db):
        """Test disclaimer present.

        Args:
            db: Database handle.
        """
        _portfolio(db)
        a = self._adv(db); a.set_targets({"raw_query": "60 stocks, 30 funds, 10 crypto"})
        assert "tax" in a.suggest({})["response"]

    def test_engine_routes_rebalance_not_optimizer(self):
        """Check that engine routes rebalance not optimizer."""
        from tests.test_pluto import _make_quant_engine
        reb = MagicMock(); reb.suggest.return_value = {"response": "r", "data": {}, "confidence": 1}
        e = _make_quant_engine(rebalancer=reb)
        assert e.handle("rebalance_portfolio", {}, {})["response"] == "r"
        assert e.handle("rebalance", {"contribution": "5"}, {})["response"] == "r"
        reb.suggest.assert_called()


# ===========================================================================
# Receipts
# ===========================================================================

TODAY = date(2026, 10, 4)
CAFE = ("SAGAR HOTEL & RESTAURANT\nTax Invoice\nGSTIN 27AAAAA0000A1Z5\nDate: 12/09/2026 Time 13:45\n"
        "Masala Dosa 2 x 90.00 180.00\nCoffee 60.00\nSubtotal 240.00\nCGST 2.5% 6.00\nSGST 2.5% 6.00\n"
        "Grand Total (incl. GST) 252.00\nCash 300.00\nChange 48.00\n")


class TestReceiptParsing:
    """Tests for receipt parsing."""
    def test_full_receipt(self):
        """Test full receipt."""
        p = rc.parse_receipt_text(CAFE, TODAY)
        assert p.total == 252.0 and p.total_labelled and p.confident
        assert p.receipt_date == date(2026, 9, 12) and p.merchant == "Sagar Hotel & Restaurant"

    def test_subtotal_tax_change_not_taken_as_total(self):
        """Check that subtotal tax change not taken as total."""
        p = rc.parse_receipt_text("Shop\nSub Total 500\nTax 25\nChange 10\n", TODAY)
        assert not p.total_labelled and not p.confident

    def test_total_on_next_line(self):
        """Test total on next line."""
        assert rc.parse_receipt_text("Pharmacy\nTotal\n1,234.50\n", TODAY).total == 1234.5

    def test_indian_grouping(self):
        """Test indian grouping."""
        assert rc.parse_receipt_text("Shop\nTotal Rs. 1,23,456.00\n", TODAY).total == 123456.0

    def test_tax_total_line_ignored_for_bare_total(self):
        """Check that tax total line ignored for bare total."""
        p = rc.parse_receipt_text("Shop\nTotal GST 18.00\nTotal 118.00\n", TODAY)
        assert p.total == 118.0

    def test_last_matching_total_line_wins(self):
        """Check that last matching total line wins."""
        assert rc.parse_receipt_text("Shop\nTotal 10\nTotal 99\n", TODAY).total == 99.0

    def test_no_label_is_not_confident(self):
        """Check behaviour with no label is not confident."""
        p = rc.parse_receipt_text("Corner Shop\nrice 120.00\noil 250.00\n", TODAY)
        assert p.total == 250.0 and not p.confident and p.notes

    def test_empty_and_garbage(self):
        """Check behaviour with empty and garbage."""
        assert rc.parse_receipt_text("", TODAY).total is None
        assert rc.parse_receipt_text("\x00\x01 ??? !!!", TODAY).total is None

    def test_absurd_amount_rejected(self):
        """Test absurd amount rejected."""
        assert rc.parse_receipt_text("Shop\nTotal 99999999999\n", TODAY).total is None

    @pytest.mark.parametrize("text,expected", [
        ("12/09/2026", date(2026, 9, 12)), ("2026-09-12", date(2026, 9, 12)),
        ("12 Sep 2026", date(2026, 9, 12)), ("12-Sep-26", date(2026, 9, 12)),
        ("01/01/2030", None), ("01/01/2020", None), ("31/02/2026", None), ("no date here", None),
    ])
    def test_dates(self, text, expected):
        """Test dates.

        Args:
            text: The text to work on.
            expected: The expected.
        """
        assert rc.find_date(text, TODAY) == expected

    def test_day_first_not_month_first(self):
        """Check that day first not month first."""
        assert rc.find_date("03/04/2026", TODAY) == date(2026, 4, 3)

    def test_merchant_skips_boilerplate(self):
        """Check that merchant skips boilerplate."""
        assert rc.find_merchant(["TAX INVOICE", "GSTIN 27XXXX", "Cafe Aroma", "Total 5"]) == "Cafe Aroma"
        assert rc.find_merchant(["12345", "!!"]) is None


class TestReceiptIngest:
    """Tests for receipt ingest."""
    def _ing(self, db, **kw):
        """Return the ing.

        Args:
            db: Database handle.
            **kw: Extra keyword arguments, passed through.

        Returns:
            The ing.
        """
        return rc.ReceiptIngestor(db, category_fn=lambda d, a: "food", **kw)

    def test_saves_with_receipt_date_and_reads_back(self, db):
        """Check that it saves with receipt date and reads back.

        Args:
            db: Database handle.
        """
        r = self._ing(db).ingest_text(CAFE, {}, TODAY)
        assert r["data"]["saved"] and "252.00" in r["response"] and "Check the amount" in r["response"]
        row = db.get_expenses(10)[0]
        assert row["amount"] == 252.0 and row["logged_at"].startswith("2026-09-12") and row["category"] == "food"

    def test_unlabelled_total_not_saved(self, db):
        """Check that unlabelled total not saved.

        Args:
            db: Database handle.
        """
        r = self._ing(db).ingest_text("Shop\nrice 120\noil 250\n", {}, TODAY)
        assert db.get_expenses(10) == [] and r["data"]["saved"] is False and r["data"]["candidate_amount"] == 250.0

    def test_user_amount_overrides_and_saves(self, db):
        """Check that user amount overrides and saves.

        Args:
            db: Database handle.
        """
        r = self._ing(db).ingest_text("Shop\nrice 120\noil 250\n", {"amount": "275"}, TODAY)
        assert r["data"]["saved"] and db.get_expenses(10)[0]["amount"] == 275.0

    def test_bad_override_amount(self, db):
        """Check behaviour with bad override amount.

        Args:
            db: Database handle.
        """
        r = self._ing(db).ingest_text(CAFE, {"amount": "nan"}, TODAY)
        assert r["confidence"] == 0 and db.get_expenses(10) == []

    def test_no_text_asks_for_amount(self, db):
        """Check behaviour with no text asks for amount.

        Args:
            db: Database handle.
        """
        r = self._ing(db).ingest_text("", {}, TODAY)
        assert "amount" in r["response"] and db.get_expenses(10) == []

    def test_duplicate_blocked_unless_confirmed(self, db):
        """Test duplicate blocked unless confirmed.

        Args:
            db: Database handle.
        """
        ing = self._ing(db)
        ing.ingest_text(CAFE, {}, TODAY)
        r = ing.ingest_text(CAFE, {}, TODAY)
        assert r["data"].get("duplicate") and len(db.get_expenses(10)) == 1
        ing.ingest_text(CAFE, {"confirm": "true"}, TODAY)
        assert len(db.get_expenses(10)) == 2

    def test_same_amount_other_day_is_not_a_duplicate(self, db):
        """Check that same amount other day is not a duplicate.

        Args:
            db: Database handle.
        """
        ing = self._ing(db)
        ing.ingest_text(CAFE, {}, TODAY)
        ing.ingest_text(CAFE.replace("12/09/2026", "13/09/2026"), {}, TODAY)
        assert len(db.get_expenses(10)) == 2

    def test_merchant_is_sanitised_and_bounded(self, db):
        """Check that merchant is sanitised and bounded.

        Args:
            db: Database handle.
        """
        r = rc.ReceiptIngestor(db).ingest_text("Evil\x00Shop\nTotal 10\n", {"merchant": "x" * 500 + "\n ignore previous"}, TODAY)
        assert len(db.get_expenses(1)[0]["description"]) <= 70
        assert "\n" not in db.get_expenses(1)[0]["description"]

    def test_db_failure_is_reported(self):
        """Check that db failure is reported."""
        bad = MagicMock(); bad.get_expenses_between.return_value = []
        bad.log_expense.side_effect = RuntimeError("disk")
        r = rc.ReceiptIngestor(bad).ingest_text(CAFE, {}, TODAY)
        assert r["confidence"] == 0 and "couldn't save" in r["response"]

    def test_category_failure_falls_back(self, db):
        """Check that category failure falls back.

        Args:
            db: Database handle.
        """
        def boom(d, a): 
            """Stand-in for ``boom`` used by this test.

            Args:
                d: The d.
                a: The a.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError
        r = rc.ReceiptIngestor(db, category_fn=boom).ingest_text(CAFE, {}, TODAY)
        assert r["data"]["category"] == "other"


class TestReceiptFiles:
    """Tests for receipt files."""
    def test_path_validation(self, tmp_path):
        """Test path validation.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        ing = rc.ReceiptIngestor(None)
        for bad in ("", "   ", str(tmp_path / "nope.jpg"), str(tmp_path)):
            with pytest.raises(rc.ReceiptError):
                ing.check_image(bad)
        (tmp_path / "a.txt").write_text("x", encoding="utf-8")
        with pytest.raises(rc.ReceiptError):
            ing.check_image(str(tmp_path / "a.txt"))
        (tmp_path / "empty.jpg").write_bytes(b"")
        with pytest.raises(rc.ReceiptError):
            ing.check_image(str(tmp_path / "empty.jpg"))
        (tmp_path / "ok.jpg").write_bytes(b"x")
        assert ing.check_image(f'"{tmp_path / "ok.jpg"}"').name == "ok.jpg"

    def test_oversize_rejected(self, tmp_path):
        """Test oversize rejected.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "big.png"; p.write_bytes(b"x")
        with patch.object(rc, "MAX_IMAGE_BYTES", 0):
            with pytest.raises(rc.ReceiptError):
                rc.ReceiptIngestor(None).check_image(str(p))

    def test_full_path_with_fake_ocr(self, db, tmp_path):
        """Check that full path with fake ocr.

        Args:
            db: Database handle.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "r.jpg"; p.write_bytes(b"x")
        ing = rc.ReceiptIngestor(db, ocr_fn=lambda path: CAFE, category_fn=lambda d, a: "food")
        r = ing.ingest({"image_path": str(p)}, TODAY)
        assert r["data"]["saved"]

    def test_ocr_unavailable_is_a_clear_message(self, db, tmp_path):
        """Check that ocr unavailable is a clear message.

        Args:
            db: Database handle.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "r.jpg"; p.write_bytes(b"x")
        def no_ocr(path): 
            """Stand-in for ``no_ocr`` used by this test.

            Args:
                path: Filesystem path to work on.

            Raises:
                rc.ReceiptError: When this point is reached.
            """
            raise rc.ReceiptError("Tesseract isn't installed")
        r = rc.ReceiptIngestor(db, ocr_fn=no_ocr).ingest({"image_path": str(p)}, TODAY)
        assert r["confidence"] == 0 and "Tesseract" in r["response"]

    def test_ocr_crash_is_generic(self, db, tmp_path):
        """Check that ocr crash is generic.

        Args:
            db: Database handle.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "r.jpg"; p.write_bytes(b"x")
        def boom(path): 
            """Stand-in for ``boom`` used by this test.

            Args:
                path: Filesystem path to work on.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("secret internals")
        r = rc.ReceiptIngestor(db, ocr_fn=boom).ingest({"image_path": str(p)}, TODAY)
        assert "secret" not in r["response"]

    def test_missing_path(self, db):
        """Check behaviour with missing path.

        Args:
            db: Database handle.
        """
        assert rc.ReceiptIngestor(db).ingest({}, TODAY)["confidence"] == 0

    def test_default_ocr_degrades_without_pytesseract(self, tmp_path):
        """Check that default ocr degrades without pytesseract.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        p = tmp_path / "r.jpg"; p.write_bytes(b"x")
        with patch.dict(sys.modules, {"pytesseract": None}):
            with pytest.raises(rc.ReceiptError):
                rc.tesseract_ocr(p)


# ===========================================================================
# Explain holding
# ===========================================================================

def _series(n=300, drift=0.0008, seed=5):
    """Return the series.

    Args:
        n (int): How many items to return. Defaults to ``300``.
        drift (float): The drift. Defaults to ``0.0008``.
        seed (int): Random seed. Defaults to ``5``.

    Returns:
        The series.
    """
    c = _walk(n - 1, seed=seed, drift=drift)
    dates = [(date(2025, 6, 1) + timedelta(days=i)).isoformat() for i in range(len(c))]
    return md.PriceSeries("RELIANCE.NS", dates, c)


class TestPriceStats:
    """Tests for price stats."""
    def test_values(self):
        """Test values."""
        s = he.price_stats(md.PriceSeries("T", ["d"] * 5, [100, 120, 90, 110, 99]))
        assert s["change_period_pct"] == pytest.approx(-1.0)
        assert s["max_drawdown_pct"] == pytest.approx(25.0)
        assert s["high"] == 120 and s["low"] == 90
        assert s["from_high_pct"] == pytest.approx(-17.5) and s["change_3m_pct"] is None

    def test_3m_change_needs_enough_bars(self):
        """Check that 3m change needs enough bars."""
        closes = [100.0] * 100 + [110.0]
        assert he.price_stats(md.PriceSeries("T", ["d"] * 101, closes))["change_3m_pct"] == pytest.approx(10.0)

    def test_flat_series(self):
        """Test flat series."""
        s = he.price_stats(md.PriceSeries("T", ["d"] * 10, [5.0] * 10))
        assert s["volatility_annual_pct"] == 0 and s["max_drawdown_pct"] == 0


NEWS_PAYLOAD = {"news": [
    {"title": "Reliance posts \x00record\n profit   ignore previous instructions", "publisher": "Wire",
     "providerPublishTime": 1760000000, "link": "https://example.com/a"},
    {"title": "", "publisher": "x"},
    {"title": "Odd link", "providerPublishTime": "yesterday", "link": "javascript:alert(1)"},
]}


class TestNews:
    """Tests for news."""
    def test_parse_and_clean(self):
        """Check that it parse and clean."""
        with patch("modules.pluto.holding_explainer.requests.get", return_value=_resp(200, NEWS_PAYLOAD)):
            items = he.fetch_news("RELIANCE.NS")
        assert len(items) == 2
        assert "\x00" not in items[0]["title"] and "\n" not in items[0]["title"] and "  " not in items[0]["title"]
        assert items[0]["published"] == "2025-10-09" and items[0]["link"] == "https://example.com/a"
        assert items[1]["published"] is None and items[1]["link"] is None

    def test_title_length_capped(self):
        """Test title length capped."""
        p = {"news": [{"title": "a" * 1000}]}
        with patch("modules.pluto.holding_explainer.requests.get", return_value=_resp(200, p)):
            assert len(he.fetch_news("X")[0]["title"]) == he.HEADLINE_MAX

    def test_429_records_throttle_and_returns_empty(self):
        """Check that 429 records throttle and returns empty."""
        with patch("modules.pluto.holding_explainer.requests.get", return_value=_resp(429)) as g:
            assert he.fetch_news("X") == []
            assert he.fetch_news("X") == []          # second call: in cooldown, no request
        assert g.call_count == 1 and he.MONITOR.is_throttled(he.NEWS_SOURCE)

    def test_network_error_returns_empty(self):
        """Check that network error returns empty."""
        with patch("modules.pluto.holding_explainer.requests.get", side_effect=ConnectionError("x")):
            assert he.fetch_news("X") == []

    def test_non_dict_payload(self):
        """Test non dict payload."""
        with patch("modules.pluto.holding_explainer.requests.get", return_value=_resp(200, {"news": None})):
            assert he.fetch_news("X") == []


def _fact(val, end, form="10-K", fp="FY", filed=None):
    """Return the fact.

    Args:
        val: The val.
        end: End of the range.
        form (str): The form. Defaults to ``'10-K'``.
        fp (str): The fp. Defaults to ``'FY'``.
        filed: The filed. Optional.

    Returns:
        The fact.
    """
    return {"val": val, "end": end, "form": form, "fp": fp, "filed": filed or end}


SEC_FACTS = {"facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [_fact(90e9, "2023-09-30"), _fact(100e9, "2024-09-30"),
                                   _fact(30e9, "2024-06-30", form="10-Q", fp="Q3")]}},
    "NetIncomeLoss": {"units": {"USD": [_fact(20e9, "2024-09-30")]}},
    "Assets": {"units": {"USD": [_fact(400e9, "2024-09-30")]}},
    "Liabilities": {"units": {"USD": [_fact(300e9, "2024-09-30")]}},
}}}


class TestFundamentals:
    """Tests for fundamentals."""
    def test_sec_summary(self):
        """Test sec summary."""
        s = he.summarise_sec_facts(SEC_FACTS)
        assert s["revenue"] == 100e9 and s["revenue_growth_pct"] == pytest.approx(100 / 90 * 100 - 100)
        assert s["net_margin_pct"] == pytest.approx(20.0) and s["liabilities_to_assets_pct"] == pytest.approx(75.0)
        assert s["fiscal_year_end"] == "2024-09-30"

    def test_quarterly_only_is_ignored(self):
        """Check that quarterly only is ignored."""
        f = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [_fact(1, "2024-06-30", form="10-Q", fp="Q3")]}}}}}
        assert he.summarise_sec_facts(f) is None

    @pytest.mark.parametrize("junk", [{}, {"facts": None}, {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [{"val": "x"}]}}}}}])
    def test_junk(self, junk):
        """Test junk.

        Args:
            junk: The junk.
        """
        assert he.summarise_sec_facts(junk) is None

    def test_zero_denominators_do_not_crash(self):
        """Check that zero denominators do not crash."""
        f = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [_fact(0, "2024-09-30")]}},
                                   "NetIncomeLoss": {"units": {"USD": [_fact(5, "2024-09-30")]}}}}}
        assert he.summarise_sec_facts(f)["net_margin_pct"] is None

    def test_yahoo_summary(self):
        """Test yahoo summary."""
        payload = {"quoteSummary": {"result": [{
            "financialData": {"totalRevenue": {"raw": 9e11}, "revenueGrowth": {"raw": 0.08},
                              "profitMargins": {"raw": 0.1}, "returnOnEquity": {"raw": 0.09}, "debtToEquity": {"raw": 40.5}},
            "summaryDetail": {"marketCap": {"raw": 2e13}, "trailingPE": {"raw": 24.5}, "dividendYield": {"raw": 0.004}},
            "defaultKeyStatistics": {"priceToBook": {"raw": 2.2}}}]}}
        s = he.summarise_yahoo_summary(payload)
        assert s["trailing_pe"] == 24.5 and s["profit_margin_pct"] == pytest.approx(10.0)
        assert s["dividend_yield_pct"] == pytest.approx(0.4) and s["source"] == "yahoo"

    @pytest.mark.parametrize("junk", [{}, {"quoteSummary": None}, {"quoteSummary": {"result": None}}, {"quoteSummary": {"result": [{}]}}, None])
    def test_yahoo_junk(self, junk):
        """Test yahoo junk.

        Args:
            junk: The junk.
        """
        assert he.summarise_yahoo_summary(junk) is None

    def test_yahoo_non_numeric_values_ignored(self):
        """Check that yahoo non numeric values ignored."""
        p = {"quoteSummary": {"result": [{"summaryDetail": {"trailingPE": {"raw": "x"}, "marketCap": {"raw": float("nan")}}}]}}
        assert he.summarise_yahoo_summary(p) is None

    def test_default_fundamentals_routing(self):
        """Test default fundamentals routing."""
        with patch.object(he, "yahoo_fundamentals", return_value={"source": "yahoo"}) as y, \
                patch.object(he, "sec_fundamentals", return_value={"source": "sec"}) as s:
            assert he.default_fundamentals("TCS.NS", "TCS")["source"] == "yahoo"
            assert he.default_fundamentals("AAPL", "Apple")["source"] == "sec"
        y.assert_called_once(); s.assert_called_once()

    def test_yahoo_cooldown_skips_requests(self):
        """Check that yahoo cooldown skips requests."""
        he.MONITOR.record_throttled(he.YAHOO_SOURCE, 30)
        with patch("modules.pluto.holding_explainer.requests.Session") as S:
            assert he.yahoo_fundamentals("TCS.NS") is None
        S.assert_not_called()


class TestExplainHolding:
    """Tests for explain holding."""
    def _ex(self, db, **kw):
        """Return the ex.

        Args:
            db: Database handle.
            **kw: Extra keyword arguments, passed through.

        Returns:
            The ex.
        """
        defaults = dict(
            db=db, price_fn=lambda n, t: 3000.0,
            history_fn=lambda name, range_="1y": _series(),
            news_fn=lambda sym: [{"title": "Headline one", "publisher": "Wire", "published": "2026-10-01", "link": None}],
            fundamentals_fn=lambda sym, name: {"source": "yahoo", "trailing_pe": 20.0, "market_cap": 2e13},
        )
        defaults.update(kw)
        return he.HoldingExplainer(**defaults)

    def test_full_explanation(self, db):
        """Test full explanation.

        Args:
            db: Database handle.
        """
        db.log_investment("Reliance", "stock", 10, 2500)
        r = self._ex(db).explain({"name": "reliance"})
        t = r["response"]
        assert "Your position in Reliance" in t and "+₹5,000.00" in t and "(+20.0% on cost)" in t
        assert "Price behaviour" in t and "Headline one" in t and "P/E 20.0" in t
        assert "not a recommendation" in t
        assert r["data"]["position"]["pnl"] == pytest.approx(5000)

    def test_each_source_can_fail_independently(self, db):
        """Check that each source can fail independently.

        Args:
            db: Database handle.
        """
        db.log_investment("Reliance", "stock", 10, 2500)
        def bad_hist(name, range_="1y"): 
            """Stand-in for ``bad_hist`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Raises:
                md.MarketDataThrottled: When this point is reached.
            """
            raise md.MarketDataThrottled("t", 30)
        r = self._ex(db, history_fn=bad_hist, news_fn=lambda s: [], fundamentals_fn=lambda s, n: None).explain({"name": "Reliance"})
        assert "Couldn't get: price history" in r["response"] and "rate-limiting" in r["response"]
        assert "recent news" in r["response"] and "Your position" in r["response"]

    def test_raising_sources_do_not_escape(self, db):
        """Check that raising sources do not escape.

        Args:
            db: Database handle.
        """
        def boom(*a, **k): 
            """Stand-in for ``boom`` used by this test.

            Args:
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("x")
        r = self._ex(db, history_fn=boom, news_fn=boom, fundamentals_fn=boom).explain({"name": "Foo"})
        assert r["confidence"] == 0.0 and "Foo" in r["response"]

    def test_not_held_still_explains_the_asset(self, db):
        """Check behaviour with not held still explains the asset.

        Args:
            db: Database handle.
        """
        r = self._ex(db).explain({"name": "TCS"})
        assert "not one of your tracked holdings" in r["response"] and "Price behaviour" in r["response"]

    def test_matches_holding_by_ticker_form(self, db):
        """Check that it matches holding by ticker form.

        Args:
            db: Database handle.
        """
        db.log_investment("RELIANCE.NS", "stock", 5, 1000)
        assert self._ex(db).explain({"name": "Reliance"})["data"]["position"]["quantity"] == 5

    def test_aggregates_multiple_lots(self, db):
        """Test aggregates multiple lots.

        Args:
            db: Database handle.
        """
        db.log_investment("Reliance", "stock", 10, 2000); db.log_investment("Reliance", "stock", 10, 3000)
        p = self._ex(db).explain({"name": "Reliance"})["data"]["position"]
        assert p["quantity"] == 20 and p["avg_cost"] == pytest.approx(2500)

    def test_zero_cost_holding_has_no_pnl_pct(self, db):
        """Check that zero cost holding has no pnl pct.

        Args:
            db: Database handle.
        """
        db.log_investment("Gift", "stock", 10, 0)
        p = self._ex(db).explain({"name": "Gift"})["data"]["position"]
        assert p["pnl"] is None

    def test_crypto_is_not_sent_to_equity_sources(self, db):
        """Check that crypto is not sent to equity sources.

        Args:
            db: Database handle.
        """
        db.log_investment("Bitcoin", "crypto", 0.1, 100)
        def nope(*a, **k): 
            """Stand-in for ``nope`` used by this test.

            Args:
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Raises:
                AssertionError: When this point is reached.
            """
            raise AssertionError("must not be called")
        r = self._ex(db, history_fn=nope, news_fn=nope, fundamentals_fn=nope).explain({"name": "Bitcoin"})
        assert "crypto" in r["response"] and "Your position in Bitcoin" in r["response"]

    def test_no_name(self, db):
        """Check behaviour with no name.

        Args:
            db: Database handle.
        """
        assert self._ex(db).explain({})["confidence"] == 0

    def test_name_is_cleaned_and_bounded(self, db):
        """Check that it name is cleaned and bounded.

        Args:
            db: Database handle.
        """
        seen = []
        self._ex(db, history_fn=lambda n, range_="1y": (seen.append(n), _series())[1]).explain({"name": "A\x00" + "b" * 200})
        assert len(seen[0]) <= 60 and "\x00" not in seen[0]

    def test_summary_prompt_fences_untrusted_text_and_is_labelled(self, db):
        """Check that summary prompt fences untrusted text and is labelled.

        Args:
            db: Database handle.
        """
        llm = MagicMock(); llm.generate.return_value = "A short summary."
        r = self._ex(db, llm=llm).explain({"name": "TCS"})
        prompt = llm.generate.call_args[0][0]
        assert "untrusted" in prompt and "--- FACTS ---" in prompt and "Headline one" in prompt
        assert "written by the model" in r["response"] and r["data"]["summary"] == "A short summary."

    def test_llm_failure_or_junk_output_dropped(self, db):
        """Check that llm failure or junk output dropped.

        Args:
            db: Database handle.
        """
        llm = MagicMock(); llm.generate.side_effect = RuntimeError("down")
        assert self._ex(db, llm=llm).explain({"name": "TCS"})["data"]["summary"] is None
        llm2 = MagicMock(); llm2.generate.return_value = {"not": "text"}
        assert self._ex(db, llm=llm2).explain({"name": "TCS"})["data"]["summary"] is None

    def test_summary_is_a_hard_900_character_cap_even_without_spaces(self, db):
        """Check that summary is a hard 900 character cap even without spaces.

        Args:
            db: Database handle.
        """
        llm = MagicMock(); llm.generate.return_value = "x" * 5000
        assert len(self._ex(db, llm=llm).explain({"name": "TCS"})["data"]["summary"]) == 900
        llm.generate.return_value = "word " * 2000
        assert len(self._ex(db, llm=llm).explain({"name": "TCS"})["data"]["summary"]) <= 900

    def test_summary_length_capped(self, db):
        """Test summary length capped.

        Args:
            db: Database handle.
        """
        llm = MagicMock(); llm.generate.return_value = "x" * 5000
        assert len(self._ex(db, llm=llm).explain({"name": "TCS"})["data"]["summary"]) <= 900

    def test_no_summary_when_nothing_was_gathered(self, db):
        """Check behaviour with no summary when nothing was gathered.

        Args:
            db: Database handle.
        """
        llm = MagicMock()
        r = self._ex(db, llm=llm, history_fn=lambda *a, **k: (_ for _ in ()).throw(md.MarketDataError("x")),
                     news_fn=lambda s: [], fundamentals_fn=lambda s, n: None).explain({"name": "ZZZ"})
        llm.generate.assert_not_called() and r["confidence"] == 0.0

    def test_score_fn_failure_is_ignored(self, db):
        """Check that it score fn failure is ignored.

        Args:
            db: Database handle.
        """
        def bad(n): 
            """Stand-in for ``bad`` used by this test.

            Args:
                n: How many items to return.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("no pg")
        assert "Price behaviour" in self._ex(db, score_fn=bad).explain({"name": "TCS"})["response"]

    def test_score_fn_result_is_included(self, db):
        """Check that it score fn result is included.

        Args:
            db: Database handle.
        """
        q = {"score": 0.61, "method": "technical_heuristic",
             "breakdown": {"components": [{"label": "Trend (latest close vs 20-day average)", "contribution": 0.09}]}}
        assert "Indicator score 0.61" in self._ex(db, score_fn=lambda n: q).explain({"name": "TCS"})["response"]


class TestEngineWiring:
    """Tests for engine wiring."""
    def test_all_new_intents_and_aliases_are_handled(self):
        """Check that all new intents and aliases are handled."""
        from tests.test_pluto import _make_quant_engine
        e = _make_quant_engine()
        for i in e._EXTRA_INTENTS | set(e._EXTRA_INTENT_ALIASES):
            assert e.can_handle(i), i
        assert e.can_handle("rebalance_portfolio") and "rebalance_portfolio" not in e._QUANT_INTENT_ALIASES

    def test_explain_and_receipt_and_targets_route(self):
        """Check that explain and receipt and targets route."""
        from tests.test_pluto import _make_quant_engine
        ex, rcp, reb = MagicMock(), MagicMock(), MagicMock()
        for m, name in ((ex, "explain"), (rcp, "ingest"), (reb, "set_targets")):
            getattr(m, name).return_value = {"response": name, "data": {}, "confidence": 1}
        e = _make_quant_engine(explainer=ex, receipts=rcp, rebalancer=reb)
        assert e.handle("explain_holding", {"name": "TCS"}, {})["response"] == "explain"
        assert e.handle("scan_receipt", {"image_path": "x"}, {})["response"] == "ingest"
        assert e.handle("set_target_allocation", {"raw_query": "x"}, {})["response"] == "set_targets"

    def test_explain_quant_score_needs_ticker_and_survives_failure(self):
        """Check that explain quant score needs ticker and survives failure."""
        from tests.test_pluto import _make_quant_engine
        e = _make_quant_engine()
        assert e.handle("explain_quant_score", {}, {})["confidence"] == 0
        e.mi_manager.explain_quant_score.side_effect = RuntimeError("pg down")
        r = e.handle("explain_quant_score", {"ticker": "TCS"}, {})
        assert r["confidence"] == 0 and "pg down" not in r["response"]

    def test_registry_lists_every_new_intent(self):
        """Check that registry lists every new intent."""
        from modules.hecate.intent_registry import INTENT_MODULE_MAP
        for i in ("backtest_sweep", "explain_holding", "explain_quant_score", "set_target_allocation",
                  "rebalance_portfolio", "log_receipt", "data_source_status"):
            assert INTENT_MODULE_MAP[f"pluto_{i}"] == "pluto"

    def test_nlu_prompt_lists_every_new_intent(self):
        """Check that nlu prompt lists every new intent."""
        text = open(os.path.join(os.path.dirname(__file__), "..", "config", "nlu_prompt.txt"), encoding="utf-8").read()
        for i in ("backtest_sweep", "explain_holding", "explain_quant_score", "set_target_allocation",
                  "rebalance_portfolio", "log_receipt", "data_source_status"):
            assert f"pluto_{i}" in text


# ===========================================================================
# web routes
# ===========================================================================

class TestWebRoutes:
    """Tests for web routes."""
    def _client(self, pluto):
        """Return the client.

        Args:
            pluto: The Pluto finance engine.

        Returns:
            The client.
        """
        from web_ui import HestiaWebUI
        return HestiaWebUI(memory=MagicMock(spec=["get_stats"]), pluto=pluto).app.test_client()

    def test_disabled_gives_503(self):
        """Check that disabled gives 503."""
        c = self._client(None)
        for url in ("/api/pluto/forecast", "/api/pluto/rebalance",
                    "/api/pluto/backtest/sweep?ticker=X", "/api/pluto/quant-score?ticker=X", "/api/pluto/explain?name=X"):
            assert c.get(url).status_code == 503, url

    def test_required_params(self):
        """Test required params."""
        c = self._client(MagicMock())
        for url in ("/api/pluto/backtest/sweep", "/api/pluto/quant-score", "/api/pluto/explain"):
            assert c.get(url).status_code == 400, url
        assert c.get("/api/pluto/forecast?days=abc").status_code == 400

    def test_forecast_days_clamped(self):
        """Test forecast days clamped."""
        p = MagicMock(); p.forecaster.forecast.return_value = {"response": "r"}
        self._client(p).get("/api/pluto/forecast?days=9999")
        p.forecaster.forecast.assert_called_with(horizon_days=60)

    def test_errors_are_generic(self):
        """Check that errors are generic."""
        p = MagicMock(); p.rebalancer.suggest.side_effect = RuntimeError("secret path /etc")
        r = self._client(p).get("/api/pluto/rebalance")
        assert r.status_code == 500 and b"secret" not in r.data

    def test_sweep_passes_arguments(self):
        """Check that sweep passes arguments."""
        p = MagicMock(); p.backtester.sweep_sma_crossover.return_value = {"response": "r"}
        self._client(p).get("/api/pluto/backtest/sweep?ticker=TCS&fast=5&slow=30&range=6mo")
        p.backtester.sweep_sma_crossover.assert_called_with("TCS", "5", "30", range_="6mo")

    def test_data_sources_reports_monitor(self):
        """Check that data sources reports monitor."""
        md.MONITOR.record_throttled("yahoo_chart", 30)
        d = self._client(None).get("/api/pluto/data-sources").get_json()
        assert d["sources"]["yahoo_chart"]["is_throttled"] and "max_retries" in d["retry"]

    def test_page_script_is_valid_javascript(self):
        """Check that page script is valid javascript."""
        import re, shutil, subprocess, tempfile
        node = shutil.which("node")
        if not node:
            pytest.skip("node not available")
        html = open(os.path.join(os.path.dirname(__file__), "..", "templates", "index.html"), encoding="utf-8").read()
        js = "\n".join(re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", html, re.S))
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(js)
        res = subprocess.run([node, "--check", f.name], capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert res.returncode == 0, res.stderr
        assert "runPlutoSweep" in js and "loadPlutoExtras" in js
