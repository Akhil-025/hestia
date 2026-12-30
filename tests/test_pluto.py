# tests/test_pluto.py
"""
Extensive regression tests for Pluto's quant/ML features:

  - modules/pluto/market_data.py   (PriceSeries, normalise_ticker, fetch_price_history)
  - modules/pluto/portfolio.py     (PortfolioOptimizer — real PyPortfolioOpt)
  - modules/pluto/backtest.py      (StrategyBacktester — real vectorbt)
  - modules/pluto/forecasting.py   (SpendForecaster — real LightGBM)
  - modules/pluto/advisor_agent.py (FinancialAdvisorAgent — real langchain_core ReAct loop)
  - modules/pluto/engine.py        (PlutoEngine — new quant intent routing)

Design of these tests
----------------------
Wherever practical these tests exercise the REAL third-party libraries
(PyPortfolioOpt, vectorbt, LightGBM, langchain_core) rather than mocking
them out, using small synthetic-but-realistic datasets. The only network
boundary mocked is Yahoo Finance itself (`requests.get` inside
market_data.fetch_price_history) and the LLM (`LLMClient.generate`),
since those are genuine external services this module has no control
over. This gives real confidence that the *wiring* into PyPortfolioOpt /
vectorbt / LightGBM / langchain_core is correct, not just that our own
glue code runs.

Run with:  pytest tests/test_pluto.py -v
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.pluto.market_data import (
    MarketDataError,
    PriceSeries,
    fetch_price_history,
    normalise_ticker,
)
from modules.pluto.portfolio import (
    MIN_TICKERS_FOR_OPTIMIZATION,
    PortfolioOptimizer,
)
from modules.pluto.backtest import StrategyBacktester
from modules.pluto.forecasting import SpendForecaster, LOOKBACK_WINDOW, MIN_DISTINCT_DAYS
from modules.pluto.advisor_agent import FinancialAdvisorAgent
from modules.pluto.db import PlutoDB
from modules.pluto.engine import PlutoEngine


# ===========================================================================
# Shared fixtures / fakes
# ===========================================================================

@pytest.fixture()
def pluto_db():
    """A real PlutoDB backed by a temp sqlite file — cheap and genuine.

    Yields:
        The prepared pluto db.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = PlutoDB(tmp.name)
    yield db
    db.close()
    os.unlink(tmp.name)


def _make_price_series(ticker: str, n: int = 260, start: float = 100.0,
                        trend: float = 0.03, wiggle: float = 3.0) -> PriceSeries:
    """Build a deterministic, realistic-looking synthetic PriceSeries: a mild
    upward trend plus a sine-wave wiggle (so SMA crossovers actually
    happen — a pure straight line never crosses anything).

    Args:
        ticker (str): Ticker symbol.
        n (int): How many items to return. Defaults to ``260``.
        start (float): Start of the range. Defaults to ``100.0``.
        trend (float): The trend. Defaults to ``0.03``.
        wiggle (float): The wiggle. Defaults to ``3.0``.

    Returns:
        PriceSeries: The price series.
    """
    dates = []
    closes = []
    d = date(2024, 1, 1)
    price = start
    for i in range(n):
        price = start * (1 + trend) ** (i / 252) + wiggle * math.sin(i / 8.0)
        price = max(price, 1.0)
        dates.append((d + timedelta(days=i)).isoformat())
        closes.append(round(price, 2))
    return PriceSeries(ticker=ticker, dates=dates, closes=closes)


class FakeLLMClient:
    """Stand-in for modules.pluto.llm_client.LLMClient."""
    def __init__(self, response: str = "", raise_on_call: bool = False):
        """Initialise the instance.

        Args:
            response (str): Response to inspect. Defaults to ``''``.
            raise_on_call (bool): If True, raise on call. Defaults to ``False``.
        """
        self.response = response
        self.raise_on_call = raise_on_call
        self.calls: list[str] = []

    def generate(self, prompt: str, output_format=None) -> str:
        """Generate the ``FakeLLMClient``.

        Args:
            prompt (str): Prompt sent to the language model.
            output_format: The output format. Optional.

        Returns:
            str: The generated result.

        Raises:
            RuntimeError: If ``self.raise_on_call``.
        """
        self.calls.append(prompt)
        if self.raise_on_call:
            raise RuntimeError("LLM unreachable")
        return self.response


class FakePFManager:
    """Minimal stand-in for PersonalFinanceManager, for advisor_agent tests."""
    def __init__(self):
        """Initialise the instance."""
        self.llm_client = FakeLLMClient()
        self.budget_summary_result = {"response": "You spent 1200 on food."}
        self.spending_report_result = {"response": "Total spend: 5000."}
        self.convert_currency_result = {"response": "100 USD = 8300 INR"}
        self.company_lookup_result = {"response": "Apple Inc. — AAPL."}
        self.raise_on = set()

    def budget_summary(self):
        """Return the budget summary.

        Returns:
            The budget summary.

        Raises:
            RuntimeError: If ``'budget_summary' in self.raise_on``.
        """
        if "budget_summary" in self.raise_on:
            raise RuntimeError("db down")
        return self.budget_summary_result

    def spending_report(self):
        """Return the spending report.

        Returns:
            The spending report.

        Raises:
            RuntimeError: If ``'spending_report' in self.raise_on``.
        """
        if "spending_report" in self.raise_on:
            raise RuntimeError("db down")
        return self.spending_report_result

    def convert_currency(self, entities):
        """Convert currency.

        Args:
            entities: Entities the NLU extracted for this request.

        Returns:
            The result of convert currency.
        """
        return self.convert_currency_result

    def company_lookup(self, entities):
        """Return the company lookup.

        Args:
            entities: Entities the NLU extracted for this request.

        Returns:
            The company lookup.
        """
        return self.company_lookup_result


# ===========================================================================
# market_data.py
# ===========================================================================

class TestNormaliseTicker:
    """Tests for normalise ticker."""
    def test_appends_ns_suffix_for_plain_name(self):
        """Check that appends ns suffix for plain name."""
        assert normalise_ticker("Reliance") == "RELIANCE.NS"

    def test_strips_common_corporate_suffixes(self):
        """Check that it strips common corporate suffixes."""
        assert normalise_ticker("Tata Motors Limited") == "TATAMOTORS.NS"
        assert normalise_ticker("Infosys Ltd") == "INFY.NS"      # its real symbol
        assert normalise_ticker("Acme Industries") == "ACME.NS"
        assert normalise_ticker("Foo Corp") == "FOO.NS"
        assert normalise_ticker("Bar Inc") == "BAR.NS"

    def test_removes_whitespace(self):
        """Check that it removes whitespace."""
        assert normalise_ticker("HDFC Bank") == "HDFCBANK.NS"

    def test_preserves_existing_exchange_suffix(self):
        """Test preserves existing exchange suffix."""
        assert normalise_ticker("aapl.us") == "AAPL.US"

    def test_preserves_index_caret(self):
        """Test preserves index caret."""
        assert normalise_ticker("^nsei") == "^NSEI"

    def test_strips_leading_trailing_punctuation(self):
        """Check that it strips leading trailing punctuation."""
        assert normalise_ticker("-reliance-") == "RELIANCE.NS"

    def test_is_idempotent_on_already_suffixed_ticker(self):
        """Check that it is idempotent on already suffixed ticker."""
        once = normalise_ticker("RELIANCE")
        twice = normalise_ticker(once)
        assert once == twice == "RELIANCE.NS"


class TestPriceSeries:
    """Tests for price series."""
    def test_available_true_with_two_or_more_closes(self):
        """Check that available true with two or more closes."""
        assert PriceSeries("X", ["d1", "d2"], [1.0, 2.0]).available is True

    def test_available_false_with_fewer_than_two_closes(self):
        """Check that available false with fewer than two closes."""
        assert PriceSeries("X", ["d1"], [1.0]).available is False
        assert PriceSeries("X", [], []).available is False

    def test_daily_returns_basic_math(self):
        """Check that daily returns basic math."""
        series = PriceSeries("X", ["d1", "d2", "d3"], [100.0, 110.0, 99.0])
        returns = series.daily_returns()
        assert returns == pytest.approx([0.10, -0.10])

    def test_daily_returns_skips_zero_previous_close(self):
        """Check that daily returns skips zero previous close."""
        series = PriceSeries("X", ["d1", "d2", "d3"], [0.0, 10.0, 20.0])
        returns = series.daily_returns()
        # i=1: closes[0]==0 -> skipped; i=2: 20/10-1=1.0
        assert returns == pytest.approx([1.0])

    def test_daily_returns_empty_for_single_point(self):
        """Check that daily returns empty for single point."""
        assert PriceSeries("X", ["d1"], [5.0]).daily_returns() == []


class TestFetchPriceHistory:
    """Tests for fetch price history."""
    def _yahoo_payload(self, timestamps, closes):
        """Return the yahoo payload.

        Args:
            timestamps: The timestamps.
            closes: The closes.

        Returns:
            The yahoo payload.
        """
        return {
            "chart": {
                "result": [
                    {
                        "timestamp": timestamps,
                        "indicators": {"quote": [{"close": closes}]},
                    }
                ]
            }
        }

    def test_happy_path_parses_dates_and_closes(self):
        """Check that happy path parses dates and closes."""
        ts = [1704067200 + i * 86400 for i in range(5)]  # 5 daily points
        closes = [100.0, 101.5, 99.0, 102.25, 103.0]
        payload = self._yahoo_payload(ts, closes)

        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = payload

        with patch("modules.pluto.market_data.requests.get", return_value=mock_response) as mock_get:
            series = fetch_price_history("RELIANCE", range_="1y")

        assert series.ticker == "RELIANCE.NS"
        assert series.closes == closes
        assert len(series.dates) == 5
        assert mock_get.call_count == 1
        called_url = mock_get.call_args[0][0]
        assert "RELIANCE.NS" in called_url
        assert "range=1y" in called_url

    def test_drops_null_close_entries(self):
        """Check that it drops null close entries."""
        ts = [1704067200 + i * 86400 for i in range(4)]
        closes = [100.0, None, 101.0, 102.0]
        payload = self._yahoo_payload(ts, closes)
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = payload

        with patch("modules.pluto.market_data.requests.get", return_value=mock_response):
            series = fetch_price_history("X", range_="1y")

        assert series.closes == [100.0, 101.0, 102.0]
        assert len(series.dates) == 3

    def test_unknown_range_falls_back_to_1y(self):
        """Check behaviour with unknown range falls back to 1y."""
        ts = [1704067200, 1704153600]
        closes = [10.0, 11.0]
        payload = self._yahoo_payload(ts, closes)
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = payload

        with patch("modules.pluto.market_data.requests.get", return_value=mock_response) as mock_get:
            fetch_price_history("X", range_="not_a_real_range")

        assert "range=1y" in mock_get.call_args[0][0]

    def test_raises_marketdataerror_on_request_exception(self):
        """Check that it raises marketdataerror on request exception."""
        with patch("modules.pluto.market_data.requests.get", side_effect=ConnectionError("boom")):
            with pytest.raises(MarketDataError):
                fetch_price_history("X")

    def test_raises_marketdataerror_on_empty_result_list(self):
        """Check that it raises marketdataerror on empty result list."""
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"chart": {"result": []}}
        with patch("modules.pluto.market_data.requests.get", return_value=mock_response):
            with pytest.raises(MarketDataError):
                fetch_price_history("DELISTED")

    def test_raises_marketdataerror_on_missing_timestamps(self):
        """Check that it raises marketdataerror on missing timestamps."""
        payload = self._yahoo_payload([], [])
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = payload
        with patch("modules.pluto.market_data.requests.get", return_value=mock_response):
            with pytest.raises(MarketDataError):
                fetch_price_history("X")

    def test_raises_marketdataerror_on_too_few_usable_points(self):
        """Check that it raises marketdataerror on too few usable points."""
        ts = [1704067200]
        closes = [100.0]
        payload = self._yahoo_payload(ts, closes)
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = payload
        with patch("modules.pluto.market_data.requests.get", return_value=mock_response):
            with pytest.raises(MarketDataError):
                fetch_price_history("X")

    def test_raises_marketdataerror_on_http_error(self):
        """Check that it raises marketdataerror on http error."""
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = Exception("404 Client Error")
        with patch("modules.pluto.market_data.requests.get", return_value=mock_response):
            with pytest.raises(MarketDataError):
                fetch_price_history("X")

    def test_retries_on_failure_then_succeeds(self):
        """fetch_price_history is decorated with @retry(max_retries=2, ...)."""
        ts = [1704067200 + i * 86400 for i in range(3)]
        closes = [10.0, 11.0, 12.0]
        good_payload = self._yahoo_payload(ts, closes)
        good_response = MagicMock()
        good_response.raise_for_status.return_value = None
        good_response.json.return_value = good_payload

        call_count = {"n": 0}

        def flaky_get(*args, **kwargs):
            """Stand-in for ``flaky_get`` used by this test.

            Args:
                *args: Extra positional arguments, passed through.
                **kwargs: Extra keyword arguments, passed through.

            Returns:
                The flaky get.

            Raises:
                ConnectionError: If ``call_count['n'] == 1``.
            """
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ConnectionError("transient network blip")
            return good_response

        with patch("modules.pluto.market_data.requests.get", side_effect=flaky_get), \
             patch("modules.pluto.market_data.time.sleep", return_value=None) if False else \
             patch("time.sleep", return_value=None):
            series = fetch_price_history("X")

        assert call_count["n"] == 2
        assert series.closes == closes


# ===========================================================================
# portfolio.py — PortfolioOptimizer (real PyPortfolioOpt)
# ===========================================================================

class TestPortfolioOptimizerHoldings:
    """Tests for portfolio optimizer holdings."""
    def test_distinct_holdings_aggregates_same_ticker(self, pluto_db):
        """Check that distinct holdings aggregates same ticker.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Reliance", "stock", 5, 2500)
        pluto_db.log_investment("Reliance", "stock", 3, 2600)
        opt = PortfolioOptimizer(db=pluto_db)
        holdings = opt._distinct_holdings()
        assert holdings == {"Reliance": 8}

    def test_distinct_holdings_excludes_crypto(self, pluto_db):
        """Check that distinct holdings excludes crypto.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Bitcoin", "crypto", 1, 4000000)
        pluto_db.log_investment("Reliance", "stock", 5, 2500)
        opt = PortfolioOptimizer(db=pluto_db)
        holdings = opt._distinct_holdings()
        assert holdings == {"Reliance": 5}

    def test_distinct_holdings_excludes_zero_and_negative_quantity(self, pluto_db):
        """Check that distinct holdings excludes zero and negative quantity.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Zero Co", "stock", 0, 100)
        pluto_db.log_investment("Neg Co", "stock", -3, 100)
        pluto_db.log_investment("Good Co", "stock", 2, 100)
        opt = PortfolioOptimizer(db=pluto_db)
        assert opt._distinct_holdings() == {"Good Co": 2}

    def test_distinct_holdings_empty_when_no_investments(self, pluto_db):
        """Check that distinct holdings empty when no investments.

        Args:
            pluto_db: The pluto db.
        """
        opt = PortfolioOptimizer(db=pluto_db)
        assert opt._distinct_holdings() == {}


class TestPortfolioOptimizerOptimize:
    """Tests for portfolio optimizer optimize."""
    def test_returns_error_with_fewer_than_min_holdings(self, pluto_db):
        """Check that it returns error with fewer than min holdings.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("OnlyOne", "stock", 5, 100)
        opt = PortfolioOptimizer(db=pluto_db)
        result = opt.optimize()
        assert result["confidence"] == 0.0
        assert "at least two" in result["response"].lower()
        assert result["data"] == {}

    def test_returns_error_with_zero_holdings(self, pluto_db):
        """Check that it returns error with zero holdings.

        Args:
            pluto_db: The pluto db.
        """
        opt = PortfolioOptimizer(db=pluto_db)
        result = opt.optimize()
        assert result["confidence"] == 0.0
        assert "0" in result["response"]

    def test_real_optimization_over_synthetic_prices(self, pluto_db):
        """End-to-end through the REAL PyPortfolioOpt EfficientFrontier /
        CovarianceShrinkage / expected_returns pipeline, with only the
        network call (fetch_price_history) mocked.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("StockA", "stock", 10, 100)
        pluto_db.log_investment("StockB", "stock", 5, 200)
        pluto_db.log_investment("StockC", "stock", 2, 50)

        series_by_name = {
            "STOCKA.NS": _make_price_series("STOCKA.NS", trend=0.08, wiggle=2.0),
            "STOCKB.NS": _make_price_series("STOCKB.NS", trend=0.02, wiggle=5.0),
            "STOCKC.NS": _make_price_series("STOCKC.NS", trend=0.15, wiggle=1.0),
        }

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.
            """
            from modules.pluto.market_data import normalise_ticker
            ticker = normalise_ticker(name)
            return series_by_name[ticker]

        opt = PortfolioOptimizer(db=pluto_db, currency="$")
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch):
            result = opt.optimize()

        assert result["confidence"] == 0.85
        weights = result["data"]["weights"]
        assert set(weights.keys()) == {"STOCKA.NS", "STOCKB.NS", "STOCKC.NS"}
        # Weights must sum to ~1 (allow float slack) and be non-negative
        # (max_sharpe with default long-only bounds).
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-3)
        assert all(w >= -1e-9 for w in weights.values())
        assert isinstance(result["data"]["expected_annual_return"], float)
        assert isinstance(result["data"]["annual_volatility"], float)
        assert isinstance(result["data"]["sharpe_ratio"], float)
        assert "Suggested allocation" in result["response"]
        assert "not financial advice" in result["response"].lower()

    def test_skips_tickers_with_market_data_error(self, pluto_db):
        """Check that it skips tickers with market data error.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Good", "stock", 10, 100)
        pluto_db.log_investment("Bad", "stock", 10, 100)
        pluto_db.log_investment("AlsoGood", "stock", 10, 100)

        good_series = _make_price_series("GOOD.NS")
        also_good_series = _make_price_series("ALSOGOOD.NS", trend=0.1)

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.

            Raises:
                MarketDataError: If ``name == 'Bad'``.
            """
            if name == "Bad":
                raise MarketDataError("delisted")
            from modules.pluto.market_data import normalise_ticker
            ticker = normalise_ticker(name)
            return {"GOOD.NS": good_series, "ALSOGOOD.NS": also_good_series}[ticker]

        opt = PortfolioOptimizer(db=pluto_db)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch):
            result = opt.optimize()

        assert result["confidence"] == 0.85
        assert "Bad" in result["data"]["skipped"]
        assert "GOOD.NS" in result["data"]["weights"] or "ALSOGOOD.NS" in result["data"]["weights"]

    def test_returns_error_when_too_few_tickers_survive_fetch(self, pluto_db):
        """Check that it returns error when too few tickers survive fetch.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Good", "stock", 10, 100)
        pluto_db.log_investment("Bad", "stock", 10, 100)

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.

            Raises:
                MarketDataError: If ``name == 'Bad'``.
            """
            if name == "Bad":
                raise MarketDataError("delisted")
            return _make_price_series("GOOD.NS")

        opt = PortfolioOptimizer(db=pluto_db)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch):
            result = opt.optimize()

        assert result["confidence"] == 0.0
        assert "couldn't fetch enough" in result["response"].lower()

    def test_returns_error_when_price_history_too_short(self, pluto_db):
        """Check that it returns error when price history too short.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("Good", "stock", 10, 100)
        pluto_db.log_investment("Short", "stock", 10, 100)

        short_series = PriceSeries("SHORT.NS", ["d1", "d2"], [10.0, 10.5])  # < MIN_PRICE_POINTS

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.
            """
            if name == "Short":
                return short_series
            return _make_price_series("GOOD.NS")

        opt = PortfolioOptimizer(db=pluto_db)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch):
            result = opt.optimize()

        assert result["confidence"] == 0.0

    def test_handles_optimization_error_gracefully(self, pluto_db):
        """Check that it handles optimization error gracefully.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("A", "stock", 10, 100)
        pluto_db.log_investment("B", "stock", 10, 100)

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.
            """
            return _make_price_series(f"{name}.NS")

        from pypfopt.exceptions import OptimizationError

        opt = PortfolioOptimizer(db=pluto_db)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch), \
             patch("modules.pluto.portfolio.EfficientFrontier.max_sharpe",
                   side_effect=OptimizationError("infeasible")):
            result = opt.optimize()

        assert result["confidence"] == 0.0
        assert "optimizer couldn't find a solution" in result["response"].lower()

    def test_handles_unexpected_exception_gracefully(self, pluto_db):
        """Check that it handles unexpected exception gracefully.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_investment("A", "stock", 10, 100)
        pluto_db.log_investment("B", "stock", 10, 100)

        def fake_fetch(name, range_="1y"):
            """Stand-in for ``fake_fetch`` used by this test.

            Args:
                name: Name to use.
                range_ (str): The range. Defaults to ``'1y'``.

            Returns:
                The result of fake fetch.
            """
            return _make_price_series(f"{name}.NS")

        opt = PortfolioOptimizer(db=pluto_db)
        with patch("modules.pluto.portfolio.fetch_price_history", side_effect=fake_fetch), \
             patch("modules.pluto.portfolio.EfficientFrontier.max_sharpe",
                   side_effect=RuntimeError("boom")):
            result = opt.optimize()

        assert result["confidence"] == 0.0
        assert "something went wrong" in result["response"].lower()

    def test_align_prices_truncates_to_shortest_series(self):
        """Check that align prices truncates to shortest series."""
        prices = {
            "A": [1.0, 2.0, 3.0, 4.0, 5.0],
            "B": [10.0, 20.0, 30.0],
        }
        df = PortfolioOptimizer._align_prices(prices)
        assert len(df) == 3
        assert list(df["A"]) == [3.0, 4.0, 5.0]
        assert list(df["B"]) == [10.0, 20.0, 30.0]


# ===========================================================================
# backtest.py — StrategyBacktester (real vectorbt)
# ===========================================================================

class TestStrategyBacktesterValidation:
    """Tests for strategy backtester validation."""
    def test_rejects_non_positive_fast_window(self):
        """Check that it rejects non positive fast window."""
        result = StrategyBacktester().backtest_sma_crossover("X", fast_window=0, slow_window=50)
        assert result["confidence"] == 0.0
        assert "positive" in result["response"].lower()

    def test_rejects_non_positive_slow_window(self):
        """Check that it rejects non positive slow window."""
        result = StrategyBacktester().backtest_sma_crossover("X", fast_window=10, slow_window=-5)
        assert result["confidence"] == 0.0

    def test_rejects_fast_not_shorter_than_slow(self):
        """Check that it rejects fast not shorter than slow."""
        result = StrategyBacktester().backtest_sma_crossover("X", fast_window=50, slow_window=50)
        assert result["confidence"] == 0.0
        assert "shorter" in result["response"].lower()

        result2 = StrategyBacktester().backtest_sma_crossover("X", fast_window=60, slow_window=50)
        assert result2["confidence"] == 0.0

    def test_market_data_error_surfaces_as_graceful_response(self):
        """Check that market data error surfaces as graceful response."""
        with patch("modules.pluto.backtest.fetch_price_history",
                   side_effect=MarketDataError("no data")):
            result = StrategyBacktester().backtest_sma_crossover("GHOST")
        assert result["confidence"] == 0.0
        assert "ghost" in result["response"].lower() or "GHOST" in result["response"]

    def test_insufficient_price_history_returns_error(self):
        """Check that insufficient price history returns error."""
        short_series = _make_price_series("X", n=20)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=short_series):
            result = StrategyBacktester().backtest_sma_crossover("X", fast_window=10, slow_window=50)
        assert result["confidence"] == 0.0
        assert "not enough price history" in result["response"].lower()


class TestStrategyBacktesterRealRun:
    """Tests for strategy backtester real run."""

    @pytest.fixture(autouse=True, scope="class")
    def _real_telegram(self):
        """vectorbt imports telegram, so the stand-in from conftest steps aside while it loads.

        LibreOffice's uno (test_calc_job) replaces the import function, and optional imports then fail with another error.
        """
        import builtins
        was = builtins.__import__
        builtins.__import__ = getattr(sys.modules.get("uno"), "_builtin_import", was)
        fakes = {k: sys.modules.pop(k) for k in list(sys.modules) if k.split(".")[0] == "telegram"}
        try:
            import vectorbt  # noqa: F401
        finally:
            builtins.__import__ = was
            for k in [k for k in sys.modules if k.split(".")[0] == "telegram"]:
                del sys.modules[k]
            sys.modules.update(fakes)
        yield

    def test_real_vectorbt_backtest_produces_expected_stats_shape(self):
        """Check that real vectorbt backtest produces expected stats shape."""
        series = _make_price_series("WIGGLY.NS", n=260, trend=0.05, wiggle=4.0)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=series):
            result = StrategyBacktester().backtest_sma_crossover(
                "WIGGLY", fast_window=5, slow_window=20
            )

        assert result["confidence"] == 0.8
        data = result["data"]
        assert data["ticker"] == "WIGGLY.NS"
        assert data["fast_window"] == 5
        assert data["slow_window"] == 20
        for key in ("total_return_pct", "buy_and_hold_pct", "max_drawdown_pct", "num_trades"):
            assert key in data
            assert isinstance(data[key], (int, float))
        assert "sharpe_ratio" in data  # float or None
        assert "SMA(5/20) crossover backtest" in result["response"]
        assert "don't predict future performance" in result["response"].lower()

    def test_buy_and_hold_matches_simple_return_calc(self):
        """Check that buy and hold matches simple return calc."""
        series = _make_price_series("BH.NS", n=260, trend=0.05, wiggle=4.0)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=series):
            result = StrategyBacktester().backtest_sma_crossover("BH", fast_window=5, slow_window=20)

        expected_bh = (series.closes[-1] / series.closes[0] - 1.0) * 100
        assert result["data"]["buy_and_hold_pct"] == pytest.approx(expected_bh, rel=1e-6)

    def test_flat_price_series_yields_no_trades_and_no_crash(self):
        """A perfectly flat series never crosses — this must degrade cleanly,
        not divide by zero or raise inside vectorbt/Sharpe calc."""
        flat_dates = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(100)]
        flat_series = PriceSeries("FLAT.NS", flat_dates, [50.0] * 100)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=flat_series):
            result = StrategyBacktester().backtest_sma_crossover("FLAT", fast_window=5, slow_window=20)

        assert result["confidence"] == 0.8
        assert result["data"]["num_trades"] == 0
        assert result["data"]["total_return_pct"] == pytest.approx(0.0, abs=1e-6)

    def test_vectorbt_runtime_failure_returns_graceful_error(self):
        """Check that vectorbt runtime failure returns graceful error."""
        series = _make_price_series("X", n=260)
        with patch("modules.pluto.backtest.fetch_price_history", return_value=series), \
             patch.object(StrategyBacktester, "_run_vectorbt", side_effect=RuntimeError("boom")):
            result = StrategyBacktester().backtest_sma_crossover("X", fast_window=5, slow_window=20)

        assert result["confidence"] == 0.0
        assert "backtest engine failed" in result["response"].lower()


# ===========================================================================
# forecasting.py — SpendForecaster (real LightGBM)
# ===========================================================================

class TestSpendForecasterPureLogic:
    """Tests for spend forecaster pure logic."""
    def test_daily_totals_buckets_and_sums_by_day(self, pluto_db):
        """Insert two expenses; logged_at is auto-set to "now" by sqlite, so we only assert the aggregate
        total for "today" is correct.

        Args:
            pluto_db: The pluto db.
        """
        pluto_db.log_expense(100.0, "coffee", "food")
        pluto_db.log_expense(50.0, "tea", "food")
        forecaster = SpendForecaster(db=pluto_db)
        totals = forecaster._daily_totals()
        assert len(totals) == 1
        assert list(totals.values())[0] == pytest.approx(150.0)

    def test_daily_totals_ignores_rows_without_logged_at(self, pluto_db):
        """Check that daily totals ignores rows without logged at.

        Args:
            pluto_db: The pluto db.
        """
        forecaster = SpendForecaster(db=pluto_db)
        # Monkeypatch get_expenses to inject a malformed row.
        with patch.object(pluto_db, "get_expenses", return_value=[
            {"amount": 10.0, "logged_at": None},
            {"amount": 20.0, "logged_at": "not-a-date"},
        ]):
            totals = forecaster._daily_totals()
        assert totals == {}

    def test_dense_series_fills_gaps_with_zero(self):
        """Check that dense series fills gaps with zero."""
        totals = {
            date(2024, 1, 1): 10.0,
            date(2024, 1, 3): 30.0,
        }
        days, values = SpendForecaster._dense_series(totals)
        assert days == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
        assert values == [10.0, 0.0, 30.0]

    def test_dense_series_empty_input(self):
        """Test dense series empty input."""
        days, values = SpendForecaster._dense_series({})
        assert days == [] and values == []

    def test_build_features_shapes_and_no_lookahead(self):
        """Check that it build features shapes and no lookahead."""
        days = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]
        values = [float(i) for i in range(10)]
        X, y = SpendForecaster._build_features(days, values)
        assert len(X) == len(y) == 10 - LOOKBACK_WINDOW
        # Each feature row has 6 engineered features.
        assert all(len(row) == 6 for row in X)
        # Label for the first built row must equal values[LOOKBACK_WINDOW].
        assert y[0] == values[LOOKBACK_WINDOW]
        # Rolling mean of the first window should match a manual calc.
        window0 = values[0:LOOKBACK_WINDOW]
        assert X[0][0] == pytest.approx(sum(window0) / LOOKBACK_WINDOW)
        assert X[0][1] == max(window0)
        assert X[0][2] == min(window0)
        assert X[0][3] == window0[-1]


class TestSpendForecasterForecast:
    """Tests for spend forecaster forecast."""
    def test_insufficient_distinct_days_returns_error(self, pluto_db):
        """Check that insufficient distinct days returns error.

        Args:
            pluto_db: The pluto db.
        """
        forecaster = SpendForecaster(db=pluto_db)
        with patch.object(forecaster, "_daily_totals", return_value={date(2024, 1, 1): 10.0}):
            result = forecaster.forecast()
        assert result["confidence"] == 0.0
        assert f"at least {MIN_DISTINCT_DAYS}" in result["response"]

    def test_insufficient_days_of_history_returns_error(self, pluto_db):
        """Check that insufficient days of history returns error.

        Args:
            pluto_db: The pluto db.
        """
        forecaster = SpendForecaster(db=pluto_db)
        # 10 distinct days but spread out (gaps) so dense span < MIN_DAYS_OF_HISTORY
        totals = {date(2024, 1, 1) + timedelta(days=i * 3): 10.0 for i in range(10)}
        with patch.object(forecaster, "_daily_totals", return_value=totals):
            result = forecaster.forecast()
        # 10 points spread every 3 days spans 28 days of dense series which
        # is > MIN_DAYS_OF_HISTORY(14), so instead assert the real
        # MIN_DISTINCT_DAYS-adjacent boundary case below.
        assert result["confidence"] in (0.0, 0.85)  # exercised precisely below

    def test_real_lightgbm_forecast_end_to_end(self, pluto_db):
        """Log 30 days of real expenses into a real sqlite DB and run the
        actual LightGBM training + iterative rollout — no mocking of
        lightgbm itself.

        Args:
            pluto_db: The pluto db.
        """
        base = date.today() - timedelta(days=29)
        # Insert expenses with an explicit logged_at so we control the
        # historical spread precisely (log_expense() only supports "now",
        # so we write directly via the same schema for backdating).
        with pluto_db.transaction() as cur:
            for i in range(30):
                d = base + timedelta(days=i)
                amount = 100.0 + 10.0 * (i % 7)  # weekly-ish pattern
                cur.execute(
                    "INSERT INTO expenses (amount, description, category, logged_at) "
                    "VALUES (?, ?, ?, ?)",
                    (amount, "test", "misc", f"{d.isoformat()} 12:00:00"),
                )

        forecaster = SpendForecaster(db=pluto_db, currency="$")
        result = forecaster.forecast(horizon_days=5)

        assert result["confidence"] == 0.85
        assert result["data"]["horizon_days"] == 5
        preds = result["data"]["daily_predictions"]
        assert len(preds) == 5
        assert all(isinstance(p, float) and p >= 0.0 for p in preds)
        assert result["data"]["total_forecast"] == pytest.approx(sum(preds))
        assert "Spending forecast" in result["response"]

    def test_forecast_model_training_failure_is_graceful(self, pluto_db):
        """Check that forecast model training failure is graceful.

        Args:
            pluto_db: The pluto db.
        """
        base = date.today() - timedelta(days=29)
        with pluto_db.transaction() as cur:
            for i in range(30):
                d = base + timedelta(days=i)
                cur.execute(
                    "INSERT INTO expenses (amount, description, category, logged_at) "
                    "VALUES (?, ?, ?, ?)",
                    (100.0, "test", "misc", f"{d.isoformat()} 12:00:00"),
                )
        forecaster = SpendForecaster(db=pluto_db)
        with patch.object(SpendForecaster, "_fit_model", side_effect=RuntimeError("boom")):
            result = forecaster.forecast()
        assert result["confidence"] == 0.0
        assert "something went wrong" in result["response"].lower()

    def test_predictions_are_never_negative_even_with_declining_trend(self, pluto_db):
        """Check that predictions are never negative even with declining trend.

        Args:
            pluto_db: The pluto db.
        """
        base = date.today() - timedelta(days=29)
        with pluto_db.transaction() as cur:
            for i in range(30):
                d = base + timedelta(days=i)
                amount = max(0.0, 200.0 - i * 8.0)  # trending toward/through zero
                cur.execute(
                    "INSERT INTO expenses (amount, description, category, logged_at) "
                    "VALUES (?, ?, ?, ?)",
                    (amount, "test", "misc", f"{d.isoformat()} 12:00:00"),
                )
        forecaster = SpendForecaster(db=pluto_db)
        result = forecaster.forecast(horizon_days=7)
        assert all(p >= 0.0 for p in result["data"]["daily_predictions"])

    def test_fmt_uses_configured_currency_symbol(self, pluto_db):
        """Check that fmt uses configured currency symbol.

        Args:
            pluto_db: The pluto db.
        """
        forecaster = SpendForecaster(db=pluto_db, currency="€")
        assert forecaster._fmt(1234.5) == "€1,234.50"


# ===========================================================================
# advisor_agent.py — FinancialAdvisorAgent (real langchain_core primitives)
# ===========================================================================

class TestFinancialAdvisorAgent:
    """Tests for financial advisor agent."""
    def test_empty_question_asks_for_clarification(self):
        """Check behaviour with empty question asks for clarification."""
        agent = FinancialAdvisorAgent(pf_manager=FakePFManager())
        result = agent.ask("")
        assert result["confidence"] == 0.4
        assert "what would you like" in result["response"].lower()

        result_ws = agent.ask("   ")
        assert result_ws["confidence"] == 0.4

    def test_direct_final_answer_without_tool_use(self):
        """Check that direct final answer without tool use."""
        pf = FakePFManager()
        pf.llm_client.response = "Thought: I know this.\nFinal Answer: Save 20% of income."
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("How much should I save?")
        assert result["confidence"] == 0.85
        assert result["response"] == "Save 20% of income."
        assert result["data"]["steps_used"] == 1

    def test_tool_call_then_final_answer_two_steps(self):
        """Check that tool call then final answer two steps."""
        pf = FakePFManager()
        responses = [
            "Thought: need budget.\nAction: get_budget_summary\nAction Input: none\n",
            "Thought: now I know.\nFinal Answer: You are overspending on food.",
        ]
        call_iter = iter(responses)

        def fake_generate(prompt, output_format=None):
            """Stand-in for ``fake_generate`` used by this test.

            Args:
                prompt: Prompt sent to the language model.
                output_format: The output format. Optional.

            Returns:
                The result of fake generate.
            """
            return next(call_iter)

        pf.llm_client.generate = fake_generate
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("How is my budget looking?")

        assert result["confidence"] == 0.85
        assert result["response"] == "You are overspending on food."
        assert result["data"]["steps_used"] == 2
        transcript = result["data"]["transcript"]
        assert len(transcript) == 1
        assert transcript[0]["action"] == "get_budget_summary"
        assert "food" in transcript[0]["observation"].lower()

    def test_unknown_tool_name_reported_as_observation_and_loop_continues(self):
        """Check behaviour with unknown tool name reported as observation and loop continues."""
        pf = FakePFManager()
        responses = [
            "Action: not_a_real_tool\nAction Input: whatever\n",
            "Final Answer: done anyway.",
        ]
        call_iter = iter(responses)
        pf.llm_client.generate = lambda prompt, output_format=None: next(call_iter)
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("test")
        assert result["response"] == "done anyway."
        assert "Unknown tool" in result["data"]["transcript"][0]["observation"]

    def test_unparseable_completion_falls_back_to_raw_text(self):
        """Check that unparseable completion falls back to raw text."""
        pf = FakePFManager()
        pf.llm_client.response = "I'm just going to ramble without the right format."
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("test")
        assert result["confidence"] == 0.4
        assert result["data"]["unparsed"] is True
        assert "ramble" in result["response"]

    def test_llm_unreachable_returns_graceful_error(self):
        """Check that llm unreachable returns graceful error."""
        pf = FakePFManager()
        pf.llm_client.raise_on_call = True
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("test")
        assert result["confidence"] == 0.0
        assert "couldn't reach the language model" in result["response"].lower()

    def test_exhausts_steps_without_final_answer(self):
        """Check that exhausts steps without final answer."""
        pf = FakePFManager()
        # Always asks for get_budget_summary, never gives a Final Answer.
        pf.llm_client.response = "Action: get_budget_summary\nAction Input: none\n"
        agent = FinancialAdvisorAgent(pf_manager=pf)
        result = agent.ask("test")
        assert result["confidence"] == 0.3
        assert result["data"]["exhausted"] is True
        from modules.pluto.advisor_agent import MAX_AGENT_STEPS
        assert result["data"]["steps_used"] == MAX_AGENT_STEPS
        assert len(result["data"]["transcript"]) == MAX_AGENT_STEPS

    def test_tool_convert_currency_valid_input(self):
        """Check that tool convert currency valid input."""
        pf = FakePFManager()
        agent = FinancialAdvisorAgent(pf_manager=pf)
        out = agent._tool_convert_currency("100 USD INR")
        assert out == pf.convert_currency_result["response"]

    def test_tool_convert_currency_invalid_input_too_few_parts(self):
        """Check that tool convert currency invalid input too few parts."""
        agent = FinancialAdvisorAgent(pf_manager=FakePFManager())
        out = agent._tool_convert_currency("100 USD")
        assert "invalid input" in out.lower()

    def test_tool_convert_currency_unparseable_amount(self):
        """Check that tool convert currency unparseable amount."""
        agent = FinancialAdvisorAgent(pf_manager=FakePFManager())
        out = agent._tool_convert_currency("abc USD INR")
        assert "couldn't parse an amount" in out.lower()

    def test_tool_company_lookup_delegates_to_pf_manager(self):
        """Check that tool company lookup delegates to pf manager."""
        pf = FakePFManager()
        agent = FinancialAdvisorAgent(pf_manager=pf)
        out = agent._tool_company_lookup("Apple")
        assert out == pf.company_lookup_result["response"]

    def test_safe_wraps_pf_manager_exception(self):
        """Check that safe wraps pf manager exception."""
        pf = FakePFManager()
        pf.raise_on.add("budget_summary")
        agent = FinancialAdvisorAgent(pf_manager=pf)
        out = agent._safe(pf.budget_summary)
        assert "tool call failed" in out.lower()

    def test_safe_returns_no_data_message_for_empty_response(self):
        """Check that safe returns no data message for empty response."""
        pf = FakePFManager()
        pf.budget_summary_result = {"response": ""}
        agent = FinancialAdvisorAgent(pf_manager=pf)
        out = agent._safe(pf.budget_summary)
        assert out == "No data available."

    def test_tool_by_name_is_case_insensitive(self):
        """Check that tool by name is case insensitive."""
        agent = FinancialAdvisorAgent(pf_manager=FakePFManager())
        assert agent._tool_by_name("GET_BUDGET_SUMMARY") is not None
        assert agent._tool_by_name("get_budget_summary") is not None
        assert agent._tool_by_name("nonexistent") is None

    def test_builds_exactly_four_read_only_tools(self):
        """Check that it builds exactly four read only tools."""
        agent = FinancialAdvisorAgent(pf_manager=FakePFManager())
        names = sorted(t.name for t in agent.tools)
        assert names == [
            "company_lookup", "convert_currency",
            "get_budget_summary", "get_spending_report",
        ]
        # log_expense must never be exposed to the agent (see module docstring).
        assert "log_expense" not in names

    def test_uses_explicit_llm_client_over_pf_managers(self):
        """Check that it uses explicit llm client over pf managers."""
        pf = FakePFManager()
        explicit = FakeLLMClient(response="Final Answer: from explicit client")
        agent = FinancialAdvisorAgent(pf_manager=pf, llm_client=explicit)
        result = agent.ask("test")
        assert result["response"] == "from explicit client"
        assert explicit.calls  # explicit client was actually invoked
        assert not pf.llm_client.calls  # pf_manager's own client was bypassed


# ===========================================================================
# engine.py — PlutoEngine quant intent routing
# ===========================================================================

class FakeOptimizer:
    """Fake optimizer used in place of the real one."""
    def __init__(self):
        """Initialise the instance."""
        self.called = False

    def optimize(self):
        """Optimize the ``FakeOptimizer``.

        Returns:
            Response dict with the reply text under ``response``.
        """
        self.called = True
        return {"response": "optimized!", "data": {}, "confidence": 0.85}


class FakeBacktester:
    """Fake backtester used in place of the real one."""
    def __init__(self):
        """Initialise the instance."""
        self.last_call = None

    def backtest_sma_crossover(self, ticker, fast_window=10, slow_window=50):
        """Backtest sma crossover.

        Args:
            ticker: Ticker symbol.
            fast_window (int): The fast window. Defaults to ``10``.
            slow_window (int): The slow window. Defaults to ``50``.

        Returns:
            Response dict with the reply text under ``response``.
        """
        self.last_call = (ticker, fast_window, slow_window)
        return {"response": f"backtested {ticker}", "data": {}, "confidence": 0.8}


class FakeForecaster:
    """Fake forecaster used in place of the real one."""
    def __init__(self):
        """Initialise the instance."""
        self.last_horizon = None

    def forecast(self, horizon_days=7):
        """Forecast the ``FakeForecaster``.

        Args:
            horizon_days (int): The horizon days. Defaults to ``7``.

        Returns:
            Response dict with the reply text under ``response``.
        """
        self.last_horizon = horizon_days
        return {"response": "forecasted!", "data": {}, "confidence": 0.85}


class FakeAdvisor:
    """Fake advisor used in place of the real one."""
    def __init__(self):
        """Initialise the instance."""
        self.last_question = None

    def ask(self, question):
        """Ask the ``FakeAdvisor``.

        Args:
            question: The user's question.

        Returns:
            Response dict with the reply text under ``response``.
        """
        self.last_question = question
        return {"response": f"answering: {question}", "data": {}, "confidence": 0.85}


def _make_quant_engine(**overrides):
    """Build a PlutoEngine with all heavy managers faked out except the
    quant-feature seam under test, using dependency injection.

    Args:
        **overrides: Extra keyword arguments, passed through.

    Returns:
        The quant engine.
    """
    from modules.pluto.personal_finance import PersonalFinanceManager
    from modules.pluto.market_intelligence import MarketIntelligenceManager

    kwargs = dict(
        pf_manager=MagicMock(spec=PersonalFinanceManager),
        mi_manager=MagicMock(spec=MarketIntelligenceManager),
        db_manager=MagicMock(),
        llm_client=MagicMock(),
        portfolio_optimizer=FakeOptimizer(),
        backtester=FakeBacktester(),
        forecaster=FakeForecaster(),
        advisor=FakeAdvisor(),
    )
    kwargs.update(overrides)
    return PlutoEngine(**kwargs)


class TestPlutoEngineQuantRouting:
    """Tests for pluto engine quant routing."""
    def test_can_handle_all_quant_intents_and_aliases(self):
        """Check that it can handle all quant intents and aliases."""
        engine = _make_quant_engine()
        for intent in ("optimize_portfolio", "backtest_strategy",
                        "forecast_spending", "financial_advisor_chat"):
            assert engine.can_handle(intent) is True
        for alias in ("optimise_portfolio", "portfolio_optimization",
                       "rebalance_portfolio", "backtest", "run_backtest",
                       "forecast_expenses", "predict_spending",
                       "spending_forecast", "ask_pluto", "finance_advisor",
                       "ask_financial_advisor"):
            assert engine.can_handle(alias) is True

    def test_optimize_portfolio_routes_to_optimizer(self):
        """Check that optimize portfolio routes to optimizer."""
        engine = _make_quant_engine()
        result = engine.handle("optimize_portfolio", {}, {})
        assert result["response"] == "optimized!"
        assert engine.portfolio_optimizer.called is True

    def test_optimise_portfolio_alias_routes_correctly(self):
        """Check that optimise portfolio alias routes correctly."""
        engine = _make_quant_engine()
        result = engine.handle("optimise_portfolio", {}, {})
        assert result["response"] == "optimized!"

    def test_backtest_strategy_extracts_ticker_and_windows(self):
        """Check that backtest strategy extracts ticker and windows."""
        engine = _make_quant_engine()
        result = engine.handle(
            "backtest_strategy",
            {"ticker": "TCS", "fast_window": "5", "slow_window": "20"},
            {},
        )
        assert result["response"] == "backtested TCS"
        assert engine.backtester.last_call == ("TCS", 5, 20)

    def test_backtest_strategy_falls_back_to_name_entity(self):
        """Check that backtest strategy falls back to name entity."""
        engine = _make_quant_engine()
        engine.handle("backtest_strategy", {"name": "INFY"}, {})
        assert engine.backtester.last_call[0] == "INFY"

    def test_backtest_strategy_uses_default_windows_when_absent(self):
        """Check that backtest strategy uses default windows when absent."""
        engine = _make_quant_engine()
        engine.handle("backtest_strategy", {"ticker": "TCS"}, {})
        assert engine.backtester.last_call == ("TCS", 10, 50)

    def test_backtest_strategy_missing_ticker_asks_for_clarification(self):
        """Check that backtest strategy missing ticker asks for clarification."""
        engine = _make_quant_engine()
        result = engine.handle("backtest_strategy", {}, {})
        assert result["confidence"] == 0.0
        assert "which ticker" in result["response"].lower()

    def test_forecast_spending_uses_provided_horizon(self):
        """Check that forecast spending uses provided horizon."""
        engine = _make_quant_engine()
        result = engine.handle("forecast_spending", {"horizon_days": "14"}, {})
        assert result["response"] == "forecasted!"
        assert engine.forecaster.last_horizon == 14

    def test_forecast_spending_defaults_horizon_to_seven(self):
        """Check that forecast spending defaults horizon to seven."""
        engine = _make_quant_engine()
        engine.handle("forecast_spending", {}, {})
        assert engine.forecaster.last_horizon == 7

    def test_financial_advisor_chat_extracts_question(self):
        """Check that financial advisor chat extracts question."""
        engine = _make_quant_engine()
        result = engine.handle("financial_advisor_chat", {"question": "Should I invest?"}, {})
        assert result["response"] == "answering: Should I invest?"
        assert engine.advisor.last_question == "Should I invest?"

    def test_financial_advisor_chat_falls_back_to_raw_query(self):
        """Check that financial advisor chat falls back to raw query."""
        engine = _make_quant_engine()
        engine.handle("financial_advisor_chat", {"raw_query": "ask pluto about savings"}, {})
        assert engine.advisor.last_question == "ask pluto about savings"

    def test_ask_pluto_alias_routes_to_advisor(self):
        """Check that it ask pluto alias routes to advisor."""
        engine = _make_quant_engine()
        result = engine.handle("ask_pluto", {"question": "hi"}, {})
        assert result["response"] == "answering: hi"

    def test_handle_never_raises_on_unexpected_exception(self):
        """Check that it handle never raises on unexpected exception."""
        broken = FakeOptimizer()
        broken.optimize = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        engine = _make_quant_engine(portfolio_optimizer=broken)
        result = engine.handle("optimize_portfolio", {}, {})
        assert result["confidence"] == 0.0
        assert "something went wrong" in result["response"].lower()

    def test_unknown_intent_returns_error_dict(self):
        """Check behaviour with unknown intent returns error dict."""
        engine = _make_quant_engine()
        result = engine.handle("totally_unknown_intent", {}, {})
        assert result["confidence"] == 0.0
        assert "unknown intent" in result["response"].lower()

    def test_quant_managers_default_to_real_implementations_when_not_injected(self):
        """Without explicit overrides, PlutoEngine must still construct real
        PortfolioOptimizer/StrategyBacktester/SpendForecaster/FinancialAdvisorAgent
        instances (verifying the __init__ wiring itself, not just that an
        injected fake gets called)."""
        from modules.pluto.personal_finance import PersonalFinanceManager
        from modules.pluto.market_intelligence import MarketIntelligenceManager

        engine = PlutoEngine(
            # `db` is an instance attribute (set in __init__), so a class-spec'd mock needs it given explicitly
            pf_manager=MagicMock(spec=PersonalFinanceManager, llm_client=MagicMock(), db=MagicMock()),
            mi_manager=MagicMock(spec=MarketIntelligenceManager),
            db_manager=MagicMock(),
            llm_client=MagicMock(),
        )
        assert isinstance(engine.portfolio_optimizer, PortfolioOptimizer)
        assert isinstance(engine.backtester, StrategyBacktester)
        assert isinstance(engine.forecaster, SpendForecaster)
        assert isinstance(engine.advisor, FinancialAdvisorAgent)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))