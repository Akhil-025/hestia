# tests/test_metrics.py
"""core/metrics.py: per-module call, error and latency counters, their hook in the orchestrator, the heartbeat's hourly log line
and the "performance" row of the status report."""
from __future__ import annotations

import logging
import os
import sys
import threading
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from core.metrics import METRICS, MAX_INTENT_KEYS, ModuleMetrics, OTHER


@pytest.fixture
def m():
    """Provide m for the tests.

    Returns:
        The m.
    """
    return ModuleMetrics(clock=iter(range(1000, 100000)).__next__)


class TestRecording:
    """Tests for recording."""
    def test_counts_errors_and_latency(self, m):
        """Check that it counts errors and latency.

        Args:
            m: The m.
        """
        for ms in (10, 20, 30, 40, 100):
            m.record("pluto", "pluto_net_worth", True, ms)
        m.record("pluto", "pluto_net_worth", False, 200)
        r = m.snapshot()["modules"]["pluto"]
        assert (r["calls"], r["errors"], r["rejected"]) == (6, 1, 0)
        assert r["error_rate"] == pytest.approx(1 / 6, abs=1e-3) and r["max_ms"] == 200 and r["mean_ms"] == pytest.approx(66.7, abs=0.05)
        assert r["last_error_intent"] == "pluto_net_worth"

    def test_percentiles_on_known_data(self, m):
        """Test percentiles on known data.

        Args:
            m: The m.
        """
        for ms in range(1, 101):
            m.record("a", "x", True, ms)
        r = m.snapshot()["modules"]["a"]
        assert r["p50_ms"] in (50.0, 51.0) and r["p95_ms"] in (95.0, 96.0) and r["max_ms"] == 100

    def test_modules_and_intents_are_kept_separately(self, m):
        """Check that modules and intents are kept separately.

        Args:
            m: The m.
        """
        m.record("pluto", "i1", True, 5); m.record("pluto", "i2", False, 7); m.record("hermes", "i1", True, 9)
        s = m.snapshot()
        assert s["modules"]["pluto"]["calls"] == 2 and s["modules"]["hermes"]["calls"] == 1
        assert s["intents"]["pluto.i1"]["calls"] == 1 and s["intents"]["pluto.i2"]["errors"] == 1 and s["intents"]["hermes.i1"]["calls"] == 1
        assert s["total_calls"] == 3 and s["total_errors"] == 1

    @pytest.mark.parametrize("bad", [float("nan"), -5, "x", None])
    def test_garbage_latencies_never_raise_and_never_poison_the_numbers(self, m, bad):
        """Check that garbage latencies never raise and never poison the numbers.

        Args:
            m: The m.
            bad: The bad.
        """
        m.record("a", "x", True, bad)
        m.record("a", "x", True, 10)
        r = m.snapshot()["modules"]["a"]
        assert r["calls"] in (1, 2) and r["max_ms"] <= 10 and r["mean_ms"] == r["mean_ms"]

    def test_odd_names_are_tolerated(self, m):
        """Check that odd names are tolerated.

        Args:
            m: The m.
        """
        m.record(None, None, True, 1)
        m.record("", "x" * 1000, True, 1)
        s = m.snapshot()
        assert "?" in s["modules"] and any(len(k) < 120 for k in s["intents"])

    def test_the_sample_window_is_bounded(self):
        """Check that the sample window is bounded."""
        mm = ModuleMetrics(max_samples=50)
        for i in range(500):
            mm.record("a", "x", True, i)
        r = mm.snapshot()["modules"]["a"]
        assert r["calls"] == 500 and r["p50_ms"] > 400              # only the latest samples feed the percentiles

    def test_the_intent_table_cannot_grow_without_bound(self, m):
        """Check that the intent table cannot grow without bound.

        Args:
            m: The m.
        """
        for i in range(MAX_INTENT_KEYS + 500):
            m.record("a", f"weird_{i}", True, 1)
        s = m.snapshot()
        assert len(s["intents"]) <= MAX_INTENT_KEYS + 1 and f"a.{OTHER}" in s["intents"]
        assert s["modules"]["a"]["calls"] == MAX_INTENT_KEYS + 500       # module totals stay exact

    def test_rejected_calls_are_counted_apart(self, m):
        """Check that rejected calls are counted apart.

        Args:
            m: The m.
        """
        m.record_rejected("pluto", "x"); m.record_rejected("pluto")
        r = m.snapshot()["modules"]["pluto"]
        assert r["rejected"] == 2 and r["calls"] == 0

    def test_thread_safety(self):
        """Test thread safety."""
        mm = ModuleMetrics()

        def work():
            """Stand-in for ``work`` used by this test."""
            for _ in range(1000):
                mm.record("a", "x", True, 1)
                mm.record("a", "y", False, 2)

        ts = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        r = mm.snapshot()["modules"]["a"]
        assert r["calls"] == 16000 and r["errors"] == 8000

    def test_snapshot_is_a_copy(self, m):
        """Check that snapshot is a copy.

        Args:
            m: The m.
        """
        m.record("a", "x", True, 1)
        s = m.snapshot()
        s["modules"]["a"]["calls"] = 999
        assert m.snapshot()["modules"]["a"]["calls"] == 1

    def test_reset(self, m):
        """Check that it reset.

        Args:
            m: The m.
        """
        m.record("a", "x", True, 1); m.record_rejected("a")
        m.reset()
        assert m.snapshot()["total_calls"] == 0 and m.snapshot()["modules"] == {}


class TestReading:
    """Tests for reading."""
    def test_slowest_and_most_errors(self, m):
        """Test slowest and most errors.

        Args:
            m: The m.
        """
        for _ in range(5):
            m.record("a", "fast", True, 5); m.record("a", "slow", True, 900)
        m.record("a", "rare_slow", True, 5000)                   # only one call: ignored by min_calls
        for _ in range(3):
            m.record("b", "broken", False, 1)
        m.record("b", "flaky", False, 1)
        assert [k for k, _ in m.slowest(2)] == ["a.slow", "a.fast"]
        assert [k for k, _ in m.most_errors()] == ["b.broken", "b.flaky"]

    def test_problems_need_enough_calls_to_judge(self, m):
        """Check that problems need enough calls to judge.

        Args:
            m: The m.
        """
        for _ in range(5):
            m.record("a", "x", False, 1)
        assert m.problems() == []                                  # 5 failures in 5 calls, but too few to call it
        for _ in range(5):
            m.record("a", "x", False, 1)
        assert "a failed 10 of 10 calls (100%)" in m.problems()

    def test_a_healthy_module_has_no_problems(self, m):
        """Check that a healthy module has no problems.

        Args:
            m: The m.
        """
        for _ in range(50):
            m.record("a", "x", True, 20)
        m.record("a", "x", False, 20)
        assert m.problems() == []

    def test_slow_module_and_breaker_skips_are_reported(self, m):
        """Check that slow module and breaker skips are reported.

        Args:
            m: The m.
        """
        for _ in range(6):
            m.record("a", "x", True, 9000)
        m.record_rejected("b")
        p = m.problems()
        assert any("a is slow" in x and "9.0 s" in x for x in p) and any("b was skipped 1 time(s)" in x for x in p)

    def test_summary(self, m):
        """Test summary.

        Args:
            m: The m.
        """
        assert m.summary() == "no module calls recorded yet"
        for _ in range(3):
            m.record("pluto", "x", True, 10)
        m.record("hermes", "y", False, 30)
        text = m.summary()
        assert text.startswith("4 calls, 1 errors") and "pluto 3 calls" in text and "hermes 1 calls, 1 errors" in text


# ------------------------------------------------------------ orchestrator integration

class TestOrchestratorHook:
    """Tests for orchestrator hook."""
    @pytest.fixture(autouse=True)
    def clean(self):
        """Provide clean for the tests.

        Yields:
            The prepared clean.
        """
        METRICS.reset()
        yield
        METRICS.reset()

    def _setup(self):
        """Setup the ``TestOrchestratorHook``.

        Returns:
            The result of setup.
        """
        from test_module_events import Publisher, _orch
        o, bus = _orch()
        o.register(Publisher())
        return o

    def test_a_successful_call_is_recorded(self):
        """Check that a successful call is recorded."""
        from test_module_events import _dispatch
        o = self._setup()
        _dispatch(o, "pluto", "log")
        r = METRICS.snapshot()["modules"]["pluto"]
        assert r["calls"] == 1 and r["errors"] == 0 and r["max_ms"] >= 0

    def test_a_failing_call_is_recorded_as_an_error(self):
        """Check that a failing call is recorded as an error."""
        from test_module_events import _dispatch
        o = self._setup()
        _dispatch(o, "pluto", "fail")
        s = METRICS.snapshot()
        assert s["modules"]["pluto"]["errors"] == 1 and s["intents"]["pluto.fail"]["errors"] == 1

    def test_calls_are_recorded_even_with_no_event_bus_attached(self):
        """Check that it calls are recorded even with no event bus attached."""
        from modules.hestia.orchestrator import HestiaOrchestrator
        from test_module_events import Publisher, _dispatch
        o = HestiaOrchestrator()
        o.register(Publisher())
        assert o._events is None
        _dispatch(o, "pluto", "fail")
        assert METRICS.snapshot()["modules"]["pluto"]["calls"] == 1

    def test_an_open_breaker_is_counted_as_rejected(self):
        """Check that an open breaker is counted as rejected."""
        from test_module_events import _dispatch
        o = self._setup()
        for _ in range(4):
            _dispatch(o, "pluto", "fail")
        r = METRICS.snapshot()["modules"]["pluto"]
        assert r["calls"] == 3 and r["rejected"] >= 1                 # the breaker opens after 3 failures

    def test_a_metrics_failure_cannot_break_dispatch(self):
        """Check that a metrics failure cannot break dispatch."""
        from test_module_events import _dispatch
        o = self._setup()
        with patch("modules.hestia.orchestrator.METRICS.record", side_effect=RuntimeError("x")):
            try:
                r = _dispatch(o, "pluto", "log")
            except RuntimeError:
                pytest.fail("metrics errors must not reach the caller")
        assert r is not None


# ------------------------------------------------------------ heartbeat and status

class TestHeartbeatAndStatus:
    """Tests for heartbeat and status."""
    @pytest.fixture(autouse=True)
    def clean(self):
        """Provide clean for the tests.

        Yields:
            The prepared clean.
        """
        METRICS.reset()
        yield
        METRICS.reset()

    def _hb(self):
        """Return the hb.

        Returns:
            The hb.
        """
        from core.heartbeat import HestiaHeartbeat
        return HestiaHeartbeat()

    def test_logs_one_line_at_most_once_an_hour(self, caplog):
        """Check that it logs one line at most once an hour.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        METRICS.record("pluto", "x", True, 12)
        hb = self._hb()
        with caplog.at_level(logging.INFO, logger="core.heartbeat"):
            hb._maybe_log_metrics(); hb._maybe_log_metrics(); hb._maybe_log_metrics()
        lines = [r for r in caplog.records if "module metrics:" in r.getMessage()]
        assert len(lines) == 1 and "pluto 1 calls" in lines[0].getMessage()

    def test_stays_silent_when_nothing_happened(self, caplog):
        """Check that it stays silent when nothing happened.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        with caplog.at_level(logging.INFO, logger="core.heartbeat"):
            self._hb()._maybe_log_metrics()
        assert not [r for r in caplog.records if "module metrics" in r.getMessage()]

    def test_problems_are_logged_as_warnings(self, caplog):
        """Check that problems are logged as warnings.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        for _ in range(12):
            METRICS.record("pluto", "x", False, 5)
        with caplog.at_level(logging.INFO, logger="core.heartbeat"):
            self._hb()._maybe_log_metrics()
        assert any(r.levelno == logging.WARNING and "pluto failed 12 of 12" in r.getMessage() for r in caplog.records)

    def test_the_first_line_is_logged_even_just_after_boot(self, caplog):
        """monotonic() can be under an hour after a reboot; the first line must not wait for that.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        METRICS.record("pluto", "x", True, 1)
        hb = self._hb()
        assert hb._last_metrics_log is None
        with patch("time.monotonic", return_value=30.0), caplog.at_level(logging.INFO, logger="core.heartbeat"):
            hb._maybe_log_metrics()
        assert [r for r in caplog.records if "module metrics:" in r.getMessage()]

    def test_logs_again_after_an_hour(self, caplog):
        """Check that it logs again after an hour.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        METRICS.record("pluto", "x", True, 1)
        hb = self._hb()
        with caplog.at_level(logging.INFO, logger="core.heartbeat"):
            hb._maybe_log_metrics(every_seconds=0.0); hb._maybe_log_metrics(every_seconds=0.0)
        assert len([r for r in caplog.records if "module metrics:" in r.getMessage()]) == 2

    def test_a_failure_in_logging_never_escapes(self):
        """Check that a failure in logging never escapes."""
        with patch("core.metrics.METRICS.snapshot", side_effect=RuntimeError("x")):
            self._hb()._maybe_log_metrics()

    def test_the_tick_calls_it(self):
        """Check that the tick calls it."""
        import inspect
        from core import heartbeat
        assert "self._maybe_log_metrics()" in inspect.getsource(heartbeat.HestiaHeartbeat)

    def test_status_performance_row(self):
        """Test status performance row."""
        from core import status as S
        assert S.check_performance().state == S.INFO
        for _ in range(20):
            METRICS.record("pluto", "x", True, 10)
        assert S.check_performance().state == S.OK
        for _ in range(20):
            METRICS.record("hermes", "y", False, 10)
        c = S.check_performance()
        assert c.state == S.WARN and "hermes failed 20 of 20" in c.detail

    def test_performance_is_in_the_collected_checks(self, tmp_path):
        """Check that performance is in the collected checks.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core import status as S
        assert "performance" in {c.name for c in S.collect(tmp_path, probe_network=False)}
