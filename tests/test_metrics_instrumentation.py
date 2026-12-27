# tests/test_metrics_instrumentation.py
"""core.metrics.instrument_orchestrator_class on a small stand-in orchestrator, so the wrapper's rules are pinned
independently of HestiaOrchestrator (tests/test_metrics.py covers the real one)."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.metrics import METRICS, instrument_orchestrator_class


class FakeOrch:
    """Fails the call when intent == 'fail'; 'boom' raises. A breaker opens after 3 failures and then skips the module."""

    def __init__(self):
        """Initialise the instance."""
        self.failures = 0
        self.calls = 0

    @property
    def circuit_breaker_status(self):
        """The circuit breaker status.

        Returns:
            The circuit breaker status.
        """
        return {"pluto": {"state": "open" if self.failures >= 3 else "closed", "total_failures": self.failures}}

    def _dispatch_primary(self, primary_name, intent, raw_intent=None, entities=None, context=None, raw_query="", nlu_result=None):
        """Handle the ``dispatch_primary`` request.

        Args:
            primary_name: The primary name.
            intent: Intent name.
            raw_intent: The raw intent. Optional.
            entities: Entities the NLU extracted for this request. Optional.
            context: Conversation context (recent turns, user details and similar). Optional.
            raw_query (str): The raw query. Defaults to ``''``.
            nlu_result: The nlu result. Optional.

        Returns:
            Response dict with the reply text under ``response``.

        Raises:
            RuntimeError: If ``intent == 'boom'``.
        """
        if self.failures >= 3:
            return {"response": "skipped", "confidence": 0.0}
        self.calls += 1
        if intent == "boom":
            raise RuntimeError("module crashed")
        if intent == "fail":
            self.failures += 1
            return {"response": "sorry", "confidence": 0.0}
        return {"response": "ok", "confidence": 0.9}


instrument_orchestrator_class(FakeOrch)


@pytest.fixture(autouse=True)
def clean():
    """Provide clean for the tests.

    Yields:
        The prepared clean.
    """
    METRICS.reset()
    yield
    METRICS.reset()


def test_success_is_counted():
    """Check that success is counted."""
    FakeOrch()._dispatch_primary(primary_name="pluto", intent="net_worth")
    r = METRICS.snapshot()["modules"]["pluto"]
    assert (r["calls"], r["errors"]) == (1, 0) and "pluto.net_worth" in METRICS.snapshot()["intents"]


def test_positional_arguments_work_too():
    """Check that positional arguments work too."""
    FakeOrch()._dispatch_primary("pluto", "net_worth")
    assert METRICS.snapshot()["intents"]["pluto.net_worth"]["calls"] == 1


def test_a_handled_failure_is_an_error_via_the_breaker_count():
    """Check that a handled failure is an error via the breaker count."""
    FakeOrch()._dispatch_primary(primary_name="pluto", intent="fail")
    assert METRICS.snapshot()["modules"]["pluto"]["errors"] == 1


def test_an_exception_is_an_error_and_still_propagates():
    """Check that an exception is an error and still propagates."""
    with pytest.raises(RuntimeError):
        FakeOrch()._dispatch_primary(primary_name="pluto", intent="boom")
    assert METRICS.snapshot()["modules"]["pluto"]["errors"] == 1


def test_open_breaker_is_rejected_not_a_call():
    """Check that it open breaker is rejected not a call."""
    o = FakeOrch()
    for _ in range(5):
        o._dispatch_primary(primary_name="pluto", intent="fail")
    r = METRICS.snapshot()["modules"]["pluto"]
    assert r["calls"] == 3 and r["errors"] == 3 and r["rejected"] == 2


def test_the_result_is_returned_unchanged():
    """Check that the result is returned unchanged."""
    assert FakeOrch()._dispatch_primary(primary_name="pluto", intent="x") == {"response": "ok", "confidence": 0.9}


def test_instrumenting_twice_does_not_double_count():
    """Check that instrumenting twice does not double count."""
    instrument_orchestrator_class(FakeOrch)
    FakeOrch()._dispatch_primary(primary_name="pluto", intent="x")
    assert METRICS.snapshot()["modules"]["pluto"]["calls"] == 1


def test_a_class_without_the_method_is_left_alone():
    """Check that a class without the method is left alone."""
    class Other:
        """Other."""
        pass
    assert instrument_orchestrator_class(Other) is Other and not hasattr(Other, "_dispatch_primary")


def test_metrics_failure_never_reaches_the_caller(monkeypatch):
    """Check that metrics failure never reaches the caller.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(METRICS, "record", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    assert FakeOrch()._dispatch_primary(primary_name="pluto", intent="x")["response"] == "ok"


# ---------------------------------------------------------------------------
# History on disk (core.metrics.persist / load_history / history_report) and the heartbeat hook
# ---------------------------------------------------------------------------

from datetime import datetime, timedelta  # noqa: E402

from core.metrics import ModuleMetrics, history_report, load_history  # noqa: E402


def test_persist_writes_one_line_per_call_and_skips_when_idle(tmp_path):
    """Check that persist writes one line per call and skips when idle.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    m = ModuleMetrics()
    assert m.persist(tmp_path) is None and not list(tmp_path.iterdir())
    m.record("pluto", "x", True, 12)
    now = datetime(2026, 12, 15, 10)
    p = m.persist(tmp_path, now=now)
    m.persist(tmp_path, now=now + timedelta(hours=1))
    assert p.name == "metrics-2026-12-15.jsonl" and len(p.read_text(encoding="utf-8").splitlines()) == 2


def test_old_day_files_are_deleted(tmp_path):
    """Check that old day files are deleted.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    m = ModuleMetrics()
    m.record("pluto", "x", True, 1)
    (tmp_path / "metrics-2026-01-01.jsonl").write_text("{}\n", encoding="utf-8")
    m.persist(tmp_path, now=datetime(2026, 12, 15), keep_days=30)
    assert not (tmp_path / "metrics-2026-01-01.jsonl").exists()


def test_history_takes_the_fullest_line_of_each_day_and_reports(tmp_path):
    """Check that history takes the fullest line of each day and reports.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    m = ModuleMetrics()
    day = datetime(2026, 12, 14, 9)
    for i in range(3):
        m.record("pluto", "x", i != 1, 20)
        m.persist(tmp_path, now=day + timedelta(hours=i))
    m.reset()                                                  # a restart: counters start again
    m.record("hermes", "y", True, 5)
    m.persist(tmp_path, now=day + timedelta(hours=5))
    (tmp_path / "metrics-2026-12-14.jsonl").open("a", encoding="utf-8").write("not json\n")
    hist = load_history(tmp_path, days=7, now=datetime(2026, 12, 15))
    assert hist["2026-12-14"]["modules"]["pluto"]["calls"] == 3
    text = history_report(tmp_path, days=7, now=datetime(2026, 12, 15))
    assert "pluto" in text and "3/1/20" in text
    assert "no metrics recorded" in history_report(tmp_path / "empty", days=3)


def test_persist_never_raises(tmp_path):
    """Check that persist never raises.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    m = ModuleMetrics()
    m.record("a", "x", True, 1)
    target = tmp_path / "file"
    target.write_text("x", encoding="utf-8")                                     # a file where a folder should be
    assert m.persist(target) is None


def test_heartbeat_persists_when_given_a_folder(tmp_path):
    """Check that heartbeat persists when given a folder.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    from core.heartbeat import HestiaHeartbeat
    METRICS.record("pluto", "x", True, 3)
    HestiaHeartbeat(metrics_dir=tmp_path)._maybe_log_metrics()
    assert list(tmp_path.glob("metrics-*.jsonl"))
    HestiaHeartbeat()._maybe_log_metrics()                    # no folder: memory only, no error


def test_cli(tmp_path, capsys):
    """Test cli.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    from core import metrics
    assert metrics.main(["report", "--dir", str(tmp_path), "--days", "3"]) == 0
    assert "no metrics recorded" in capsys.readouterr().out
