"""API rate limiting, entity sanitising, JSON logs and retention, error-burst alerts
and the heartbeat's log pruning."""
import json
import logging
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ------------------------------------------------------------------ rate limiting

class TestRateLimiter:
    """Tests for rate limiter."""
    def test_bucket_allows_a_burst_then_refills(self):
        """Check that bucket allows a burst then refills."""
        from api import RateLimiter
        t = [0.0]
        rl = RateLimiter(3, clock=lambda: t[0])
        assert [rl.check("a") for _ in range(3)] == [0.0, 0.0, 0.0]
        wait = rl.check("a")
        assert wait == pytest.approx(20.0)              # one token per 20 s at 3/min
        assert rl.check("b") == 0.0                      # other clients are independent
        t[0] += 20.0
        assert rl.check("a") == 0.0

    def test_forgets_least_recent_clients(self):
        """Check that it forgets least recent clients."""
        from api import RateLimiter
        rl = RateLimiter(1, max_clients=2)
        for c in "abc":
            rl.check(c)
        assert list(rl._buckets) == ["b", "c"]

    def test_middleware_answers_429_with_retry_after(self):
        """Check that middleware answers 429 with retry after."""
        from fastapi.testclient import TestClient
        from api import create_app
        client = TestClient(create_app(rate_limit_per_minute=2))
        codes = [client.get("/health").status_code for _ in range(3)]
        assert codes[:2] == [200, 200] and codes[2] == 429
        r = client.get("/health")
        assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1

    def test_limit_off(self):
        """Check that it limit off."""
        from fastapi.testclient import TestClient
        from api import create_app
        client = TestClient(create_app(rate_limit_per_minute=0))
        assert all(client.get("/health").status_code == 200 for _ in range(10))

    def test_api_key_is_still_enforced(self):
        """Check that api key is still enforced."""
        from fastapi.testclient import TestClient
        from api import create_app
        app = create_app(api_key="s3cret", rate_limit_per_minute=0)
        client = TestClient(app, raise_server_exceptions=False)
        guarded = ["/sync/pull"]
        assert client.get(guarded[0]).status_code == 401
        assert client.get(guarded[0], headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get(guarded[0], headers={"X-API-Key": "s3cre"}).status_code == 401   # a prefix is not enough
        assert client.get(guarded[0], headers={"X-API-Key": "s3cret"}).status_code != 401


# ------------------------------------------------------------------ sanitising

class TestSanitising:
    """Tests for sanitising."""
    def test_control_characters_removed_newlines_kept(self):
        """Check that control characters removed newlines kept."""
        from core.entity_coerce import coerce_entities
        out = coerce_entities({"note": "a\x00b\x07c\n\td\r", "ids": ["x\x1b", 3], "_raw": "\x00", "n": 5})
        assert out == {"note": "abc\n\td\r", "ids": ["x", 3], "_raw": "\x00", "n": 5}

    def test_long_values_are_cut_with_a_warning(self, caplog):
        """Check that long values are cut with a warning.

        Args:
            caplog: Pytest fixture capturing log records.
        """
        from core.entity_coerce import MAX_TEXT_CHARS, coerce_entities
        with caplog.at_level(logging.WARNING, logger="core.entity_coerce"):
            out = coerce_entities({"content": "x" * (MAX_TEXT_CHARS + 10)})
        assert len(out["content"]) == MAX_TEXT_CHARS
        assert "keeping the first" in caplog.text

    def test_ordinary_unicode_is_untouched(self):
        """Check that ordinary unicode is untouched."""
        from core.entity_coerce import coerce_entities
        text = "₹500 at चाय wala 😊 — ok"
        assert coerce_entities({"note": text})["note"] == text


# ------------------------------------------------------------------ logging

class TestLogSetup:
    """Tests for log setup."""
    def _record(self, **extra):
        """Record the ``TestLogSetup``.

        Args:
            **extra: Extra keyword arguments, passed through.

        Returns:
            The result of record.
        """
        rec = logging.LogRecord("hestia.test", logging.ERROR, __file__, 1, "hello %s", ("world",), None)
        rec.request_id = "abc123"
        for k, v in extra.items():
            setattr(rec, k, v)
        return rec

    def test_json_formatter(self):
        """Test json formatter."""
        from core.log_setup import JsonFormatter
        out = json.loads(JsonFormatter().format(self._record(hestia_module="pluto")))
        assert out["msg"] == "hello world" and out["req"] == "abc123" and out["level"] == "ERROR"
        assert out["hestia_module"] == "pluto" and out["ts"].endswith("+00:00")

    def test_json_formatter_includes_exceptions(self):
        """Check that json formatter includes exceptions."""
        from core.log_setup import JsonFormatter
        try:
            raise ValueError("boom")
        except ValueError:
            rec = self._record()
            rec.exc_info = sys.exc_info()
        assert "ValueError: boom" in json.loads(JsonFormatter().format(rec))["exc"]

    def test_env_selects_format_and_file(self, tmp_path):
        """Check that env selects format and file.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core import log_setup
        assert isinstance(log_setup.formatter_from_env({"HESTIA_LOG_FORMAT": "JSON"}), log_setup.JsonFormatter)
        assert not isinstance(log_setup.formatter_from_env({}), log_setup.JsonFormatter)
        assert log_setup.file_handler_from_env({}) is None
        h = log_setup.file_handler_from_env({"HESTIA_LOG_FILE": "logs/x.log", "HESTIA_LOG_MAX_MB": "2"}, root=tmp_path)
        try:
            assert h.maxBytes == 2 * 2**20 and Path(h.baseFilename) == tmp_path / "logs" / "x.log"
        finally:
            h.close()

    def test_apply_adds_the_file_handler_once(self, tmp_path):
        """Check that it apply adds the file handler once.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core import log_setup
        root_logger = logging.getLogger()
        before = list(root_logger.handlers)
        try:
            env = {"HESTIA_LOG_FILE": str(tmp_path / "h.log")}
            log_setup.apply(env)
            log_setup.apply(env)
            added = [h for h in root_logger.handlers if h not in before]
            assert len(added) == 1
        finally:
            for h in [h for h in root_logger.handlers if h not in before]:
                root_logger.removeHandler(h)
                h.close()

    def test_prune_keeps_recent_and_the_newest_few(self, tmp_path):
        """Check that prune keeps recent and the newest few.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core.log_setup import prune_logs
        now = time.time()
        for i in range(6):
            p = tmp_path / f"test_run_2026010{i}.log"
            p.write_text("x", encoding="utf-8")
            os.utime(p, (now - (40 + i) * 86400,) * 2)
        fresh = tmp_path / "hestia.log"
        fresh.write_text("x", encoding="utf-8")
        sub = tmp_path / "keep_dir"
        sub.mkdir()
        assert len(prune_logs(tmp_path, keep_days=30, keep_min=3, dry_run=True)) == 3
        gone = prune_logs(tmp_path, keep_days=30, keep_min=3)
        assert len(gone) == 3 and fresh.exists() and sub.exists()
        assert len(list(tmp_path.glob("test_run_*"))) == 3
        assert prune_logs(tmp_path / "missing", 30) == [] and prune_logs(tmp_path, 0) == []

    def test_heartbeat_prunes_once_a_day(self, tmp_path, monkeypatch):
        """Check that heartbeat prunes once a day.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from core import heartbeat as hb, log_setup
        calls = []
        monkeypatch.setattr(log_setup, "prune_logs", lambda d, keep_days: calls.append((d, keep_days)) or [])
        h = hb.HestiaHeartbeat(logs_dir=tmp_path, log_retention_days=14)
        h._maybe_prune_logs()
        h._maybe_prune_logs()
        assert calls == [(tmp_path, 14)]
        off = hb.HestiaHeartbeat(logs_dir=None)
        off._maybe_prune_logs()
        assert len(calls) == 1


# ------------------------------------------------------------------ error-burst alerts

class TestErrorBursts:
    """Tests for error bursts."""
    def _metrics(self):
        """Return the metrics.

        Returns:
            The metrics.
        """
        from core.metrics import ModuleMetrics
        t = [1000.0]
        return ModuleMetrics(clock=lambda: t[0]), t

    def test_alerts_once_per_burst_and_respects_cooldown(self):
        """Check that alerts once per burst and respects cooldown."""
        m, t = self._metrics()
        sent = []
        m.configure_alerts(sent.append, threshold=3, window_seconds=600, cooldown_seconds=3600)
        for _ in range(2):
            m.record("pluto", "add_expense", False, 5)
        assert sent == []
        m.record("pluto", "add_expense", False, 5)
        assert len(sent) == 1 and "pluto module has failed 3 times in the last 10 minutes" in sent[0]
        for _ in range(5):
            m.record("pluto", "add_expense", False, 5)
        assert len(sent) == 1                               # cooldown
        t[0] += 3601
        for _ in range(3):
            m.record("pluto", "x", False, 5)
        assert len(sent) == 2

    def test_spread_out_failures_and_successes_do_not_alert(self):
        """Check that spread out failures and successes do not alert."""
        m, t = self._metrics()
        sent = []
        m.configure_alerts(sent.append, threshold=3, window_seconds=600)
        for _ in range(5):
            m.record("hermes", "send", False, 5)
            m.record("hermes", "send", True, 5)
            t[0] += 400
        assert sent == []

    def test_modules_are_counted_separately_and_off_by_default(self):
        """Check that modules are counted separately and off by default."""
        m, _ = self._metrics()
        for mod in ("a", "b", "a", "b"):
            m.record(mod, "i", False, 1)                     # not configured: nothing happens
        sent = []
        m.configure_alerts(sent.append, threshold=2)
        m.record("a", "i", False, 1)
        m.record("b", "i", False, 1)
        assert sent == []
        m.record("a", "i", False, 1)
        assert len(sent) == 1 and "the a module" in sent[0]

    def test_a_failing_notifier_never_breaks_recording(self):
        """Check that a failing notifier never breaks recording."""
        m, _ = self._metrics()

        def boom(text):
            """Stand-in for ``boom`` used by this test.

            Args:
                text: The text to work on.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("telegram down")
        m.configure_alerts(boom, threshold=1)
        m.record("x", "y", False, 1)
        assert m.snapshot()["modules"]["x"]["errors"] == 1

    def test_reset_clears_burst_state(self):
        """Check that it reset clears burst state."""
        m, _ = self._metrics()
        sent = []
        m.configure_alerts(sent.append, threshold=2)
        m.record("x", "y", False, 1)
        m.reset()
        m.record("x", "y", False, 1)
        assert sent == []
