# tests/test_main_cli.py
"""
Tests for main.py's CLI surface.

Everything here exercises the pure/near-pure helpers — argument parsing,
verbosity mapping, --check-config, dry-run rendering, and the routing-log
call — without constructing a Hestia instance. Booting Hestia would start
Ollama, a heartbeat thread, a web UI and a mic listener, none of which
belong in a unit test; the parts worth testing are separable from that by
design (that's what `_parse_args(argv)` taking an explicit argv is for).

The Hestia methods that do need an instance (`_log_routing`,
`resolve_only`, `install_signal_handlers`) are tested by calling them
unbound against a lightweight stand-in, which is possible because they
only touch the attributes they declare.
"""
import argparse
import logging
import os
import signal
import sys
import threading
import types

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main as main_module


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def test_defaults_with_no_arguments():
    """Check that defaults with no arguments."""
    args = main_module._parse_args([])
    assert args.voice is False
    assert args.dry_run is None
    assert args.check_config is False
    assert args.verbose is False
    assert args.quiet is False
    assert args.config.endswith("laptop_config.yaml")


def test_config_flag_is_respected():
    """Check that config flag is respected."""
    assert main_module._parse_args(["--config", "/tmp/x.yaml"]).config == "/tmp/x.yaml"


def test_voice_flag():
    """Check that voice flag."""
    assert main_module._parse_args(["--voice"]).voice is True


def test_dry_run_accepts_a_quoted_query():
    """Check that dry run accepts a quoted query."""
    args = main_module._parse_args(["--dry-run", "log my sleep"])
    assert args.dry_run == ["log my sleep"]


def test_dry_run_accepts_an_unquoted_multi_word_query():
    """Nargs="+" so forgetting the quotes still works."""
    args = main_module._parse_args(["--dry-run", "log", "my", "sleep"])
    assert " ".join(args.dry_run) == "log my sleep"


def test_dry_run_requires_a_query():
    """Check that dry run requires a query."""
    with pytest.raises(SystemExit):
        main_module._parse_args(["--dry-run"])


def test_check_config_flag():
    """Check that check config flag."""
    assert main_module._parse_args(["--check-config"]).check_config is True


def test_verbose_and_quiet_are_mutually_exclusive():
    """Check that verbose and quiet are mutually exclusive."""
    with pytest.raises(SystemExit):
        main_module._parse_args(["--verbose", "--quiet"])


@pytest.mark.parametrize("flag", ["--verbose", "-v"])
def test_verbose_flag_forms(flag):
    """Check that verbose flag forms.

    Args:
        flag: The flag.
    """
    assert main_module._parse_args([flag]).verbose is True


@pytest.mark.parametrize("flag", ["--quiet", "-q"])
def test_quiet_flag_forms(flag):
    """Check that quiet flag forms.

    Args:
        flag: The flag.
    """
    assert main_module._parse_args([flag]).quiet is True


def test_unknown_flag_is_rejected():
    """Check behaviour with unknown flag is rejected."""
    with pytest.raises(SystemExit):
        main_module._parse_args(["--definitely-not-a-flag"])


# ---------------------------------------------------------------------------
# Verbosity mapping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "argv,expected",
    [([], "normal"), (["--verbose"], "verbose"), (["--quiet"], "quiet")],
)
def test_verbosity_from_args(argv, expected):
    """Test verbosity from args.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).
        expected: The expected.
    """
    assert main_module._verbosity_from_args(main_module._parse_args(argv)) == expected


def test_verbosity_from_args_tolerates_a_bare_namespace():
    """Web_ui.py and the tests build Namespaces without these attributes."""
    assert main_module._verbosity_from_args(argparse.Namespace()) == "normal"


@pytest.mark.parametrize(
    "verbosity,expected_level",
    [
        ("quiet", logging.WARNING),
        ("normal", logging.INFO),
        ("verbose", logging.DEBUG),
    ],
)
def test_configure_logging_sets_the_hestia_logger_level(verbosity, expected_level):
    """Check that configure logging sets the hestia logger level.

    Args:
        verbosity: The verbosity.
        expected_level: The expected level.
    """
    try:
        returned = main_module._configure_logging(verbosity)
        assert returned.level == expected_level
        assert logging.getLogger("hestia").level == expected_level
    finally:
        main_module._configure_logging("normal")


def test_configure_logging_attaches_the_request_id_filter():
    """Without the filter, the format string's %(request_id)s raises a KeyError on any record from a
    third-party logger.
    """
    try:
        main_module._configure_logging("normal")
        handlers = logging.getLogger().handlers
        assert handlers
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "m", (), None)
        for handler in handlers:
            for f in handler.filters:
                f.filter(record)
        assert hasattr(record, "request_id")
    finally:
        main_module._configure_logging("normal")


def test_configure_logging_is_idempotent():
    """BasicConfig(force=True) means repeated calls must not stack handlers."""
    main_module._configure_logging("normal")
    before = len(logging.getLogger().handlers)
    main_module._configure_logging("verbose")
    main_module._configure_logging("normal")
    assert len(logging.getLogger().handlers) == before


# ---------------------------------------------------------------------------
# --check-config
# ---------------------------------------------------------------------------

def test_check_config_returns_zero_for_the_shipped_config():
    """Check that check config returns zero for the shipped config."""
    path = os.path.join(os.path.dirname(__file__), "..", "config", "laptop_config.yaml")
    if not os.path.exists(path):  # a fresh checkout has only the example config
        path = os.path.join(os.path.dirname(__file__), "..", "config", "laptop_config.example.yaml")
    assert main_module._run_check_config(path) == 0


def test_check_config_returns_one_for_a_missing_file(tmp_path):
    """Check that check config returns one for a missing file.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    assert main_module._run_check_config(str(tmp_path / "nope.yaml")) == 1


def test_check_config_returns_one_for_invalid_yaml(tmp_path):
    """Check that check config returns one for invalid yaml.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    path = tmp_path / "bad.yaml"
    path.write_text("ollama: [unclosed\n", encoding="utf-8")
    assert main_module._run_check_config(str(path)) == 1


def test_check_config_returns_one_for_a_config_missing_required_keys(tmp_path, capsys):
    """Check that check config returns one for a config missing required keys.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    path = tmp_path / "partial.yaml"
    path.write_text(yaml.safe_dump({"database": {"path": "x.db"}}), encoding="utf-8")
    assert main_module._run_check_config(str(path)) == 1
    # The whole point is that the offending key is named.
    assert "ollama" in capsys.readouterr().out


def test_check_config_prints_the_registry_version(tmp_path, capsys):
    """Check that check config prints the registry version.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    path = os.path.join(os.path.dirname(__file__), "..", "config", "laptop_config.yaml")
    if not os.path.exists(path):  # a fresh checkout has only the example config
        path = os.path.join(os.path.dirname(__file__), "..", "config", "laptop_config.example.yaml")
    main_module._run_check_config(path)
    assert "Intent registry v" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Dry-run rendering
# ---------------------------------------------------------------------------

def sample_dry_run(**overrides):
    """Sample dry run.

    Args:
        **overrides: Extra keyword arguments, passed through.

    Returns:
        The result of sample dry run.
    """
    result = {
        "query": "log my sleep",
        "request_id": "abc12345",
        "intent": "apollo_track_sleep",
        "entities": {},
        "confidence": 0.92,
        "nlu_source": "alias",
        "nlu_latency_ms": 3.2,
        "registry_module": "apollo",
        "primary": "apollo",
        "secondary": [],
        "reason": "registry: intent 'apollo_track_sleep' -> apollo",
        "dispatch_intent": "track_sleep",
        "primary_can_handle": True,
        "synthesize": False,
        "active_modules": ["core", "apollo"],
        "executed": False,
    }
    result.update(overrides)
    return result


def test_format_dry_run_includes_the_key_fields():
    """Check that format dry run includes the key fields."""
    text = main_module.Hestia.format_dry_run(sample_dry_run())
    for fragment in ("log my sleep", "apollo_track_sleep", "apollo", "abc12345"):
        assert fragment in text


def test_format_dry_run_states_that_nothing_ran():
    """Check that format dry run states that nothing ran."""
    assert "no handler executed" in main_module.Hestia.format_dry_run(sample_dry_run())


def test_format_dry_run_reports_an_error_result():
    """Check that format dry run reports an error result."""
    text = main_module.Hestia.format_dry_run({"error": "NLU failed: timeout"})
    assert "dry-run failed" in text
    assert "timeout" in text


def test_format_dry_run_flags_a_registry_routing_disagreement():
    """The single most useful thing a dry run can surface."""
    text = main_module.Hestia.format_dry_run(
        sample_dry_run(registry_module="apollo", primary="core")
    )
    assert "NOTE" in text
    assert "registry maps this intent to 'apollo'" in text


def test_format_dry_run_does_not_flag_agreement():
    """Check that format dry run does not flag agreement."""
    assert "NOTE: registry maps" not in main_module.Hestia.format_dry_run(
        sample_dry_run()
    )


def test_format_dry_run_flags_a_can_handle_rejection():
    """Check that format dry run flags a can handle rejection."""
    text = main_module.Hestia.format_dry_run(
        sample_dry_run(primary_can_handle=False)
    )
    assert "can_handle() rejects" in text


def test_format_dry_run_does_not_flag_unknown_can_handle():
    """None means "couldn't probe", which is not the same as a rejection."""
    text = main_module.Hestia.format_dry_run(sample_dry_run(primary_can_handle=None))
    assert "can_handle() rejects" not in text


def test_format_dry_run_handles_an_unregistered_intent():
    """Check that format dry run handles an unregistered intent."""
    text = main_module.Hestia.format_dry_run(
        sample_dry_run(registry_module=None, primary="core")
    )
    assert "None" in text
    assert "NOTE: registry maps" not in text   # nothing to disagree with


# ---------------------------------------------------------------------------
# _log_routing
# ---------------------------------------------------------------------------

class _RecordingDiagnostics:
    """Recording diagnostics."""
    def __init__(self):
        """Initialise the instance."""
        self.calls = []

    def record_classification(self, **kwargs):
        """Record classification.

        Args:
            **kwargs: Extra keyword arguments, passed through.

        Returns:
            The result of record classification.
        """
        self.calls.append(kwargs)
        return kwargs


def _stub_hestia(decision):
    """Minimal stand-in exposing only what _log_routing touches.

    Args:
        decision: The decision.

    Returns:
        The result of stub hestia.
    """
    return types.SimpleNamespace(
        diagnostics=_RecordingDiagnostics(),
        orchestrator=types.SimpleNamespace(last_decision=decision),
    )


def test_log_routing_uses_the_orchestrators_actual_decision():
    """Not a second Hecate call: the log must record where the query really went, including via
    fallback tiers.
    """
    stub = _stub_hestia({"primary": "apollo", "reason": "registry"})
    main_module.Hestia._log_routing(
        stub,
        "log my sleep",
        {"intent": "apollo_track_sleep", "confidence": 0.92, "source": "alias"},
        41.5,
    )
    call = stub.diagnostics.calls[0]
    assert call["module"] == "apollo"
    assert call["reason"] == "registry"
    assert call["intent"] == "apollo_track_sleep"
    assert call["confidence"] == 0.92
    assert call["latency_ms"] == 41.5
    assert call["source"] == "alias"


def test_log_routing_defaults_when_no_decision_is_recorded():
    """Check that it log routing defaults when no decision is recorded."""
    stub = _stub_hestia(None)
    main_module.Hestia._log_routing(stub, "hello", {}, 1.0)
    call = stub.diagnostics.calls[0]
    assert call["module"] == "unknown"
    assert call["intent"] == "chat"
    assert call["source"] == "nlu"


# ---------------------------------------------------------------------------
# Signal handlers
# ---------------------------------------------------------------------------

def test_install_signal_handlers_registers_sigterm_and_sigint():
    """Check that install signal handlers registers sigterm and sigint."""
    shutdowns = []
    stub = types.SimpleNamespace(_shutdown=lambda: shutdowns.append(True))
    original = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        main_module.Hestia.install_signal_handlers(stub)
        for sig in (signal.SIGTERM, signal.SIGINT):
            handler = signal.getsignal(sig)
            assert callable(handler)
            # Invoke it directly rather than actually signalling the test
            # runner; SystemExit is the documented contract.
            with pytest.raises(SystemExit):
                handler(sig, None)
        assert len(shutdowns) == 2
    finally:
        for sig, handler in original.items():
            signal.signal(sig, handler)


def test_install_signal_handlers_is_a_noop_off_the_main_thread():
    """Python only allows signal registration on the main thread; the web UI and test suite import main
    from worker threads.
    """
    stub = types.SimpleNamespace(_shutdown=lambda: None)
    errors = []

    def run():
        """Stand-in for ``run`` used by this test."""
        try:
            main_module.Hestia.install_signal_handlers(stub)
        except Exception as exc:       # pragma: no cover - the bug case
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert errors == []


# ---------------------------------------------------------------------------
# Config change detection
# ---------------------------------------------------------------------------

def _minimal_valid_config():
    """Return the minimal valid config.

    Returns:
        The minimal valid config.
    """
    return {
        "ollama": {"model": "mistral", "host": "127.0.0.1", "port": 11434},
        "database": {"path": "data/hestia.db"},
    }


def _stub_hestia_for_config_reload(config_path, snapshot):
    """Stub hestia for config reload.

    Args:
        config_path: Path of the config.
        snapshot: The snapshot.

    Returns:
        The result of stub hestia for config reload.
    """
    return types.SimpleNamespace(
        _config_path=config_path,
        _config_snapshot=snapshot,
    )


def test_config_change_updates_the_snapshot_and_logs_the_diff(tmp_path, caplog):
    """Check that config change updates the snapshot and logs the diff.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        caplog: Pytest fixture capturing log records.
    """
    cfg = _minimal_valid_config()
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    new_cfg = dict(cfg)
    new_cfg["chronos"] = {"timezone": "UTC"}
    path.write_text(yaml.safe_dump(new_cfg), encoding="utf-8")

    stub = _stub_hestia_for_config_reload(path, dict(cfg))
    with caplog.at_level(logging.INFO):
        main_module.Hestia._on_config_file_changed(stub)

    assert stub._config_snapshot == new_cfg
    assert any("added: chronos" in r.message for r in caplog.records)


def test_invalid_config_change_is_not_applied(tmp_path, caplog):
    """Check behaviour with invalid config change is not applied.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        caplog: Pytest fixture capturing log records.
    """
    cfg = _minimal_valid_config()
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    broken = dict(cfg)
    broken["ollama"] = {"port": "11434"}  # quoted string — invalid
    path.write_text(yaml.safe_dump(broken), encoding="utf-8")

    original_snapshot = dict(cfg)
    stub = _stub_hestia_for_config_reload(path, original_snapshot)
    with caplog.at_level(logging.ERROR):
        main_module.Hestia._on_config_file_changed(stub)

    # The running process's snapshot is untouched by an invalid edit.
    assert stub._config_snapshot == original_snapshot
    assert any("UNAFFECTED" in r.message for r in caplog.records)


def test_unparseable_yaml_change_does_not_raise(tmp_path):
    """Check that unparseable yaml change does not raise.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    path = tmp_path / "cfg.yaml"
    path.write_text("ollama: [unclosed\n", encoding="utf-8")
    stub = _stub_hestia_for_config_reload(path, _minimal_valid_config())
    main_module.Hestia._on_config_file_changed(stub)  # must not raise


def test_a_resave_with_no_real_change_does_not_log(tmp_path, caplog):
    """Check that a resave with no real change does not log.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        caplog: Pytest fixture capturing log records.
    """
    cfg = _minimal_valid_config()
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    stub = _stub_hestia_for_config_reload(path, dict(cfg))
    with caplog.at_level(logging.INFO):
        main_module.Hestia._on_config_file_changed(stub)
    assert not any("changed and is valid" in r.message for r in caplog.records)


def test_a_removed_section_is_reported(tmp_path, caplog):
    """Check that a removed section is reported.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        caplog: Pytest fixture capturing log records.
    """
    cfg = _minimal_valid_config()
    cfg["chronos"] = {"timezone": "UTC"}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    without_chronos = _minimal_valid_config()
    path.write_text(yaml.safe_dump(without_chronos), encoding="utf-8")

    stub = _stub_hestia_for_config_reload(path, dict(cfg))
    with caplog.at_level(logging.INFO):
        main_module.Hestia._on_config_file_changed(stub)
    assert any("removed: chronos" in r.message for r in caplog.records)


def test_stop_hot_reload_watchers_is_a_noop_when_none_started():
    """No _hot_reload_watchers attribute at all on a fresh test double."""
    main_module.Hestia._stop_hot_reload_watchers(types.SimpleNamespace())
