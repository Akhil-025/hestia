# tests/test_chronos_main_wiring.py
"""
Tests that main.py hands Chronos its configuration and sibling modules, starts
and stops its scheduler, and stops the heartbeat firing reminders twice.


Every engine except ChronosEngine is replaced with a BaseModule-shaped mock, so
this needs no Ollama, hardware or optional dependencies.

Run with:  pytest tests/test_chronos_main_wiring.py -v
"""
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main  # noqa: E402
from modules.base import BaseModule  # noqa: E402

_OTHER_ENGINES = (
    "ArtemisEngine", "HermesEngine", "HephaestusEngine", "ApolloEngine", "AresEngine",
    "OrpheusEngine", "MetisEngine", "DionysusEngine", "PlutoEngine",
)


def _module_mock(name):
    """Return the module mock.

    Args:
        name: Name to use.

    Returns:
        The module mock.
    """
    m = MagicMock(spec=BaseModule)
    m.name = name
    m.can_handle.return_value = False
    # Orpheus/Metis are cross-wired by main.py; a
    # spec=BaseModule mock doesn't know those extra hooks.
    for hook in ("attach_metis", "attach_orpheus", "attach_web_search"):
        setattr(m, hook, MagicMock())
    return m


def _build(chronos_cfg, google_agent=None):
    """Build.

    Args:
        chronos_cfg: Chronos settings.
        google_agent: The google agent. Optional.

    Returns:
        The result.
    """
    made = {}

    def factory(cls_name):
        """Stand-in for ``factory`` used by ``_build``.

        Args:
            cls_name: The cls name.

        Returns:
            The factory.
        """
        def _f(*a, **k):
            """Stand-in for ``_f`` used by ``factory``.

            Args:
                *a: Extra positional arguments, passed through.
                **k: Extra keyword arguments, passed through.

            Returns:
                The f.
            """
            made[cls_name] = _module_mock(cls_name.replace("Engine", "").lower())
            return made[cls_name]
        return _f

    patches = [patch.object(main, n, side_effect=factory(n)) for n in _OTHER_ENGINES]
    for p in patches:
        p.start()
    try:
        builder = main.HestiaBuilder({"chronos": chronos_cfg})
        result = builder.build_orchestrator(
            _module_mock("mnemosyne"),
            {"athena": None, "iris": None, "google_agent": google_agent, "browser_agent": None},
        )
    finally:
        for p in patches:
            p.stop()
    return result, made


def test_chronos_receives_its_config():
    """Test chronos receives its config."""
    (_, _, _, _, chronos), _ = _build({
        "timezone": "Asia/Tokyo", "skip_public_holidays": True, "holiday_country": "JP",
        "default_snooze_minutes": 5, "proactive_weather": True,
    })
    assert getattr(chronos._tz, "key", None) == "Asia/Tokyo"
    assert chronos._proactive_weather is True


def test_chronos_defaults_when_options_are_missing():
    """Check that chronos defaults when options are missing."""
    (_, _, _, _, chronos), _ = _build({})
    assert chronos._proactive_weather is False
    assert getattr(chronos._tz, "key", None) == "Asia/Kolkata"


def test_chronos_holds_no_sibling_modules():
    """Chronos reads goals and calendar through query-backed sources and keeps no other module."""
    from modules.chronos.sources import CalendarSource, GoalsSource
    (_, _, _, artemis, chronos), made = _build({})
    assert isinstance(chronos._artemis, GoalsSource) and isinstance(chronos._hermes, CalendarSource)
    held = [v for v in vars(chronos).values() if v is artemis or v is made["DionysusEngine"]]
    assert not held


def test_chronos_keeps_its_own_store():
    """Reminders live in Chronos's own database, not Mnemosyne's."""
    from modules.chronos.store import ChronosStore
    (_, _, _, _, chronos), _ = _build({})
    assert isinstance(chronos._store, ChronosStore) and chronos.extended


def test_chronos_calendar_comes_from_hermes_query():
    """The agenda's calendar source asks Hermes's upcoming_events query."""
    from tests.port_fakes import DictQueries
    (_, _, _, _, chronos), _ = _build({}, google_agent=MagicMock())
    chronos.queries = DictQueries({("hermes", "upcoming_events"): lambda p: [{"title": "Standup"}]})
    assert chronos._hermes.handle("list_events", {"days": 2}, {})["data"]["events"] == [{"title": "Standup"}]


def test_chronos_is_registered_with_the_orchestrator():
    """Check that chronos is registered with the orchestrator."""
    (orch, _, _, _, chronos), _ = _build({})
    assert "chronos" in orch.registered_modules


# -- shutdown ----------------------------------------------------------------

def test_shutdown_stops_the_chronos_scheduler():
    """Check that shutdown stops the chronos scheduler."""
    h = object.__new__(main.Hestia)
    for attr in ("barge_in", "heartbeat", "chronos"):
        setattr(h, attr, MagicMock())
    h._stop_hot_reload_watchers = MagicMock()
    with patch.object(main, "bus", MagicMock()):
        h._shutdown()
    h.chronos.stop_scheduler.assert_called_once()
    h.heartbeat.stop.assert_called_once()


def test_shutdown_survives_a_scheduler_that_raises():
    """Check that shutdown survives a scheduler that raises."""
    h = object.__new__(main.Hestia)
    for attr in ("barge_in", "heartbeat", "chronos"):
        setattr(h, attr, MagicMock())
    h._stop_hot_reload_watchers = MagicMock()
    h.chronos.stop_scheduler.side_effect = RuntimeError("boom")
    with patch.object(main, "bus", MagicMock()):
        h._shutdown()          # must not raise
    h.heartbeat.stop.assert_called_once()
