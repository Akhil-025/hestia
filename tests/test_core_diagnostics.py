# tests/test_core_diagnostics.py
"""
Tests for CoreModule's diagnostic intents:
modules_status, explain_routing, report_mistake.

These are the user-facing half of core/observability.py. What's tested
here is the contract CoreModule has to hold up regardless of what
Diagnostics does internally:

  - can_handle() declares all three (a registry entry alone isn't enough —
    if can_handle() disagrees, dispatch silently falls back to chat);
  - each returns the standard {response, data, confidence} dict;
  - a missing Diagnostics degrades to an honest message instead of raising
    (CoreModule is constructed without one in plenty of tests and in any
    stripped-down process);
  - a Diagnostics whose method raises is caught, because a broken
    diagnostic is the most likely thing to be broken when you reach for
    the diagnostics.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.hestia.core_module import CoreModule

_DIAGNOSTIC_INTENTS = ("modules_status", "explain_routing", "report_mistake")


class _FakeDiagnostics:
    """Fake diagnostics used in place of the real one."""
    def __init__(self, raises=False):
        """Initialise the instance.

        Args:
            raises (bool): If True, raises. Defaults to ``False``.
        """
        self._raises = raises
        self.feedback_notes = []

    def _maybe_raise(self):
        """Maybe raise.

        Raises:
            RuntimeError: If ``self._raises``.
        """
        if self._raises:
            raise RuntimeError("diagnostics exploded")

    def status_summary(self):
        """Return the status summary.

        Returns:
            The status summary.
        """
        self._maybe_raise()
        return "3 module(s) registered.\nready: athena\nunknown: core, chronos"

    def module_status(self):
        """Return the module status.

        Returns:
            The module status.
        """
        self._maybe_raise()
        return {
            "athena": {"registered": True, "state": "ready", "probe": "ready"},
            "core": {"registered": True, "state": "unknown", "probe": None},
            "chronos": {"registered": True, "state": "unknown", "probe": None},
        }

    def explain_last(self):
        """Explain last.

        Returns:
            The text.
        """
        self._maybe_raise()
        return "Your last query was 'i spent 200'. Hecate routed it to 'pluto'."

    def last_decision(self):
        """Return the last decision.

        Returns:
            The last decision.
        """
        self._maybe_raise()
        return {"query": "i spent 200", "intent": "pluto_log_expense", "module": "pluto"}

    def record_feedback(self, note=""):
        """Record feedback.

        Args:
            note (str): Note text. Defaults to ``''``.

        Returns:
            The result of record feedback.
        """
        self._maybe_raise()
        self.feedback_notes.append(note)
        return "Logged."


def make_core(diagnostics=None):
    """Build a core.

    Args:
        diagnostics: The diagnostics. Optional.

    Returns:
        The core.
    """
    return CoreModule(
        memory=None,
        ollama_cfg={"model": "mistral"},
        timezone_name="Asia/Kolkata",
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("intent", _DIAGNOSTIC_INTENTS)
def test_can_handle_declares_each_diagnostic_intent(intent):
    """Check that it can handle declares each diagnostic intent.

    Args:
        intent: Intent name.
    """
    assert make_core().can_handle(intent) is True


def test_existing_intents_still_declared():
    """Test existing intents still declared."""
    core = make_core()
    for intent in ("chat", "get_history", "get_user_info"):
        assert core.can_handle(intent) is True
    assert core.can_handle("take_note") is False      # notes are Mnemosyne's


def test_diagnostics_is_an_optional_constructor_argument():
    """Every existing call site (and test) constructs CoreModule without it."""
    core = CoreModule(memory=None, ollama_cfg={})
    assert core.can_handle("modules_status") is True


# ---------------------------------------------------------------------------
# modules_status
# ---------------------------------------------------------------------------

def test_modules_status_reports_the_summary():
    """Check that modules status reports the summary."""
    result = make_core(_FakeDiagnostics()).handle("modules_status", {}, {})
    assert "3 module(s) registered" in result["response"]
    assert "athena" in result["data"]["modules"]
    assert result["confidence"] > 0.9


def test_modules_status_without_diagnostics_is_honest():
    """Check that modules status without diagnostics is honest."""
    result = make_core().handle("modules_status", {}, {})
    assert "aren't wired up" in result["response"]
    assert result["data"] == {}


def test_modules_status_survives_a_raising_diagnostics():
    """Check that modules status survives a raising diagnostics."""
    result = make_core(_FakeDiagnostics(raises=True)).handle("modules_status", {}, {})
    assert "couldn't read" in result["response"].lower()
    assert result["confidence"] < 0.5


# ---------------------------------------------------------------------------
# explain_routing
# ---------------------------------------------------------------------------

def test_explain_routing_returns_the_explanation():
    """Check that explain routing returns the explanation."""
    result = make_core(_FakeDiagnostics()).handle("explain_routing", {}, {})
    assert "pluto" in result["response"]
    assert result["data"]["intent"] == "pluto_log_expense"


def test_explain_routing_without_diagnostics_is_honest():
    """Check that explain routing without diagnostics is honest."""
    result = make_core().handle("explain_routing", {}, {})
    assert "aren't wired up" in result["response"]


def test_explain_routing_survives_a_raising_diagnostics():
    """Check that explain routing survives a raising diagnostics."""
    result = make_core(_FakeDiagnostics(raises=True)).handle("explain_routing", {}, {})
    assert "couldn't reconstruct" in result["response"].lower()


# ---------------------------------------------------------------------------
# report_mistake
# ---------------------------------------------------------------------------

def test_report_mistake_forwards_the_raw_query_as_the_note():
    """Check that it report mistake forwards the raw query as the note."""
    diag = _FakeDiagnostics()
    make_core(diag).handle(
        "report_mistake",
        {"raw_query": "that was wrong, i meant my sleep log"},
        {},
    )
    assert "sleep log" in diag.feedback_notes[0]


def test_report_mistake_prefers_an_extracted_note_entity():
    """The NLU prompt's few-shot examples put the useful half in entities.note; that should win over
    the whole raw utterance.
    """
    diag = _FakeDiagnostics()
    make_core(diag).handle(
        "report_mistake",
        {"note": "meant sleep not workout", "raw_query": "that was wrong, ..."},
        {},
    )
    assert diag.feedback_notes[0] == "meant sleep not workout"


def test_report_mistake_with_no_note_at_all():
    """Check that it report mistake with no note at all."""
    diag = _FakeDiagnostics()
    result = make_core(diag).handle("report_mistake", {}, {})
    assert diag.feedback_notes == [""]
    assert result["confidence"] > 0.9


def test_report_mistake_without_diagnostics_is_honest():
    """Check that it report mistake without diagnostics is honest."""
    result = make_core().handle("report_mistake", {"raw_query": "that was wrong"}, {})
    assert "aren't wired up" in result["response"]


def test_report_mistake_survives_a_raising_diagnostics():
    """Check that it report mistake survives a raising diagnostics."""
    result = make_core(_FakeDiagnostics(raises=True)).handle(
        "report_mistake", {"raw_query": "that was wrong"}, {}
    )
    assert "couldn't save" in result["response"].lower()


# ---------------------------------------------------------------------------
# Response shape (the BaseModule contract)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("intent", _DIAGNOSTIC_INTENTS)
@pytest.mark.parametrize("diagnostics", [None, _FakeDiagnostics(), _FakeDiagnostics(True)])
def test_every_path_returns_the_standard_response_dict(intent, diagnostics):
    """Check that every path returns the standard response dict.

    Args:
        intent: Intent name.
        diagnostics: The diagnostics.
    """
    result = make_core(diagnostics).handle(intent, {"raw_query": "x"}, {})
    assert set(result) >= {"response", "data", "confidence"}
    assert isinstance(result["response"], str) and result["response"]
    assert isinstance(result["data"], dict)
    assert 0.0 <= result["confidence"] <= 1.0
