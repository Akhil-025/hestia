# tests/test_decision_engine.py
"""
Tests for the Hecate decision-engine features:

  - multi-module conference     (core/conference.py + Hecate's conference tier)
  - what-if simulator           (core/whatif.py)
  - routing audit trail         (Hecate's ``checked`` + Diagnostics.audit_last)
  - weekly critical-path list   (Chronos build_week_focus / weekly_focus)

Everything here uses small fakes; nothing touches a database, a model or the
network.
"""
import os
import sys
from datetime import date, datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.conference import LENSES, MAX_PERSPECTIVE_CHARS, Conference, _trim
from core.whatif import (
    LOW_SLEEP_HOURS, WhatIfEngine, parse_amount_per_month, parse_sleep_change,
)
from modules.hecate import HecateEngine
from modules.hestia.orchestrator import HestiaOrchestrator
from modules.base import BaseModule

ALL = ["core", "pluto", "ares", "apollo", "artemis", "chronos"]
TODAY = date(2026, 10, 5)  # a Monday


def decide(query, intent="chat", conf=0.9, active=None, entities=None):
    """Decide.

    Args:
        query: The user's query.
        intent (str): Intent name. Defaults to ``'chat'``.
        conf (float): The conf. Defaults to ``0.9``.
        active: The active. Optional.
        entities: Entities the NLU extracted for this request. Optional.

    Returns:
        The result of decide.
    """
    nlu = {"intent": intent, "confidence": conf, "entities": entities or {}}
    return HecateEngine().decide(query, nlu, active if active is not None else ALL)


# ===========================================================================
# Audit trail
# ===========================================================================

class TestAuditTrail:
    """Tests for audit trail."""
    def test_every_decision_has_a_nonempty_trail(self):
        """Check that every decision has a nonempty trail."""
        for intent in ("chat", "pluto_log_expense", "weekly_focus", "nonsense_intent"):
            d = decide("hello there", intent)
            assert isinstance(d["checked"], list) and d["checked"]
            assert all(isinstance(s, str) and s for s in d["checked"])

    def test_trail_starts_with_what_nlu_said(self):
        """Check that trail starts with what nlu said."""
        d = decide("log my expense", "pluto_log_expense", 0.93)
        assert "pluto_log_expense" in d["checked"][0] and "93%" in d["checked"][0]

    def test_trail_records_the_deciding_registry_hit(self):
        """Check that trail records the deciding registry hit."""
        d = decide("log my expense", "pluto_log_expense")
        assert d["primary"] == "pluto"
        assert any("registry" in s and "pluto" in s for s in d["checked"])

    def test_trail_records_checks_that_did_not_decide(self):
        """Check that trail records checks that did not decide."""
        d = decide("just chatting about the weather", "chat", 0.6)
        text = " ".join(d["checked"])
        assert "text triggers" in text and "none matched" in text
        assert "prefix fallback" in text and "keyword match" in text

    def test_trail_notes_an_inactive_owning_module(self):
        """Check that trail notes an inactive owning module."""
        d = decide("log my expense", "pluto_log_expense", 0.9, active=["core"])
        assert d["primary"] == "core"
        assert any("pluto" in s and "isn't active" in s for s in d["checked"])

    def test_trail_records_the_confidence_gate(self):
        """Check that trail records the confidence gate."""
        d = decide("something", "pluto_log_expense", 0.2)
        assert d["intent"] == "clarify_intent"
        assert any("confidence gate" in s and "floor" in s for s in d["checked"])

    def test_trail_records_text_trigger_that_matched(self):
        """Check that trail records text trigger that matched."""
        d = decide("what did we talk about yesterday", "chat", 0.5)
        assert any("text trigger matched" in s for s in d["checked"])

    def test_trails_are_independent_between_calls(self):
        """Check that trails are independent between calls."""
        h = HecateEngine()
        nlu = {"intent": "chat", "confidence": 0.6, "entities": {}}
        a = h.decide("hi", nlu, ALL)["checked"]
        b = h.decide("hi", nlu, ALL)["checked"]
        assert a == b and a is not b

    def test_decision_keys_are_complete(self):
        """Check that decision keys are complete."""
        d = decide("hi")
        assert {"primary", "secondary", "confidence", "reason", "synthesize",
                "intent", "conference", "checked"} <= set(d)


@pytest.fixture
def diag(tmp_path, monkeypatch):
    """Diagnostics with its log directory pointed at tmp_path (same pattern
    as tests/test_observability.py).

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.

    Yields:
        The prepared diag.
    """
    monkeypatch.setenv("HESTIA_LOG_DIR", str(tmp_path))
    import importlib, logging
    import core.observability as obs
    obs = importlib.reload(obs)
    yield obs.Diagnostics()
    for name in ("hestia.routing", "hestia.feedback"):
        log = logging.getLogger(name)
        for h in list(log.handlers):
            h.close()
            log.removeHandler(h)


class TestDiagnosticsAudit:
    """Tests for diagnostics audit."""
    def _rec(self, diag, query, intent, **kw):
        """Return the rec.

        Args:
            diag: The diag.
            query: The user's query.
            intent: Intent name.
            **kw: Extra keyword arguments, passed through.

        Returns:
            The rec.
        """
        return diag.record_classification(
            query=query, intent=intent, confidence=0.9, module="pluto",
            reason="r", **kw)

    def test_checked_is_stored_on_the_record(self, diag):
        """Check that checked is stored on the record.

        Args:
            diag: The diag.
        """
        rec = self._rec(diag, "log", "pluto_log_expense", checked=["a", "b"])
        assert rec["checked"] == ["a", "b"]

    def test_record_without_checked_has_no_key(self, diag):
        """Check that it record without checked has no key.

        Args:
            diag: The diag.
        """
        assert "checked" not in self._rec(diag, "log", "pluto_log_expense")

    def test_checked_is_bounded(self, diag):
        """Check that checked is bounded.

        Args:
            diag: The diag.
        """
        rec = self._rec(diag, "q", "chat", checked=["x" * 1000] * 100)
        assert len(rec["checked"]) == 30 and all(len(s) <= 300 for s in rec["checked"])

    def test_audit_lists_steps_in_order(self, diag):
        """Check that audit lists steps in order.

        Args:
            diag: The diag.
        """
        self._rec(diag, "log my lunch", "pluto_log_expense",
                  checked=["NLU said X", "registry hit"])
        out = diag.audit_last()
        assert "log my lunch" in out
        assert out.index("1. NLU said X") < out.index("2. registry hit")
        assert "'pluto'" in out

    def test_audit_with_nothing_routed(self, diag):
        """Test audit with nothing routed.

        Args:
            diag: The diag.
        """
        assert "nothing to audit" in diag.audit_last()

    def test_audit_without_a_recorded_trail_is_honest(self, diag):
        """Check that audit without a recorded trail is honest.

        Args:
            diag: The diag.
        """
        self._rec(diag, "old query", "chat")
        out = diag.audit_last()
        assert "didn't keep a step-by-step record" in out and "pluto" in out

    def test_audit_skips_meta_questions(self, diag):
        """Check that audit skips meta questions.

        Args:
            diag: The diag.
        """
        self._rec(diag, "log my lunch", "pluto_log_expense", checked=["step one"])
        self._rec(diag, "what did you check", "audit_routing", checked=["meta"])
        self._rec(diag, "why did you route that", "explain_routing", checked=["meta2"])
        assert "log my lunch" in diag.audit_last()
        assert "log my lunch" in diag.explain_last()

    def test_core_module_audit_intent(self, diag):
        """Test core module audit intent.

        Args:
            diag: The diag.
        """
        from modules.hestia.core_module import CoreModule
        self._rec(diag, "log my lunch", "pluto_log_expense", checked=["step one"])
        core = CoreModule(None, {}, diagnostics=diag)
        res = core.handle("audit_routing", {}, {})
        assert "step one" in res["response"] and res["data"]["checked"] == ["step one"]

    def test_core_module_audit_without_diagnostics(self):
        """Check that core module audit without diagnostics."""
        from modules.hestia.core_module import CoreModule
        res = CoreModule(None, {}).handle("audit_routing", {}, {})
        assert res["response"] and res["confidence"] < 0.5


# ===========================================================================
# Hecate's conference tier
# ===========================================================================

class TestConferenceDecision:
    """Tests for conference decision."""
    def test_money_and_health_topic_seats_both_sides(self):
        """Check that money and health topic seats both sides."""
        d = decide("should I buy a laptop, my budget is tight and I'm stressed",
                   "conference")
        assert d["primary"] == "core" and d["intent"] == "conference"
        assert d["conference"] and len(d["conference"]) >= 2
        assert "pluto" in d["conference"] and "apollo" in d["conference"]
        assert d["secondary"] == []

    def test_seats_are_capped_at_three(self):
        """Check that seats are capped at three."""
        d = decide("my budget, my sleep, my exam, my habits", "conference")
        assert len(d["conference"]) <= 3

    def test_explicit_modules_win(self):
        """Check that explicit modules win."""
        d = decide("weigh it up", "conference",
                   entities={"modules": ["artemis", "pluto"]})
        assert d["conference"] == ["artemis", "pluto"]

    def test_explicit_modules_as_string(self):
        """Test explicit modules as string."""
        d = decide("weigh it up", "conference",
                   entities={"modules": "pluto and apollo"})
        assert d["conference"] == ["pluto", "apollo"]

    def test_unknown_and_inactive_modules_are_dropped(self):
        """Check behaviour with unknown and inactive modules are dropped."""
        d = decide("my budget and sleep", "conference", active=["core", "pluto", "apollo"],
                   entities={"modules": ["pluto", "ghost", "ares", "apollo", "core"]})
        assert d["conference"] == ["pluto", "apollo"]

    def test_duplicates_in_explicit_list_collapse(self):
        """Check that duplicates in explicit list collapse."""
        d = decide("x", "conference",
                   entities={"modules": ["pluto", "pluto", "apollo"]})
        assert d["conference"] == ["pluto", "apollo"]

    def test_fewer_than_two_modules_does_not_convene(self):
        """Check that fewer than two modules does not convene."""
        d = decide("my budget", "conference", active=["core", "pluto"])
        assert d["conference"] is None and d["intent"] == "conference"
        assert any("nothing to convene" in s for s in d["checked"])

    def test_no_topic_words_does_not_convene(self):
        """Check behaviour with no topic words does not convene."""
        d = decide("hmm what do you think", "conference")
        assert d["conference"] is None

    def test_low_confidence_conference_asks_first(self):
        """Check that low confidence conference asks first."""
        d = decide("budget and sleep", "conference", conf=0.2)
        assert d["intent"] == "clarify_intent" and d["conference"] is None

    def test_other_intents_never_convene(self):
        """Check that other intents never convene."""
        assert decide("my budget and my sleep", "pluto_log_expense")["conference"] is None
        assert decide("my budget and my sleep", "chat")["conference"] is None

    def test_conference_needs_core_active(self):
        """Check that conference needs core active."""
        d = decide("my budget and sleep", "conference", active=["pluto", "apollo"])
        assert d["conference"] is None

    def test_conference_trail_names_the_seats(self):
        """Check that conference trail names the seats."""
        d = decide("my budget and sleep", "conference")
        assert any(s.startswith("conference: topic touches") for s in d["checked"])

    def test_seat_order_is_stable(self):
        """Check that seat order is stable."""
        a = decide("my budget and sleep", "conference")["conference"]
        b = decide("my budget and sleep", "conference")["conference"]
        assert a == b


# ===========================================================================
# Conference (gathering and merging)
# ===========================================================================

def _caller(table):
    """A fake orchestrator.call_module backed by {module: result-or-exception}.

    Args:
        table: The table.

    Returns:
        The caller.
    """
    calls = []

    def call(name, intent, entities, context):
        """Stand-in for ``call`` used by ``_caller``.

        Args:
            name: Name to use.
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context (recent turns, user details and similar).

        Returns:
            Response dict with the reply text under ``response``.
        """
        calls.append((name, intent, entities))
        out = table.get(name)
        if isinstance(out, Exception):
            raise out
        return out
    call.calls = calls
    return call


def _view(text, data=True, conf=0.9):
    """View.

    Args:
        text: The text to work on.
        data (bool): Input data. Defaults to ``True``.
        conf (float): The conf. Defaults to ``0.9``.

    Returns:
        Response dict with the reply text under ``response``.
    """
    return {"response": text, "data": {"k": 1} if data else {}, "confidence": conf}


class _Consensus:
    """Consensus."""
    def __init__(self, found=True, boom=False):
        """Initialise the instance.

        Args:
            found (bool): If True, found. Defaults to ``True``.
            boom (bool): If True, boom. Defaults to ``False``.
        """
        self.found, self.boom = found, boom

    def rest_signals(self): 
        """Return the rest signals.

        Returns:
            The rest signals.
        """
        return ["r"]
    def push_signals(self): 
        """Push signals.

        Returns:
            The result of push signals.
        """
        return ["p"]

    def evaluate(self, signals):
        """Evaluate the ``_Consensus``.

        Args:
            signals: The signals.

        Returns:
            The result of evaluate.

        Raises:
            RuntimeError: If ``self.boom``.
        """
        if self.boom:
            raise RuntimeError("x")
        return ["t"] if self.found else []

    def describe(self, found): 
        """Describe the ``_Consensus``.

        Args:
            found: The found.

        Returns:
            The text.
        """
        return "Your sleep and your streak pull in opposite directions."


class TestConference:
    """Tests for conference."""
    def test_lens_table_matches_real_modules(self):
        """Read the engine source rather than importing it, so this runs without each module's heavy
        dependencies (pydantic, psycopg...). An intent that is renamed or removed no longer appears
        quoted in its module's engine file, which is what this catches.
        """
        root = os.path.join(os.path.dirname(__file__), "..", "modules")
        for mod, (intent, label) in LENSES.items():
            with open(os.path.join(root, mod, "engine.py"), encoding="utf-8") as fh:
                assert f'"{intent}"' in fh.read(), f"{mod} no longer offers {intent!r}"
            assert label

    def test_no_lens_writes_data(self):
        """A conference must be read-only. These names are the writing ones the lenses must never drift
        towards.
        """
        assert "decision_support" not in {i for i, _ in LENSES.values()}
        for intent, _ in LENSES.values():
            assert not intent.startswith(("log_", "set_", "add_", "delete_", "create_"))

    def test_merges_views_side_by_side(self):
        """Check that it merges views side by side."""
        call = _caller({"pluto": _view("You have 12,000 spare."),
                        "apollo": _view("You average 5.5h sleep.")})
        out = Conference(call).convene("can I afford this", ["pluto", "apollo"])
        assert out["data"]["convened"] is True and out["confidence"] >= 0.8
        assert "- Money (Pluto): You have 12,000 spare." in out["response"]
        assert "- Health (Apollo): You average 5.5h sleep." in out["response"]

    def test_asks_each_module_its_own_lens(self):
        """Check that it asks each module its own lens."""
        call = _caller({"pluto": _view("a"), "artemis": _view("b")})
        Conference(call).convene("q", ["pluto", "artemis"])
        assert [(n, i) for n, i, _ in call.calls] == [
            ("pluto", "financial_health"), ("artemis", "productivity_summary")]
        assert all(e == {"raw_query": "q"} for _, _, e in call.calls)

    def test_a_module_that_raises_just_loses_its_seat(self):
        """Check that a module that raises just loses its seat."""
        call = _caller({"pluto": RuntimeError("db down"), "apollo": _view("a"),
                        "artemis": _view("b")})
        out = Conference(call).convene("q", ["pluto", "apollo", "artemis"])
        assert out["data"]["convened"] is True
        assert "Money (Pluto)" in out["response"] and "didn't answer" in out["response"]

    def test_module_returning_none_is_silent(self):
        """Check that module returning none is silent."""
        call = _caller({"pluto": None, "apollo": _view("a"), "artemis": _view("b")})
        out = Conference(call).convene("q", ["pluto", "apollo", "artemis"])
        assert "Nothing to add from" in out["response"]

    def test_reply_with_no_data_is_not_a_voice(self):
        """Check that it reply with no data is not a voice."""
        call = _caller({"pluto": _view("Nothing tracked yet.", data=False, conf=0.5),
                        "apollo": _view("a"), "artemis": _view("b")})
        out = Conference(call).convene("q", ["pluto", "apollo", "artemis"])
        assert "nothing recorded yet" in out["response"]
        assert "- Money (Pluto)" not in out["response"]

    def test_too_few_voices_says_so_instead_of_inventing(self):
        """Check that too few voices says so instead of inventing."""
        call = _caller({"pluto": _view("a"), "apollo": None})
        out = Conference(call).convene("q", ["pluto", "apollo"])
        assert out["data"]["convened"] is False and out["confidence"] <= 0.5
        assert "enough recorded" in out["response"]

    def test_unknown_seat_is_reported_not_crashed(self):
        """Check behaviour with unknown seat is reported not crashed."""
        call = _caller({"pluto": _view("a"), "apollo": _view("b")})
        out = Conference(call).convene("q", ["pluto", "apollo", "dionysus"])
        assert out["data"]["convened"] is True

    def test_summary_uses_llm_when_available(self):
        """Check that summary uses llm when available."""
        seen = {}

        def synth(prompt):
            """Stand-in for ``synth`` used by this test.

            Args:
                prompt: Prompt sent to the language model.

            Returns:
                The synth.
            """
            seen["p"] = prompt
            return "  Pluto and Apollo agree on caution.  "
        call = _caller({"pluto": _view("p"), "apollo": _view("a")})
        out = Conference(call, synthesize=synth).convene("q?", ["pluto", "apollo"])
        assert out["response"].startswith("Pluto and Apollo agree on caution.")
        assert "[Money (Pluto)] p" in seen["p"] and "invent nothing" in seen["p"]

    @pytest.mark.parametrize("bad", [None, "", "   "])
    def test_summary_falls_back_when_llm_gives_nothing(self, bad):
        """Check that summary falls back when llm gives nothing.

        Args:
            bad: The bad.
        """
        call = _caller({"pluto": _view("p"), "apollo": _view("a")})
        out = Conference(call, synthesize=lambda p: bad).convene("q", ["pluto", "apollo"])
        assert "side by side" in out["response"]

    def test_summary_falls_back_when_llm_raises(self):
        """Check that summary falls back when llm raises."""
        def boom(p): 
            """Stand-in for ``boom`` used by this test.

            Args:
                p: The p.

            Raises:
                TimeoutError: When this point is reached.
            """
            raise TimeoutError()
        call = _caller({"pluto": _view("p"), "apollo": _view("a")})
        out = Conference(call, synthesize=boom).convene("q", ["pluto", "apollo"])
        assert "side by side" in out["response"] and out["data"]["convened"]

    def test_tension_is_appended_when_both_sides_are_seated(self):
        """Check that tension is appended when both sides are seated."""
        call = _caller({"apollo": _view("a"), "artemis": _view("b")})
        out = Conference(call, consensus=_Consensus()).convene("q", ["apollo", "artemis"])
        assert "pull in opposite directions" in out["response"]
        assert out["data"]["tension"]

    def test_no_tension_without_both_sides(self):
        """Check behaviour with no tension without both sides."""
        call = _caller({"pluto": _view("a"), "apollo": _view("b")})
        out = Conference(call, consensus=_Consensus()).convene("q", ["pluto", "apollo"])
        assert out["data"]["tension"] is None

    def test_no_tension_when_signals_agree(self):
        """Check behaviour with no tension when signals agree."""
        call = _caller({"apollo": _view("a"), "artemis": _view("b")})
        out = Conference(call, consensus=_Consensus(found=False)).convene("q", ["apollo", "artemis"])
        assert out["data"]["tension"] is None

    def test_consensus_failure_is_swallowed(self):
        """Check that consensus failure is swallowed."""
        call = _caller({"apollo": _view("a"), "artemis": _view("b")})
        out = Conference(call, consensus=_Consensus(boom=True)).convene("q", ["apollo", "artemis"])
        assert out["data"]["convened"] is True and out["data"]["tension"] is None

    def test_long_views_are_trimmed(self):
        """Check that long views are trimmed."""
        long = "A fact. " * 200
        out = Conference(_caller({"pluto": _view(long), "apollo": _view("b")})).convene(
            "q", ["pluto", "apollo"])
        line = next(l for l in out["response"].splitlines() if l.startswith("- Money"))
        assert len(line) < MAX_PERSPECTIVE_CHARS + 60 and line.endswith("…")

    def test_trim_short_text_untouched(self):
        """Check that it trim short text untouched."""
        assert _trim("  hello   world ") == "hello world"

    def test_convene_never_raises(self):
        """Check that convene never raises."""
        def call(*a): 
            """Stand-in for ``call`` used by this test.

            Args:
                *a: Extra positional arguments, passed through.

            Raises:
                KeyboardInterrupt if False else ValueError('x'): When this point is reached.
            """
            raise KeyboardInterrupt if False else ValueError("x")
        out = Conference(call).convene("q", ["pluto", "apollo"])
        assert out["data"]["convened"] is False

    def test_convene_survives_garbage_seats(self):
        """Check that convene survives garbage seats."""
        out = Conference(_caller({})).convene("q", None)
        assert out["data"]["convened"] is False


class _CoreStub(BaseModule):
    """Core stub."""
    name = "core"

    def can_handle(self, intent):
        """Return whether this module handles *intent*.

        Args:
            intent: Intent name.

        Returns:
            True if so, otherwise False.
        """
        return intent in ("conference", "what_if")

    def handle(self, intent, entities, context):
        """Handle the ``_CoreStub``.

        Args:
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context (recent turns, user details and similar).

        Returns:
            Response dict with the reply text under ``response``.
        """
        return {"response": "core couldn't", "data": {}, "confidence": 0.3}


class _Seat(BaseModule):
    """Seat."""
    def __init__(self, name, intent, text, raises=False):
        """Initialise the instance.

        Args:
            name: Name to use.
            intent: Intent name.
            text: The text to work on.
            raises (bool): If True, raises. Defaults to ``False``.
        """
        self.name, self._i, self._t, self._r = name, intent, text, raises

    def can_handle(self, intent): 
        """Return whether this module handles *intent*.

        Args:
            intent: Intent name.

        Returns:
            True if so, otherwise False.
        """
        return intent == self._i

    def handle(self, intent, entities, context):
        """Handle the ``_Seat``.

        Args:
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context (recent turns, user details and similar).

        Returns:
            Response dict with the reply text under ``response``.

        Raises:
            RuntimeError: If ``self._r``.
        """
        if self._r:
            raise RuntimeError("boom")
        return {"response": self._t, "data": {"k": 1}, "confidence": 0.9}


def _orch(*mods):
    """Return the orch.

    Args:
        *mods: Extra positional arguments, passed through.

    Returns:
        The orch.
    """
    o = HestiaOrchestrator()
    o.register_hecate(HecateEngine())
    o.register(_CoreStub())
    for m in mods:
        o.register(m)
    return o


class TestOrchestratorWiring:
    """Tests for orchestrator wiring."""
    def test_call_module_reaches_a_module(self):
        """Check that it call module reaches a module."""
        o = _orch(_Seat("pluto", "financial_health", "ok"))
        assert o.call_module("pluto", "financial_health", {}, {})["response"] == "ok"

    def test_call_module_unknown_module_or_intent(self):
        """Check that it call module unknown module or intent."""
        o = _orch(_Seat("pluto", "financial_health", "ok"))
        assert o.call_module("ghost", "x", {}, {}) is None
        assert o.call_module("pluto", "other", {}, {}) is None

    def test_call_module_swallows_errors_and_trips_the_breaker(self):
        """Check that it call module swallows errors and trips the breaker."""
        o = _orch(_Seat("pluto", "financial_health", "x", raises=True))
        for _ in range(10):
            assert o.call_module("pluto", "financial_health", {}, {}) is None

    def test_end_to_end_conference(self):
        """Test end to end conference."""
        o = _orch(_Seat("pluto", "financial_health", "Money is fine."),
                  _Seat("apollo", "get_health_summary", "Sleep is short."))
        o.attach_conference(Conference(o.call_module))
        out = o.dispatch("should I buy this, my budget and my sleep",
                         {"intent": "conference", "entities": {}, "confidence": 0.95})
        assert "Money is fine." in out and "Sleep is short." in out
        assert "core couldn't" not in out

    def test_conference_without_the_layer_keeps_core_reply(self):
        """Check that conference without the layer keeps core reply."""
        o = _orch(_Seat("pluto", "financial_health", "a"), _Seat("apollo", "get_health_summary", "b"))
        out = o.dispatch("my budget and my sleep",
                         {"intent": "conference", "entities": {}, "confidence": 0.95})
        assert out == "core couldn't"

    def test_what_if_end_to_end(self):
        """Check that what if end to end."""
        class W:
            """W."""
            def project(self, q, e): 
                """Stand-in for ``project`` used by this test.

                Args:
                    q: The search query.
                    e: The exception that was raised.

                Returns:
                    Response dict with the reply text under ``response``.
                """
                return {"response": "projected!", "data": {}, "confidence": 0.9}
        o = _orch()
        o.attach_whatif(W())
        out = o.dispatch("what if I cancel netflix",
                         {"intent": "what_if", "entities": {}, "confidence": 0.95})
        assert out == "projected!"

    def test_what_if_layer_failure_keeps_core_reply(self):
        """Check that what if layer failure keeps core reply."""
        class W:
            """W."""
            def project(self, q, e): 
                """Stand-in for ``project`` used by this test.

                Args:
                    q: The search query.
                    e: The exception that was raised.

                Raises:
                    RuntimeError: When this point is reached.
                """
                raise RuntimeError("x")
        o = _orch()
        o.attach_whatif(W())
        out = o.dispatch("what if I cancel netflix",
                         {"intent": "what_if", "entities": {}, "confidence": 0.95})
        assert out == "core couldn't"

    def test_attach_none_turns_it_off(self):
        """Check that attach none turns it off."""
        o = _orch()
        o.attach_whatif(None); o.attach_conference(None)
        out = o.dispatch("what if I cancel netflix",
                         {"intent": "what_if", "entities": {}, "confidence": 0.95})
        assert out == "core couldn't"


# ===========================================================================
# what-if
# ===========================================================================

class _Habit:
    """Habit."""
    def __init__(self, streak=12, best=20, total=80, done=24, possible=30):
        """Initialise the instance.

        Args:
            streak (int): The streak. Defaults to ``12``.
            best (int): The best. Defaults to ``20``.
            total (int): The total. Defaults to ``80``.
            done (int): The done. Defaults to ``24``.
            possible (int): The possible. Defaults to ``30``.
        """
        self.streak, self.best_streak, self.total_completions = streak, best, total
        self._d = (done, possible)

    def window_stats(self, start, end, today): 
        """Return the window stats.

        Args:
            start: Start of the range.
            end: End of the range.
            today: Today's date (injectable for tests).

        Returns:
            The window stats.
        """
        return self._d


class _Goal:
    """Goal."""
    def __init__(self, progress=0.4, status="active", due=None):
        """Initialise the instance.

        Args:
            progress (float): The progress. Defaults to ``0.4``.
            status (str): Status value. Defaults to ``'active'``.
            due: The due. Optional.
        """
        self.progress, self.status, self._due = progress, status, due

    def days_until_due(self, today):
        """Return the days until due.

        Args:
            today: Today's date (injectable for tests).

        Returns:
            The days until due.
        """
        return None if self._due is None else (self._due - today).days


class _Tracker:
    """Tracker."""
    def __init__(self, habits=None, goals=None):
        """Initialise the instance.

        Args:
            habits: The habits. Optional.
            goals: The goals. Optional.
        """
        self._h, self._g = habits or {}, goals or {}
        self.default_grace_days = 0

    def get_habits(self): 
        """Return the habits.

        Returns:
            The habits.
        """
        return self._h
    def get_goals(self): 
        """Return the goals.

        Returns:
            The goals.
        """
        return self._g


class _Artemis:
    """Artemis."""
    def __init__(self, **kw): 
        """Initialise the instance.

        Args:
            **kw: Extra keyword arguments, passed through.
        """
        self.tracker = _Tracker(**kw)


class _Db:
    """Db."""
    def __init__(self, avg=7.0, workouts=3):
        """Initialise the instance.

        Args:
            avg (float): The avg. Defaults to ``7.0``.
            workouts (int): The workouts. Defaults to ``3``.
        """
        self._a, self._w = avg, workouts

    def avg_sleep(self, days): 
        """Return the avg sleep.

        Args:
            days: Number of days.

        Returns:
            The avg sleep.
        """
        return self._a
    def workout_count(self, days): 
        """Return the workout count.

        Args:
            days: Number of days.

        Returns:
            The workout count.
        """
        return self._w


class _Apollo:
    """Apollo."""
    def __init__(self, **kw): 
        """Initialise the instance.

        Args:
            **kw: Extra keyword arguments, passed through.
        """
        self.db = _Db(**kw)


class _Pluto:
    """Pluto."""
    def __init__(self, rows=None, sts=None, boom=False):
        """Initialise the instance.

        Args:
            rows: Database rows. Optional.
            sts: The sts. Optional.
            boom (bool): If True, boom. Defaults to ``False``.
        """
        self.rows, self.sts, self.boom = rows or [], sts, boom

    def handle(self, intent, entities, context):
        """Handle the ``_Pluto``.

        Args:
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context (recent turns, user details and similar).

        Returns:
            Response dict with the reply text under ``response``.

        Raises:
            RuntimeError: If ``self.boom``.
        """
        if self.boom:
            raise RuntimeError("x")
        if intent == "recurring_expenses":
            return {"response": "", "data": {"recurring": self.rows}, "confidence": 0.9}
        if intent == "safe_to_spend":
            return {"response": "", "data": self.sts or {}, "confidence": 0.9}
        return None


NETFLIX = {"key": "netflix", "description": "Netflix", "typical_amount": 649.0,
           "cadence": "monthly", "monthly_cost": 649.0, "next_expected": "2026-10-20",
           "active": True}
GYM = {"key": "gym membership", "description": "Gym membership", "typical_amount": 1500.0,
       "cadence": "monthly", "monthly_cost": 1500.0, "next_expected": "2026-11-02",
       "active": True}
STS = {"budget": 30000.0, "remaining": 10000.0, "per_day": 500.0, "days_left": 26}


def wi(**kw):
    """Return the wi.

    Args:
        **kw: Extra keyword arguments, passed through.

    Returns:
        The wi.
    """
    return WhatIfEngine(today=lambda: TODAY, **kw)


class TestParsers:
    """Tests for parsers."""
    @pytest.mark.parametrize("text,expected", [
        ("cut 500 a month", 500), ("save 1,200 per week", 1200 * 52 / 12),
        ("spend 50 less every day", 50 * 365 / 12), ("6000 a year", 500),
        ("cut 2k", 2000), ("drop 700", 700),
    ])
    def test_amounts(self, text, expected):
        """Test amounts.

        Args:
            text: The text to work on.
            expected: The expected.
        """
        assert parse_amount_per_month(text) == pytest.approx(expected)

    @pytest.mark.parametrize("text", ["cancel 3 subscriptions", "no numbers", "", None])
    def test_not_amounts(self, text):
        """Check behaviour with not amounts.

        Args:
            text: The text to work on.
        """
        assert parse_amount_per_month(text) is None

    @pytest.mark.parametrize("text,expected", [
        ("what if I slept an hour less", {"delta": -1.0}),
        ("what if I sleep 2 hours more", {"delta": 2.0}),
        ("what if I only slept 5 hours", {"target": 5.0}),
        ("what if I slept half an hour less", {"delta": -0.5}),
        ("what if I sleep 1.5 hours extra", {"delta": 1.5}),
    ])
    def test_sleep_changes(self, text, expected):
        """Check that sleep changes.

        Args:
            text: The text to work on.
            expected: The expected.
        """
        assert parse_sleep_change(text) == expected

    @pytest.mark.parametrize("text", ["what if I eat less", "I walked 3 hours", "sleep", ""])
    def test_not_sleep_changes(self, text):
        """Check behaviour with not sleep changes.

        Args:
            text: The text to work on.
        """
        assert parse_sleep_change(text) is None

    def test_threshold_matches_apollos(self):
        """Check that threshold matches apollos."""
        import modules.apollo.engine as apollo_engine
        assert LOW_SLEEP_HOURS == apollo_engine._LOW_SLEEP_THRESHOLD


class TestWhatIfExpense:
    """Tests for what if expense."""
    def test_cancelling_a_detected_subscription(self):
        """Test cancelling a detected subscription."""
        out = wi(pluto=_Pluto([NETFLIX], STS)).project("what if I cancel netflix")
        d = out["data"]
        assert d["kind"] == "cut_expense" and d["matched_recurring"] is True
        assert d["monthly_saving"] == 649 and d["saving_12m"] == 649 * 12
        assert "Netflix" in out["response"] and "7,788" in out["response"]

    def test_safe_to_spend_moves_when_still_due_this_month(self):
        """Check that safe to spend moves when still due this month."""
        d = wi(pluto=_Pluto([NETFLIX], STS)).project("what if I cancel netflix")["data"]
        assert d["safe_per_day_before"] == 500
        assert d["safe_per_day_after"] == pytest.approx((10000 + 649) / 26, abs=0.01)

    def test_safe_to_spend_unchanged_when_due_next_month(self):
        """Check that safe to spend unchanged when due next month."""
        out = wi(pluto=_Pluto([GYM], STS)).project("what if I cancel my gym membership")
        assert "safe_per_day_after" not in out["data"]
        assert "wouldn't move" in out["response"]

    def test_budget_share_is_reported(self):
        """Check that budget share is reported."""
        d = wi(pluto=_Pluto([NETFLIX], STS)).project("what if I cancel netflix")["data"]
        assert d["budget_share"] == pytest.approx(649 / 30000, abs=1e-4)

    def test_stated_amount_without_a_match(self):
        """Check that stated amount without a match."""
        out = wi(pluto=_Pluto([NETFLIX], STS)).project("what if I cut 3000 a month on eating out")
        assert out["data"]["monthly_saving"] == 3000 and out["data"]["matched_recurring"] is False

    def test_stated_amount_via_entities(self):
        """Test stated amount via entities."""
        out = wi(pluto=_Pluto([], None)).project("what if I cut my spending", {"amount": "1,000"})
        assert out["data"]["monthly_saving"] == 1000

    def test_weekly_amount_is_normalised(self):
        """Check that weekly amount is normalised."""
        out = wi(pluto=_Pluto([], None)).project("what if I cut 100 per week")
        assert out["data"]["monthly_saving"] == pytest.approx(100 * 52 / 12, abs=0.01)

    def test_inactive_recurring_charge_is_not_matched(self):
        """Check that inactive recurring charge is not matched."""
        dead = dict(NETFLIX, active=False)
        out = wi(pluto=_Pluto([dead], STS)).project("what if I cancel netflix")
        assert out["data"]["projected"] is False

    def test_unknown_item_with_no_amount_is_not_invented(self):
        """Check behaviour with unknown item with no amount is not invented."""
        out = wi(pluto=_Pluto([NETFLIX], STS)).project("what if I cancel disney")
        assert out["data"]["projected"] is False and "can't project" in out["response"]

    def test_pluto_failure_is_survivable(self):
        """Check that pluto failure is survivable."""
        out = wi(pluto=_Pluto(boom=True)).project("what if I cut 500 a month")
        assert out["data"]["monthly_saving"] == 500

    def test_no_pluto_at_all(self):
        """Check behaviour with no pluto at all."""
        assert wi().project("what if I cancel netflix")["data"]["projected"] is False

    def test_needs_a_cutting_word(self):
        """Check that it needs a cutting word."""
        out = wi(pluto=_Pluto([NETFLIX], STS)).project("what is netflix costing me")
        assert out["data"]["projected"] is False

    def test_zero_budget_does_not_divide(self):
        """Check that zero budget does not divide."""
        sts = dict(STS, budget=0)
        out = wi(pluto=_Pluto([NETFLIX], sts)).project("what if I cancel netflix")
        assert "budget_share" not in out["data"]


class TestWhatIfHabit:
    """Tests for what if habit."""
    def _eng(self, **hk):
        """Return the eng.

        Args:
            **hk: Extra keyword arguments, passed through.

        Returns:
            The eng.
        """
        return wi(artemis=_Artemis(habits={"meditation": _Habit(**hk), "running": _Habit()}),
                  apollo=_Apollo())

    def test_stopping_a_habit_reports_streak_and_rate(self):
        """Check that stopping a habit reports streak and rate."""
        out = self._eng().project("what if I stop meditating")
        d = out["data"]
        assert d["habit"] == "meditation" and d["streak"] == 12 and d["best_streak"] == 20
        assert d["last_30_done"] == 24 and d["completion_rate"] == pytest.approx(0.8)
        assert "12-day" in out["response"] and "best is 20" in out["response"]
        assert "not a prediction" in out["response"]

    def test_best_streak_wording(self):
        """Test best streak wording."""
        out = self._eng(streak=20, best=20).project("what if I stop meditating")
        assert "your best so far" in out["response"]

    def test_no_live_streak(self):
        """Check behaviour with no live streak."""
        out = self._eng(streak=0, best=5).project("what if I stop meditating")
        assert "no live streak" in out["response"]

    def test_fitness_habit_pulls_in_apollo_workouts(self):
        """Check that fitness habit pulls in apollo workouts."""
        out = self._eng().project("what if I stop running")
        assert out["data"]["linked"] and "3 workout" in out["data"]["linked"][0]

    def test_related_goal_is_mentioned(self):
        """Check that related goal is mentioned."""
        eng = wi(artemis=_Artemis(habits={"meditation": _Habit()},
                                  goals={"meditation retreat": _Goal(0.5)}))
        out = eng.project("what if I stop meditating")
        assert any("50% done" in l for l in out["data"]["linked"])

    def test_completed_goal_is_not_mentioned(self):
        """Check that completed goal is not mentioned."""
        eng = wi(artemis=_Artemis(habits={"meditation": _Habit()},
                                  goals={"meditation retreat": _Goal(1.0, status="completed")}))
        assert self._linked(eng) == []

    @staticmethod
    def _linked(eng):
        """Return the linked.

        Args:
            eng: The eng.

        Returns:
            The linked.
        """
        return eng.project("what if I stop meditating")["data"]["linked"]

    def test_unknown_habit_falls_through_to_unsupported(self):
        """Check behaviour with unknown habit falls through to unsupported."""
        out = self._eng().project("what if I stop knitting")
        assert out["data"]["projected"] is False

    def test_requires_a_quitting_word(self):
        """Test requires a quitting word."""
        out = self._eng().project("how is my meditation going")
        assert out["data"]["projected"] is False

    def test_explicit_habit_entity(self):
        """Test explicit habit entity."""
        out = self._eng().project("what if", {"habit": "meditation"})
        assert out["data"]["habit"] == "meditation"

    def test_no_history_still_answers(self):
        """Check behaviour with no history still answers."""
        eng = wi(artemis=_Artemis(habits={"meditation": _Habit(done=0, possible=0, total=4)}))
        out = eng.project("what if I stop meditating")
        assert out["data"]["completion_rate"] is None and "4 time(s)" in out["response"]

    def test_longest_habit_name_wins(self):
        """Check that longest habit name wins."""
        eng = wi(artemis=_Artemis(habits={"run": _Habit(streak=1), "run club": _Habit(streak=9)}))
        assert eng.project("what if I stop run club")["data"]["habit"] == "run club"


class TestWhatIfSleep:
    """Tests for what if sleep."""
    def test_dropping_below_the_line(self):
        """Test dropping below the line."""
        out = wi(apollo=_Apollo(avg=6.5)).project("what if I slept an hour less")
        d = out["data"]
        assert d["current_avg"] == 6.5 and d["new_avg"] == 5.5 and d["crosses_low_sleep_line"]
        assert "burnout" in out["response"] and "7.0h less over a week" in out["response"]

    def test_staying_above_the_line(self):
        """Test staying above the line."""
        out = wi(apollo=_Apollo(avg=8.0)).project("what if I slept an hour less")
        assert "stay above" in out["response"] and not out["data"]["crosses_low_sleep_line"]

    def test_already_below(self):
        """Test already below."""
        out = wi(apollo=_Apollo(avg=5.0)).project("what if I slept an hour less")
        assert "already" in out["response"]

    def test_recovering_above_the_line(self):
        """Test recovering above the line."""
        out = wi(apollo=_Apollo(avg=5.0)).project("what if I slept 2 hours more")
        assert "back above" in out["response"]

    def test_target_hours(self):
        """Test target hours."""
        d = wi(apollo=_Apollo(avg=7.0)).project("what if I only slept 5 hours")["data"]
        assert d["new_avg"] == 5.0 and d["weekly_change_hours"] == -14.0

    def test_no_change(self):
        """Check behaviour with no change."""
        out = wi(apollo=_Apollo(avg=7.0)).project("what if I only slept 7 hours")
        assert "about what you already get" in out["response"]

    def test_no_sleep_data(self):
        """Check behaviour with no sleep data."""
        out = wi(apollo=_Apollo(avg=None)).project("what if I slept an hour less")
        assert out["data"]["projected"] is False and "Log a few nights" in out["response"]

    def test_never_negative(self):
        """Check behaviour with never negative."""
        d = wi(apollo=_Apollo(avg=0.5)).project("what if I slept 3 hours less")["data"]
        assert d["new_avg"] == 0.0


class TestWhatIfGeneral:
    """Tests for what if general."""
    def test_unsupported_lists_what_is_supported(self):
        """Check that unsupported lists what is supported."""
        out = wi().project("what if I move to Berlin")
        assert out["data"]["projected"] is False and "netflix" in out["response"].lower()

    @pytest.mark.parametrize("q", ["", None])
    def test_empty_query(self, q):
        """Check behaviour with empty query.

        Args:
            q: The search query.
        """
        assert wi().project(q)["data"]["projected"] is False

    def test_never_raises(self):
        """Check behaviour with never raises."""
        class Bad:
            """Bad."""
            tracker = property(lambda s: (_ for _ in ()).throw(RuntimeError("x")))
        out = wi(artemis=Bad()).project("what if I stop meditating")
        assert out["response"]

    def test_read_only(self):
        """Check that it read only."""
        pluto = _Pluto([NETFLIX], STS)
        seen = []
        orig = pluto.handle
        pluto.handle = lambda i, e, c: (seen.append(i), orig(i, e, c))[1]
        wi(pluto=pluto).project("what if I cancel netflix")
        assert set(seen) <= {"recurring_expenses", "safe_to_spend"}


# ===========================================================================
# Weekly critical path
# ===========================================================================

class _Hermes:
    """Hermes."""
    def __init__(self, events=None, connected=True, boom=False):
        """Initialise the instance.

        Args:
            events: Events to work on. Optional.
            connected (bool): If True, connected. Defaults to ``True``.
            boom (bool): If True, boom. Defaults to ``False``.
        """
        self.events, self.connected, self.boom = events or [], connected, boom

    def handle(self, intent, entities, context):
        """Handle the ``_Hermes``.

        Args:
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context (recent turns, user details and similar).

        Returns:
            Response dict with the reply text under ``response``.

        Raises:
            RuntimeError: If ``self.boom``.
        """
        if self.boom:
            raise RuntimeError("x")
        return {"response": "", "data": {"events": self.events} if self.connected else {},
                "confidence": 0.9}


@pytest.fixture
def agenda():
    """Provide agenda for the tests.

    Returns:
        The agenda.
    """
    pytest.importorskip("yaml")
    try:
        import modules.chronos.agenda as a
    except ImportError as e:
        pytest.skip(str(e))
    return a


NOW = datetime(2026, 10, 5, 9, 0, tzinfo=timezone.utc)


def focus(agenda, **kw):
    """Return the focus.

    Args:
        agenda: The agenda.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The focus.
    """
    return agenda.build_week_focus(None, timezone.utc, NOW, **kw)


def ev(day, title, start="10:00", end="11:00"):
    """Return the ev.

    Args:
        day: The day to use.
        title: Title text.
        start (str): Start of the range. Defaults to ``'10:00'``.
        end (str): End of the range. Defaults to ``'11:00'``.

    Returns:
        The ev.
    """
    d = TODAY + timedelta(days=day)
    return {"title": title, "start": f"{d}T{start}:00+00:00", "end": f"{d}T{end}:00+00:00"}


def allday(day, title):
    """Return the allday.

    Args:
        day: The day to use.
        title: Title text.

    Returns:
        The allday.
    """
    return {"title": title, "start": str(TODAY + timedelta(days=day)), "end": str(TODAY + timedelta(days=day + 1))}


class TestWeekFocus:
    """Tests for week focus."""
    def test_nothing_pressing(self, agenda):
        """Test nothing pressing.

        Args:
            agenda: The agenda.
        """
        f = focus(agenda)
        assert f.items == [] and "Nothing looks pressing" in agenda.format_week_focus(f)

    def test_overdue_goal_outranks_a_due_goal(self, agenda):
        """Check that overdue goal outranks a due goal.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"tax filing": _Goal(0.1, due=TODAY - timedelta(days=2)),
                              "report": _Goal(0.2, due=TODAY + timedelta(days=2))})
        f = focus(agenda, artemis=art)
        assert [i.text for i in f.items] == ["tax filing", "report"]
        assert "overdue by 2 days" in f.items[0].why

    def test_less_finished_goal_ranks_higher(self, agenda):
        """Check that less finished goal ranks higher.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"a": _Goal(0.9, due=TODAY + timedelta(days=3)),
                              "b": _Goal(0.1, due=TODAY + timedelta(days=3))})
        assert [i.text for i in focus(agenda, artemis=art).items] == ["b", "a"]

    def test_goal_outside_the_window_is_ignored(self, agenda):
        """Check that goal outside the window is ignored.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"later": _Goal(0.0, due=TODAY + timedelta(days=30)),
                              "undated": _Goal(0.0)})
        assert focus(agenda, artemis=art).items == []

    def test_inactive_goal_is_ignored(self, agenda):
        """Check that inactive goal is ignored.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"done": _Goal(0.1, status="completed", due=TODAY + timedelta(days=1))})
        assert focus(agenda, artemis=art).items == []

    def test_busy_calendar_raises_a_goals_urgency(self, agenda):
        """Check that busy calendar raises a goals urgency.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"report": _Goal(0.3, due=TODAY + timedelta(days=3))})
        free = focus(agenda, artemis=art, hermes=_Hermes([ev(6, "dentist")])).items[0]
        busy = focus(agenda, artemis=art, hermes=_Hermes(
            [allday(0, "offsite"), allday(1, "travel"), allday(2, "wedding")])).items[0]
        assert busy.open_days < free.open_days and busy.score > free.score
        assert "open day" in busy.why

    def test_long_meetings_make_a_day_busy(self, agenda):
        """Check that long meetings make a day busy.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"report": _Goal(0.3, due=TODAY + timedelta(days=1))})
        h = _Hermes([ev(0, "workshop", "09:00", "14:00"), ev(1, "board", "09:00", "15:00")])
        assert focus(agenda, artemis=art, hermes=h).items[0].open_days == 0

    def test_calendar_deadline_is_picked_up(self, agenda):
        """Check that calendar deadline is picked up.

        Args:
            agenda: The agenda.
        """
        f = focus(agenda, hermes=_Hermes([ev(2, "GATE exam"), ev(2, "lunch")]))
        assert [i.text for i in f.items] == ["GATE exam"] and f.items[0].source == "calendar"

    def test_deadline_outside_window_ignored(self, agenda):
        """Test deadline outside window ignored.

        Args:
            agenda: The agenda.
        """
        assert focus(agenda, hermes=_Hermes([ev(10, "exam")])).items == []

    def test_streak_ending_today_is_surfaced(self, agenda):
        """Check that streak ending today is surfaced.

        Args:
            agenda: The agenda.
        """
        class H(_Habit):
            """H."""
            def streak_ends_if_skipped_today(self, today, grace): 
                """Stand-in for ``streak_ends_if_skipped_today`` used by this test.

                Args:
                    today: Today's date (injectable for tests).
                    grace: The grace.

                Returns:
                    The streak ends if skipped today.
                """
                return True
        f = focus(agenda, artemis=_Artemis(habits={"meditation": H(streak=10)}))
        assert f.items and f.items[0].source == "habit" and "10-day" in f.items[0].why

    def test_short_streaks_are_not_surfaced(self, agenda):
        """Check that short streaks are not surfaced.

        Args:
            agenda: The agenda.
        """
        class H(_Habit):
            """H."""
            def streak_ends_if_skipped_today(self, today, grace): 
                """Stand-in for ``streak_ends_if_skipped_today`` used by this test.

                Args:
                    today: Today's date (injectable for tests).
                    grace: The grace.

                Returns:
                    The streak ends if skipped today.
                """
                return True
        assert focus(agenda, artemis=_Artemis(habits={"x": H(streak=2)})).items == []

    def test_limit_and_considered_count(self, agenda):
        """Check that it limit and considered count.

        Args:
            agenda: The agenda.
        """
        goals = {f"g{i}": _Goal(0.1 * i / 10, due=TODAY + timedelta(days=1 + i % 5)) for i in range(9)}
        f = focus(agenda, artemis=_Artemis(goals=goals), limit=3)
        assert len(f.items) == 3 and f.considered == 9
        assert "out of 9" in agenda.format_week_focus(f)

    def test_ranking_is_deterministic(self, agenda):
        """Check that ranking is deterministic.

        Args:
            agenda: The agenda.
        """
        goals = {n: _Goal(0.5, due=TODAY + timedelta(days=3)) for n in ("b", "a", "c")}
        a = [i.text for i in focus(agenda, artemis=_Artemis(goals=goals)).items]
        b = [i.text for i in focus(agenda, artemis=_Artemis(goals=dict(reversed(list(goals.items()))))).items]
        assert a == b == ["a", "b", "c"]

    def test_duplicates_collapse(self, agenda):
        """Test duplicates collapse.

        Args:
            agenda: The agenda.
        """
        h = _Hermes([ev(1, "exam"), ev(1, "exam", "14:00", "15:00")])
        assert len(focus(agenda, hermes=h).items) == 1

    def test_disconnected_calendar_is_noted_not_fatal(self, agenda):
        """Check that disconnected calendar is noted not fatal.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"report": _Goal(0.2, due=TODAY + timedelta(days=2))})
        f = focus(agenda, artemis=art, hermes=_Hermes(connected=False))
        assert f.items and any("calendar" in n.lower() for n in f.notes)

    def test_failing_calendar_is_noted_not_fatal(self, agenda):
        """Check that failing calendar is noted not fatal.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"report": _Goal(0.2, due=TODAY + timedelta(days=2))})
        f = focus(agenda, artemis=art, hermes=_Hermes(boom=True))
        assert f.items and f.notes

    def test_window_is_clamped(self, agenda):
        """Check that window is clamped.

        Args:
            agenda: The agenda.
        """
        assert focus(agenda, days=99).days == 14 and focus(agenda, days=0).days == 1

    def test_single_item_wording(self, agenda):
        """Test single item wording.

        Args:
            agenda: The agenda.
        """
        art = _Artemis(goals={"report": _Goal(0.2, due=TODAY + timedelta(days=2))})
        assert "is the one thing" in agenda.format_week_focus(focus(agenda, artemis=art))

    def test_to_dict_is_json_friendly(self, agenda):
        """Check that to dict is json friendly.

        Args:
            agenda: The agenda.
        """
        import json
        art = _Artemis(goals={"report": _Goal(0.2, due=TODAY + timedelta(days=2))})
        json.dumps([i.to_dict() for i in focus(agenda, artemis=art).items])

    def test_chronos_intent_is_declared_and_registered(self):
        """Check that chronos intent is declared and registered."""
        from modules.hecate.intent_registry import module_for_intent
        assert module_for_intent("weekly_focus") == "chronos"
        for name in ("audit_routing", "conference", "what_if"):
            assert module_for_intent(name) == "core"
