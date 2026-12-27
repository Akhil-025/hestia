"""Self-improvement and rectification: learning from corrections, rephrase detection, learned shortcuts, self-check."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from core.self_improve import Rectifier, correction_text, normalise
from core import self_check


def _rect(tmp_path, router=None, **kw):
    """Return the rect.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        router: The router. Optional.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The rect.
    """
    calls = {"retrain": 0, "aliases": 0}
    r = Rectifier(router=router or (lambda t: ("apollo_track_sleep", 0.9)),
                  retrain=lambda: calls.__setitem__("retrain", calls["retrain"] + 1),
                  on_aliases_changed=lambda: calls.__setitem__("aliases", calls["aliases"] + 1),
                  labels_path=tmp_path / "labels.jsonl", learned_path=tmp_path / "learned.yaml",
                  feedback_path=tmp_path / "feedback.jsonl", **kw)
    return r, calls


@pytest.mark.parametrize("note,expected", [
    ("that was wrong, I meant log my sleep", "log my sleep"),
    ("wrong! i wanted show my budget", "show my budget"),
    ("no, I meant: add a reminder", "add a reminder"),
])
def test_correction_text_strips_the_complaint(note, expected):
    """Check that correction text strips the complaint.

    Args:
        note: Note text.
        expected: The expected.
    """
    assert correction_text(note) == expected


def test_learning_writes_a_label_and_promotes_after_two(tmp_path, monkeypatch):
    """Check that learning writes a label and promotes after two.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    monkeypatch.setattr(Rectifier, "_retrain_async", lambda self: self.retrain())
    r, calls = _rect(tmp_path)
    first = r.learn("zonked out at 11", "chat_smalltalk", "I meant log my sleep")
    assert first.learned and first.correct_intent == "apollo_track_sleep" and not first.promoted
    labels = [json.loads(l) for l in (tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert labels[0]["intent"] == "apollo_track_sleep" and labels[0]["source"] == "correction"
    assert calls["retrain"] == 1
    second = r.learn("zonked out at 11", "chat_smalltalk", "I meant log my sleep")
    assert second.promoted
    assert r.learned() == {normalise("zonked out at 11"): "apollo_track_sleep"}
    assert calls["aliases"] == 1


def test_no_guessing_when_the_correction_is_unclear(tmp_path):
    """Check behaviour with no guessing when the correction is unclear.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path, router=lambda t: ("chat", 0.3))
    lesson = r.learn("blah", "apollo_track_sleep", "that was wrong")
    assert not lesson.learned and not (tmp_path / "labels.jsonl").exists()


def test_same_answer_is_not_learned(tmp_path):
    """Check that same answer is not learned.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path, router=lambda t: ("apollo_track_sleep", 0.95))
    assert not r.learn("slept at 11", "apollo_track_sleep", "I meant log my sleep").learned


def test_intent_named_directly_is_accepted(tmp_path):
    """Check that intent named directly is accepted.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path, router=None)
    lesson = r.learn("how did I sleep", "chat", "I meant apollo_get_sleep_quality")
    assert lesson.learned and lesson.correct_intent == "apollo_get_sleep_quality"


def test_risky_intents_never_become_shortcuts(tmp_path):
    """Check that risky intents never become shortcuts.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path, router=lambda t: ("delete_notes", 0.95))
    for _ in range(3):
        r.learn("clean slate please", "chat_smalltalk", "I meant delete my notes")
    assert r.learned() == {}


def test_forget_and_summary(tmp_path):
    """Check that it forget and summary.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path)
    r._write_learned({"zonked out": "apollo_track_sleep"})
    assert r.summary()["shortcuts"] == {"zonked out": "apollo_track_sleep"}
    assert r.forget("Zonked out") == "apollo_track_sleep"
    assert r.forget("zonked out") is None
    assert r.learned() == {}


def test_quick_rephrase_marks_previous_answer_doubtful(tmp_path):
    """Check that quick rephrase marks previous answer doubtful.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    t = [1000.0]
    r, _ = _rect(tmp_path, clock=lambda: t[0])
    assert not r.observe({"query": "show my spending this week", "intent": "pluto_net_worth", "module": "pluto"})
    t[0] += 20
    assert r.observe({"query": "show my spending for this week", "intent": "pluto_spending_report", "module": "pluto"})
    fb = [json.loads(l) for l in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    assert fb[0]["intent"] == "pluto_net_worth" and fb[0]["implicit"] is True
    # unrelated follow-up or a long pause is not a rephrase
    t[0] += 500
    assert not r.observe({"query": "what's the weather", "intent": "get_weather"})


def test_alias_resolver_loads_learned_shortcuts_but_yours_win(tmp_path):
    """Check that alias resolver loads learned shortcuts but yours win.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    from core.intent_aliases import IntentAliasResolver
    learned = tmp_path / "learned.yaml"
    learned.write_text(yaml.safe_dump({"apollo_track_sleep": [{"phrase": "zonked out at eleven", "match": "exact"}],
                                        "no_such_intent": ["not a real thing"],
                                        "delete_notes": ["wipe it all"]}), encoding="utf-8")
    res = IntentAliasResolver(learned_path=learned)
    hit = res.resolve_result("zonked out at eleven")
    assert hit and hit["intent"] == "apollo_track_sleep"
    assert res.resolve_result("not a real thing") is None
    assert res.resolve_result("wipe it all") is None
    assert res.learned_count == 1


def test_nlu_reload_picks_up_new_shortcut(tmp_path, monkeypatch):
    """Check that nlu reload picks up new shortcut.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    from core.nlu import HestiaNLU
    import core.intent_aliases as ia
    learned = tmp_path / "learned.yaml"
    monkeypatch.setattr(ia, "_LEARNED_PATH", learned)
    nlu = HestiaNLU.__new__(HestiaNLU)
    from modules.hecate.intent_registry import ALL_INTENTS
    from core.nlu_cache import NLUCache
    nlu.valid_intents = set(ALL_INTENTS)
    nlu._aliases = ia.IntentAliasResolver(valid_intents=nlu.valid_intents)
    nlu._cache = NLUCache(ttl_seconds=60)
    assert nlu._aliases.resolve_result("zonked out at eleven") is None
    learned.write_text(yaml.safe_dump({"apollo_track_sleep": ["zonked out at eleven"]}), encoding="utf-8")
    nlu.reload_aliases()
    assert nlu._aliases.resolve_result("zonked out at eleven")["intent"] == "apollo_track_sleep"


class _Diag:
    """Diag."""
    def __init__(self, recs):
        """Initialise the instance.

        Args:
            recs: The recs.
        """
        self.recs = recs

    def recent_decisions(self, n=10):
        """Return the recent decisions.

        Args:
            n (int): How many items to return. Defaults to ``10``.

        Returns:
            The recent decisions.
        """
        return self.recs

    def record_feedback(self, note):
        """Record feedback.

        Args:
            note: Note text.

        Returns:
            The result of record feedback.
        """
        return "Thanks, noted."


def _core(diag):
    """Return the core.

    Args:
        diag: The diag.

    Returns:
        The core.
    """
    from modules.hestia.core_module import CoreModule
    return CoreModule(memory=None, ollama_cfg={}, diagnostics=diag)


def test_report_mistake_learns_the_right_answer(tmp_path):
    """Check that it report mistake learns the right answer.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path)
    core = _core(_Diag([{"query": "zonked out at 11", "intent": "chat_smalltalk"},
                        {"query": "that was wrong", "intent": "report_mistake"}]))
    core.attach_self_improvement(r, lambda: None)
    out = core.handle("report_mistake", {"raw_query": "that was wrong, I meant log my sleep"}, {})
    assert out["data"]["learned"] and out["data"]["correct_intent"] == "apollo_track_sleep"
    assert "track sleep" in out["response"].lower()


def test_report_mistake_without_rectifier_still_works():
    """Check that it report mistake without rectifier still works."""
    core = _core(_Diag([{"query": "x", "intent": "chat"}]))
    out = core.handle("report_mistake", {"raw_query": "that was wrong"}, {})
    assert out["response"] == "Thanks, noted."


def test_learning_report_and_forget_intents(tmp_path):
    """Check that learning report and forget intents.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path)
    core = _core(_Diag([]))
    core.attach_self_improvement(r, lambda: None)
    assert "nothing learned" in core.handle("learning_report", {"raw_query": "what have you learned"}, {})["response"].lower()
    r._write_learned({"zonked out": "apollo_track_sleep"})
    rep = core.handle("learning_report", {"raw_query": "what have you learned"}, {})["response"]
    assert "zonked out" in rep
    out = core.handle("forget_learned", {"raw_query": "forget the shortcut for zonked out"}, {})
    assert "forgotten" in out["response"].lower() and r.learned() == {}


def test_self_check_fixes_bad_learned_shortcuts(tmp_path):
    """Check that self check fixes bad learned shortcuts.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    r, _ = _rect(tmp_path)
    r._write_learned({"zonked out": "apollo_track_sleep", "ghost phrase": "no_longer_exists"})
    rep = self_check.run(rectifier=r, routing=False, report_path=tmp_path / "sc.json")
    assert any(f.fixed and "no longer exists" in f.text for f in rep.findings)
    assert r.learned() == {"zonked out": "apollo_track_sleep"}
    saved = json.loads((tmp_path / "sc.json").read_text(encoding="utf-8"))
    assert saved["findings"]


def test_self_check_reports_module_refusing_its_intents():
    """Check that self check reports module refusing its intents."""
    class Refuser:
        """Refuser."""
        def can_handle(self, intent):
            """Stand-in for ``can_handle`` used by this test.

            Args:
                intent: Intent name.

            Returns:
                True if so, otherwise False.
            """
            return False

    class Orch:
        """Orch."""
        _modules = {"orpheus": Refuser()}

    found = self_check.check_modules(Orch())
    assert found and found[0].severity == "error" and "orpheus" in found[0].text


def test_self_check_retrains_stale_classifier(tmp_path):
    """Check that self check retrains stale classifier.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    labels = tmp_path / "labels.jsonl"
    labels.write_text("{}\n", encoding="utf-8")

    class Clf:
        """Clf."""
        enabled, ready = True, True
        model_path = str(tmp_path / "missing.joblib")
        trained = 0

        def train(self):
            """Stand-in for ``train`` used by this test."""
            Clf.trained += 1

    found = self_check.check_classifier(Clf(), labels)
    assert found[0].fixed


def test_self_check_routing_is_clean_on_this_build():
    """Check that self check routing is clean on this build."""
    found = self_check.check_routing()
    assert all(f.severity == "info" for f in found), [f.text for f in found]


def test_report_summary_wording():
    """Check that it report summary wording."""
    rep = self_check.Report("now", 0.1, [self_check.Finding("a", "warn", "fixed x", fixed=True),
                                          self_check.Finding("b", "error", "broken y")])
    s = rep.summary()
    assert "fixed 1 thing" in s and "broken y" in s


def test_heartbeat_runs_self_check_once_per_night(monkeypatch):
    """Check that heartbeat runs self check once per night.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    from core import heartbeat as hb
    from datetime import datetime as real_dt

    class Night(real_dt):
        """Night."""
        @classmethod
        def now(cls, tz=None):
            """Stand-in for ``now`` used by this test.

            Args:
                tz: Time zone to use. Optional.

            Returns:
                The now.
            """
            return real_dt(2026, 12, 18, 3, 0)

    monkeypatch.setattr(hb, "datetime", Night)
    h = hb.HestiaHeartbeat.__new__(hb.HestiaHeartbeat)
    n = {"c": 0}
    h.self_check = lambda: (n.__setitem__("c", n["c"] + 1), self_check.Report("n", 0, []))[1]
    h._last_self_check_date = None
    h._maybe_run_self_check()
    h._maybe_run_self_check()
    assert n["c"] == 1
