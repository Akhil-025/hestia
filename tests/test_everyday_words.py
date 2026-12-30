"""What a run of 44,000 phrasings and 9,000 real requests found (28 December 2026)."""
import time
from types import SimpleNamespace

import pytest

from core.llm_shape import fit, shape_of
from core.politeness import bare


@pytest.mark.parametrize("said, meant", [
    ("hey hestia what time is it", "what time is it"), ("Hestia, open notepad please", "open notepad"),
    ("could you please check my email, thanks", "check my email"), ("I want you to remind me at 5pm please, Hestia", "remind me at 5pm"),
    ("Um, so, open Spotify", "open Spotify"), ("can you tell me what the weather is?", "what the weather is?"),
    ("can you order me a pizza?", "order me a pizza?"), (", open notepad", "open notepad")])
def test_courtesies_are_taken_off(said, meant):
    assert bare(said) == meant and bare(meant) == meant


@pytest.mark.parametrize("said", [
    "can you swim", "can you hear me?", "how do you say please", "translate to hindi: sit down please", "hestia was the goddess of the hearth, right?",
    "hey there", "please", "thanks", "hestia", "ok", "so sad", "add a habit: drink water please", "translate thank you", "tell me about yourself", ""])
def test_words_that_belong_to_the_request_stay(said):
    assert bare(said) == said


def test_a_polite_request_is_understood_like_the_plain_one():
    from core.nlu import HestiaNLU
    n = HestiaNLU(use_known=True)
    n._health_check = lambda: False
    for t in ("what time is it", "do i have any new emails", "take a note: buy M6 bolts", "what are my goals"):
        want = n.understand(t, [])["intent"]
        assert want != "chat"
        for v in (f"hey hestia {t}", f"please {t}", f"{t} please, hestia" if ":" not in t else t):
            assert n.understand(v, [])["intent"] == want, v


def _orchestrator(slot="to", module="hermes"):
    from modules.hestia.orchestrator import HestiaOrchestrator, PendingSlotFill
    o = HestiaOrchestrator.__new__(HestiaOrchestrator)
    o._pending_slot = PendingSlotFill(module=module, intent="send_email", entities={}, missing_slot=slot, created_at=time.time())
    return o


@pytest.mark.parametrize("slot, module, said, intent, source, new", [
    ("to", "hermes", "what time is it", "get_time", "example", True), ("to", "hermes", "take a note: buy bolts", "take_note", "slots", True),
    ("to", "hermes", "raj at gmail dot com", "chat", "nlu", False), ("to", "hermes", "Priya", "mnemosyne_person_info", "nlu", False),
    ("to", "hermes", "never mind", "dionysus_game_move", "skill", False), ("body", "hermes", "remind me to call him tomorrow", "set_reminder", "alias", False),
    ("body", "hermes", "open notepad and type hello", "tethys_screen_do", "skill", True),
    ("answer", "mnemosyne", "stop the quiz", "answer_quiz", "example", False)])
def test_a_new_request_is_not_taken_as_the_missing_address(slot, module, said, intent, source, new):
    assert _orchestrator(slot, module)._is_new_request(said, {"intent": intent, "source": source}) is new


def test_the_answer_of_a_model_gets_the_shape_that_was_asked_for():
    s = shape_of('Reply as {"corrected": "...", "changes": [{"type": "...", "why": "..."}], "notes": ["..."], "score": 3}')
    assert s == {"corrected": "text", "changes": "list", "type": "text", "why": "text", "notes": "texts"}
    assert fit({"corrected": ["a", "b"], "changes": 7, "notes": "one", "score": 3}, s) == {"corrected": "a; b", "changes": [], "notes": ["one"], "score": 3}
    assert fit({"corrected": {"x": "a"}, "changes": {"type": ["u"]}, "notes": [{"n": "k"}], "other": [1]}, s) == {"corrected": "a", "changes": [{"type": "u"}], "notes": ["k"], "other": [1]}
    assert fit({"corrected": None, "changes": None}, s) == {"corrected": None, "changes": None} and fit([1], s) == [1]


def test_figures_of_a_company_and_the_name_of_a_bond():
    from modules.pluto.fundamentals import FundamentalsManager
    from modules.pluto.planning import parse_amount
    assert FundamentalsManager._v({"fcf": "500 crore"}, "fcf") == 5e9 and parse_amount("500 crore") is None


def test_which_papers_cite_each_other():
    from modules.athena.services.citation_graph_service import parse_graph_request
    assert parse_graph_request("show me which of my papers cite each other") == ("", "")
    assert parse_graph_request("which of my papers on fuel cells cite each other") == ("fuel cells", "")
    assert parse_graph_request("who cites attention is all you need") == ("", "attention is all you need")


def test_one_question_is_not_spelled_out():
    from modules.metis.engine import _clarify
    assert _clarify("Which file?")["response"] == "Which file?" and _clarify(["A?", "B?"])["response"] == "A? B?"


def test_continuity_with_sentences_instead_of_parts():
    from modules.orpheus.bible import check_continuity
    facts = [{"kind": "character", "subject": "Mira", "fact": "green eyes"}]
    assert check_continuity("X", facts, "Mira has blue eyes", lambda p: {"issues": ["eyes"]}) == []
    assert len(check_continuity("X", facts, "Mira has blue eyes", lambda p: {"issues": [{"fact": "green", "draft": "blue eyes"}]})) == 1


def test_which_holidays_this_year_is_not_about_today(monkeypatch):
    from modules.chronos import engine
    monkeypatch.setattr(engine, "public_holidays", lambda y, c: [{"localName": "Diwali", "name": "Diwali"}])
    ch = SimpleNamespace(_tz="Asia/Kolkata", _now_in=lambda tz: __import__("datetime").datetime(2026, 12, 28, 9, tzinfo=__import__("datetime").timezone.utc))
    assert "India has 1 public holidays in 2026" in engine.ChronosEngine._get_holiday(ch, {"raw_query": "what public holidays are there this year"})["response"]


def test_a_story_written_in_the_wrong_shape_is_asked_again(monkeypatch):
    from core import creative
    replies = iter(['{"title": "X", "episodes": "some words"}', '{"title": ["The hostel"], "episodes": [{"title": "One"}, {"title": "Two"}, {"title": "Three"}]}'])
    monkeypatch.setattr(creative, "write", lambda *a, **k: (next(replies), "test"))
    d, _ = creative.write_json('Form: {"title": "...", "episodes": [{"title": "..."}]}', lambda x: bool(x["title"]) and len(x["episodes"]) >= 3)
    assert d["title"] == "The hostel" and len(d["episodes"]) == 3


def test_a_quiz_and_conflicts_without_a_list():
    import json
    from modules.mnemosyne.quiz_engine import QuizEngine
    q = QuizEngine.__new__(QuizEngine)
    for bad in (None, 7, {"a": 1}, "words"):
        q.llm = SimpleNamespace(generate=lambda *a, **k: json.dumps({"questions": bad}))
        assert q.generate_quiz(["Entropy is disorder."], "entropy") == []
