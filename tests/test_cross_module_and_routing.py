"""Cross-module events (modules reacting to each other) and the offline routing safeguards."""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules.base import BaseModule  # noqa: E402


# ====================================================================== events between modules

def _artemis(tmp_path, habits=("gym", "read 20 pages", "writing", "brunch", "bread baking"), **kw):
    """Return the artemis.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        habits: The habits.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The artemis.
    """
    from modules.artemis.engine import ArtemisEngine
    from modules.artemis.tracker import ArtemisTracker
    t = ArtemisTracker(path=Path(tmp_path) / "a.json")
    for h in habits:
        t.add_habit(h)
    said = []
    return ArtemisEngine(tracker=t, llm=object(), notify=said.append, **kw), t, said


class TestHabitLinks:
    """Tests for habit links."""
    @pytest.mark.parametrize("topic,payload,expected", [
        ("apollo.workout_logged", {"type": "gym"}, ["gym"]),
        ("apollo.workout_logged", {"type": "strength"}, ["gym"]),              # "gym" is a workout word
        ("orpheus.words_logged", {"words": 500}, ["writing"]),
        ("dionysus.item_finished", {"kind": "read"}, ["read 20 pages"]),
        ("dionysus.item_finished", {"kind": "watch"}, []),
        ("chronos.anything", {}, []),
    ])
    def test_matching(self, tmp_path, topic, payload, expected):
        """Test matching.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            topic: The topic.
            payload: Request or event payload.
            expected: The expected.
        """
        art, _, _ = _artemis(tmp_path)
        assert art.linked_habits(topic, payload) == expected

    def test_whole_words_only(self, tmp_path):
        """Check that whole words only.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        art, _, _ = _artemis(tmp_path, habits=("brunch", "bread baking", "run"))
        assert art.linked_habits("dionysus.item_finished", {"kind": "read"}) == []          # not "bread"
        assert art.linked_habits("apollo.workout_logged", {"type": "run"}) == ["run"]       # not "brunch"

    def test_paused_done_and_overrides(self, tmp_path):
        """Test paused done and overrides.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        art, t, _ = _artemis(tmp_path, habits=("gym", "morning run"),
                             habit_links={"morning run": ["apollo.workout_logged"]})
        assert art.linked_habits("apollo.workout_logged", {"type": "swim"}) == ["morning run"]
        t.complete_habit("morning run")
        assert art.linked_habits("apollo.workout_logged", {"type": "swim"}) == ["gym"]    # falls back to words
        t.pause_habit("gym", None)
        assert art.linked_habits("apollo.workout_logged", {"type": "gym"}) == []
        off, _, _ = _artemis(tmp_path / "x", habit_links=False)
        assert off.linked_habits("apollo.workout_logged", {"type": "gym"}) == []

    def test_handler_completes_and_announces_once(self, tmp_path):
        """Check that handler completes and announces once.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        art, t, said = _artemis(tmp_path)
        art.on_linked_activity({"topic": "apollo.workout_logged", "payload": {"type": "gym"}})
        art.on_linked_activity({"topic": "apollo.workout_logged", "payload": {"type": "gym"}})
        assert said == ["Also ticked off 'gym' (1-day streak) for the workout."]
        assert t.get_habit("gym").last_done == t.now().date().isoformat()

    def test_end_to_end_through_the_orchestrator(self, tmp_path):
        """A module publishes after its real work; Artemis, subscribed through the orchestrator's wiring, reacts.
        Neither holds a reference to the other.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from core.event_bus import EventBus
        from modules.hestia.orchestrator import HestiaOrchestrator
        art, t, said = _artemis(tmp_path)

        class Apollo(BaseModule):
            """Apollo."""
            name = "apollo"

            def can_handle(self, intent):
                """Stand-in for ``can_handle`` used by this test.

                Args:
                    intent: Intent name.

                Returns:
                    True if so, otherwise False.
                """
                return intent == "log_workout"

            def handle(self, intent, entities, context):
                """Stand-in for ``handle`` used by this test.

                Args:
                    intent: Intent name.
                    entities: Entities the NLU extracted for this request.
                    context: Conversation context (recent turns, user details and similar).

                Returns:
                    Response dict with the reply text under ``response``.
                """
                self.events.publish("workout_logged", {"type": "gym", "minutes": 40})
                return {"response": "Logged.", "data": {}, "confidence": 1.0}

            def get_context(self):
                """Stand-in for ``get_context`` used by this test.

                Returns:
                    The context.
                """
                return {}
        o = HestiaOrchestrator()
        o.attach_event_bus(EventBus())
        o.register(art)
        o.register(Apollo())
        o._dispatch_primary(primary_name="apollo", intent="log_workout", raw_intent="log_workout", entities={},
                            context={}, raw_query="log a gym workout", nlu_result={})
        for _ in range(50):
            if said:
                break
            time.sleep(0.05)
        assert said == ["Also ticked off 'gym' (1-day streak) for the workout."]

    def test_modules_can_publish_before_registration(self):
        """Check that modules can publish before registration."""
        class Lonely(BaseModule):
            """Lonely."""
            name = "lonely"

            def can_handle(self, intent):
                """Stand-in for ``can_handle`` used by this test.

                Args:
                    intent: Intent name.

                Returns:
                    True if so, otherwise False.
                """
                return False

            def handle(self, intent, entities, context):
                """Stand-in for ``handle`` used by this test.

                Args:
                    intent: Intent name.
                    entities: Entities the NLU extracted for this request.
                    context: Conversation context (recent turns, user details and similar).

                Returns:
                    Response dict with the reply text under ``response``.
                """
                return {}

            def get_context(self):
                """Stand-in for ``get_context`` used by this test.

                Returns:
                    The context.
                """
                return {}
        assert Lonely().events.publish("anything", {"x": 1}) is None


def test_publishers_publish(tmp_path):
    """Apollo, Orpheus and Dionysus publish after their real work succeeds.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    from modules.dionysus.db import DionysusDB
    from modules.dionysus.engine import DionysusEngine
    from modules.orpheus.engine import OrpheusEngine
    d = DionysusEngine(ollama_cfg={}, llm=object())
    d.db = DionysusDB(str(tmp_path / "d.db"))
    d.events = MagicMock()
    d.handle("finish_item", {"title": "Dune", "raw_query": "finished reading dune, 5 stars"}, {})
    d.events.publish.assert_called_once_with("item_finished", {"kind": "read", "title": "Dune", "rating": 5.0})
    o = OrpheusEngine(llm=object(), db_path=tmp_path / "o.db")
    o.events = MagicMock()
    o.handle("log_words", {"words": "300"}, {})
    o.events.publish.assert_called_once_with("words_logged", {"words": 300, "today": 300, "project": ""})


# ====================================================================== offline routing safeguards

class TestClassifierGuard:
    """Tests for classifier guard."""
    def test_risky_intents(self):
        """Test risky intents."""
        from core.intent_classifier import risky_for_guessing
        for intent in ("send_email", "delete_notes", "forget_fact", "create_event", "iris_forget_faces",
                       "cancel_reminder", "pluto_remove_bill"):
            assert risky_for_guessing(intent), intent
        for intent in ("get_notes", "pluto_log_expense", "apollo_log_workout", "attention_inbox"):
            assert not risky_for_guessing(intent), intent

    def _nlu(self, guess):
        """Return the nlu.

        Args:
            guess: The guess.

        Returns:
            The nlu.
        """
        from core.nlu import HestiaNLU
        nlu = HestiaNLU.__new__(HestiaNLU)
        nlu._classifier = SimpleNamespace(enabled=True, classify=lambda text: guess)
        return nlu

    def test_nlu_fallback_asks_instead_of_guessing_a_risky_intent(self):
        """Check that nlu fallback asks instead of guessing a risky intent."""
        r = self._nlu(SimpleNamespace(intent="send_email", probability=0.9))._classifier_fallback("emial priya")
        assert r["intent"] == "chat" and "say it again in full" in r["clarify"] and r["source"] == "classifier_guarded"
        safe = self._nlu(SimpleNamespace(intent="get_notes", probability=0.9))._classifier_fallback("shwo notes")
        assert safe["intent"] == "get_notes" and safe["source"] == "classifier"

    def test_hecate_tier_declines_risky_guesses(self):
        """Check that hecate tier declines risky guesses."""
        from modules.hecate.engine import HecateEngine
        h = HecateEngine(classifier=SimpleNamespace(enabled=True, classify=lambda q: SimpleNamespace(
            intent="delete_notes", probability=0.99)))
        trace = []
        assert h._classifier_pick("delte my notes", ["core"], trace) is None
        assert "a guess is not enough" in trace[-1]

    def test_classifier_is_on_by_default_and_off_when_asked(self, monkeypatch):
        """Check that classifier is on by default and off when asked.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        import main
        made = []
        monkeypatch.setattr(main, "ClassifierService", lambda **kw: made.append(kw) or SimpleNamespace(
            ensure_ready=lambda background=True: None))
        builder = main.HestiaBuilder.__new__(main.HestiaBuilder)
        builder.config = {}
        builder._classifier_kwargs = lambda cfg, mode: {"mode": mode}
        assert builder.build_classifier() is not None and made[-1]["mode"] == "assist"
        builder.config = {"classifier": {"mode": "off"}}
        assert builder.build_classifier() is None
        builder.config = {"classifier": {"mode": False}}           # YAML's bare `off`
        assert builder.build_classifier() is None


def test_previously_unreachable_intents_now_have_phrases():
    """Check that previously unreachable intents now have phrases."""
    from core.intent_aliases import IntentAliasResolver
    r = IntentAliasResolver()
    for phrase, intent in (("optimize my portfolio", "pluto_optimize_portfolio"),
                           ("forecast my spending for next month", "pluto_forecast_spending"),
                           ("backtest a strategy on TCS", "pluto_backtest_strategy"),
                           ("analyse this photo", "iris_analyse")):
        res = r.resolve_result(phrase)
        assert res and res["intent"] == intent, (phrase, res)
