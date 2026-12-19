"""Artemis: why a streak broke."""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.artemis.engine import ArtemisEngine  # noqa: E402
from modules.artemis.tracker import ArtemisTracker, Habit  # noqa: E402

D0 = date(2026, 3, 1)


def _days(n):
    """Return the days.

    Args:
        n: How many items to return.

    Returns:
        The days.
    """
    return D0 + timedelta(days=n)


@pytest.fixture
def tracker(tmp_path):
    """Provide tracker for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The tracker.
    """
    t = ArtemisTracker(path=tmp_path / "artemis.json")
    t.add_habit("reading")
    return t


def _streak(t, name, start, n):
    """Streak.

    Args:
        t: The t.
        name: Name to use.
        start: Start of the range.
        n: How many items to return.
    """
    for i in range(n):
        t.complete_habit(name, today=_days(start + i))


class TestHabitModel:
    """Tests for habit model."""
    def test_a_reset_streak_of_two_or_more_is_recorded(self, tracker):
        """Check that a reset streak of two or more is recorded.

        Args:
            tracker: The tracker.
        """
        _streak(tracker, "reading", 0, 4)
        res = tracker.complete_habit("reading", today=_days(7))
        assert res["streak"] == 1 and res["broke_streak"] == 4
        assert tracker.get_habit("reading").breaks == [{"date": _days(7).isoformat(), "streak": 4, "note": ""}]

    def test_a_one_day_streak_or_a_new_habit_is_not_a_break(self, tracker):
        """Check that a one day streak or a new habit is not a break.

        Args:
            tracker: The tracker.
        """
        tracker.complete_habit("reading", today=_days(0))
        res = tracker.complete_habit("reading", today=_days(5))
        assert res["broke_streak"] == 0 and tracker.get_habit("reading").breaks == []

    def test_note_attaches_to_the_latest_unnoted_break(self, tracker):
        """Check that it note attaches to the latest unnoted break.

        Args:
            tracker: The tracker.
        """
        _streak(tracker, "reading", 0, 3)
        tracker.complete_habit("reading", today=_days(6))
        entry = tracker.note_streak_break("reading", "  flu   week ", today=_days(6))
        assert entry == {"date": _days(6).isoformat(), "streak": 3, "note": "flu week"}

    def test_note_for_a_lapsed_streak_records_the_break_now(self, tracker):
        """Check that it note for a lapsed streak records the break now.

        Args:
            tracker: The tracker.
        """
        _streak(tracker, "reading", 0, 5)
        entry = tracker.note_streak_break("reading", "travelling", today=_days(8))
        assert entry["streak"] == 5 and entry["note"] == "travelling"

    def test_no_broken_streak_or_empty_note_is_an_error(self, tracker):
        """Check behaviour with no broken streak or empty note is an error.

        Args:
            tracker: The tracker.
        """
        _streak(tracker, "reading", 0, 3)
        with pytest.raises(ValueError, match="isn't broken"):
            tracker.note_streak_break("reading", "x", today=_days(3))
        with pytest.raises(ValueError):
            tracker.note_streak_break("reading", "   ", today=_days(9))

    def test_grace_days_mean_the_streak_is_not_broken(self, tmp_path):
        """Check that grace days mean the streak is not broken.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        t = ArtemisTracker(path=tmp_path / "a.json", default_grace_days=2)
        t.add_habit("run")
        _streak(t, "run", 0, 3)
        with pytest.raises(ValueError):
            t.note_streak_break("run", "busy", today=_days(4))      # 1 missed day, inside the grace period

    def test_round_trip_and_bad_data(self):
        """Check that it round trip and bad data."""
        h = Habit.from_dict("x", {"streak": 2, "breaks": [{"date": "2026-01-02", "streak": 5, "note": "a"},
                                                         {"date": "bad"}, "junk", {"date": "2026-01-01", "streak": 2}]})
        assert [b["date"] for b in h.breaks] == ["2026-01-01", "2026-01-02"]
        assert Habit.from_dict("x", h.to_dict()).breaks == h.breaks
        assert "breaks" not in Habit("y").to_dict()               # old state files keep their shape

    def test_list_newest_first(self, tracker):
        """Check that it list newest first.

        Args:
            tracker: The tracker.
        """
        tracker.add_habit("gym")
        _streak(tracker, "reading", 0, 3)
        tracker.complete_habit("reading", today=_days(6))
        _streak(tracker, "gym", 0, 2)
        tracker.complete_habit("gym", today=_days(9))
        rows = tracker.streak_breaks()
        assert [r["habit"] for r in rows] == ["gym", "reading"]
        assert [r["habit"] for r in tracker.streak_breaks("reading")] == ["reading"]


class TestEngine:
    """Tests for engine."""
    @pytest.fixture
    def engine(self, tracker):
        """Provide engine for the tests.

        Args:
            tracker: The tracker.

        Returns:
            The engine.
        """
        return ArtemisEngine(tracker=tracker, llm=object())

    def test_registered_and_routed(self):
        """Test registered and routed."""
        from modules.hecate.intent_registry import INTENT_MODULE_MAP
        assert INTENT_MODULE_MAP["artemis_streak_break_reflection"] == "artemis"
        assert ArtemisEngine(llm=object()).can_handle("streak_break_note")

    def test_complete_habit_invites_a_note_after_a_real_break(self, engine, tracker, monkeypatch):
        """Check that complete habit invites a note after a real break.

        Args:
            engine: The engine under test or in use.
            tracker: The tracker.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        _streak(tracker, "reading", 0, 5)
        real = tracker.complete_habit
        monkeypatch.setattr(tracker, "complete_habit", lambda name, **k: real(name, today=_days(9)))
        reply = engine.handle("complete_habit", {"name": "reading"}, {})
        assert "ended a 5-day streak" in reply["response"] and "note on my reading streak" in reply["response"]

    def test_saving_and_listing_notes(self, engine, tracker, monkeypatch):
        """Check that saving and listing notes.

        Args:
            engine: The engine under test or in use.
            tracker: The tracker.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        _streak(tracker, "reading", 0, 4)
        tracker.complete_habit("reading", today=_days(8))
        real = tracker.note_streak_break
        monkeypatch.setattr(tracker, "note_streak_break", lambda n, note: real(n, note, today=_days(8)))
        saved = engine.handle("streak_break_note", {"name": "reading", "note": "exams"}, {})
        assert "Noted for 'reading'" in saved["response"] and "exams" in saved["response"]
        listed = engine.handle("streak_break_note", {}, {})
        assert "lost a 4-day streak: exams" in listed["response"]

    def test_listing_with_nothing_recorded_and_unknown_habit(self, engine):
        """Check that listing with nothing recorded and unknown habit.

        Args:
            engine: The engine under test or in use.
        """
        assert "No broken streaks" in engine.handle("streak_break_note", {}, {})["response"]
        assert "don't have a habit" in engine.handle("streak_break_note", {"name": "piano", "note": "x"}, {})["response"]

    def test_explaining_an_unbroken_streak(self, engine, tracker):
        """Test explaining an unbroken streak.

        Args:
            engine: The engine under test or in use.
            tracker: The tracker.
        """
        tracker.complete_habit("reading")
        assert "isn't broken" in engine.handle("streak_break_note", {"name": "reading", "note": "x"}, {})["response"]
