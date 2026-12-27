# tests/test_apollo_crossmodule.py
"""
Cross-module pieces of Apollo:
  Artemis completion history, tension surfacing,
  mood-aware Dionysus, DB maintenance, heartbeat hooks
  and the dashboard endpoints.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.consensus import ConsensusEngine
from core.db_maintenance import DBMaintenance
from modules.apollo.engine import ApolloEngine
from modules.artemis.tracker import HISTORY_CAP_DAYS, ArtemisTracker, Habit

UTC = timezone.utc
NOW = datetime.now(UTC).replace(hour=15, minute=0, second=0, microsecond=0)

def _mood_from(engine, apollo):
    """Answer Dionysus's ``recent_mood`` query from an Apollo-like object.

    Args:
        engine: The Dionysus engine.
        apollo: Anything with ``recent_mood_context()``.
    """
    from tests.port_fakes import DictQueries
    engine.queries = DictQueries({("apollo", "recent_mood"): lambda p: apollo.recent_mood_context()})



class FakeLLM:
    """Fake LLM used in place of the real one."""
    def generate(self, *a, **k):
        """Generate the ``FakeLLM``.

        Args:
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.

        Returns:
            The generated result.
        """
        return "ok"


def apollo(tmp_path, **cfg):
    """Return the apollo.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        **cfg: Extra keyword arguments, passed through.

    Returns:
        The apollo.
    """
    return ApolloEngine(ollama_cfg={}, db_path=Path(tmp_path) / "apollo.db",
                        llm=FakeLLM(), config=cfg or None)


# ===================================================== Artemis history

class TestArtemisHistory:
    """Tests for artemis history."""
    def _tracker(self, tmp_path):
        """Return the tracker.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.

        Returns:
            The tracker.
        """
        return ArtemisTracker(str(tmp_path / "artemis_state.json")) \
            if "state_path" not in ArtemisTracker.__init__.__code__.co_varnames \
            else ArtemisTracker(state_path=str(tmp_path / "artemis_state.json"))

    def test_completion_dates_are_recorded_and_persist(self, tmp_path):
        """Check that completion dates are recorded and persist.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        t = self._tracker(tmp_path)
        t.add_habit("meditate")
        d1, d2 = date(2026, 9, 1), date(2026, 9, 2)
        t.complete_habit("meditate", today=d1)
        t.complete_habit("meditate", today=d2)
        h = t.habit_history()["meditate"]
        assert h["dates"] == ["2026-09-01", "2026-09-02"] and h["since"] == "2026-09-01"
        reloaded = self._tracker(tmp_path).habit_history()["meditate"]
        assert reloaded["dates"] == h["dates"]

    def test_same_day_twice_does_not_duplicate(self, tmp_path):
        """Check that same day twice does not duplicate.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        t = self._tracker(tmp_path)
        t.add_habit("walk")
        d = date(2026, 9, 1)
        t.complete_habit("walk", today=d)
        t.complete_habit("walk", today=d)
        assert t.habit_history()["walk"]["dates"] == ["2026-09-01"]

    def test_old_state_file_loads_unchanged_and_has_no_history(self, tmp_path):
        """Check that old state file loads unchanged and has no history.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        path = tmp_path / "artemis_state.json"
        path.write_text(json.dumps({"habits": {"read": {
            "streak": 4, "last_done": "2026-08-30", "best_streak": 9,
            "total_completions": 40, "created_at": "2026-01-01T00:00:00+00:00"}}}), encoding="utf-8")
        t = self._tracker(tmp_path)
        assert t.get_habit("read").streak == 4
        info = t.habit_history()["read"]
        assert info["dates"] == [] and info["since"] == ""
        # until something is completed, the serialised shape is exactly the old one
        assert set(Habit.from_dict("read", json.loads(path.read_text(encoding="utf-8"))["habits"]["read"]).to_dict()) == {
            "streak", "last_done", "best_streak", "total_completions", "created_at"}

    def test_history_is_capped(self):
        """Check that history is capped."""
        many = [(date(2024, 1, 1) + timedelta(days=i)).isoformat() for i in range(HISTORY_CAP_DAYS + 120)]
        h = Habit.from_dict("x", {"history": many, "history_since": many[0]})
        assert len(h.history) == HISTORY_CAP_DAYS
        assert h.history[-1] == many[-1]                     # newest kept, oldest dropped

    def test_garbage_history_entries_are_ignored(self):
        """Check that garbage history entries are ignored."""
        h = Habit.from_dict("x", {"history": ["2026-09-01", "nonsense", None, 5, "2026-09-01"]})
        assert h.history == ["2026-09-01"]

    def test_completing_a_habit_already_done_today_backfills_history(self, tmp_path):
        """Check that completing a habit already done today backfills history.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        path = tmp_path / "artemis_state.json"
        today = date(2026, 9, 1)
        path.write_text(json.dumps({"habits": {"read": {
            "streak": 1, "last_done": today.isoformat(), "best_streak": 1,
            "total_completions": 1, "created_at": "2026-08-01T00:00:00+00:00"}}}), encoding="utf-8")
        t = self._tracker(tmp_path)
        t.complete_habit("read", today=today)
        assert t.habit_history()["read"]["dates"] == ["2026-09-01"]


# ===================================================== Consensus

def fake_artemis_with_streak(streak=6, done_yesterday=True, goals=None):
    """Fake artemis with streak.

    Args:
        streak (int): The streak. Defaults to ``6``.
        done_yesterday (bool): If True, done yesterday. Defaults to ``True``.
        goals: The goals. Optional.

    Returns:
        The result of fake artemis with streak.
    """
    yesterday = (datetime.now(UTC).date() - timedelta(days=1)).isoformat()
    habit = SimpleNamespace(streak=streak, last_done=yesterday if done_yesterday else "2000-01-01")
    return SimpleNamespace(tracker=SimpleNamespace(
        get_habits=lambda: {"meditate": habit},
        get_at_risk_goals=lambda today=None: goals or {},
    ))


def fake_apollo(*signals):
    """Fake apollo.

    Args:
        *signals: Extra positional arguments, passed through.

    Returns:
        The result of fake apollo.
    """
    return SimpleNamespace(rest_signals=lambda now=None: list(signals))


REST = {"direction": "rest", "weight": 1.0, "source": "apollo",
        "reason": "you've averaged 4.5h of sleep over the last few nights"}


class TestConsensus:
    """Tests for consensus."""
    def test_surfaces_a_real_disagreement_and_explains_it(self):
        """Check that surfaces a real disagreement and explains it."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak())
        out = c.annotate("complete_habit", "Habit logged.")
        assert out.startswith("Habit logged.")
        assert "point in different directions" in out
        assert "4.5h of sleep" in out and "'meditate' streak" in out
        assert "not quietly picking one" in out

    def test_original_reply_is_never_altered(self):
        """Check that original reply is never altered."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak())
        text = "Habit logged."
        assert c.annotate("complete_habit", text).startswith(text + "\n\n")

    def test_silent_when_only_one_side_speaks(self):
        """Check that silent when only one side speaks."""
        assert ConsensusEngine(fake_apollo(), fake_artemis_with_streak()).note_for("complete_habit") is None
        assert ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak(done_yesterday=False)).note_for("complete_habit") is None

    def test_weak_signals_do_not_fire(self):
        """Check that weak signals do not fire."""
        weak = dict(REST, weight=0.5)
        assert ConsensusEngine(fake_apollo(weak), fake_artemis_with_streak()).note_for("get_motivation") is None

    def test_short_streaks_are_not_worth_defending(self):
        """Check that short streaks are not worth defending."""
        assert ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak(streak=2)).note_for("complete_habit") is None

    def test_only_whitelisted_intents(self):
        """Check behaviour with only whitelisted intents."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak())
        for intent in ("complete_habit", "get_motivation", "suggest_exercise"):
            assert c.note_for(intent)
        for intent in ("log_expense", "recommend_movie", "chat"):
            assert c.note_for(intent) is None
            assert c.annotate(intent, "x") == "x"

    def test_kill_switch(self):
        """Test kill switch."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak(), enabled=False)
        assert c.annotate("complete_habit", "x") == "x"

    def test_lean_wording_reflects_the_weights(self):
        """Check that lean wording reflects the weights."""
        many_rest = [REST, dict(REST, reason="your latest logged mood was 'exhausted'")]
        c = ConsensusEngine(fake_apollo(*many_rest), fake_artemis_with_streak(streak=3))
        assert "rest signals look stronger" in c.note_for("complete_habit")
        even = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak(streak=14))
        assert "evenly matched" in even.note_for("complete_habit")

    def test_a_broken_module_means_silence_not_a_crash(self):
        """Check that a broken module means silence not a crash."""
        boom = SimpleNamespace(rest_signals=MagicMock(side_effect=RuntimeError("db gone")))
        c = ConsensusEngine(boom, fake_artemis_with_streak())
        assert c.annotate("complete_habit", "x") == "x"

    def test_does_not_repeat_itself(self):
        """Check that it does not repeat itself."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak())
        once = c.annotate("complete_habit", "x")
        assert c.annotate("complete_habit", once) == once

    def test_goal_signal_counts_as_push(self):
        """Check that goal signal counts as push."""
        c = ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak(streak=0, goals={"g": object()}))
        assert "goal(s) are due soon" in c.note_for("get_motivation")


class TestOrchestratorHook:
    """Tests for orchestrator hook."""
    def _orch(self, module_reply="Habit logged."):
        """Return the orch.

        Args:
            module_reply (str): The module reply. Defaults to ``'Habit logged.'``.

        Returns:
            The orch.
        """
        from modules.base import BaseModule
        from modules.hecate import HecateEngine
        from modules.hestia.orchestrator import HestiaOrchestrator

        class Mod(BaseModule):
            """Mod."""
            name = "artemis"
            def can_handle(self, intent): 
                """Stand-in for ``can_handle`` used by ``_orch``.

                Args:
                    intent: Intent name.

                Returns:
                    True if so, otherwise False.
                """
                return True
            def handle(self, intent, entities, context):
                """Stand-in for ``handle`` used by ``_orch``.

                Args:
                    intent: Intent name.
                    entities: Entities the NLU extracted for this request.
                    context: Conversation context (recent turns, user details and similar).

                Returns:
                    Response dict with the reply text under ``response``.
                """
                return {"response": module_reply, "data": {}, "confidence": 0.95}

        orch = HestiaOrchestrator()
        orch.register_hecate(HecateEngine())
        orch.register(Mod())
        return orch, "artemis_complete_habit"      # routed by the artemis_ prefix

    def _dispatch(self, orch, intent):
        """Route *intent* to the handler that answers it.

        Args:
            orch: The Hestia orchestrator.
            intent: Intent name.

        Returns:
            The result of dispatch.
        """
        return orch.dispatch("x", {"intent": intent, "entities": {}, "confidence": 0.95})

    def test_off_by_default(self):
        """Test off by default."""
        orch, intent = self._orch()
        assert self._dispatch(orch, intent) == "Habit logged."

    def test_note_is_appended_when_attached(self):
        """Check that it note is appended when attached."""
        orch, intent = self._orch()
        orch.attach_consensus(ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak()))
        out = self._dispatch(orch, intent)
        assert out.startswith("Habit logged.") and "different directions" in out

    def test_a_crashing_layer_cannot_break_the_reply(self):
        """Check that a crashing layer cannot break the reply."""
        orch, intent = self._orch()
        bad = MagicMock()
        bad.annotate.side_effect = RuntimeError("boom")
        orch.attach_consensus(bad)
        assert self._dispatch(orch, intent) == "Habit logged."

    def test_can_be_detached(self):
        """Check that it can be detached."""
        orch, intent = self._orch()
        orch.attach_consensus(ConsensusEngine(fake_apollo(REST), fake_artemis_with_streak()))
        orch.attach_consensus(None)
        assert self._dispatch(orch, intent) == "Habit logged."


# ===================================================== Dionysus

def make_dionysus(tmp_path, response, mood_ctx, **kw):
    """Build a dionysus.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
        response: Response to inspect.
        mood_ctx: The mood ctx.
        **kw: Extra keyword arguments, passed through.

    Returns:
        The dionysus.
    """
    from modules.dionysus.db import DionysusDB
    from modules.dionysus.engine import DionysusEngine

    llm = MagicMock()
    llm.generate.return_value = response
    e = DionysusEngine(ollama_cfg={}, llm=llm, **kw)
    e.db = DionysusDB(str(tmp_path / "d.db"))
    if mood_ctx is not None:
        _mood_from(e, SimpleNamespace(recent_mood_context=lambda: mood_ctx))
    return e, llm


MOVIES = json.dumps({"recommendations": [{"title": "Paddington", "year": "2014", "reason": "warm"}]})
SONGS = json.dumps({"recommendations": [{"title": "Sunrise", "artist": "Norah", "reason": "soft"}]})


class TestDionysusMoodAware:
    """Tests for dionysus mood aware."""
    @pytest.fixture(autouse=True)
    def _no_omdb(self, monkeypatch):
        """Provide no omdb for the tests.

        Args:
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        monkeypatch.setattr("modules.dionysus.engine.OMDB_KEY", "")

    def test_uses_logged_mood_when_user_gave_none_and_says_so(self, tmp_path):
        """Check that it uses logged mood when user gave none and says so.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, llm = make_dionysus(tmp_path, MOVIES, {"mood": "tired", "low_trend": False})
        r = e.handle("recommend_movie", {"raw_query": "recommend me a movie"}, {})
        assert "based on your logged mood: tired" in r["response"]
        assert "tired" in llm.generate.call_args[0][0]

    def test_low_trend_leans_comforting(self, tmp_path):
        """Test low trend leans comforting.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, llm = make_dionysus(tmp_path, MOVIES, {"mood": "sad", "low_trend": True})
        r = e.handle("recommend_movie", {"raw_query": "suggest something to watch"}, {})
        assert "leaned toward comforting" in r["response"]
        assert "comforting" in llm.generate.call_args[0][0]
        assert "avoid forced cheerfulness" in llm.generate.call_args[0][0]

    def test_music_too(self, tmp_path):
        """Test music too.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, llm = make_dionysus(tmp_path, SONGS, {"mood": "stressed", "low_trend": False})
        r = e.handle("recommend_music", {"raw_query": "recommend some music"}, {})
        assert "based on your logged mood: stressed" in r["response"]

    def test_explicit_mood_or_genre_always_wins(self, tmp_path):
        """Check that explicit mood or genre always wins.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, llm = make_dionysus(tmp_path, MOVIES, {"mood": "tired", "low_trend": False})
        r = e.handle("recommend_movie", {"mood": "action", "raw_query": "an action movie"}, {})
        assert "logged mood" not in r["response"]
        r = e.handle("recommend_movie", {"genre": "horror"}, {})
        assert "logged mood" not in r["response"]

    def test_specific_query_is_left_alone(self, tmp_path):
        """Check that specific query is left alone.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, _ = make_dionysus(tmp_path, MOVIES, {"mood": "tired", "low_trend": False})
        r = e.handle("recommend_movie", {"raw_query": "a scary movie about sharks"}, {})
        assert "logged mood" not in r["response"]

    def test_no_recent_mood_behaves_as_before(self, tmp_path):
        """Check behaviour with no recent mood behaves as before.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, _ = make_dionysus(tmp_path, MOVIES, None)
        r = e.handle("recommend_movie", {"raw_query": "recommend me a movie"}, {})
        assert "logged mood" not in r["response"]
        e2, _ = make_dionysus(tmp_path, MOVIES, None)
        _mood_from(e2, SimpleNamespace(recent_mood_context=lambda: None))
        assert "logged mood" not in e2.handle("recommend_movie", {"raw_query": "recommend a movie"}, {})["response"]

    def test_opt_out(self, tmp_path):
        """Test opt out.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, _ = make_dionysus(tmp_path, MOVIES, {"mood": "tired", "low_trend": False}, mood_aware=False)
        assert "logged mood" not in e.handle("recommend_movie", {"raw_query": "recommend a movie"}, {})["response"]

    def test_apollo_failure_is_ignored(self, tmp_path):
        """Check that apollo failure is ignored.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        e, _ = make_dionysus(tmp_path, MOVIES, None)
        _mood_from(e, SimpleNamespace(recent_mood_context=MagicMock(side_effect=RuntimeError("x"))))
        assert "Paddington" in e.handle("recommend_movie", {"raw_query": "recommend a movie"}, {})["response"]

    def test_end_to_end_with_real_apollo(self, tmp_path):
        """Check that end to end with real apollo.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        a = apollo(tmp_path)
        a.db.log_mood("exhausted", "")
        e, llm = make_dionysus(tmp_path, MOVIES, None)
        _mood_from(e, a)
        r = e.handle("recommend_movie", {"raw_query": "recommend me a movie"}, {})
        assert "based on your logged mood: exhausted" in r["response"]


# ===================================================== DB maintenance

def _bloat(path: Path, rows=2500, keep=20):
    """Bloat.

    Args:
        path (Path): Filesystem path to work on.
        rows (int): Database rows. Defaults to ``2500``.
        keep (int): Whether to keep. Defaults to ``20``.
    """
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, blob BLOB)")
    conn.executemany("INSERT INTO t (blob) VALUES (?)", [(os.urandom(1024),) for _ in range(rows)])
    conn.commit()
    conn.execute("DELETE FROM t WHERE id > ?", (keep,))
    conn.commit()
    conn.close()


def _count(path: Path) -> int:
    """Count.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        int: The computed value.
    """
    conn = sqlite3.connect(path)
    try:
        return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    finally:
        conn.close()


class TestDBMaintenance:
    """Tests for DB maintenance."""
    @pytest.fixture(autouse=True)
    def _data_dir(self, tmp_path):
        """Provide data dir for the tests.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        (tmp_path / "data").mkdir(exist_ok=True)

    def _m(self, tmp_path, **kw):
        """Return the m.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            **kw: Extra keyword arguments, passed through.

        Returns:
            The m.
        """
        return DBMaintenance(root=tmp_path, busy_timeout_ms=50, **kw)

    def test_vacuums_a_bloated_database_and_keeps_every_row(self, tmp_path):
        """Check that vacuums a bloated database and keeps every row.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        db = tmp_path / "data" / "x.db"
        _bloat(db)
        before = db.stat().st_size
        res = self._m(tmp_path).run()
        assert [r["status"] for r in res] == ["vacuumed"]
        assert db.stat().st_size < before / 4
        assert _count(db) == 20                                 # never deletes data

    def test_healthy_database_is_left_alone(self, tmp_path):
        """Check that healthy database is left alone.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        db = tmp_path / "data" / "ok.db"
        conn = sqlite3.connect(db)
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, blob BLOB)")
        conn.executemany("INSERT INTO t (blob) VALUES (?)", [(b"x" * 100,)] * 50)
        conn.commit()
        conn.close()
        size = db.stat().st_size
        assert self._m(tmp_path).run()[0]["status"] == "healthy"
        assert db.stat().st_size == size

    def test_at_most_weekly_per_database(self, tmp_path):
        """Check that at most weekly per database.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        db = tmp_path / "data" / "x.db"
        _bloat(db)
        m = self._m(tmp_path)
        t0 = datetime(2026, 9, 1, 3, 0, tzinfo=UTC)
        assert m.run(t0)[0]["status"] == "vacuumed"
        _bloat_more = sqlite3.connect(db)
        _bloat_more.close()
        assert m.run(t0 + timedelta(days=3))[0]["status"] == "recent"
        assert m.run(t0 + timedelta(days=8))[0]["status"] in ("healthy", "vacuumed")

    def test_locked_database_is_skipped_and_retried(self, tmp_path):
        """Check that locked database is skipped and retried.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        db = tmp_path / "data" / "x.db"
        _bloat(db)
        m = self._m(tmp_path)
        blocker = sqlite3.connect(db, isolation_level=None)
        blocker.execute("BEGIN EXCLUSIVE")
        try:
            res = m.run()
            assert res[0]["status"] == "locked" and DBMaintenance.needs_retry(res)
        finally:
            blocker.execute("ROLLBACK")
            blocker.close()
        assert _count(db) == 20
        assert m.run()[0]["status"] == "vacuumed"               # retried, not marked done

    def test_insufficient_disk_space_skips(self, tmp_path):
        """Check that insufficient disk space skips.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        db = tmp_path / "data" / "x.db"
        _bloat(db)
        with patch("core.db_maintenance.shutil.disk_usage",
                   return_value=SimpleNamespace(total=1, used=1, free=1024)):
            res = self._m(tmp_path).run()
        assert res[0]["status"] == "no_space" and DBMaintenance.needs_retry(res)
        assert _count(db) == 20

    def test_non_sqlite_files_are_never_touched(self, tmp_path):
        """Check that non sqlite files are never touched.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        fake = tmp_path / "data" / "notes.db"
        fake.write_text("this is not a database", encoding="utf-8")
        assert self._m(tmp_path).run()[0]["status"] == "not_sqlite"
        assert fake.read_text(encoding="utf-8") == "this is not a database"

    def test_discovers_nested_databases_and_extra_paths(self, tmp_path):
        """Check that discovers nested databases and extra paths.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        nested = tmp_path / "data" / "apollo" / "apollo.db"
        nested.parent.mkdir(parents=True)
        sqlite3.connect(nested).close()
        extra = tmp_path / "elsewhere.db"
        sqlite3.connect(extra).close()
        found = {p.name for p in DBMaintenance(root=tmp_path, paths=[extra]).databases()}
        assert found == {"apollo.db", "elsewhere.db"}

    def test_state_is_persisted_and_survives_corruption(self, tmp_path):
        """Check that state is persisted and survives corruption.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        m = self._m(tmp_path)
        (tmp_path / "data" / "a.db").write_bytes(b"")
        sqlite3.connect(tmp_path / "data" / "a.db").close()
        m.run()
        assert m.state_path.exists()
        m.state_path.write_text("{corrupt", encoding="utf-8")
        assert isinstance(m.run(), list)                          # tolerated, no crash

    def test_missing_file(self, tmp_path):
        """Check behaviour with missing file.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        assert self._m(tmp_path).maintain(tmp_path / "data" / "nope.db")["status"] == "missing"


# ===================================================== Heartbeat hooks

class TestHeartbeatHooks:
    """Tests for heartbeat hooks."""
    def _hb(self, **kw):
        """Return the hb.

        Args:
            **kw: Extra keyword arguments, passed through.

        Returns:
            The hb.
        """
        from core.heartbeat import HestiaHeartbeat
        return HestiaHeartbeat(interval=1, mnemosyne=MagicMock(), **kw)

    def test_apollo_checkins_are_spoken(self):
        """Check that apollo checkins are spoken."""
        apollo_ = SimpleNamespace(
            check_hydration_nudge=lambda: "drink",
            check_weekly_summary=lambda: None,
            check_burnout=lambda: "  ",
            check_goal_pace_reminder=lambda: "pace",
        )
        hb = self._hb(apollo=apollo_)
        with patch("core.heartbeat.bus") as bus:
            hb._maybe_run_apollo_checkins()
        spoken = [c.args[1]["text"] for c in bus.emit.call_args_list if c.args[0] == "speak"]
        assert spoken == ["drink", "pace"]

    def test_one_failing_hook_does_not_stop_the_others(self):
        """Check that one failing hook does not stop the others."""
        def boom(): 
            """Stand-in for ``boom`` used by this test.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("db locked")
        apollo_ = SimpleNamespace(check_hydration_nudge=boom, check_weekly_summary=lambda: "summary")
        hb = self._hb(apollo=apollo_)
        with patch("core.heartbeat.bus") as bus:
            hb._maybe_run_apollo_checkins()
        assert [c.args[1]["text"] for c in bus.emit.call_args_list] == ["summary"]

    def test_no_apollo_is_a_no_op(self):
        """Check behaviour with no apollo is a no op."""
        with patch("core.heartbeat.bus") as bus:
            self._hb()._maybe_run_apollo_checkins()
        bus.emit.assert_not_called()

    def test_maintenance_only_runs_in_the_small_hours(self):
        """Check that maintenance only runs in the small hours."""
        maint = MagicMock()
        maint.run.return_value = []
        maint.needs_retry.return_value = False
        hb = self._hb(maintenance=maint)
        with patch("core.heartbeat.datetime") as dt:
            dt.now.return_value = datetime(2026, 9, 30, 14, 0)
            hb._maybe_run_db_maintenance()
            maint.run.assert_not_called()
            dt.now.return_value = datetime(2026, 9, 30, 2, 0)
            hb._maybe_run_db_maintenance()
            maint.run.assert_called_once()
            hb._maybe_run_db_maintenance()                        # already done today
            maint.run.assert_called_once()

    def test_busy_database_is_retried_on_the_next_tick(self):
        """Check that busy database is retried on the next tick."""
        maint = MagicMock()
        maint.run.return_value = [{"status": "locked"}]
        maint.needs_retry.return_value = True
        hb = self._hb(maintenance=maint)
        with patch("core.heartbeat.datetime") as dt:
            dt.now.return_value = datetime(2026, 9, 30, 2, 0)
            hb._maybe_run_db_maintenance()
            hb._maybe_run_db_maintenance()
        assert maint.run.call_count == 2

    def test_maintenance_crash_does_not_propagate(self):
        """Check that maintenance crash does not propagate."""
        maint = MagicMock()
        maint.run.side_effect = RuntimeError("disk on fire")
        hb = self._hb(maintenance=maint)
        with patch("core.heartbeat.datetime") as dt:
            dt.now.return_value = datetime(2026, 9, 30, 2, 0)
            hb._maybe_run_db_maintenance()                        # must not raise

    def test_run_heartbeat_calls_both_hooks(self):
        """Check that it run heartbeat calls both hooks."""
        hb = self._hb()
        hb._maybe_run_apollo_checkins = MagicMock()
        hb._maybe_run_db_maintenance = MagicMock()
        try:
            hb._run_heartbeat()
        except Exception:
            pass
        hb._maybe_run_apollo_checkins.assert_called_once()
        hb._maybe_run_db_maintenance.assert_called_once()


# ===================================================== Web endpoints

class TestWebEndpoints:
    """Tests for web endpoints."""
    def _client(self, tmp_path, artemis=None):
        """Return the client.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            artemis: The Artemis habit engine. Optional.

        Returns:
            The client.
        """
        import web_ui

        a = apollo(tmp_path)
        cls = next(getattr(web_ui, n) for n in dir(web_ui)
                   if isinstance(getattr(web_ui, n), type) and hasattr(getattr(web_ui, n), "_register_apollo_routes"))
        ui = cls.__new__(cls)
        from flask import Flask
        ui.app = Flask(__name__)
        for attr in ("mnemosyne", "pluto", "chronos", "athena", "iris", "hestia", "orchestrator"):
            setattr(ui, attr, None)
        ui.apollo, ui.artemis = a, artemis
        ui._register_apollo_routes()
        return ui, a

    def test_dashboard_endpoints(self, tmp_path):
        """Test dashboard endpoints.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        ui, a = self._client(tmp_path)
        a.db.log_sleep(7.5, "good", "", bed_time="23:00", wake_time="06:30")
        a.db.log_weight(70, "")
        a.db.log_mood("good", "")
        c = ui.app.test_client()
        data = c.get("/api/apollo/dashboard?days=14").get_json()
        assert set(data) >= {"sleep", "weight", "water", "mood", "streaks", "units"}
        assert data["sleep"][0]["score"] is not None
        for key in ("sleep", "weight", "water", "mood", "streaks", "steps"):
            assert c.get(f"/api/apollo/{key}").status_code == 200
        assert c.get("/api/apollo/sleep").get_json()[0]["hours"] == 7.5

    def test_days_param_is_clamped(self, tmp_path):
        """Check that days param is clamped.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        ui, _ = self._client(tmp_path)
        assert ui.app.test_client().get("/api/apollo/dashboard?days=99999").get_json()["days"] == 180

    def test_no_apollo_degrades_to_empty(self, tmp_path):
        """Check behaviour with no apollo degrades to empty.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        ui, _ = self._client(tmp_path)
        ui.apollo = None
        c = ui.app.test_client()
        assert c.get("/api/apollo/dashboard").get_json() == {}
        assert c.get("/api/apollo/sleep").get_json() == []

    def test_heatmap_endpoint(self, tmp_path):
        """Test heatmap endpoint.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        import web_ui
        t = ArtemisTracker(state_path=str(tmp_path / "s.json")) \
            if "state_path" in ArtemisTracker.__init__.__code__.co_varnames \
            else ArtemisTracker(str(tmp_path / "s.json"))
        t.add_habit("meditate")
        t.complete_habit("meditate", today=datetime.now(UTC).date())
        ui, _ = self._client(tmp_path, artemis=SimpleNamespace(tracker=t))
        ui._register_artemis_routes()
        data = ui.app.test_client().get("/api/artemis/heatmap?days=30").get_json()
        assert len(data["days"]) == 30
        h = data["habits"][0]
        assert h["name"] == "meditate" and h["done"] == [data["days"][-1]]
        assert h["since"] == data["days"][-1]


class TestIndexHtml:
    """The UI can't be rendered here, so pin the things that would silently
    break it: JS that parses, and every new tab wired end to end."""

    def _html(self):
        """Return the html.

        Returns:
            The html.
        """
        return (Path(__file__).parent.parent / "templates" / "index.html").read_text(encoding="utf-8")

    def test_new_tabs_are_wired(self):
        """Check that new tabs are wired."""
        html = self._html()
        for section in ("health", "heatmap"):
            assert f'data-section="{section}"' in html
            assert f'<section id="{section}"' in html
            assert f"section === '{section}'" in html
        assert "/api/apollo/dashboard" in html and "/api/artemis/heatmap" in html
        assert 'id="plutoCatChart"' in html

    def test_moods_tab_reads_fields_the_api_returns(self):
        """Check that moods tab reads fields the api returns."""
        html = self._html()
        assert "m.mood || m.valence" in html

    def test_script_blocks_parse(self, tmp_path):
        """Check that script blocks parse.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        import re, shutil, subprocess
        node = shutil.which("node")
        if not node:
            pytest.skip("node not available")
        for i, block in enumerate(re.findall(r"<script>(.*?)</script>", self._html(), flags=re.S)):
            f = tmp_path / f"b{i}.js"
            f.write_text(block, encoding="utf-8")
            r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            assert r.returncode == 0, r.stderr
