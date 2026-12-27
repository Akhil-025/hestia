"""Inbox, undo for destructive actions, focus mode, and the confirmation gate that
prefixed destructive intents used to skip."""
import json
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import inbox as inbox_mod  # noqa: E402
from core.inbox import HELD, InboxStore, format_inbox, refresh  # noqa: E402
from core.undo import UndoJournal, diff_json, discover_data_files  # noqa: E402


# ------------------------------------------------------------------ a small module with real storage

class NotesModule:
    """Stands in for any module: notes in SQLite, settings in a JSON file."""
    name = "notes"

    def __init__(self, tmp: Path):
        """Initialise the instance.

        Args:
            tmp (Path): The tmp.
        """
        self.db_path = tmp / "notes.db"
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT UNIQUE)")
        self.conn.execute("CREATE TABLE log (id INTEGER PRIMARY KEY, line TEXT)")
        self.conn.executemany("INSERT INTO notes (body) VALUES (?)", [("milk",), ("eggs",), ("bread",)])
        self.conn.commit()
        self.state = tmp / "state.json"
        self.state.write_text(json.dumps({"habits": {"read": {"streak": 5}, "run": {"streak": 2}}, "v": 1}), encoding="utf-8")

    def delete_notes(self, *bodies):
        """Delete notes.

        Args:
            *bodies: Extra positional arguments, passed through.
        """
        self.conn.executemany("DELETE FROM notes WHERE body=?", [(b,) for b in bodies])
        self.conn.commit()

    def log(self, line):
        """Log the ``NotesModule``.

        Args:
            line: One line of text.
        """
        self.conn.execute("INSERT INTO log (line) VALUES (?)", (line,))
        self.conn.commit()

    def notes(self):
        """Return the notes.

        Returns:
            The notes.
        """
        return sorted(r[0] for r in self.conn.execute("SELECT body FROM notes"))


@pytest.fixture
def mod(tmp_path):
    """Provide mod for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The mod.
    """
    return NotesModule(tmp_path)


class TestDiscovery:
    """Tests for discovery."""
    def test_finds_open_databases_and_json_state(self, mod):
        """Check that it finds open databases and json state.

        Args:
            mod: The mod.
        """
        dbs, jsons = discover_data_files(mod)
        assert dbs == [mod.db_path.resolve()] and jsons == [mod.state.resolve()]

    def test_skips_vector_stores_and_honours_undo_paths(self, tmp_path, mod):
        """Check that it skips vector stores and honours undo paths.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
            mod: The mod.
        """
        chroma = tmp_path / "chroma_db"
        chroma.mkdir()
        sqlite3.connect(chroma / "chroma.sqlite3").execute("CREATE TABLE t (x)")
        mod.vec = sqlite3.connect(chroma / "chroma.sqlite3")
        assert all("chroma" not in str(p) for p in discover_data_files(mod)[0])
        mod.undo_paths = lambda: [mod.state]
        assert discover_data_files(mod) == ([], [mod.state.resolve()])


class TestUndo:
    """Tests for undo."""
    def test_deleted_rows_come_back_and_newer_writes_stay(self, mod):
        """Check that deleted rows come back and newer writes stay.

        Args:
            mod: The mod.
        """
        j = UndoJournal()
        p = j.begin("notes", mod, "delete_notes")
        mod.delete_notes("milk", "eggs")
        entry = j.commit(p)
        assert entry and "2 items" in entry.summary()
        mod.log("something unrelated happened")          # e.g. the conversation log
        mod.conn.execute("INSERT INTO notes (body) VALUES ('jam')")
        mod.conn.commit()
        res = j.undo_last()
        assert res["ok"] and res["restored"] == 2 and res["skipped"] == 0
        assert mod.notes() == ["bread", "eggs", "jam", "milk"]
        assert mod.conn.execute("SELECT COUNT(*) FROM log").fetchone()[0] == 1
        assert j.undo_last()["ok"] is False                 # each entry undoes once

    def test_rows_changed_again_since_are_kept(self, mod):
        """Check that rows changed again since are kept.

        Args:
            mod: The mod.
        """
        j = UndoJournal()
        p = j.begin("notes", mod, "edit")
        mod.conn.execute("UPDATE notes SET body='oat milk' WHERE body='milk'")
        mod.conn.commit()
        j.commit(p)
        mod.conn.execute("UPDATE notes SET body='soy milk' WHERE body='oat milk'")
        mod.conn.commit()
        res = j.undo_last()
        assert res["restored"] == 0 and res["skipped"] == 1 and "changed since" in res["text"]
        assert "soy milk" in mod.notes()

    def test_a_reused_unique_value_is_skipped_not_duplicated(self, mod):
        """Check that a reused unique value is skipped not duplicated.

        Args:
            mod: The mod.
        """
        j = UndoJournal()
        p = j.begin("notes", mod, "delete_notes")
        mod.delete_notes("milk")
        j.commit(p)
        mod.conn.execute("INSERT INTO notes (body) VALUES ('milk')")
        mod.conn.commit()
        res = j.undo_last()
        assert res["skipped"] == 1 and mod.notes().count("milk") == 1

    def test_json_state_entries_are_restored_individually(self, mod):
        """Check that json state entries are restored individually.

        Args:
            mod: The mod.
        """
        j = UndoJournal()
        p = j.begin("notes", mod, "remove_habit")
        data = json.loads(mod.state.read_text(encoding="utf-8"))
        del data["habits"]["run"]
        mod.state.write_text(json.dumps(data), encoding="utf-8")
        j.commit(p)
        data["habits"]["read"]["streak"] = 6               # an unrelated change since
        data["v"] = 2
        mod.state.write_text(json.dumps(data), encoding="utf-8")
        assert j.undo_last()["restored"] == 1
        after = json.loads(mod.state.read_text(encoding="utf-8"))
        assert after["habits"]["run"] == {"streak": 2} and after["habits"]["read"]["streak"] == 6 and after["v"] == 2

    def test_nothing_changed_means_nothing_journalled(self, mod):
        """Check that nothing changed means nothing journalled.

        Args:
            mod: The mod.
        """
        j = UndoJournal()
        assert j.commit(j.begin("notes", mod, "delete_notes")) is None
        assert "nothing to undo" in j.undo_last()["text"]

    def test_window_and_limits(self, mod):
        """Check that window and limits.

        Args:
            mod: The mod.
        """
        t = [1000.0]
        j = UndoJournal(window_minutes=10, max_entries=2, clock=lambda: t[0])
        for body in ("milk", "eggs", "bread"):
            p = j.begin("notes", mod, "delete_notes")
            mod.delete_notes(body)
            j.commit(p)
        assert len(j.available()) == 2
        t[0] += 11 * 60
        assert j.available() == [] and not j.undo_last()["ok"]

    def test_remote_and_disabled_are_not_journalled(self, mod):
        """Check that remote and disabled are not journalled.

        Args:
            mod: The mod.
        """
        assert UndoJournal().begin("hermes", mod, "delete_events") is None
        assert UndoJournal(enabled=False).begin("notes", mod, "delete_notes") is None

    def test_after_undo_hook_gets_the_restored_rows(self, mod):
        """Check that after undo hook gets the restored rows.

        Args:
            mod: The mod.
        """
        got = {}
        mod.after_undo = lambda rows: got.update(rows)
        j = UndoJournal()
        p = j.begin("notes", mod, "delete_notes")
        mod.delete_notes("milk")
        j.commit(p)
        j.undo_last()
        assert got["notes"][0]["body"] == "milk"

    def test_undo_by_module(self, mod, tmp_path):
        """Check that it undo by module.

        Args:
            mod: The mod.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        other = NotesModule(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
        j = UndoJournal()
        for m, name in ((mod, "notes"), (other, "other")):
            p = j.begin(name, m, "delete_notes")
            m.delete_notes("milk")
            j.commit(p)
        assert j.undo_last("notes")["module"] == "notes"
        assert "milk" in mod.notes() and "milk" not in other.notes()

    def test_diff_json_shapes(self):
        """Test diff json shapes."""
        assert diff_json({"a": 1, "b": {"c": 2}}, {"b": {"c": 3}}) == [(("a",), 1, diff_json.__globals__["_MISSING"]),
                                                                    (("b", "c"), 2, 3)]


# ------------------------------------------------------------------ orchestrator integration

def _orch():
    """Return the orch.

    Returns:
        The orch.
    """
    from modules.hestia.orchestrator import HestiaOrchestrator
    return HestiaOrchestrator()


def _iris_module(store):
    """Return the iris module.

    Args:
        store: Storage backend.

    Returns:
        The iris module.
    """
    from modules.base import BaseModule

    class Iris(BaseModule):
        """Iris."""
        name = "iris"

        def can_handle(self, intent):
            """Stand-in for ``can_handle`` used by ``_iris_module``.

            Args:
                intent: Intent name.

            Returns:
                True if so, otherwise False.
            """
            return intent == "forget_faces"

        def handle(self, intent, entities, context):
            """Stand-in for ``handle`` used by ``_iris_module``.

            Args:
                intent: Intent name.
                entities: Entities the NLU extracted for this request.
                context: Conversation context (recent turns, user details and similar).

            Returns:
                Response dict with the reply text under ``response``.
            """
            store.delete_notes("milk")
            return {"response": "Forgot every face.", "data": {}, "confidence": 0.9}
    m = Iris()
    m.notes_store = store                   # its data, found by core.undo's discovery
    return m


def _dispatch(o, entities):
    """Dispatch.

    Args:
        o: The o.
        entities: Entities the NLU extracted for this request.

    Returns:
        The result of dispatch.
    """
    return o._dispatch_primary(primary_name="iris", intent="forget_faces", raw_intent="iris_forget_faces",
                               entities=entities, context={}, raw_query="forget all faces", nlu_result={})


def test_prefixed_destructive_intents_ask_for_confirmation_then_can_be_undone(mod):
    """iris_forget_faces is in ORCHESTRATOR_CONFIRMED, but dispatch strips the prefix to forget_faces and the gate
    compared the stripped name, so it deleted every face without asking.

    Args:
        mod: The mod.
    """
    from core.undo import UNDO
    from modules.hestia.orchestrator import HestiaOrchestrator
    UNDO._entries.clear()
    o = HestiaOrchestrator()
    iris = _iris_module(mod)
    o.register(iris)
    asked = _dispatch(o, {"raw_query": "forget all faces"})
    assert getattr(asked, "needs_confirmation", False) and "Say yes to confirm" in asked.response
    assert "milk" in mod.notes()                              # nothing deleted yet
    done = _dispatch(o, {"raw_query": "forget all faces", "_confirmed": True})
    text = done.response if hasattr(done, "response") else done["response"]
    assert "milk" not in mod.notes() and 'undo that' in text
    assert UNDO.available()[0].intent == "iris_forget_faces"
    assert UNDO.undo_last()["ok"] and "milk" in mod.notes()


def test_registry_name_helper():
    """Check that registry name helper."""
    from modules.hestia.orchestrator import _registry_name
    from modules.hecate.intent_registry import ORCHESTRATOR_CONFIRMED, risk_for, DESTRUCTIVE
    assert _registry_name("iris", "forget_faces") == "iris_forget_faces"
    assert _registry_name("ares", "delete_playbook") == "ares_delete_playbook"
    assert _registry_name("artemis", "remove_habit") == "remove_habit"
    assert _registry_name("core", "made_up") == "made_up"
    for full in ORCHESTRATOR_CONFIRMED:
        from modules.hecate.intent_registry import INTENT_MODULE_MAP, strip_module_prefix
        assert _registry_name(INTENT_MODULE_MAP[full], strip_module_prefix(full)) == full
    assert risk_for("pluto_remove_bill") == DESTRUCTIVE


# ------------------------------------------------------------------ inbox

class TestInbox:
    """Tests for inbox."""
    @pytest.fixture
    def store(self, tmp_path):
        """Provide store for the tests.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.

        Returns:
            The result of store.
        """
        return InboxStore(tmp_path / "inbox.db")

    def test_sync_adds_updates_and_retires_items(self, store):
        """Check that sync adds updates and retires items.

        Args:
            store: Storage backend.
        """
        store.sync_module("pluto", [{"key": "bill:rent", "title": "Rent due", "priority": 2},
                                    {"key": "bill:wifi", "title": "Wifi due"}])
        assert [i["title"] for i in store.unseen()] == ["Rent due", "Wifi due"]   # urgent first
        store.sync_module("pluto", [{"key": "bill:wifi", "title": "Wifi due tomorrow"}])
        assert [i["title"] for i in store.unseen()] == ["Wifi due tomorrow"]
        store.mark_seen([store.unseen()[0]["id"]])
        store.sync_module("pluto", [{"key": "bill:wifi", "title": "Wifi due today"}])
        assert store.unseen() == []                                         # seen stays seen

    def test_bad_items_are_dropped(self, store):
        """Check behaviour with bad items are dropped.

        Args:
            store: Storage backend.
        """
        assert store.sync_module("x", [{"title": "no key"}, {"key": "k"}, "junk", None,
                                       {"key": "ok", "title": "fine", "priority": "high"}]) == 1
        assert store.unseen()[0]["priority"] == 1

    def test_held_notifications_and_clear(self, store):
        """Check that held notifications and clear.

        Args:
            store: Storage backend.
        """
        store.hold("Your budget is at 80%")
        store.hold("")
        assert store.unseen_count() == 1 and store.unseen()[0]["module"] == HELD
        assert store.mark_all_seen() == 1 and store.unseen_count() == 0

    def test_refresh_keeps_items_from_a_failing_provider(self, store):
        """Check that refresh keeps items from a failing provider.

        Args:
            store: Storage backend.
        """
        refresh(store, {"a": lambda: [{"key": "1", "title": "one"}]})

        def boom():
            """Stand-in for ``boom`` used by this test.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("db locked")
        errors = refresh(store, {"a": boom, "b": lambda: [{"key": "2", "title": "two"}]})
        assert errors == {"a": "RuntimeError"} and store.unseen_count() == 2

    def test_format(self, store):
        """Test format.

        Args:
            store: Storage backend.
        """
        assert format_inbox([]) == "Your Hestia inbox is clear."
        store.sync_module("chronos", [{"key": "r1", "title": "Call mum", "detail": "overdue", "priority": 2}])
        store.hold("Page changed")
        text = format_inbox(store.unseen())
        assert text.startswith("2 things in your Hestia inbox, 1 urgent:")
        assert "URGENT [chronos] Call mum - overdue" in text and "[held alert] Page changed" in text

    def test_core_module_inbox_intents(self, store):
        """Test core module inbox intents.

        Args:
            store: Storage backend.
        """
        from modules.hestia.core_module import CoreModule
        core = CoreModule(memory=MagicMock(), ollama_cfg={})
        assert "isn't set up" in core.handle("attention_inbox", {}, {})["response"]
        core.attach_inbox(store, lambda: {"pluto": lambda: [{"key": "b", "title": "Rent due"}]})
        first = core.handle("attention_inbox", {}, {})
        assert "Rent due" in first["response"]
        assert core.handle("attention_inbox", {}, {})["response"] == "Your Hestia inbox is clear."    # shown = seen
        store.hold("x")
        assert "Cleared 1 item" in core.handle("attention_inbox_clear", {}, {})["response"]

    def test_core_module_undo_intents(self, mod):
        """Check that core module undo intents.

        Args:
            mod: The mod.
        """
        from core.undo import UNDO
        from modules.hestia.core_module import CoreModule
        core = CoreModule(memory=MagicMock(), ollama_cfg={})
        UNDO._entries.clear()
        assert "nothing to undo" in core.handle("undo_list", {}, {})["response"]
        p = UNDO.begin("notes", mod, "delete_notes", "delete notes")
        mod.delete_notes("milk")
        UNDO.commit(p)
        assert "delete notes" in core.handle("undo_list", {}, {})["response"]
        assert core.handle("undo_last", {}, {})["response"].startswith("Undone: delete notes")
        assert "milk" in mod.notes()


class TestProviders:
    """Tests for providers."""
    def test_chronos_reminders(self, tmp_path):
        """Test chronos reminders.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.chronos.engine import ChronosEngine
        from modules.mnemosyne.db import MnemosyneDB
        mem = MagicMock()
        mem.db = MnemosyneDB(str(tmp_path / "m.db"))
        mem.get_device_location.return_value = None
        now = datetime.now(timezone.utc)
        mem.db.add_reminder("call mum", (now - timedelta(hours=1)).isoformat())
        mem.db.add_reminder("dentist", (now + timedelta(hours=3)).isoformat())
        mem.db.add_reminder("far away", (now + timedelta(days=5)).isoformat())
        eng = ChronosEngine(store=mem.db, local_tz="Asia/Kolkata", proactive_weather=False)
        items = {i["title"]: i for i in eng.inbox_items()}
        assert set(items) == {"call mum", "dentist"}
        assert items["call mum"]["priority"] == 2 and items["call mum"]["detail"].startswith("overdue")

    def test_artemis_streaks_at_risk(self, tmp_path):
        """Test artemis streaks at risk.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.artemis.engine import ArtemisEngine
        from modules.artemis.tracker import ArtemisTracker
        t = ArtemisTracker(path=tmp_path / "a.json")
        t.add_habit("read")
        t.add_habit("new")
        today = t.now().date()
        for i in range(8, 0, -1):
            t.complete_habit("read", today=today - timedelta(days=i))
        items = ArtemisEngine(tracker=t, llm=object()).inbox_items()
        assert len(items) == 1 and "8-day streak" in items[0]["title"] and items[0]["priority"] == 2

    def test_mnemosyne_and_prometheus_are_safe_without_stores(self):
        """Check that mnemosyne and prometheus are safe without stores."""
        from modules.prometheus.engine import PrometheusEngine
        from modules.mnemosyne.engine import MnemosyneEngine
        m = MnemosyneEngine.__new__(MnemosyneEngine)
        m.study_store = None
        assert m.inbox_items() == []
        h = PrometheusEngine.__new__(PrometheusEngine)
        h._monitor_store = None
        assert h.inbox_items() == []
        store = MagicMock()
        store.pending_alerts.return_value = [{"id": 3, "text": "Price dropped on the page you watch"}]
        h._monitor_store = store
        assert h.inbox_items()[0]["key"] == "watch:3"

    def test_orchestrator_lists_providers(self):
        """Check that orchestrator lists providers."""
        o = _orch()
        a, b = MagicMock(spec=["inbox_items"]), MagicMock(spec=[])
        o._modules.update({"a": a, "b": b})
        assert list(o.inbox_providers()) == ["a"]


# ------------------------------------------------------------------ focus mode

@pytest.mark.parametrize("text,minutes", [("focus mode", None), ("start focus mode for 2 hours", 120),
                                          ("deep work mode for 90 minutes", 90), ("enter deep work", None),
                                          ("do not disturb", None)])
def test_focus_mode_phrases_turn_on_dnd(text, minutes):
    """Check that focus mode phrases turn on dnd.

    Args:
        text: The text to work on.
        minutes: Duration in minutes.
    """
    from core.voice_commands import DND_ON, parse_voice_command
    cmd = parse_voice_command(text)
    assert cmd is not None and cmd.name == DND_ON and cmd.minutes == minutes


@pytest.mark.parametrize("text", ["start focus", "start a focus timer", "focus for 25 minutes", "focus stats"])
def test_artemis_focus_timer_phrases_are_left_alone(text):
    """Check that artemis focus timer phrases are left alone.

    Args:
        text: The text to work on.
    """
    from core.voice_commands import DND_ON, parse_voice_command
    cmd = parse_voice_command(text)
    assert cmd is None or cmd.name != DND_ON


def test_chronos_reminders_are_urgent_but_weather_is_not(monkeypatch):
    """Check that chronos reminders are urgent but weather is not.

    Args:
        monkeypatch: Pytest fixture for patching attributes and environment variables.
    """
    from modules.chronos import engine as ce
    sent = []
    import core.event_bus as eb
    monkeypatch.setattr(eb.bus, "emit", lambda ev, data=None: sent.append(data))
    ce._default_notify("Reminder: call mum", urgent=True)
    ce._default_notify("Heads up: rain at 5")
    assert sent == [{"text": "Reminder: call mum", "priority": "urgent"}, {"text": "Heads up: rain at 5"}]


# ------------------------------------------------------------------ daily score

class TestDailyScore:
    """Tests for daily score."""
    def _core(self, providers):
        """Return the core.

        Args:
            providers: Providers to try, in order.

        Returns:
            The core.
        """
        from modules.hestia.core_module import CoreModule
        core = CoreModule(memory=MagicMock(), ollama_cfg={})
        core.attach_daily_score(lambda: providers)
        return core

    def test_weighted_average_with_parts_shown(self):
        """Check that weighted average with parts shown."""
        core = self._core({
            "artemis": lambda: [{"name": "habits", "score": 50, "weight": 2, "detail": "1 of 2 habits done"}],
            "apollo": lambda: [{"name": "water", "score": 100, "weight": 1, "detail": "2.0 of 2.0 L"}],
        })
        r = core.handle("daily_score", {}, {})
        assert r["data"]["score"] == 67 and r["response"].startswith("Today's score: 67/100.")
        assert "habits 50 (1 of 2 habits done)" in r["response"]

    def test_failing_or_empty_providers(self):
        """Test failing or empty providers."""
        def boom():
            """Stand-in for ``boom`` used by this test.

            Raises:
                RuntimeError: When this point is reached.
            """
            raise RuntimeError("x")
        core = self._core({"a": boom, "b": lambda: [], "c": lambda: [{"name": "x", "score": 250, "weight": 0}]})
        assert "nothing to score" in core.handle("daily_score", {}, {})["response"]
        core = self._core({"a": boom, "b": lambda: [{"name": "y", "score": 250}]})
        assert core.handle("daily_score", {}, {})["data"]["score"] == 100      # clamped

    def test_artemis_part(self, tmp_path):
        """Test artemis part.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.artemis.engine import ArtemisEngine
        from modules.artemis.tracker import ArtemisTracker
        t = ArtemisTracker(path=tmp_path / "a.json")
        eng = ArtemisEngine(tracker=t, llm=object())
        assert eng.daily_score_parts() == []
        for h in ("read", "run", "stretch"):
            t.add_habit(h)
        t.complete_habit("read", today=t.now().date())
        t.pause_habit("stretch", None)
        part = eng.daily_score_parts()[0]
        assert part["score"] == 50 and part["detail"] == "1 of 2 habits done"

    def test_orchestrator_lists_score_providers(self):
        """Check that orchestrator lists score providers."""
        o = _orch()
        o._modules.update({"a": MagicMock(spec=["daily_score_parts"]), "b": MagicMock(spec=[])})
        assert list(o.daily_score_providers()) == ["a"]


class TestPlutoAndApolloHooks:
    """Tests for pluto and apollo hooks."""
    def _pluto(self, bills=(), budgets=None, spent=0.0, month_spend=None):
        """Return the pluto.

        Args:
            bills: The bills. Defaults to ``()``.
            budgets: The budgets. Optional.
            spent (float): The spent. Defaults to ``0.0``.
            month_spend: The month spend. Optional.

        Returns:
            The pluto.
        """
        from modules.pluto.engine import PlutoEngine
        eng = PlutoEngine.__new__(PlutoEngine)
        eng.everyday = MagicMock()
        eng.everyday.db.get_bills.return_value = list(bills)
        eng.everyday._m = lambda v: f"Rs {v:,.0f}"
        eng.planner = MagicMock()
        eng.planner.db.get_budgets.return_value = budgets or {}
        eng.planner.db.get_totals_between.return_value = [{"total": spent}]
        eng.planner._month_spend.return_value = month_spend or {}
        return eng

    def test_pluto_bills_and_budgets_in_the_inbox(self):
        """Check that pluto bills and budgets in the inbox."""
        today = date.today()
        eng = self._pluto(
            bills=[{"name": "Rent", "amount": 20000, "due_day": today.day, "paid_month": None},
                   {"name": "Gym", "amount": 1500, "due_day": today.day, "paid_month": today.strftime("%Y-%m")}],
            budgets={"Food": 1000, "Fun": 1000}, month_spend={"Food": 950, "Fun": 100})
        items = {i["key"].split(":")[0] + ":" + i["key"].split(":")[1]: i for i in eng.inbox_items()}
        assert items["bill:rent"]["title"] == "Rent (Rs 20,000) due today" and items["bill:rent"]["priority"] == 2
        assert "bill:gym" not in items                                       # paid this month
        assert items["budget:food"]["title"] == "Food budget 95% used" and "budget:fun" not in items

    def test_pluto_spending_part(self):
        """Test pluto spending part."""
        import calendar
        today = date.today()
        days = calendar.monthrange(today.year, today.month)[1]
        assert self._pluto().daily_score_parts() == []                       # no budgets, no part
        under = self._pluto(budgets={"All": days * 100.0}, spent=80).daily_score_parts()[0]
        over = self._pluto(budgets={"All": days * 100.0}, spent=150).daily_score_parts()[0]
        assert under["score"] == 100 and over["score"] == 50 and "Rs 150 of Rs 100" in over["detail"]

    def test_apollo_water_part(self):
        """Test apollo water part."""
        from modules.apollo.engine import ApolloEngine
        eng = ApolloEngine.__new__(ApolloEngine)
        eng._hydration_snapshot = lambda: {"total_ml": 750, "expected_ml": 1000, "goal_ml": 2500}
        part = eng.daily_score_parts()[0]
        assert part == {"name": "water", "score": 75, "weight": 1, "detail": "0.8 of 2.5 L"}
        eng._hydration_snapshot = lambda: {"total_ml": 0, "expected_ml": 0, "goal_ml": 2500}     # before waking
        assert eng.daily_score_parts()[0]["score"] == 100

    def test_ares_reviews_in_the_inbox(self, tmp_path):
        """Check that ares reviews in the inbox.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.ares.engine import AresEngine
        eng = AresEngine(memory=None, ollama_cfg={}, llm=object(), db_path=str(tmp_path / "a.db"))
        did = eng._db.add_decision("plan", "launch the app", "ship by May") if hasattr(eng._db, "add_decision") else None
        if did is None:
            pytest.skip("AresDB has no add_decision")
        eng._db.set_review(did, (datetime.now(timezone.utc) - timedelta(days=1)).isoformat())
        items = eng.inbox_items()
        assert items and items[0]["key"] == f"review:{did}" and "launch the app" in items[0]["title"]
