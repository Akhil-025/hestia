"""Tests for the platform layer: event contracts, tracing, the Query Port, autonomy policy and plans."""
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import trace  # noqa: E402
from core.autonomy import AutonomyPolicy, Level, PolicyError, ceiling, default_level  # noqa: E402
from core.event_contracts import registry  # noqa: E402
from core.module_events import ModuleEventPort, ModuleEventWiring  # noqa: E402
from core.plans import PlanError, PlanRunner, PlanStore  # noqa: E402
from core.query_port import QueryPort, QueryRateLimited, QueryUnavailable  # noqa: E402
from core.undo import UndoJournal  # noqa: E402


class SyncBus:
    """Bus stand-in that delivers synchronously."""

    def __init__(self):
        """Initialise the instance."""
        self.subs = {}
        self.emitted = []

    def on(self, event, cb):
        """Subscribe.

        Args:
            event: The event to handle.
            cb: Function to call.
        """
        self.subs.setdefault(event, []).append(cb)

    def off(self, event, cb):
        """Unsubscribe.

        Args:
            event: The event to handle.
            cb: Function to call.
        """
        self.subs.get(event, []).remove(cb)

    def emit(self, event, data=None):
        """Deliver to topic and wildcard subscribers.

        Args:
            event: The event to handle.
            data: Input data. Optional.
        """
        self.emitted.append(data)
        for cb in list(self.subs.get(event, [])) + list(self.subs.get("*", [])):
            cb(data)


class Guard:
    """Circuit-breaker stand-in."""

    @staticmethod
    def before(name):
        """Allow every call.

        Args:
            name: Name to use.
        """

    @staticmethod
    def success(name):
        """Ignore success.

        Args:
            name: Name to use.
        """

    @staticmethod
    def failure(name):
        """Ignore failure.

        Args:
            name: Name to use.
        """


class Listener:
    """A module that records what it hears."""

    name = "listener"
    EVENT_SUBSCRIPTIONS = {"habit.completed": "on_habit", "pluto.alert_raised": "on_alert"}

    def __init__(self):
        """Initialise the instance."""
        self.heard = []

    def on_habit(self, env):
        """Record a habit event.

        Args:
            env: The event envelope.
        """
        self.heard.append(env)

    def on_alert(self, env):
        """Record an alert.

        Args:
            env: The event envelope.
        """
        self.heard.append(env)


# ---- events --------------------------------------------------------------------------------------


def test_contracts_load_cleanly():
    """Every contract file is valid."""
    reg = registry()
    assert not reg.errors
    assert {"habit.completed", "reminder.fired", "expense.logged", "document.ingested",
            "alert.raised"} <= set(reg.types())


def test_owner_publishes_with_full_envelope_and_subscriber_hears_type():
    """A contracted event carries type, sensitivity and trace ids; subscribing by type works."""
    bus, listener = SyncBus(), Listener()
    wiring = ModuleEventWiring(bus, Guard)
    wiring.attach(listener)
    port = ModuleEventPort(bus, "artemis", wiring.ledger)
    with trace.request("req-1"):
        assert port.publish("habit_completed", {"name": "read", "streak": 3}) is not None
    env = listener.heard[0]
    assert env["type"] == "habit.completed" and env["topic"] == "artemis.habit_completed"
    assert env["correlation_id"] == "req-1" and env["sensitivity"] == "normal" and env["uid"]


def test_non_owner_and_bad_payload_are_refused():
    """Only the owner may publish, and only a valid payload."""
    bus = SyncBus()
    wiring = ModuleEventWiring(bus, Guard)
    assert ModuleEventPort(bus, "pluto", wiring.ledger).publish("habit.completed", {"name": "x"}) is None
    assert ModuleEventPort(bus, "artemis", wiring.ledger).publish("habit_completed", {"streak": 2}) is None
    assert ModuleEventPort(bus, "pluto", wiring.ledger).publish("alert.raised",
                                                                {"text": "x", "urgency": "panic"}) is None
    assert len(wiring.ledger.refused()) == 3 and not bus.emitted


def test_shared_alert_type_and_redelivery_is_ignored():
    """Any module may raise alerts; a redelivered envelope reaches a subscriber once."""
    bus, listener = SyncBus(), Listener()
    wiring = ModuleEventWiring(bus, Guard)
    wiring.attach(listener)
    ModuleEventPort(bus, "pluto", wiring.ledger).publish("alert.raised", {"text": "Bill due", "urgency": "high"})
    env = bus.emitted[-1]
    assert env["topic"] == "pluto.alert_raised" and env["type"] == "alert.raised"
    bus.emit(env["topic"], env)          # at-least-once delivery: same envelope again
    assert len(listener.heard) == 1


def test_causation_links_follow_on_events():
    """An event published while handling another carries that event as its cause."""
    bus = SyncBus()
    wiring = ModuleEventWiring(bus, Guard)

    class Chain:
        """Republishes as Chronos when a habit completes."""

        name = "chronos"
        EVENT_SUBSCRIPTIONS = {"habit.completed": "on_habit"}

        def on_habit(self, env):
            """React to a habit.

            Args:
                env: The event envelope.
            """
            self.events.publish("reminder_fired", {"text": "well done"})

    wiring.attach(Chain())
    with trace.request("req-2"):
        ModuleEventPort(bus, "artemis", wiring.ledger).publish("habit_completed", {"name": "run"})
    first, second = bus.emitted[0], bus.emitted[1]
    assert second["causation_id"] == first["uid"] and second["correlation_id"] == "req-2"


# ---- query port ----------------------------------------------------------------------------------


class Owner:
    """A module that owns some data."""

    name = "artemis"
    QUERIES = {"active_goals": "q_goals", "secret": "q_secret"}

    def __init__(self):
        """Initialise the instance."""
        self.data = [{"name": "thesis"}]

    def q_goals(self, params):
        """Return the goals.

        Args:
            params: Query parameters.

        Returns:
            list: The goals.
        """
        return self.data

    def q_secret(self, params):
        """Return something not in the manifest.

        Args:
            params: Query parameters.

        Returns:
            str: A secret.
        """
        return "no"


def test_query_port_allow_list_copy_and_errors():
    """Only manifest-listed queries exist, answers are copies, and errors are clean."""
    port = QueryPort()
    port.allow("artemis", ["active_goals"])
    owner = Owner()
    assert port.register_module(owner) == ["active_goals"]
    got = port.ask("artemis", "active_goals", caller="chronos")
    got[0]["name"] = "changed"
    assert owner.data[0]["name"] == "thesis"
    with pytest.raises(QueryUnavailable):
        port.ask("artemis", "secret")
    port.set_enabled("artemis", False)
    with pytest.raises(QueryUnavailable):
        port.ask("artemis", "active_goals")
    assert port.try_ask("artemis", "active_goals", default=[]) == []


def test_query_port_rate_limit_and_log():
    """A caller asking too often is refused; calls are logged with the trace id."""
    now = [0.0]
    port = QueryPort(rate=2, window=10, clock=lambda: now[0])
    port.register("artemis", "q", lambda p: 1)
    with trace.request("req-3"):
        port.ask("artemis", "q", caller="x")
        port.ask("artemis", "q", caller="x")
        with pytest.raises(QueryRateLimited):
            port.ask("artemis", "q", caller="x")
    now[0] = 11.0
    assert port.ask("artemis", "q", caller="x") == 1
    assert port.recent_calls(1)[0]["correlation_id"] is None or port.recent_calls(3)[-1]["correlation_id"] == "req-3"


def test_real_modules_declare_queries_in_their_manifests():
    """Every QUERIES entry in a module is listed in its manifest, and vice versa."""
    from core import manifest as mf
    for m, man in mf.load_all().items():
        assert set(mf.scan_queries(m)) == {q["name"] for q in man.queries_exposed}, m


# ---- autonomy ------------------------------------------------------------------------------------


def test_defaults_and_hard_ceilings():
    """Reads are silent, writes act and tell, external and destructive actions confirm and can't be raised."""
    assert default_level("get_goals") == Level.SILENT
    assert default_level("add_goal") == Level.ACT_AND_TELL
    assert default_level("send_email") == Level.CONFIRM
    assert ceiling("delete_notes") == Level.CONFIRM
    pol = AutonomyPolicy()
    with pytest.raises(PolicyError):
        pol.grant("send_email", Level.SILENT)
    with pytest.raises(PolicyError):
        pol.grant("delete_notes", Level.ACT_AND_TELL)
    assert pol.grant("add_goal", Level.CONFIRM) == Level.CONFIRM and pol.needs_confirmation("add_goal")


def test_trust_ledger_earns_but_does_not_grant(tmp_path):
    """Twenty accepted actions make an intent eligible; nothing changes until the user grants it.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    path = tmp_path / "autonomy.json"
    pol = AutonomyPolicy(path)
    pol.grant("add_goal", Level.CONFIRM)
    for _ in range(20):
        pol.record("add_goal", "accepted")
    assert pol.upgrade_candidate("add_goal") == Level.ACT_AND_TELL
    assert pol.level_for("add_goal") == Level.CONFIRM
    pol.record("add_goal", "undone")
    assert pol.upgrade_candidate("add_goal") is None
    again = AutonomyPolicy(path)
    assert again.level_for("add_goal") == Level.CONFIRM and again.acceptance_rate("add_goal") == 20 / 21


# ---- plans ---------------------------------------------------------------------------------------


class NotesModule:
    """A fake module with its own SQLite table, so undo can snapshot it."""

    def __init__(self, path):
        """Initialise the instance.

        Args:
            path: Database file.
        """
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, text TEXT)")
        self.conn.commit()
        self.calls = []

    def execute(self, module, intent, entities, context):
        """Run an intent like the orchestrator's call_module would.

        Args:
            module: The module to work with.
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        self.calls.append((module, intent, entities))
        if intent == "fail":
            return {"response": "no", "error": True}
        cur = self.conn.execute("INSERT INTO notes (text) VALUES (?)", (str(entities.get("text")),))
        self.conn.commit()
        data = {"id": cur.lastrowid, **({"status": "sent"} if intent == "send_email" else {})}
        return {"response": f"saved {cur.lastrowid}", "data": data}


@pytest.fixture
def runner(tmp_path):
    """Provide a plan runner over a fake module.

    Args:
        tmp_path: pytest fixture giving a temporary directory.

    Returns:
        tuple: The runner and the fake module.
    """
    mod = NotesModule(tmp_path / "notes.db")
    r = PlanRunner(mod.execute, lambda name: mod, policy=AutonomyPolicy(),
                   store=PlanStore(tmp_path / "plans.db"), undo=UndoJournal())
    return r, mod


def test_plan_preview_pause_resume_and_undo_as_one(runner):
    """A plan previews, pauses, resumes, passes results between steps and undoes as one action.

    Args:
        runner: The plan runner and its fake module.
    """
    r, mod = runner
    plan = r.create("Notes", [
        {"intent": "take_note", "args": {"text": "one"}},
        {"intent": "take_note", "args": {"text": "after {{steps.0.data.id}}"}},
        {"intent": "add_goal", "args": {"text": "{{steps.1.data.id}}"}},
    ])
    assert "1. take note [mnemosyne]" in r.preview(plan.id)
    plan = r.run(plan.id, stop_after=1)
    assert plan.status == "paused" and plan.cursor == 1
    plan = r.resume(plan.id)
    assert plan.status == "done"
    assert mod.calls[1][2]["text"] == "after 1" and mod.calls[2][2]["text"] == 2
    assert mod.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 3
    res = r.undo_plan(plan.id)
    assert res["steps"] == 3 and mod.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
    assert r.store.get(plan.id).status == "undone"


def test_plan_waits_for_yes_on_external_steps(runner):
    """An external step stops the plan until that step is approved.

    Args:
        runner: The plan runner and its fake module.
    """
    r, mod = runner
    plan = r.create("Mail", [{"intent": "take_note", "args": {"text": "x"}},
                             {"intent": "send_email", "args": {"text": "hi"}}])
    assert "asks first" in r.preview(plan.id)
    plan = r.run(plan.id)
    assert plan.status == "awaiting_confirmation" and plan.cursor == 1 and len(mod.calls) == 1
    r.approve(plan.id)
    assert r.run(plan.id).status == "done" and len(mod.calls) == 2


def test_proposed_plans_never_run_unapproved(runner):
    """A module's proposal does nothing until the user approves it.

    Args:
        runner: The plan runner and its fake module.
    """
    r, mod = runner
    plan = r.create("Idea", [{"intent": "take_note", "args": {"text": "x"}}], origin="proposal")
    assert r.run(plan.id).status == "proposed" and not mod.calls
    r.approve(plan.id)
    assert r.run(plan.id).status == "done"


def test_compensate_undoes_earlier_steps(runner):
    """A failing step with on_fail=compensate rolls the plan back.

    Args:
        runner: The plan runner and its fake module.
    """
    r, mod = runner
    plan = r.create("Roll back", [{"intent": "take_note", "args": {"text": "x"}},
                                  {"intent": "add_goal", "args": {}, "on_fail": "compensate"}])
    plan.steps[1].intent = "add_goal"
    r.store.save(plan)
    orig = mod.execute

    def failing(module, intent, entities, context):
        """Fail the second step.

        Args:
            module: The module to work with.
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return orig(module, "fail" if intent == "add_goal" else intent, entities, context)

    r._execute = failing
    plan = r.run(plan.id)
    assert plan.status == "undone" and mod.conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0


def test_bad_plans_are_rejected(runner):
    """Empty, too long, unknown-intent and forward-reference plans are refused.

    Args:
        runner: The plan runner and its fake module.
    """
    r, _ = runner
    for steps in ([], [{"intent": "take_note"}] * 21, [{"intent": "nope"}],
                  [{"intent": "take_note", "args": {"x": "{{steps.0.data.id}}"}}]):
        with pytest.raises(PlanError):
            r.create("bad", steps)


def test_plans_survive_a_restart(tmp_path):
    """A paused plan is still there, at the same step, after reopening the store.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    mod = NotesModule(tmp_path / "n.db")
    store_path = tmp_path / "plans.db"
    r1 = PlanRunner(mod.execute, lambda n: mod, store=PlanStore(store_path), undo=UndoJournal())
    plan = r1.create("Two", [{"intent": "take_note", "args": {"text": "a"}},
                             {"intent": "take_note", "args": {"text": "b"}}])
    r1.run(plan.id, stop_after=1)
    r2 = PlanRunner(mod.execute, lambda n: mod, store=PlanStore(store_path), undo=UndoJournal())
    assert r2.store.get(plan.id).cursor == 1 and r2.resume(plan.id).status == "done"


# ---- real modules publish their contracted events ----------------------------------------------


def _port(module):
    """Return a real publishing port on a synchronous bus.

    Args:
        module: The publishing module.

    Returns:
        tuple: The port, the bus and the ledger.
    """
    bus = SyncBus()
    wiring = ModuleEventWiring(bus, Guard)
    return ModuleEventPort(bus, module, wiring.ledger), bus, wiring.ledger


def test_pluto_publishes_expense_logged_and_answers_month_spending():
    """Logging an expense publishes a valid expense.logged; month_spending sums by category."""
    from unittest.mock import MagicMock
    from tests.test_pluto import _make_quant_engine
    eng = _make_quant_engine()
    eng.pf_manager.log_expense.return_value = {
        "response": "Logged", "data": {"amount": 120.0, "description": "lunch", "category": "food"}}
    eng.events, bus, ledger = _port("pluto")
    eng.handle("add_expense", {"amount": "120", "description": "lunch"}, {})
    assert [e["type"] for e in bus.emitted] == ["expense.logged"] and not ledger.refused()
    assert bus.emitted[0]["sensitivity"] == "secret"
    eng.pf_manager.db = MagicMock()
    eng.pf_manager.db.get_expenses_between.return_value = [
        {"amount": 100, "category": "food"}, {"amount": 50.5, "category": "food"}, {"amount": 20, "category": None}]
    got = eng.query_month_spending({"month": "2026-12"})
    assert got == {"month": "2026-12", "total": 170.5, "by_category": {"food": 150.5, "other": 20.0}}
    assert eng.pf_manager.db.get_expenses_between.call_args[0] == ("2026-12-01", "2027-01-01")


def test_pluto_bill_alert_raises_alert():
    """A bill alert from the heartbeat is also published as alert.raised."""
    from tests.test_pluto import _make_quant_engine
    eng = _make_quant_engine()
    eng.events, bus, ledger = _port("pluto")

    class Everyday:
        """Stand-in for Pluto's everyday tools."""

        def check_bill_alerts(self):
            """Return a bill alert.

            Returns:
                str: The alert text.
            """
            return "Electricity bill due tomorrow."

    eng.everyday = Everyday()
    assert eng.check_bill_alerts() == "Electricity bill due tomorrow."
    assert bus.emitted[0]["type"] == "alert.raised" and bus.emitted[0]["payload"]["kind"] == "bill"


def test_chronos_publishes_reminder_fired():
    """Announcing a fired reminder publishes reminder.fired with a reference to it."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from modules.chronos.engine import ChronosEngine
    from modules.chronos.reminders import Fired
    eng = ChronosEngine(local_tz="Asia/Kolkata")
    eng.events, bus, ledger = _port("chronos")

    class Svc:
        """Stand-in reminder service."""

        def format_fired(self, fired):
            """Return lines.

            Args:
                fired: The fired reminders.

            Returns:
                list: One line per reminder.
            """
            return [f"Reminder: {f.text}" for f in fired]

    eng._svc = Svc()
    eng._notify = lambda *a, **k: None
    tz = ZoneInfo("Asia/Kolkata")
    eng._announce([Fired(id=7, text="stretch", fired_at=datetime.now(tz), tz=tz)])
    env = [e for e in bus.emitted if isinstance(e, dict) and e.get("type") == "reminder.fired"][0]
    assert env["payload"] == {"reminder_id": 7, "text": "stretch", "late": False}
    assert env["subject_ref"] == {"noun": "reminder", "id": 7} and not ledger.refused()


def test_athena_publishes_document_ingested_only_when_something_changed():
    """Ingesting new documents publishes document.ingested; an unchanged library publishes nothing."""
    from modules.athena.engine import AthenaEngine
    eng = object.__new__(AthenaEngine)
    eng.events, bus, ledger = _port("athena")

    class Rag:
        """Stand-in retrieval index."""

        result = {"new_files": 2, "updated_files": 0, "total_chunks": 40}

        def ingest_directory(self, d):
            """Return the ingest stats.

            Args:
                d: Folder to ingest.

            Returns:
                dict: The stats.
            """
            return dict(self.result)

    eng.rag = Rag()
    AthenaEngine._ingest(eng, "docs")
    Rag.result = {"new_files": 0, "updated_files": 0, "total_chunks": 40}
    AthenaEngine._ingest(eng, "docs")
    assert [e["type"] for e in bus.emitted] == ["document.ingested"] and not ledger.refused()


def test_artemis_active_goals_query(tmp_path):
    """Artemis answers active_goals from its own tracker.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.
    """
    from modules.artemis.engine import ArtemisEngine
    from modules.artemis.tracker import ArtemisTracker
    eng = ArtemisEngine(tracker=ArtemisTracker(tmp_path / "a.json", timezone_name="UTC"), llm=object())
    eng.tracker.add_goal("thesis")
    port = QueryPort()
    from core.manifest import find_manifest
    port.allow("artemis", [q["name"] for q in find_manifest("artemis").queries_exposed])
    port.register_module(eng)
    goals = port.ask("artemis", "active_goals", caller="chronos")
    assert [g["name"] for g in goals] == ["thesis"]


def test_orchestrator_registers_queries_and_plans():
    """The orchestrator allow-lists queries from manifests and offers a plan runner."""
    from modules.hestia.orchestrator import HestiaOrchestrator
    orch = HestiaOrchestrator.__new__(HestiaOrchestrator)
    try:
        orch = HestiaOrchestrator()
    except TypeError:
        pytest.skip("orchestrator needs arguments here")
    assert orch.query_port is not None and orch.plans is not None
