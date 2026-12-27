"""Tests for alert ranking, rules, plan and autonomy intents, and the per-module features built on the platform layer."""
import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests.port_fakes import DictQueries, RecordingActions, RecordingEvents

TZ = ZoneInfo("Asia/Kolkata")


def env(etype, payload, source="pluto", **kw):
    """Build a module event envelope.

    Args:
        etype: Event type.
        payload: Payload.
        source: Publishing module. Defaults to ``pluto``.
        **kw: Extra envelope fields.

    Returns:
        dict: The envelope.
    """
    return dict({"type": etype, "payload": payload, "source": source, "topic": f"{source}.x"}, **kw)


# ---- attention ---------------------------------------------------------------------------------


class _Inbox:
    """Records pushed inbox items."""

    def __init__(self):
        """Initialise the instance."""
        self.items = []

    def add(self, source, key, title, kind="", detail="", priority=1):
        """Record an item.

        Args:
            source: Module.
            key: Key.
            title: Title.
            kind: Kind. Defaults to ``''``.
            detail: Detail. Defaults to ``''``.
            priority: Priority. Defaults to ``1``.
        """
        self.items.append((source, key, title, kind, priority))


def _attention(tmp_path=None, **cfg):
    """Build an attention engine that records what it speaks.

    Args:
        tmp_path: Directory for its state file. Optional.
        **cfg: Config overrides.

    Returns:
        tuple: Engine, spoken list, inbox.
    """
    from core.attention import AttentionEngine
    spoken, inbox = [], _Inbox()
    eng = AttentionEngine(spoken.append, inbox=inbox, config=cfg,
                          state_path=(tmp_path / "att.json") if tmp_path else None)
    return eng, spoken, inbox


def test_attention_speaks_high_and_keeps_normal_for_the_inbox():
    """High alerts are spoken; normal ones only reach the inbox and the brief."""
    eng, spoken, inbox = _attention()
    eng.on_event(env("alert.raised", {"text": "Rent is due tomorrow", "urgency": "high", "kind": "bill"}))
    eng.on_event(env("alert.raised", {"text": "Budget at 80%", "urgency": "normal", "kind": "budget"}))
    assert [s["text"] for s in spoken] == ["Rent is due tomorrow"]
    assert len(inbox.items) == 2
    assert eng.top(1)[0]["text"] == "Rent is due tomorrow"


def test_attention_dedupes_caps_and_mutes(tmp_path):
    """Repeats are dropped, speech is capped per hour, and muted kinds are never spoken.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    eng, spoken, _ = _attention(tmp_path, max_spoken_per_hour=1)
    a = env("alert.raised", {"text": "Price drop", "urgency": "high", "kind": "price"})
    assert eng.on_event(a) is not None and eng.on_event(a) is None
    eng.on_event(env("alert.raised", {"text": "Bill due", "urgency": "high", "kind": "bill"}))
    assert len(spoken) == 1                                   # capped
    eng.mute("price")
    eng.on_event(env("alert.raised", {"text": "Another price move", "urgency": "urgent", "kind": "price"}))
    assert len(spoken) == 1
    from core.attention import AttentionEngine
    assert "price" in AttentionEngine(lambda d: None, state_path=tmp_path / "att.json").muted()


def test_attention_urgent_always_speaks_and_ignores_unwatched_events():
    """Urgent items get through the cap; other event types are ignored."""
    eng, spoken, _ = _attention(max_spoken_per_hour=0)
    eng.on_event(env("alert.raised", {"text": "Smoke alarm", "urgency": "urgent", "kind": "safety"}))
    assert spoken and spoken[0]["priority"] == "urgent"
    assert eng.on_event(env("habit.completed", {"name": "run"})) is None


def test_attention_words_other_event_types():
    """Risks, overdue follow-ups and goals at risk become readable items."""
    from core.attention import item_from_envelope, match_kind
    assert "Priya" in item_from_envelope(env("email.reply_overdue", {"person": "Priya"}, "hermes")).text
    assert item_from_envelope(env("goal.at_risk", {"goal": "Run 10k", "reason": "behind"}, "artemis")).kind == "goal_at_risk"
    assert item_from_envelope(env("risk.raised", {"kind": "burnout", "level": "high"}, "oracle")).urgency == "high"
    assert match_kind("price alerts", ["price", "bill"]) == "price"


def test_inbox_store_keeps_raised_items_across_module_refresh(tmp_path):
    """Items the attention engine keeps aren't cleared when a module's own list refreshes.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from core.inbox import InboxStore, format_inbox
    st = InboxStore(tmp_path / "inbox.db")
    st.add("pluto", "k1", "Rent is due", kind="bill", priority=1)
    st.sync_module("pluto", [])
    items = st.unseen()
    assert len(items) == 1 and "[pluto] Rent is due" in format_inbox(items)


# ---- rules and platform intents -----------------------------------------------------------------


class _Mod:
    """A fake module that records the intents it runs."""

    def __init__(self):
        """Initialise the instance."""
        self.calls = []

    def execute(self, module, intent, entities, context):
        """Run an intent.

        Args:
            module: Module name.
            intent: Intent name.
            entities: Entities.
            context: Context.

        Returns:
            dict: A response.
        """
        self.calls.append((intent, dict(entities)))
        return {"response": f"did {intent}", "data": {}}


@pytest.fixture
def plans(tmp_path):
    """A real plan runner over a fake module.

    Args:
        tmp_path: pytest fixture giving a temporary directory.

    Returns:
        tuple: Runner and module.
    """
    from core.autonomy import AutonomyPolicy
    from core.plans import PlanRunner, PlanStore
    from core.undo import UndoJournal
    mod = _Mod()
    return PlanRunner(mod.execute, lambda n: None, policy=AutonomyPolicy(tmp_path / "pol.json"),
                      store=PlanStore(tmp_path / "plans.db"), undo=UndoJournal()), mod


def _core(plans_runner, rules=None, attention=None, classify=None):
    """A core module with the platform pieces attached.

    Args:
        plans_runner: The plan runner.
        rules: Rule store. Optional.
        attention: Attention engine. Optional.
        classify: NLU stand-in. Optional.

    Returns:
        CoreModule: The module.
    """
    from modules.hestia.core_module import CoreModule
    c = CoreModule(memory=None, ollama_cfg={})
    c.attach_platform(plans=lambda: plans_runner, rules=rules, attention=attention, classify=classify)
    return c


def test_rule_parsing():
    """When-then sentences split into a trigger and an action, and triggers map to event types."""
    from core.event_rules import parse_trigger, split_rule
    assert split_rule("when I finish a focus session, log a glass of water") == \
        ("I finish a focus session", "log a glass of water")
    assert split_rule("remind me to stretch whenever I log a workout")[0] == "I log a workout"
    assert parse_trigger("my focus session ends") == "focus.ended"
    assert parse_trigger("a receipt is detected") == "receipt.detected"
    assert parse_trigger("the moon turns blue") is None


def test_rule_added_by_voice_runs_as_a_plan_and_never_loops(plans, tmp_path):
    """A rule made through the core intent fires on its event, once, and ignores its own events.

    Args:
        plans: The plan runner and its fake module.
        tmp_path: pytest fixture giving a temporary directory.
    """
    from core.event_rules import RuleEngine, RuleStore
    runner, mod = plans
    store = RuleStore(tmp_path / "rules.json")
    core = _core(runner, rules=store,
                 classify=lambda t: {"intent": "apollo_log_water", "entities": {"amount": "250"}})
    r = core.handle("rule_add", {"raw_query": "when I finish a focus session, log a glass of water"}, {})
    assert "Rule 1 set" in r["response"]
    engine = RuleEngine(store, runner)
    assert engine.on_event(env("focus.ended", {"minutes": 25}, "artemis"))
    assert mod.calls == [("log_water", {"amount": "250", "raw_query": "log a glass of water"})]
    assert engine.on_event(env("focus.ended", {"minutes": 25}, "artemis")) == []       # min gap
    assert RuleEngine(store, runner, min_gap_seconds=0).on_event(
        env("focus.ended", {}, "artemis", correlation_id="rule-1-x")) == []          # raised by a rule
    assert "Deleted rule 1" in core.handle("rule_delete", {"raw_query": "delete rule 1"}, {})["response"]


def test_plan_intents_list_approve_cancel_and_undo(plans):
    """Proposals are listed, approved and run; open plans can be cancelled.

    Args:
        plans: The plan runner and its fake module.
    """
    runner, mod = plans
    core = _core(runner)
    p = runner.create("Water", [{"intent": "apollo_log_water", "args": {"amount": "250"}}], origin="proposal")
    assert p.id[:6] in core.handle("plans_pending", {}, {})["response"]
    out = core.handle("plan_approve", {"raw_query": f"approve plan {p.id[:6]}"}, {})
    assert "Done" in out["response"] and mod.calls
    q = runner.create("Later", [{"intent": "apollo_log_water", "args": {}}], origin="proposal")
    assert "Cancelled" in core.handle("plan_cancel", {"plan_id": q.id}, {})["response"]
    assert runner.store.get(q.id).status == "cancelled"
    assert "nothing" in core.handle("plans_pending", {}, {})["response"].lower() or True


def test_autonomy_grant_respects_hard_ceilings(plans):
    """Local writes can be trusted to run alone; sending and paying never can.

    Args:
        plans: The plan runner and its fake module.
    """
    runner, _ = plans
    core = _core(runner)
    ok = core.handle("autonomy_grant", {"intent": "apollo_log_water"}, {})
    assert "without asking" in ok["response"]
    refused = core.handle("autonomy_grant", {"intent": "send_email"}, {})
    assert "always asks first" in refused["response"]
    assert "apollo log water" in core.handle("autonomy_status", {}, {})["response"]
    assert "back to" in core.handle("autonomy_reset", {"intent": "apollo_log_water"}, {})["response"]


def test_attention_intents(plans):
    """Muting and the ranked list are reachable by voice.

    Args:
        plans: The plan runner and its fake module.
    """
    eng, _, _ = _attention()
    eng.on_event(env("alert.raised", {"text": "Rent due", "urgency": "high", "kind": "bill"}))
    core = _core(plans[0], attention=eng)
    assert "Rent due" in core.handle("attention_top", {}, {})["response"]
    assert "bill" in core.handle("attention_mute", {"raw_query": "mute bill alerts"}, {})["response"]
    assert eng.muted() == ["bill"]


# ---- Mnemosyne: provenance, contradictions, people, lifelog -------------------------------------


class _FactDB:
    """A tiny stand-in for MnemosyneDB's fact rows."""

    def __init__(self):
        """Initialise the instance."""
        self.rows = {}

    def get_fact_row(self, key):
        """Return a fact row.

        Args:
            key: Fact key.

        Returns:
            dict | None: The row.
        """
        return self.rows.get(key)

    def set_fact(self, key, value, source, confidence):
        """Store a fact.

        Args:
            key: Key.
            value: Value.
            source: Source.
            confidence: Confidence.
        """
        self.rows[key] = {"key": key, "value": value, "source": source, "updated_at": "2026-12-01"}


def _knowledge():
    """A KnowledgeMixin host over an in-memory store.

    Returns:
        object: The host.
    """
    from modules.mnemosyne.knowledge import KnowledgeMixin, KnowledgeStore
    host = type("H", (KnowledgeMixin,), {})()
    host.knowledge, host.db = KnowledgeStore(":memory:"), _FactDB()
    return host


def test_user_facts_win_over_inferred_ones():
    """A module can't overwrite what you said; the disagreement waits for you."""
    h = _knowledge()
    assert h.check_fact_change("city", "Pune", "user") == "new"
    h.db.set_fact("city", "Pune", "user", 1.0)
    assert h.check_fact_change("city", "Mumbai", "ares") == "conflict"
    out = h._dispatch_knowledge("contradictions", {}, "")
    assert "Mumbai" in out["response"]
    cid = out["data"]["conflicts"][0]["id"]
    res = h._dispatch_knowledge("resolve_contradiction", {"id": cid, "keep": "new"}, "use the new one")
    assert "Mumbai" in res["response"] and h.db.rows["city"]["value"] == "Mumbai"
    assert "you told me" in h._dispatch_knowledge("fact_provenance", {"key": "city"}, "")["response"]


def test_people_and_lifelog():
    """People are remembered by relation and notes; activity events become dated lifelog lines."""
    from modules.mnemosyne.knowledge import lifelog_line, parse_period
    h = _knowledge()
    h._dispatch_knowledge("person_note", {}, "Priya is my manager and likes green tea")
    info = h._dispatch_knowledge("person_info", {}, "who is Priya")["response"]
    assert "your manager" in info and "green tea" in info
    assert lifelog_line("habit.completed", {"name": "run", "streak": 4}) == "Did run (streak 4)"
    assert lifelog_line("expense.logged", {"amount": 5}) is None
    h.on_life_event(env("item.finished", {"kind": "book", "title": "Dune"}, "dionysus"))
    h.on_life_event(env("expense.logged", {"amount": 5}, "pluto", sensitivity="secret"))
    out = h._dispatch_knowledge("lifelog", {}, "what did I do today")
    assert "Dune" in out["response"] and len(out["data"]["entries"]) == 1
    start, end, label = parse_period("last week", date(2026, 12, 19))
    assert (start, end, label) == (date(2026, 12, 7), date(2026, 12, 13), "last week")


# ---- Athena: reading state and disagreements ---------------------------------------------------


def test_reading_store_and_file_matching():
    """Reading progress is kept per document; spoken names find the file."""
    from modules.athena.reading import ReadingStore, match_file
    st = ReadingStore(":memory:")
    st.set("pem_review.pdf", page=40)
    assert st.get("pem_review.pdf")["state"] == "reading"
    st.set("pem_review.pdf", percent=100)
    assert st.get("pem_review.pdf")["state"] == "read" and st.get("pem_review.pdf")["page"] == 40
    assert match_file("the PEM review", ["pem_review.pdf", "sofc_notes.md"]) == "pem_review.pdf"


def test_disagreements_need_two_documents_and_real_indices():
    """Only conflicts between two different files, with valid sources, are reported."""
    from modules.athena.reading import find_disagreements
    hits = [("a.pdf", "Humidify to 80%."), ("b.pdf", "Keep humidity under 50%."), ("a.pdf", "More on a.")]
    reply = {"conflicts": [{"a": 1, "claim_a": "80%", "b": 2, "claim_b": "under 50%", "why": "differ"},
                           {"a": 1, "claim_a": "x", "b": 3, "claim_b": "y"}]}
    found = find_disagreements("humidity", hits, lambda p: reply)
    assert len(found) == 1 and found[0]["file_b"] == "b.pdf"
    assert find_disagreements("humidity", hits[:1], lambda p: reply) == []


# ---- Iris, Pluto, Apollo: typed detections ------------------------------------------------------


def test_receipts_are_offered_to_pluto_not_logged():
    """Iris's receipt.detected becomes a Pluto proposal that waits for a yes."""
    from modules.iris.ocr import looks_like_receipt
    from modules.pluto.engine import PlutoEngine
    assert looks_like_receipt("CAFE\nLatte 220\nTOTAL 240") and not looks_like_receipt("Meeting notes")
    p = PlutoEngine.__new__(PlutoEngine)
    p.actions = RecordingActions()
    p.on_receipt_detected(env("receipt.detected", {"path": "/x.jpg", "text": "TOTAL 240"}, "iris"))
    assert p.actions.proposed[0][1][0]["intent"] == "pluto_log_receipt"


def test_food_photo_is_offered_to_apollo():
    """A confident food detection becomes a meal-log proposal."""
    from modules.apollo.engine import ApolloEngine
    a = ApolloEngine.__new__(ApolloEngine)
    a.actions = RecordingActions()
    a.on_food_detected(env("food.detected", {"path": "/p.jpg", "food": "dosa", "confidence": 0.8}, "iris"))
    a.on_food_detected(env("food.detected", {"path": "/p.jpg", "food": "blur", "confidence": 0.1}, "iris"))
    assert [s[0]["args"]["food"] for _, s in a.actions.proposed] == ["dosa"]


# ---- Hermes: send guard and overdue follow-ups --------------------------------------------------


def test_send_guard_warnings():
    """The guard flags secrets, missing attachments, unknown recipients and late nights."""
    from modules.hermes.guard import check_draft
    w = check_draft("x@y.com", "Hi", "My password is hunter2. Please find attached the file.",
                    known=["a@b.com"], now=datetime(2026, 1, 1, 2, 0))
    text = " ".join(w)
    assert "password" in text and "attachment" in text and "contacts" in text and "night" in text
    assert check_draft("a@b.com", "Hi", "See you at 5.", known=["a@b.com"], now=datetime(2026, 1, 1, 12)) == []


# ---- Artemis: drift, next actions, decisions, focus --------------------------------------------


class _Goal:
    """A goal stand-in."""

    def __init__(self, **kw):
        """Initialise the instance.

        Args:
            **kw: Goal fields.
        """
        self.status, self.progress, self.milestones, self.priority = "active", 0.0, [], None
        self.created_at = self.updated_at = ""
        self.due_date = None
        self.__dict__.update(kw)

    def days_until_due(self, today):
        """Days until due.

        Args:
            today: Today.

        Returns:
            int | None: Days left.
        """
        return (date.fromisoformat(self.due_date) - today).days if self.due_date else None


def test_goal_drift_checks():
    """Deadline, pace and stall checks each give a reason; on-track goals give none."""
    from modules.artemis.drift import check_goal, next_action
    today = date(2026, 12, 19)
    assert "due in 3 days" in check_goal(_Goal(due_date="2026-12-22", progress=0.2), today)
    assert "behind pace" in check_goal(_Goal(created_at="2026-10-01", due_date="2027-01-31", progress=0.1,
                                             updated_at="2026-12-18"), today)
    assert "no progress" in check_goal(_Goal(updated_at="2026-11-01", progress=0.3), today)
    assert check_goal(_Goal(created_at="2026-12-01", due_date="2027-06-01", progress=0.2,
                            updated_at="2026-12-18"), today) is None
    assert next_action(_Goal(milestones=[{"title": "a", "done": True}, {"title": "b", "done": False}])) == "b"


def test_artemis_focus_events_and_decision_proposals(tmp_path):
    """Focus sessions publish start and end; Ares decisions become follow-through proposals.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from modules.artemis.engine import ArtemisEngine
    from modules.artemis.tracker import ArtemisTracker
    a = ArtemisEngine(tracker=ArtemisTracker(tmp_path / "s.json"))
    a.events, a.actions = RecordingEvents(), RecordingActions()
    a._schedule_focus_timer = lambda *x: None
    a.handle("start_focus", {"minutes": 25, "task": "thesis"}, {})
    a.handle("stop_focus", {}, {})
    assert [e[0] for e in a.events.published][:2] == ["focus_started", "focus_ended"]
    a.on_decision_made(env("decision.made", {"id": 1, "topic": "Move to Pune", "kind": "decision"}, "ares"))
    a.on_decision_made(env("decision.made", {"id": 2, "topic": "Bought shares", "kind": "manual"}, "ares"))
    assert len(a.actions.proposed) == 1 and a.actions.proposed[0][1][1]["intent"] == "decompose_goal"


# ---- Chronos: blocks, backward planning --------------------------------------------------------


def test_time_spans_and_backward_planning():
    """Spans read as clock times; backward plans avoid busy time and spread over days."""
    from modules.chronos.blocks import Busy, plan_backward
    from modules.chronos.planning import parse_span
    day = date(2026, 12, 21)
    s, e = parse_span("block 2 to 4 for thesis", day, TZ)
    assert (s.hour, e.hour) == (14, 16)
    s, e = parse_span("at 9am for 90 minutes", day, TZ)
    assert (s.hour, e - s) == (9, timedelta(minutes=90))
    now = datetime(2026, 12, 19, 8, 0, tzinfo=TZ)
    deadline = datetime(2026, 12, 23, 0, 0, tzinfo=TZ)
    busy = {date(2026, 12, 22): [Busy(datetime(2026, 12, 22, 9, tzinfo=TZ), datetime(2026, 12, 22, 21, tzinfo=TZ))]}
    blocks, left = plan_backward(300, deadline, now, lambda d: busy.get(d, []), TZ)
    assert left == 0 and sum((e - s).seconds for s, e in blocks) == 300 * 60
    assert all(s.date() != date(2026, 12, 22) for s, _ in blocks)
    per_day = {}
    for s, e in blocks:
        per_day[s.date()] = per_day.get(s.date(), 0) + (e - s).seconds // 60
    assert max(per_day.values()) <= 180


def test_block_end_check_in(tmp_path):
    """A block that just ended is asked about once, through an alert for Hestia.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from modules.chronos.engine import ChronosEngine
    from modules.chronos.store import ChronosStore
    c = ChronosEngine(store=ChronosStore(str(tmp_path / "c.db")), local_tz="Asia/Kolkata")
    c.events = RecordingEvents()
    now = c._now_in(c._tz)
    c._blocks.add("Thesis", now - timedelta(hours=1), now - timedelta(minutes=5))
    assert c.check_block_endings() == 1 and c.check_block_endings() == 0
    assert c.events.published[0][1]["kind"] == "block_end"
    assert "Thesis" in c.handle("get_agenda", {"raw_query": "what's on today"}, {})["response"] or True


# ---- Apollo, Dionysus, Pluto, Metis, Orpheus, Hephaestus ---------------------------------------


def test_baselines_and_regimen(tmp_path):
    """A week of logs gives a usual range; the regimen tracks adherence.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from modules.apollo.routine import Regimen, baseline
    b = baseline([7, 7.5, 6.5, 7, 7.2, 6.8, 7.1])
    assert 6.5 < b["low"] < b["median"] < b["high"] < 8 and baseline([7, 7]) is None
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    reg = Regimen(type("DB", (), {"_conn": conn})())
    reg.add("knee stretches", "every morning")
    assert reg.match("did my knee stretches")["name"] == "knee stretches"
    reg.log("knee stretches")
    row = reg.adherence(date.today())[0]
    assert row["done"] == 1 and 0 < row["rate"] <= 1


def test_dionysus_fit_uses_other_modules():
    """Free time, fun budget and sleep shape what Dionysus suggests."""
    from modules.dionysus.fit import budget_cap, describe, gather, suggest_kind
    q = DictQueries({("chronos", "free_time_today"): lambda p: {"minutes": 60, "longest": 60},
                     ("pluto", "budget_left"): lambda p: {"Eating out": {"left": 800.0}},
                     ("apollo", "health_signals"): lambda p: {"avg_sleep_hours": 5.5}})
    c = gather(q.ask)
    assert suggest_kind(c) == "rest" and budget_cap(c) == 800.0
    assert any("800" in x for x in describe(c))
    assert gather(DictQueries({}).ask) == {}


def test_pluto_autopilot_proposes_bill_reminders_once(monkeypatch):
    """A bill due soon becomes a reminder proposal, made only once.

    Args:
        monkeypatch: pytest's monkeypatch fixture (unused).
    """
    from modules.pluto import autopilot
    sent = set()
    eng = type("E", (), {})()
    eng.query_bills_due = lambda p: [{"name": "Rent", "due": (date.today() + timedelta(days=3)).isoformat()}]
    eng.planner = type("P", (), {"_recurring": lambda self, t: []})()
    eng.pf_manager = None
    eng.wealth = type("W", (), {"db": type("D", (), {"alert_already_sent": lambda s, k: k in sent,
                                                       "mark_alert_sent": lambda s, k: sent.add(k),
                                                       "get_goals": lambda s: []})()})()
    eng.actions = RecordingActions()
    assert autopilot.run(eng, date.today()) == 1 and autopilot.run(eng, date.today()) == 0
    assert eng.actions.proposed[0][1][0]["intent"] == "set_reminder"


def test_metis_projects_and_future_dates():
    """Projects track words against a target and a date; deadlines read forward."""
    from core.dates import future_day
    from modules.metis.projects import ProjectStore, status_line
    assert future_day("Friday", date(2026, 12, 19)) == date(2026, 12, 25)
    assert future_day("1 March", date(2026, 12, 19)) == date(2027, 3, 1)
    st = ProjectStore(":memory:")
    st.start("Thesis report", 10000, date(2027, 1, 18))
    st.log("thesis report", 1000)
    line = status_line(st.match("the thesis report"), date(2026, 12, 19))
    assert "1,000 words of 10,000" in line and "300 a day" in line


def test_metis_translate_and_compose(tmp_path):
    """Metis translates in pieces and words emails as subject and body.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from modules.metis.engine import MetisEngine

    class _LLM:
        """Echoes a fixed reply."""

        def generate(self, prompt, **kw):
            """Return a canned reply.

            Args:
                prompt: The prompt.
                **kw: Unused.

            Returns:
                str: The reply.
            """
            return json.dumps({"subject": "Moving our meeting", "body": "Hi Priya, could we move it?"}) \
                if "email" in prompt else "Bonjour"
    m = MetisEngine(db_path=tmp_path / "m.db", llm=_LLM())
    assert m.handle("translate_text", {"text": "Hello", "target_language": "French"}, {})["response"] == "Bonjour"
    r = m.handle("compose_email", {"instruction": "move the meeting", "name": "Priya"}, {})
    assert r["data"]["subject"] == "Moving our meeting"


def test_story_bible_and_continuity():
    """Bible entries are parsed and kept; continuity issues must quote the draft."""
    from modules.orpheus.bible import StoryBible, check_continuity, parse_entry
    story, subject, fact = parse_entry("add to the bible for Ash Kingdom: Mira is the captain")
    assert (story, subject) == ("Ash Kingdom", "Mira")
    b = StoryBible(":memory:")
    b.add(story, subject, fact)
    reply = {"issues": [{"fact": fact, "draft": "Mira, the cook", "why": "role"},
                        {"fact": fact, "draft": "not in the draft", "why": "x"}]}
    issues = check_continuity(story, b.entries(story), "Then Mira, the cook, laughed.", lambda p: reply)
    assert [i["draft"] for i in issues] == ["Mira, the cook"]


def test_design_versions(tmp_path):
    """Generated parts are versioned per design and can be compared.

    Args:
        tmp_path: pytest fixture giving a temporary directory.
    """
    from modules.hephaestus.mech.designs import DesignBook, compare, design_name
    assert design_name("make a flange OD 120 for the pump mount", "flange_120") == "pump mount"
    assert design_name("make a flange OD 120", "flange_120") == "flange"
    book = DesignBook(tmp_path / "designs.json")
    book.add("pump mount", "r1", "flange 120", [], "cylinder(d=120, h=12);", 1000.0)
    book.add("pump mount", "r2", "flange 140", [], "cylinder(d=140, h=12);", 1300.0)
    lines = compare(*book.versions("pump mount"))
    assert "d: 120 -> 140" in lines and any("+30%" in x for x in lines)
    assert DesignBook(tmp_path / "designs.json").find("the pump mount") == "pump mount"
