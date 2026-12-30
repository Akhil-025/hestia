"""
Regression tests for faults found in the 19 December 2026 session log: each one
failed before its fix. No network, model or real data is used.
"""
from __future__ import annotations

import os
import sqlite3
import sys
import threading
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.known_routes import asks_for_action, known_route
from core.query_splitter import candidate_segments
from core.safe_sqlite import SafeConnection
from core.slot_extract import extract_slots, words_to_number
from modules.apollo.engine import ApolloEngine, _parse_water, _parse_workout_text
from modules.artemis.engine import ArtemisEngine, _find_habit
from modules.mnemosyne.db import MnemosyneDB
from modules.mnemosyne.notes import NotesMixin, note_topic

IST = ZoneInfo("Asia/Kolkata")


# ------------------------------------------------------------- 1. shared connections
def test_two_threads_never_get_each_others_rows(tmp_path):
    """Each thread gets its own fact back, every time."""
    db = MnemosyneDB(str(tmp_path / "m.db"))
    db.set_fact("a", "A")
    db.set_fact("b", "B")
    wrong: list = []

    def read(key, want):
        """Read one fact many times.

        Args:
            key: Fact key.
            want: The only right answer.
        """
        for _ in range(3000):
            try:
                got = db.get_fact(key)
            except Exception as exc:                       # noqa: BLE001 - any error is the fault
                got = repr(exc)
            if got != want:
                wrong.append(got)

    threads = [threading.Thread(target=read, args=a) for a in (("a", "A"), ("b", "B"), ("a", "A"), ("b", "B"))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not wrong


def test_every_shared_connection_is_a_safe_one():
    """No store may open a cross-thread connection without the lock."""
    root = Path(__file__).resolve().parent.parent
    bare = [str(p.relative_to(root)) for d in ("core", "modules") for p in (root / d).rglob("*.py")
            if p.name != "safe_sqlite.py"
            and p.read_text(encoding="utf-8").count("check_same_thread=False")
            != p.read_text(encoding="utf-8").count("factory=SafeConnection")]
    assert bare == []


def test_safe_connection_behaves_like_sqlite():
    """Transactions, row access and iteration work as before."""
    con = sqlite3.connect(":memory:", check_same_thread=False, factory=SafeConnection)
    con.row_factory = sqlite3.Row
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    with con:
        assert con.execute("INSERT INTO t (v) VALUES (?)", ("x",)).lastrowid == 1
    with pytest.raises(ValueError):
        with con:
            con.execute("INSERT INTO t (v) VALUES ('lost')")
            raise ValueError
    con.executemany("INSERT INTO t (v) VALUES (?)", [("y",), ("z",)])
    con.commit()
    cur = con.execute("SELECT v FROM t ORDER BY id")
    assert cur.fetchone()["v"] == "x" and [r["v"] for r in cur] == ["y", "z"] and cur.fetchall() == []
    assert con.execute("DELETE FROM t WHERE v = 'y'").rowcount == 1


def test_a_reader_waits_for_a_transaction():
    """A half-finished transaction is never seen by another thread."""
    con = sqlite3.connect(":memory:", check_same_thread=False, factory=SafeConnection)
    con.execute("CREATE TABLE t (v INTEGER)")
    seen: list = []
    with con:
        con.execute("INSERT INTO t VALUES (1)")
        t = threading.Thread(target=lambda: seen.append(con.execute("SELECT COUNT(*) FROM t").fetchone()[0]))
        t.start()
        t.join(0.1)
        assert seen == []
        con.execute("INSERT INTO t VALUES (2)")
    t.join(5)
    assert seen == [2]


# ------------------------------------------------------------- 2. permissions
def _core(tmp_path, classify):
    """A core module with a real autonomy policy.

    Args:
        tmp_path: Temporary folder.
        classify: Stands in for the model.

    Returns:
        tuple: The module and its policy.
    """
    from core.autonomy import AutonomyPolicy
    from modules.hestia.core_module import CoreModule
    core = CoreModule.__new__(CoreModule)
    policy = AutonomyPolicy(tmp_path / "autonomy.json")
    core._runner = lambda: MagicMock(policy=policy)
    core._classify = classify
    return core, policy


def test_asking_about_an_ability_grants_nothing(tmp_path):
    """The smart-lights question used to be recorded as permission to set reminders."""
    core, policy = _core(tmp_path, lambda t: {"intent": "set_reminder"})
    r = core._pf_autonomy_grant({"action": "control smart lights"}, "can you control my smart lights?")
    assert "haven't changed" in r["response"] and policy._levels == {}


def test_a_guess_that_does_not_match_the_words_grants_nothing(tmp_path):
    """Even with "without asking", the guessed action must be the one named."""
    core, policy = _core(tmp_path, lambda t: {"intent": "set_reminder"})
    core._pf_autonomy_grant({"action": "control smart lights"}, "you can control my smart lights without asking")
    assert policy._levels == {}


def test_a_real_permission_still_works(tmp_path):
    """The documented wording still grants."""
    core, policy = _core(tmp_path, lambda t: {"intent": "apollo_log_water"})
    r = core._pf_autonomy_grant({"action": "logging water"}, "you can log water without asking")
    assert "without asking" in r["response"] and "apollo_log_water" in policy._levels


# ------------------------------------------------------------- 3, 10, 17. notes
class _Notes(NotesMixin):
    """The notes handlers over a temporary database."""

    def __init__(self, path):
        """Create the store with three notes.

        Args:
            path: Database file.
        """
        self.db = MnemosyneDB(str(path))
        for text in ("buy new headphones", "pick up dry cleaning", "entropy lecture on monday"):
            self.db.push_interaction(f"take a note: {text}", f"Note saved: {text}", "take_note")
        self.db.push_interaction("hello", "hi", "chat")

    def left(self):
        """Return the notes that remain.

        Returns:
            list: Note texts, newest first.
        """
        return [r["response"][len("Note saved: "):] for r in self.db.get_notes_with_ids()]


def test_deleting_one_note_leaves_the_others(tmp_path):
    """Naming a note deletes that note only, after a yes."""
    n = _Notes(tmp_path / "n.db")
    ask = n._dispatch_notes("delete_notes", {"note_content": "x"}, "delete the note about dry cleaning")
    assert ask["needs_confirmation"] and "pick up dry cleaning" in ask["response"] and len(n.left()) == 3
    done = n._dispatch_notes("delete_notes", {**ask["confirm_entities"], "_confirmed": True}, "yes")
    assert done["data"]["deleted"] == 1 and n.left() == ["entropy lecture on monday", "buy new headphones"]


def test_unknown_or_vague_note_deletes_nothing(tmp_path):
    """No match, or "delete that", never turns into deleting everything."""
    n = _Notes(tmp_path / "n.db")
    for raw in ("delete the note about taxes", "delete that"):
        r = n._dispatch_notes("delete_notes", {}, raw)
        assert not r.get("needs_confirmation"), raw
    assert len(n.left()) == 3


@pytest.mark.parametrize("raw", ["delete all my notes", "clear my notes", "delete my notes", "erase every note"])
def test_deleting_every_note_still_works(tmp_path, raw):
    """Asking for all of them still offers all of them."""
    n = _Notes(tmp_path / "n.db")
    r = n._dispatch_notes("delete_notes", {}, raw)
    assert r["needs_confirmation"] and "all 3" in r["response"]


def test_notes_about_a_topic(tmp_path):
    """Asking about a topic lists only the matching notes."""
    r = _Notes(tmp_path / "n.db")._dispatch_notes("get_notes", {"entity": "entropy"}, "what do my notes say about entropy?")
    assert r["data"]["notes"] == ["entropy lecture on monday"]
    assert note_topic("show my notes") == "" and note_topic("what are my notes") == ""


def test_note_text_leaves_out_the_command():
    """"take a note to X" saves X, and a timeless note to self is a note."""
    assert extract_slots("take a note to buy peanut butter")["entities"]["content"] == "buy peanut butter"
    assert extract_slots("note to self: call the dentist") == {"intent": "take_note", "entities": {"content": "call the dentist"}}
    assert extract_slots("note to self: call the dentist at 5pm") is None


# ------------------------------------------------------------- 5, 10, 11. health
@pytest.fixture
def apollo(tmp_path):
    """Apollo on a temporary database, with no model.

    Args:
        tmp_path: Temporary folder.

    Returns:
        ApolloEngine: The engine.
    """
    from modules.apollo.engine import LLMError
    e = ApolloEngine(db_path=tmp_path / "a.db", config={"timezone": "Asia/Kolkata"})
    e._llm = MagicMock(side_effect=LLMError("off"))
    return e


@pytest.mark.parametrize("said, kind, minutes", [
    ("log a workout: 5k run, 28 minutes", "run", 28), ("log a workout: 30 min run", "run", 30),
    ("log a workout: yoga for 1 hour 15 min", "yoga", 75), ("log a workout: an hour and a half of cycling", "cycling", 90)])
def test_workout_details_come_from_your_words(apollo, said, kind, minutes):
    """The activity and length you said are what gets saved."""
    apollo.handle("log_workout", {"raw_query": said}, {})
    row = apollo.db.get_workouts(7)[0]
    assert (row["type"], row["duration"]) == (kind, minutes)


def test_workout_without_a_length_asks(apollo):
    """No made-up 30 minutes."""
    r = apollo.handle("log_workout", {"raw_query": "log a workout: 5k run"}, {})
    assert "minutes" in r["response"] and apollo.db.get_workouts(7) == []
    assert _parse_workout_text("log my workout") == (None, None)


def test_mood_leaves_out_the_command(apollo):
    """Only the mood itself is stored."""
    apollo.handle("log_mood", {"raw_query": "log my mood: tired but okay"}, {})
    assert apollo.db.get_mood(7)[0]["mood"] == "tired but okay"


@pytest.mark.parametrize("entities, ml", [
    ({"quantity": "2 litres", "unit": "litre", "raw_query": "log 2 litres of water"}, 2000),
    ({"amount": 2, "raw_query": "log 2l of water"}, 2000), ({"raw_query": "log half a litre of water"}, 500),
    ({"raw_query": "i drank a glass of water"}, 250), ({"amount": 500, "raw_query": "log 500 ml water"}, 500)])
def test_water_units(apollo, entities, ml):
    """Litres, glasses and spoken amounts are understood."""
    apollo.handle("log_water", entities, {})
    assert apollo._water_today() == ml


def test_water_string_amount():
    """An amount and unit in one string."""
    assert _parse_water("2 litres", "ml") == (2000, None) and _parse_water(8, "oz")[0] == 237


# ------------------------------------------------------------- 6, 7, 8. goals and habits
@pytest.mark.parametrize("said, want", [
    ("add goal: launch website, due august 20th, high priority", "2027-08-20"), ("finish it by 20 august", "2027-08-20"),
    ("finish it by the 20th of august", "2027-08-20"), ("due aug 20", "2027-08-20"), ("due may 5th 2027", "2027-05-05"),
    ("add a goal: finish the hestia project by september", "2027-09-30"), ("due by may", "2027-05-31"),
    ("due next friday", "2027-01-01"), ("due tomorrow", "2026-12-27"), ("finish it within 2 weeks", "2027-01-09"),
    ("add a goal: learn how i may improve my writing", None), ("add a goal: march to the summit", None)])
def test_goal_due_dates(tmp_path, said, want):
    """Due dates are read from your words; ordinary verbs aren't months."""
    e = ArtemisEngine.__new__(ArtemisEngine)
    e._now = lambda: datetime(2026, 12, 26, 12, tzinfo=IST)
    assert e._resolve_due_date(said, None)[0] == want


def test_goals_are_not_matched_on_joining_words():
    """"The pune decision" is not the goal that also contains "the"."""
    goals = {"finish the hestia project": 1, "publish research paper": 1}
    assert _find_habit(goals, "the pune decision worked out well") is None
    assert _find_habit(goals, "break down my goal to publish the paper into steps") == "publish research paper"


def test_an_outcome_is_logged_as_an_outcome():
    """Reporting a result goes to Ares, not to the goal planner."""
    r = known_route("the pune decision worked out well")
    assert r["intent"] == "ares_record_outcome" and r["entities"]["topic"] == "pune" and r["entities"]["outcome"] == "success"
    assert known_route("the job offer went badly")["entities"]["outcome"] == "failed"
    assert known_route("the plan went to the printer on friday") is None


def test_habits_are_dated_where_you_are(tmp_path, monkeypatch):
    """1 AM in India is today, not yesterday."""
    from modules.artemis import tracker as t
    tr = t.ArtemisTracker(tmp_path / "s.json", timezone_name="Asia/Kolkata")
    monkeypatch.setattr(t.ArtemisTracker, "now", lambda self: datetime(2026, 12, 26, 1, 0, tzinfo=IST))
    tr.add_habit("meditate")
    tr.complete_habit("meditate")
    assert tr.habit_history()["meditate"]["last_done"] == "2026-12-26"


def test_week_focus_can_read_habits(tmp_path, monkeypatch):
    """A streak about to break reaches the week planner (the lookup used to fail silently)."""
    from modules.artemis import tracker as t
    from modules.chronos.sources import GoalsSource
    tr = t.ArtemisTracker(tmp_path / "s.json", timezone_name="Asia/Kolkata")
    tr.add_habit("meditate")
    for day in (22, 23, 24, 25):
        tr.complete_habit("meditate", today=date(2026, 12, day))
    monkeypatch.setattr(t.ArtemisTracker, "now", lambda self: datetime(2026, 12, 26, 9, tzinfo=IST))
    port = MagicMock(ask=lambda module, query, params, default=None: tr.habit_history())
    habit = GoalsSource(port).tracker.get_habits()["meditate"]
    assert habit.streak == 4 and habit.streak_ends_if_skipped_today(date(2026, 12, 26))


def test_a_writing_check_is_not_an_engineering_sum():
    """Engineering words inside text to proofread don't make it a calculation."""
    import core.nlu as nlu
    r = nlu.HestiaNLU().understand("check this for units, acronyms and references: the shaft rotates at 1440 rpm with a 25mm dia.", [])
    assert r["intent"] == "metis_technical_check"
    assert nlu.HestiaNLU().understand("shaft diameter for 5 kw at 1440 rpm, factor of safety 2", [])["intent"].startswith("hephaestus_")


# ------------------------------------------------------------- 9, 14, 16. money
@pytest.mark.parametrize("said, name, qty, price", [
    ("track bitcoin's price", "bitcoin", None, None), ("bought 10 TCS at 3800", "TCS", 10, 3800),
    ("track my investment in Reliance", "Reliance", None, None), ("track the price of ethereum", "ethereum", None, None)])
def test_investment_names(said, name, qty, price):
    """The asset is saved, not the request."""
    pytest.importorskip("polars")
    from modules.pluto.personal_finance import _parse_investment_text
    assert _parse_investment_text(said) == {"name": name, "quantity": qty, "price": price}


@pytest.mark.parametrize("said, path", [
    (r"log this receipt c:\users\pilla\pictures\receipt.jpg", r"c:\users\pilla\pictures\receipt.jpg"),
    (r"log this receipt C:\My Pictures\dinner bill.PNG please", r"C:\My Pictures\dinner bill.PNG"),
    ('log the receipt "/home/me/a b.heic"', "/home/me/a b.heic"), ("log this receipt", "")])
def test_receipt_path_in_the_request(said, path):
    """A path typed in the request is used."""
    pytest.importorskip("polars")
    from modules.pluto.receipts import path_in_text
    assert path_in_text(said) == path


@pytest.mark.parametrize("words, n", [("four hundred fifty", 450), ("two thousand five hundred", 2500), ("a hundred and twenty", 120),
                                      ("two lakh", 200000), ("twenty five", 25), ("one", 1), ("bananas", None)])
def test_numbers_in_words(words, n):
    """Spoken amounts, Indian scales included."""
    assert words_to_number(words) == n


def test_spoken_expense():
    """An amount in words is logged with its description."""
    r = extract_slots("log an expense of four hundred fifty rupees on groceries")
    assert r == {"intent": "pluto_log_expense", "entities": {"amount": "450", "description": "groceries", "currency": "INR"}}
    assert extract_slots("i spent 2k on shoes")["entities"] == {"amount": "2k", "description": "shoes"}


# ------------------------------------------------------------- 12, 13, 15. dates, typos, timers
@pytest.mark.parametrize("said", ["working days until month end", "working days until the end of the month",
                                  "how many working days until month end"])
def test_working_days_until_month_end(said):
    """Hestia's own example works."""
    from modules.chronos.clock import date_answer
    assert date_answer(said, date(2026, 12, 26))["days"] == 4


def test_misspelt_remember_keeps_the_fact():
    """The typo is repaired for the handler as well as the router."""
    from modules.mnemosyne.keys import salvage_fact
    assert salvage_fact("remeber that i am looking for internship in my semester 8") == (
        "user_is_looking_for_internship_in_my_semester_8", "yes")
    assert salvage_fact("learn this fact: my sister's name is arpita") == ("sister_name", "arpita")


def test_add_minutes_goes_to_the_running_timer():
    """With a timer running and no block, "add 5 minutes" extends the timer."""
    from modules.chronos.planning import ChronosPlanningMixin
    p = ChronosPlanningMixin.__new__(ChronosPlanningMixin)
    p._tz = IST
    p._now_in = lambda tz: datetime(2026, 12, 26, 10, tzinfo=tz)
    p._blocks = MagicMock(latest_today=lambda now: None)
    p._timer_board = lambda: MagicMock(list=lambda: [MagicMock(label="pasta")])
    p._timer = lambda e: {"response": e["raw_query"]}
    assert p._p_extend_block({"minutes": "5", "raw_query": "add 5 minutes"})["response"] == "add 5 minutes to the timer"
    p._timer_board = lambda: MagicMock(list=lambda: [])
    assert "no time block" in p._p_extend_block({"minutes": "5", "raw_query": "add 5 minutes"})["response"]


# ------------------------------------------------------------- 18, 19. photos and honesty
def test_heic_photos_open(tmp_path):
    """An iPhone photo can be opened once pillow-heif is installed."""
    heif = pytest.importorskip("pillow_heif")
    from PIL import Image
    from core.image_formats import enable_heic
    assert enable_heic()
    path = tmp_path / "p.heic"
    heif.from_pillow(Image.new("RGB", (64, 64), "red")).save(path)
    with Image.open(path) as img:
        assert img.size == (64, 64)


def test_a_model_timeout_is_not_answered_with_a_made_up_result(monkeypatch):
    """When the model never answers, an action request says it wasn't done."""
    import core.nlu as nlu
    monkeypatch.setattr(nlu.time, "sleep", lambda *_: None)
    n = nlu.HestiaNLU()
    n._health_check = lambda: True
    n._call_llm = lambda prompt: None
    r = n.understand("open the invoice folder on my desktop", [])
    assert "haven't done that" in r["clarify"]
    assert asks_for_action("find the screenshot") and not asks_for_action("how are you feeling")
    assert not n.understand("i feel great about it all", []).get("clarify")


# ------------------------------------------------------------- 20. stock calls
@pytest.mark.parametrize("score, call", [(0.491, "HOLD"), (0.75, "BUY"), (0.2, "SELL")])
def test_the_call_follows_the_score(score, call):
    """The model explains the call; it no longer chooses it."""
    pytest.importorskip("langgraph")
    from modules.pluto.agents import LangGraphOrchestrator
    llm = MagicMock()
    llm.generate.side_effect = lambda p, output_format=None: (
        {"recommendation": "BUY", "reasoning": "Because of the figures."} if "Investment Committee" in p else "ok")
    out = LangGraphOrchestrator(llm).run_analysis("TCS", score, facts="- Last close: 100")
    assert out.startswith(f"{call} TCS.")
    prompts = [c.args[0] for c in llm.generate.call_args_list]
    assert not any("latest unstructured news" in p for p in prompts) and all("Use only what is given" in p for p in prompts)


# ------------------------------------------------------------- services and routing
def test_food_lookup_names_itself(monkeypatch):
    """Open Food Facts refuses the default requests agent."""
    from core import free_apis
    seen = {}
    monkeypatch.setattr(free_apis.requests, "get",
                        lambda url, **k: seen.update(k) or MagicMock(json=lambda: {"products": []}))
    free_apis.food_lookup("banana")
    assert "Hestia" in seen["headers"]["User-Agent"]


@pytest.mark.parametrize("said, intent", [
    ("check my email", "read_email"), ("what day is 15 august 2027", "chronos_date_math"), ("how did i sleep this week?", "apollo_track_sleep"),
    ("critique this poem: roses are red", "orpheus_critique_writing"), ("continue this story: the door creaked open", "orpheus_continue_writing"),
    ("start a writing project: thesis report, 15000 words by 1 march", "metis_project_start"),
    ("wrote 800 words on the thesis report", "metis_project_log"), ("check my draft for continuity", "orpheus_continuity_check"),
    ("check plagiarism on this paragraph: the quick brown fox", "metis_check_plagiarism"),
    ("check this for units, acronyms and references: the shaft rotates at 1440 rpm", "metis_technical_check"),
    ("find a restaurant near me", "dionysus_find_restaurant"), ("find the screenshot that says invoice", "iris_search"),
    ("which of my emails need a reply?", "inbox_zero"), ("what's your name?", "get_user_info")])
def test_logged_misroutes(said, intent):
    """Requests the model sent elsewhere now have a fixed route to a registered intent."""
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    assert known_route(said)["intent"] == intent and intent in INTENT_MODULE_MAP


@pytest.mark.parametrize("said", ["check my email settings for forwarding", "what day is it", "write a poem about sleep",
                                  "email priya that i'll be late", "my plan is to sleep early", "how are you"])
def test_ordinary_requests_still_reach_the_model(said):
    """The rules don't swallow other requests."""
    assert known_route(said) is None


def test_one_request_with_and_is_not_split():
    """Comparing two things is one request; two commands still split."""
    assert candidate_segments("compare 6061 and 7075 for a bracket") == []
    assert len(candidate_segments("log my workout and tell me the weather")) == 2


# ------------------------------------------------------------- repairing saved data
def test_saved_data_check_repairs_only_on_request(tmp_path, capsys):
    """Reporting changes nothing; --apply repairs from your stored words and keeps a backup."""
    pytest.importorskip("polars")
    from modules.apollo.db import ApolloDB
    from scripts import check_saved_data as c
    (tmp_path / "apollo").mkdir()
    path = tmp_path / "apollo" / "apollo.db"
    db = ApolloDB(str(path))
    db.log_workout("general", 30, "log a workout: 5k run, 28 minutes")
    db.log_workout("yoga", 45, "log a workout: yoga 45 min")
    db.log_mood("log my mood: tired but okay", "")
    c.main(["--data", str(tmp_path)])
    assert "Nothing was changed" in capsys.readouterr().out and db.get_workouts(7)[-1]["type"] == "general"
    c.main(["--data", str(tmp_path), "--apply"])
    rows = {(r["type"], r["duration"]) for r in db.get_workouts(7)}
    assert rows == {("run", 28), ("yoga", 45)} and db.get_mood(7)[0]["mood"] == "tired but okay"
    assert list(path.parent.glob("*before_repair*")) and c.find_repairs(tmp_path) == []
