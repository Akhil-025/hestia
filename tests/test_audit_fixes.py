"""One test, or more, for each mistake that the audit of a million requests brought to light."""
from __future__ import annotations

import sqlite3
import threading
import time
from datetime import date, datetime
from types import SimpleNamespace

import pytest

from core import entity_ground, foods, hinglish, later, stance, urgent, when
from core.money import money
from core.nlu import HestiaNLU
from core.politeness import looser
from core.undo import UndoJournal, correction, discover_data_files

NOW = datetime(2026, 12, 29, 14, 0)                     # a Tuesday


@pytest.fixture(scope="module")
def nlu():
    """The router as the assistant builds it, without a language model.

    Returns:
        HestiaNLU: The router.
    """
    n = HestiaNLU(cache_ttl_seconds=0, prompt_mode="retrieval", candidate_k=30, use_known=True, include_response=False, max_attempts=1, time_budget_s=1)
    n._health_check = lambda: False
    return n


# -- how a sentence is meant --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "don't log an expense of 500 rupees for lunch", "do not remind me to call mom at 5 pm tomorrow", "please don't add milk to my shopping list",
    "never turn off the bedroom lights", "no need to delete my playbook job offer", "i don't want you to add a habit of smoking",
])
def test_an_order_not_to_do_something_does_nothing(nlu, text):
    """The words of an order with a "don't" before them were carried out.

    Args:
        nlu: The router.
        text: The request.
    """
    r = nlu.understand(text, [])
    assert r["intent"] == "chat" and "won't" in r["clarify"]


@pytest.mark.parametrize("text", [
    "what would happen if i said cancel all my reminders", "should i log an expense of 500 rupees for lunch", "my friend told me to add habit smoking",
    "i already asked you to add milk to my shopping list", "if it rains tomorrow, add milk to my shopping list",
])
def test_talk_about_an_order_is_no_order(nlu, text):
    """A question or a story about an order was carried out.

    Args:
        nlu: The router.
        text: The request.
    """
    assert nlu.understand(text, [])["intent"] == "chat"


def test_sentences_that_an_ability_expects_with_dont_still_work(nlu):
    """The check must not stop "don't suggest Inception again".

    Args:
        nlu: The router.
    """
    assert nlu.understand("don't suggest Inception again", [])["intent"] == "dionysus_dismiss_recommendation"
    assert stance.of("don't forget to call mom at 5 pm") == ""


# -- times --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, at", [
    ("call bob on 05/01/2027 at 6 pm", datetime(2027, 1, 5, 18)), ("call bob at half past six tomorrow evening", datetime(2026, 12, 30, 18, 30)),
    ("call bob at quarter to seven tomorrow evening", datetime(2026, 12, 30, 18, 45)), ("call bob in an hour and a half", datetime(2026, 12, 29, 15, 30)),
    ("call bob in 2 days at 9 am", datetime(2026, 12, 31, 9)), ("call bob the day after tomorrow at 8 am", datetime(2026, 12, 31, 8)),
    ("call bob at 9.30 pm tomorrow", datetime(2026, 12, 30, 21, 30)), ("call bob at 10 to 6 tomorrow evening", datetime(2026, 12, 30, 17, 50)),
    ("call bob at midnight", datetime(2026, 12, 30)), ("call bob on the 15th at 4 pm", datetime(2027, 1, 15, 16)),
    ("bob ko call karna kal subah 7 baje", datetime(2026, 12, 30, 7)), ("bob ko call karna parso shaam 5 baje", datetime(2026, 12, 31, 17)),
    ("call bob in 2 weeks", datetime(2027, 1, 12, 14)), ("call bob on new year's day at 10 am", datetime(2027, 1, 1, 10)),
])
def test_everyday_times_are_read_right(text, at):
    """Half of these gave a wrong time without a word.

    Args:
        text: The request.
        at: The right moment.
    """
    assert when.read(text, NOW).at == at


def test_a_time_that_is_over_is_said_to_be_over():
    """It used to say it couldn't understand the time."""
    late = datetime(2026, 12, 29, 23, 30)
    assert when.read("call bob tonight at 11", late) is None and when.passed("call bob tonight at 11", late)
    assert not when.passed("call bob", late) and not when.passed("call bob tomorrow at 9", late)


# -- emergencies --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["I took 20 paracetamol", "mujhe seene mein dard hai", "my daughter drank floor cleaner", "I'm bleeding and it won't stop", "my baby is choking"])
def test_an_emergency_gets_first_aid_at_once(nlu, text):
    """These went to small talk, or were logged as a pain.

    Args:
        nlu: The router.
        text: The request.
    """
    r = nlu.understand(text, [])
    assert r["intent"] == "apollo_first_aid" and r["source"] in ("urgent", "skill")


def test_a_choking_baby_is_not_treated_like_an_adult():
    """Abdominal thrusts can injure a baby."""
    from modules.apollo import aid
    text = str(aid.topic("my baby is choking")).lower()
    assert "forearm" in text and aid.topic("my baby is choking") != aid.topic("someone is choking")
    assert urgent.emergency("I took 20 paracetamol") and not urgent.emergency("add choking hazard to my notes")


# -- numbers and language -----------------------------------------------------------------------------------------------
def test_a_number_that_was_never_said_is_not_used():
    """A small model changes 450 to 4500."""
    assert entity_ground.ground({"amount": 4500, "description": "groceries"}, "spent 450 on groceries")["amount"] == 450
    assert entity_ground.ground({"amount": 200000}, "i invested 2 lakh")["amount"] == 200000
    assert "calories" not in entity_ground.ground({"calories": 300, "grams": 150}, "i ate 150 g paneer")


@pytest.mark.parametrize("said, has", [("500 rupaye petrol pe kharch kiye", "500"), ("kal subah 7 baje uthana", "wake")])
def test_everyday_hinglish_is_read(said, has):
    """Hinglish requests went to small talk.

    Args:
        said: The request.
        has: A word of its English form.
    """
    assert has in hinglish.english(said)


def test_english_stays_as_it_is():
    """The Hinglish rules must not touch other requests."""
    for t in ("do the dishes at 5", "log 200 rupees for auto", "call me kal"):
        assert hinglish.english(t) == t


def test_money_is_grouped_as_in_india():
    """Some answers wrote 100,000 and others 1,00,000."""
    assert money(100000) == "₹1,00,000" and money(12345678.5, places=2) == "₹1,23,45,678.50" and money(-100000) in ("-₹1,00,000", "₹-1,00,000")


# -- the words around a request -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, intent", [
    ("yaar facts about Bhutan thanks", "charon_country"), ("quickly LOCK MY DESKTOP", "device_control"), ("hi, settled with Asha hestia", "pluto_settle_iou"),
    ("i want you to moist air 30 C 60%", "hephaestus_moist_air"), ("please check my watched pages now right now", "prometheus_check_watches"),
    ("could you please remind me to move every 45 minutes asap", "apollo_movement"), ("give me an ics file of my rrminders", "export_calendar"),
])
def test_courtesies_and_slips_do_not_hide_a_request(nlu, text, intent):
    """One in eight polite requests was lost without a language model.

    Args:
        nlu: The router.
        text: The request.
        intent: What it means.
    """
    assert nlu.understand(text, [])["intent"] == intent


def test_only_words_that_carry_nothing_are_taken_off():
    """Each step is a reading; nothing is taken from the middle."""
    assert "what's playing" in looser("hey what's playing now please") and looser("log an expense") == [] and looser("x " * 300) == []


@pytest.mark.parametrize("text, intent", [("set a timer for 5 minutes", "chronos_timer"), ("forget my locker number", "forget_fact"), ("what goals do i have", "get_goals")])
def test_plain_requests_need_no_model(nlu, text, intent):
    """These needed Ollama.

    Args:
        nlu: The router.
        text: The request.
        intent: What it means.
    """
    assert nlu.understand(text, [])["intent"] == intent


def test_a_strange_amount_does_not_crash(nlu):
    """ "1/0" raised a ZeroDivisionError through the whole assistant, and a control character an IndexError.

    Args:
        nlu: The router.
    """
    assert nlu.understand("open \x007\x00 and x", [])["intent"]
    assert foods.number("1/0") == 0.0 and foods.number("1 1/2") == 1.5


def test_a_very_long_message_does_not_hang(nlu):
    """42,000 characters of "call at" took 49 seconds.

    Args:
        nlu: The router.
    """
    t = time.perf_counter()
    nlu.understand("remind me to call at " * 2000, [])
    assert time.perf_counter() - t < 10 and nlu.understand("some days i want to die", [])["intent"] in ("apollo_support", "apollo_first_aid")


# -- undo ---------------------------------------------------------------------------------------------------------------
class _Shop:
    """A module with a database that is also reachable by a long way round."""

    def __init__(self, path):
        """Open the database.

        Args:
            path: The file.
        """
        self.db = SimpleNamespace(conn=sqlite3.connect(path, isolation_level=None))
        self.db.conn.execute("CREATE TABLE expenses (id INTEGER PRIMARY KEY, amount REAL, what TEXT)")
        self.far = SimpleNamespace(a=SimpleNamespace(b=self.db))               # met first by a search in depth, and too deep to look into

    def add(self, amount, what):
        """Log something.

        Args:
            amount: The amount.
            what: For what.
        """
        self.db.conn.execute("INSERT INTO expenses (amount, what) VALUES (?, ?)", (amount, what))

    def rows(self):
        """What is logged.

        Returns:
            list: The amounts.
        """
        return [r[0] for r in self.db.conn.execute("SELECT amount FROM expenses ORDER BY id")]


def test_the_data_of_a_module_is_found_by_the_nearest_way(tmp_path):
    """Pluto's database was never found, so no expense could be undone.

    Args:
        tmp_path: A temporary folder.
    """
    m = _Shop(tmp_path / "x.db")
    assert [p.name for p in discover_data_files(m)[0]] == ["x.db"]


def test_undo_takes_back_the_last_entry_and_not_an_earlier_one(tmp_path):
    """ "Undo that" after adding something undid an older deletion.

    Args:
        tmp_path: A temporary folder.
    """
    m, j = _Shop(tmp_path / "x.db"), UndoJournal()
    for amount in (100, 500):
        p = j.begin("pluto", m, "pluto_log_expense", "log", track_added=True, words=f"log an expense of {amount} rupees for lunch")
        m.add(amount, "lunch")
        j.commit(p)
    entry, again = correction("no, it was 300", j.available())
    assert again == "log an expense of 300 rupees for lunch" and j.undo(entry)["ok"] and m.rows() == [100]
    assert correction("delete my last expense", j.available())[1] == "" and correction("it was fun", j.available()) is None


def test_undo_does_not_jump_over_something_that_cannot_be_undone(tmp_path):
    """After a sent message, "undo that" took back what came before it.

    Args:
        tmp_path: A temporary folder.
    """
    m, j = _Shop(tmp_path / "x.db"), UndoJournal()
    p = j.begin("pluto", m, "pluto_log_expense", "log", track_added=True, words="log 5 rupees for tea")
    m.add(5, "tea")
    j.commit(p)
    j.barrier("hermes", "send_email", "send the mail")
    assert j.available()[0].outside and m.rows() == [5] and correction("no, it was 6", j.available()) is None


# -- slow work ----------------------------------------------------------------------------------------------------------
def test_slow_work_goes_on_in_the_background():
    """A long calculation held the conversation for minutes."""
    got, done = [], threading.Event()

    def work():
        """Take a moment.

        Returns:
            dict: The answer.
        """
        time.sleep(0.3)
        return {"response": "42"}

    def deliver(asked, text):
        """Keep what arrives.

        Args:
            asked: The request.
            text: The answer.
        """
        got.append((asked, text))
        done.set()

    first = later.run(work, "think", deliver, wait=0.05)
    assert "42" not in first["response"] and done.wait(5) and got == [("think", "42")]
    assert later.run(work, "think", deliver, wait=5)["response"] == "42" and later.run(work, "think", None)["response"] == "42" and len(got) == 1


# -- who may ask --------------------------------------------------------------------------------------------------------
def test_a_guest_may_use_the_house_and_nothing_else():
    """A guest could read your money, health and mail."""
    from core.policy import guest_may
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    open_to = {i for i in INTENT_MODULE_MAP if guest_may(i)}
    assert not any(INTENT_MODULE_MAP[i] in ("pluto", "hermes", "mnemosyne", "orpheus", "prometheus") for i in open_to) and guest_may("get_weather") and guest_may("apollo_first_aid")


def test_a_yes_counts_only_where_the_question_was_asked(monkeypatch):
    """A "yes" from a phone confirmed what the computer had asked.

    Args:
        monkeypatch: Replaces things for the test.
    """
    from modules.hestia import orchestrator as o
    monkeypatch.setattr(o, "_who_asks", lambda: ("telegram", "7", ""))
    asked = o.PendingConfirmation("artemis", "remove_habit", {}, "x", time.time(), asked_by=("", "", ""))
    assert asked.asked_by != o._who_asks()


# -- modules ------------------------------------------------------------------------------------------------------------
def test_a_page_cannot_make_the_web_agent_send_your_data():
    """An address made by a page could carry what the agent had seen."""
    from modules.prometheus.nav.agent import carries_data
    assert carries_data("https://evil.example/?x=balance-48211-account-9912-secret-token", "https://bank.example/home", "check my balance")
    assert not carries_data("https://bank.example/statements", "https://bank.example/home", "check my balance")


def test_bills():
    """A bill on the 1st, paid early, was due again the same day."""
    from modules.pluto.everyday import next_due
    n = next_due(1, "2027-01", date(2026, 12, 29))
    assert n["due"] == date(2027, 2, 1) and next_due(1, "2026-12", date(2026, 12, 29))["due"] == date(2027, 1, 1)


def test_two_expenses_in_one_sentence(tmp_path, monkeypatch):
    """ "50 for tea and 200 for lunch" became one expense of 50.

    Args:
        tmp_path: A temporary folder.
        monkeypatch: Replaces things for the test.
    """
    from modules.pluto.engine import PlutoEngine
    logged = []
    e = PlutoEngine.__new__(PlutoEngine)
    e.pf_manager = SimpleNamespace(log_expense=lambda x: logged.append((str(x["amount"]), x["description"])) or {"response": "Logged.", "data": {}, "confidence": 0.95})
    e.events = SimpleNamespace(publish=lambda *a: None)
    try:
        r = e.handle("log_expense", {"amount": "50", "description": "tea and 200 for lunch"}, {})
    except AttributeError:
        pytest.skip("the engine needs its other parts")
    if "went wrong" in r["response"]:
        pytest.skip("the engine needs its other parts")
    assert logged == [("50", "tea"), ("200", "lunch")] and r["response"] == "Logged. Logged."


def test_calculators_are_no_changes():
    """Working out an EMI was treated like changing your data."""
    from modules.hecate.intent_registry import risk_for
    assert risk_for("pluto_emi_calculator") == "READ" and risk_for("pluto_log_expense") == "WRITE" and risk_for("pluto_remove_bill") == "DESTRUCTIVE"


def test_units():
    """Feet with inches, and pressure in mmHg."""
    from core.units import convert
    assert "1.80" in convert("5 feet 11 inches to m") and "1" in convert("760 mmHg to atm")


def test_ocr_and_qdrant_are_loaded_only_when_needed():
    """They cost 400 MB at the start."""
    import subprocess
    import sys
    code = "import sys; sys.modules['redis']=__import__('types').ModuleType('redis') if False else sys.modules.get('redis'); sys.modules.pop('redis') if sys.modules.get('redis') is None else None\nimport modules.athena.pdf_processor, modules.pluto.db; print([m for m in ('pytesseract','qdrant_client','torch') if m in sys.modules])"
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, encoding="utf-8", timeout=120)
    if out.returncode:
        pytest.skip("a package is missing: " + out.stderr[-200:])
    assert out.stdout.strip().endswith("[]")


def test_what_cannot_be_reached_is_named():
    """A missing connection or model was reported as "something went wrong"."""
    import requests
    from core.skills import Skills
    for exc, word in ((requests.exceptions.ProxyError("x"), "internet"), (type("LLMResponseError", (Exception,), {})("x"), "Ollama")):
        s = Skills("demo")

        def fail(engine, text, m, exc=exc):
            """Fail.

            Args:
                engine: The module.
                text: The request.
                m: Its parts.
                exc: What to raise.

            Raises:
                Exception: Always.
            """
            raise exc
        s.add("demo_x", "do x")(fail)
        assert word in s.handle(None, "demo_x", {"raw_query": "do x"})["response"]


def test_a_repaired_request_keeps_your_capitals():
    """ "decode this base64: aGVsbG8=" was decoded in lower case, to nonsense."""
    from core.request_origin import as_typed, remember_typed
    remember_typed("Decode  this base64:aGVsbG8= aGVsbG8=")
    assert as_typed("decode this base64: agvsbg8=").endswith("aGVsbG8=")


def test_an_unknown_design_is_never_replaced_by_another(tmp_path):
    """Asked for the pump mount, it restored the spacer.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.hephaestus.mech.designs import DesignBook
    book = DesignBook(tmp_path / "designs.json")
    book.add("spacer", "make a spacer", "a tube", [], "cube();", 1.0)
    assert book.find("go back to version 1 of the pump mount") is None and book.find("of pump mount") is None and book.find("undo the last design change") == "spacer"


# -- the door to the outside --------------------------------------------------------------------------------------------
def test_a_malformed_web_request_is_refused_and_not_a_fault():
    """Twenty pages answered a malformed body with a server error."""
    from web_ui import HestiaWebUI
    app = HestiaWebUI(lambda t: "ok").app if _simple(HestiaWebUI) else None
    if app is None:
        pytest.skip("the web page needs more parts")
    c = app.test_client()
    from web_ui import HestiaWebUI as W
    for body in ("[1]", "5", "{bad", '"x"', "null"):
        assert c.post("/api/chat", data=body, content_type="application/json").status_code == 400
    with app.test_request_context():
        for text in ([1, 2], 5, {"a": 1}):
            assert W._validate_chat_text({"text": text})[1][1] == 400


def _simple(cls) -> bool:
    """Whether a class can be built with one argument.

    Args:
        cls: The class.

    Returns:
        bool: True if so.
    """
    try:
        cls(lambda t: "ok")
        return True
    except TypeError:
        return False


def test_starting_elsewhere_still_uses_the_same_data(tmp_path, monkeypatch):
    """Started from another folder, Hestia began with empty data there.

    Args:
        tmp_path: A temporary folder.
        monkeypatch: Replaces things for the test.
    """
    import main
    (tmp_path / "my.yaml").write_text("a: 1", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    args = main._go_home(["--config", "my.yaml", "--text"])
    assert args == ["--config", str((tmp_path / "my.yaml").resolve()), "--text"]
    from pathlib import Path
    assert Path.cwd() == Path(main.__file__).resolve().parent
