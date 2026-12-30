"""Step 7: study, deadlines, receipts, trips and meals. They look, say what they couldn't see, and only offer changes."""
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from core.request_origin import request_from, shared_speakers
from core.skills import classify
from modules.hecate.intent_registry import ALL_INTENTS
from modules.hestia import joint_skills as js
from tests.port_fakes import DictQueries

TOMORROW = date.today() + timedelta(days=1)


def slot(day, a, b):
    """A free stretch.

    Args:
        day: Days from today.
        a: First hour.
        b: Last hour.

    Returns:
        dict: As Chronos gives it.
    """
    d = datetime.combine(date.today() + timedelta(days=day), datetime.min.time())
    return {"start": (d + timedelta(hours=a)).isoformat(), "end": (d + timedelta(hours=b)).isoformat(), "minutes": int((b - a) * 60)}


class Core:
    """Hestia's core module with pretended neighbours."""

    def __init__(self, **answers):
        """Connect it.

        Args:
            **answers: ``module__query`` to an answer; everything else is unavailable.
        """
        table = {tuple(k.split("__")): (lambda params, v=v: v) for k, v in answers.items()}
        self.queries, self.offers = DictQueries(table), []
        self.actions = self

    def propose(self, title, steps):
        """Keep an offer.

        Args:
            title: Its title.
            steps: Its steps.

        Returns:
            str: Its id.
        """
        assert len(steps) <= 20 and all(s["intent"] in ALL_INTENTS for s in steps)
        self.offers.append((title, steps))
        return "abcd1234"


def ask(core, text):
    """Put a request to the right ability.

    Args:
        core: The core module.
        text: The request.

    Returns:
        dict: The reply.
    """
    intent = classify(text)
    assert intent and intent.startswith("joint_"), (intent, text)
    return js.SKILLS.handle(core, intent, {"raw_query": text})


TOPICS = {"subject": "gate", "topics": [{"name": "heat transfer", "mastery": 0.3, "tried": True, "needs": []}, {"name": "design", "mastery": 0, "tried": False, "needs": ["strength"]}, {"name": "strength", "mastery": 0, "tried": False, "needs": []}, {"name": "thermo", "mastery": 0.8, "tried": True, "needs": []}]}


def test_study_sessions_never_overlap_and_weak_topics_return():
    """Inside free time, at most two a day, prerequisites first, and the weak topic again two days later."""
    free = [slot(1, 9, 13), slot(2, 18, 20), slot(3, 9, 12), slot(4, 9, 12)]
    c = Core(mnemosyne__study_topics=TOPICS, chronos__free_slots=free, hermes__upcoming_events=[])
    r = ask(c, "plan my study week for gate with 9 hours")
    got = [(x["topic"], datetime.fromisoformat(x["start"]), datetime.fromisoformat(x["end"])) for x in r["data"]["sessions"]]
    assert all(a[2] <= b[1] for a, b in zip(got, got[1:]))
    assert all(any(js._span(s)[0] <= a and b <= js._span(s)[1] for s in free) for _, a, b in got)
    assert max(sum(1 for g in got if g[1].date() == d) for d in {g[1].date() for g in got}) <= 2
    names = [g[0] for g in got]
    assert names[0] == "heat transfer" and names.count("heat transfer") >= 2 and names.index("strength") < names.index("design")
    assert (got[names.index("heat transfer", 1)][1].date() - got[0][1].date()).days >= 2
    assert all(s["args"]["title"].startswith("Study: ") for s in c.offers[0][1]) and "Nothing is changed yet" in r["response"]


def test_study_says_what_did_not_fit_and_what_it_could_not_see():
    """A short week and a missing calendar are said, not smoothed over."""
    r = ask(Core(mnemosyne__study_topics=TOPICS, chronos__free_slots=[slot(1, 9, 10)]), "plan my study week for gate with 10 hours")
    assert "didn't fit" in r["response"] and "couldn't read your online calendar" in r["response"]
    assert "syllabus" in ask(Core(), "plan my study week")["response"]


def test_deadlines_fit_or_are_short():
    """The most urgent first; what doesn't fit is named with its missing hours; nothing is moved."""
    c = Core(chronos__free_slots=[slot(1, 9, 12), slot(2, 9, 10)], artemis__active_goals=[{"name": "Thesis", "progress": 0.4, "due_date": TOMORROW.isoformat()}], chronos__coming_reminders=[], pluto__bills_due=[], hermes__upcoming_events=[{"title": "Review", "start": f"{TOMORROW}T10:00"}])
    r = ask(c, "sort out my deadlines: slides 3 hours by tomorrow; report 2 hours by tomorrow")
    assert [x["name"] for x in r["data"]["short"]] == ["report"] and "2 hours short" in r["response"] and "I moved no appointment" in r["response"]
    assert {s["intent"] for s in c.offers[0][1]} == {"chronos_block_time"}
    assert "Thesis, 40% done" in r["response"] and "Review (calendar)" in r["response"]


def test_deadlines_without_hours_ask_for_them():
    """How long your work takes isn't guessed, and unreadable sources are named."""
    c = Core(chronos__free_slots=[slot(1, 9, 12)])
    r = ask(c, "reconcile tomorrow's competing deadlines")
    assert "Tell me the hours" in r["response"] and "couldn't look at your goals, reminders and bills" in r["response"] and not c.offers


@pytest.fixture
def pluto(tmp_path):
    """Provide Pluto's real receipt reader with an empty ledger.

    Args:
        tmp_path: A temporary folder.

    Returns:
        ReceiptIngestor: The reader.
    """
    from modules.pluto.db import PlutoDB
    from modules.pluto.receipts import ReceiptIngestor
    return ReceiptIngestor(db=PlutoDB(str(tmp_path / "p.db")), currency="₹", ocr_fn=lambda p: "", category_fn=lambda d, a: "food", sanitize_fn=lambda t: t)


def test_a_receipt_is_logged_once(pluto, tmp_path):
    """Read, offered, logged after a yes, and recognised the second time."""
    text = f"CAFE MADRAS\nDosa 120\nCoffee 60\nGrand Total 180.00\nDate {date.today():%d/%m/%Y}"
    (tmp_path / "bill.jpg").write_bytes(b"x")
    c = Core(iris__image_text={"text": text})
    c.queries.answers[("pluto", "receipt_look")] = lambda p: pluto.look(p["text"])
    said = f"turn the receipt \"{tmp_path / 'bill.jpg'}\" into an expense"
    r = ask(c, said)
    assert "₹180.00" in r["response"] and not pluto.look(text)["duplicate"]
    done = pluto.ingest_text(c.offers[0][1][0]["args"]["receipt_text"], {})
    assert done["data"]["status"] == "saved"
    again = ask(c, said)
    assert again["data"]["status"] == "already_done" and len(c.offers) == 1
    from core.outcome import outcome
    assert outcome(pluto.ingest_text(text, {}), writes=True) == "failed"                   # a refused duplicate isn't "done" for a plan


def test_a_trip_is_checked_against_everything():
    """Appointments, deadlines right after it and the budget are named; nothing is booked."""
    a, b = date.today() + timedelta(days=5), date.today() + timedelta(days=7)
    c = Core(hermes__upcoming_events=[{"title": "Lab demo", "start": a.isoformat()}], chronos__coming_reminders=[], artemis__active_goals=[{"name": "Paper", "due_date": (b + timedelta(days=1)).isoformat()}],
             charon__itinerary_constraints={"unavailable": [{"starts": b.isoformat(), "ends": b.isoformat(), "kind": "train"}]}, pluto__budget_left={"travel": {"left": 9000}})
    r = ask(c, f"check my trip to Pune from {a.day} {a:%B} to {b.day} {b:%B} under 15000")
    for words in ("Lab demo", "Paper is due 1 day after", "train booked", "₹6,000 too little", "booked and paid nothing"):
        assert words in r["response"]
    assert [s["intent"] for s in c.offers[0][1]] == ["charon_trip", "charon_trip_money"]


def test_trip_days_across_a_month():
    """"From 30 to 2 February" starts in January; a day that doesn't exist is refused."""
    assert js._dates("30", "2 February", date(2027, 1, 5)) == (date(2027, 1, 30), date(2027, 2, 2))
    with pytest.raises(ValueError):
        js._dates("9 February", "2 February", date(2027, 1, 5))


@pytest.mark.parametrize("have,words", [({}, "check every dish yourself"), ({"apollo__allergies": [], "mnemosyne__allergies": []}, "isn't proof"), ({"apollo__allergies": ["allergy: peanut"], "mnemosyne__allergies": []}, "leaves out")])
def test_meals_are_honest_about_allergies(have, words):
    """Unknown isn't safe, and which allergy it is stays private."""
    c = Core(pluto__budget_left={"food": {"left": 900}}, **have)
    r = ask(c, "plan my meals for the week and shopping within 1500")
    assert words in r["response"] and "peanut" not in r["response"] + str(c.offers) and "₹600 less" in r["response"] and "order nothing" in r["response"]


ALL = ("plan my study week for gate", "sort out my deadlines", "turn the receipt a.jpg into an expense", "check my trip to Pune from 3 to 5 January", "plan my meals for the week and shopping")


@pytest.mark.parametrize("text", ALL)
def test_a_shared_speaker_and_a_guest_hear_nothing(text, monkeypatch):
    """On an Echo nobody knows who asks, so nothing is looked up either."""
    monkeypatch.setitem(shared_speakers, "alexa", lambda module, intent: False)
    c = Core(mnemosyne__study_topics=TOPICS, chronos__free_slots=[slot(1, 9, 12)])
    with request_from("alexa", "alexa"):
        r = ask(c, text)
    assert "private" in r["response"] and not c.queries.asked and not c.offers


def test_the_real_modules_answer_the_new_questions(tmp_path, monkeypatch):
    """Chronos, Mnemosyne and Pluto publish what the joint abilities ask."""
    import yaml
    for module, names in {"chronos": {"free_slots", "coming_reminders"}, "mnemosyne": {"study_topics"}, "pluto": {"receipt_look"}}.items():
        with open(Path(__file__).parents[1] / f"modules/{module}/manifest.yaml", encoding="utf-8") as f:
            assert names <= {q["name"] for q in yaml.safe_load(f)["queries_exposed"]}
    from modules.chronos.engine import ChronosEngine
    from modules.chronos.store import ChronosStore
    ch = ChronosEngine(store=ChronosStore(str(tmp_path / "c.db")), local_tz="Asia/Kolkata", data_dir=str(tmp_path))
    ch.handle("block_time", {"raw_query": "block 9 to 11 tomorrow for the lab"}, {})
    rows = ch.query_free_slots({"days": 3, "window": [8, 22]})
    now = ch._now_in(ch._tz)
    d = (now.date() + timedelta(days=1)).isoformat()
    mine = [(r["start"][11:16], r["end"][11:16]) for r in rows if r["start"][:10] == d]
    assert mine == [("08:00", "09:00"), ("11:00", "22:00")]
