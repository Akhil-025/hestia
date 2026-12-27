"""Tests for Charon, the travel module. The travel sites are stand-ins (tests/travel_web.py)."""
import re
import sys
from datetime import date, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from travel_web import Web  # noqa: E402

from core import crypto_store  # noqa: E402
from modules.charon import words  # noqa: E402
from modules.charon.engine import CharonEngine  # noqa: E402
from modules.charon.info import Info, km, shortest, spread  # noqa: E402
from modules.charon.route import classify  # noqa: E402
from modules.charon.store import TripStore  # noqa: E402

TODAY = date(2026, 12, 26)


class Trip:
    """A Charon with a clock you can set, stand-in sites, and a memory of what it asked others."""

    def __init__(self, folder):
        """Start on 26 December 2026.

        Args:
            folder: Where files go.
        """
        self.now, self.web, self.alerts, self.asked, self.flight = datetime(2026, 12, 26, 9), Web(), [], [], ""
        store = TripStore(str(folder / "c.db"))
        self.engine = CharonEngine(store, Info(store, self.web), {"data_dir": str(folder), "home_city": "Chennai"}, lambda: self.now, lambda a, f, t: a * 90)
        self.engine.events, self.engine.actions, self.engine.queries, self.slot = self, self, self, None

    def publish(self, event, payload, **kw):
        """Collect an alert.

        Args:
            event: Its type.
            payload: Its content.
            **kw: Unused.
        """
        self.alerts.append(payload["text"])

    def request(self, intent, entities=None, label=""):
        """Collect a request to another module.

        Args:
            intent: What is asked.
            entities: Its values.
            label: Unused.

        Returns:
            dict: A reply.
        """
        self.asked.append((intent, entities))
        return {"response": "ok"}

    def ask(self, module, name, params=None, default=None):
        """Answer a question to another module.

        Args:
            module: The module.
            name: The question.
            params: Its values.
            default: Unused.

        Returns:
            str: The flight's state.
        """
        assert (module, name) == ("prometheus", "flight_status")
        return self.flight

    def __call__(self, text):
        """Say something, or answer the last question.

        Args:
            text: The words.

        Returns:
            str: The reply.
        """
        r = self.engine.handle("trip", {**self.slot, "answer": text} if self.slot else {"raw_query": text}, {})
        self.data = r["data"]
        self.slot = self.data["slot_entities"] if self.data.get("needs_clarification") else None
        return r["response"]


@pytest.fixture
def say(tmp_path):
    """Provide a fresh Charon.

    Args:
        tmp_path: A temporary folder.

    Returns:
        Trip: The helper.
    """
    return Trip(tmp_path)


# ------------------------------------------------------------------ reading what you say
@pytest.mark.parametrize("text, want", [
    ("from 3 to 8 January", ["2027-01-03", "2027-01-08"]), ("3-8 Jan 2027", ["2027-01-03", "2027-01-08"]), ("30 Dec to 4 Jan", ["2026-12-30", "2027-01-04"]), ("on 5 Jan 10 pm", ["2027-01-05"]),
    ("tomorrow for 3 nights", ["2026-12-27", "2026-12-30"]), ("from Monday to Thursday", ["2026-12-28", "2026-12-31"]), ("5th of March for a week", ["2027-03-05", "2027-03-12"]), ("in March", []), ("31 February", []),
])
def test_dates(text, want):
    """Dates in words come out as days, and nothing is made up.

    Args:
        text: The words.
        want: The ISO days.
    """
    assert [d.isoformat() for d in words.dates(text, TODAY)] == want


def test_a_pasted_confirmation_is_read():
    """An airline's own wording gives the flight, the route, the times past midnight, the price and the reference."""
    b = words.booking("IndiGo 6E-2134 Chennai (MAA) - Goa (GOI) 03 Jan 2027 23:10 01:05 Booking reference: XK4P2Q Total: INR 6,230", TODAY)
    assert b == {"ref": "XK4P2Q", "provider": "IndiGo", "number": "6E 2134", "kind": "flight", "origin": "Chennai", "dest": "Goa", "start": "2027-01-03T23:10", "end": "2027-01-04T01:05", "price": 6230.0, "currency": "INR"}


def test_speech_without_capitals_gives_the_same_trip(say):
    """Names are found although nothing is capitalised.

    Args:
        say: The helper.
    """
    say("plan a trip to goa from 3 to 8 january with riya and arjun")
    r = say("i booked a flight ai 542 from chennai to goa on 3 january at 6:40 am, pnr abc123, seat 12a")
    assert "Flight AI 542, Chennai to Goa" in r and "ref ABC123" in r and "seat 12A" in r
    assert "Arjun and Riya" in say("who is coming on the goa trip")


@pytest.mark.parametrize("text", ["remove the holiday", "tell me about myself", "best time for a call", "how do i get to sleep", "is this link safe", "what are the rules of cricket", "I'm going to the gym", "find a bus stop near me",
                                  "book a room for the meeting", "save my visa card", "what's the weather in Goa", "convert 100 usd to inr", "remind me to book a flight tomorrow", "train a model on my data", ""])
def test_other_requests_are_left_alone(text):
    """Words like "trip", "visa" and "train" outside travel don't reach Charon.

    Args:
        text: The request.
    """
    assert classify(text) is None


def test_no_phrase_of_another_module_is_taken():
    """No alias or training example of another module reaches Charon, and its own examples do."""
    import yaml
    from core.skills import classify as skill
    for intent, phrases in yaml.safe_load((ROOT / "config/intent_aliases.yaml").read_text(encoding="utf-8")).items():
        assert not [p for p in phrases or [] if isinstance(p, str) and classify(p)], intent
    for f in ("nlu_examples.yaml", "nlu_examples_extra.yaml"):
        for e in yaml.safe_load((ROOT / "config" / f).read_text(encoding="utf-8"))["examples"]:
            if skill(e["utterance"]):                      # a deeper ability takes it first
                continue
            got = classify(e["utterance"])
            assert got == e["intent"] if e["intent"].startswith("charon_") else got is None, e["utterance"]


# ------------------------------------------------------------------ trips and bookings
def test_a_missing_detail_is_asked_for(say):
    """"Plan a trip" asks where and when, and the answer completes it.

    Args:
        say: The helper.
    """
    assert "Where to" in say("plan a trip")
    assert "domestic trip to Goa" in say("Goa from 3 to 8 January") and say.slot is None


def test_bookings_join_the_trip_and_tight_connections_are_seen(say):
    """A booking lands in the right trip, twice is once, and a short change is pointed out.

    Args:
        say: The helper.
    """
    say("plan a trip to Goa from 3 to 8 January")
    first = "I booked a flight AI 542 from Chennai to Goa on 3 January at 6:40 am, arriving 9:30 am, PNR ABC123, for 5400"
    assert "for your trip Goa" in say(first) and "already have" in say(first)
    assert "Careful: only 30 min" in say("I booked a train 10104 from Goa to Mumbai on 3 January at 10 am")
    assert "2 h late" in (r := say("my flight is delayed by 2 hours")) and "will miss the train" in r and "irctc" in r


def test_a_cancellation_leads_to_a_refund(say):
    """Cancelled by the airline: advice, alternatives, a refund to wait for, a nudge, and the amount that came.

    Args:
        say: The helper.
    """
    say("I booked a flight AI 542 from Chennai to Goa on 3 January at 6:40 am, PNR ABC123, for 5400")
    r = say("my flight has been cancelled")
    assert "airsewa" in r and "google.com/travel/flights" in r and "ABC123" in r
    assert "₹5,400, waiting 0 days" in say("show my pending refunds")
    say.now = datetime(2027, 1, 12, 9)
    say.engine.run_background_jobs()
    say.engine.run_background_jobs()
    assert sum("refund" in a for a in say.alerts) == 1
    assert "₹400 less" in say("got a refund of 5000 for the flight") and "aren't waiting" in say("show my pending refunds")


def test_it_never_claims_to_book_or_cancel(say):
    """A search ends in links, and cancelling only changes the notes.

    Args:
        say: The helper.
    """
    r = say("find flights from Chennai to Bangkok on 10 February for 2 people business class")
    assert "can't book or pay" in r and "business+class" in r and "2027-02-10" in r
    say("I booked a hotel: Taj Fort Aguada in Goa from 3 to 7 January for 25000")
    assert "can't cancel it with the company" in say("cancel my hotel")


def test_moving_a_trip_moves_the_plan_and_names_what_no_longer_fits(say):
    """Activities shift along; bookings can't, so they are listed.

    Args:
        say: The helper.
    """
    say("plan a trip to Goa from 3 to 8 January")
    say("add Fort Aguada to the itinerary on 4 January at 10 am")
    say("I booked a hotel: Taj Fort Aguada in Goa from 3 to 7 January for 25000")
    r = say("postpone my Goa trip to 10 January")
    assert "Sun 10 Jan to Fri 15 Jan" in r and "no longer fit" in r and "hotel" in r
    assert "10:00 Fort Aguada" in say("what am I doing on day 2")


def test_the_best_order_of_stops():
    """The shortest route is found, also with many stops."""
    pts = [("a", (0, 0)), ("c", (0, 2)), ("b", (0, 1)), ("d", (0, 3))]
    assert [pts[i][0] for i in shortest(pts)] == ["a", "b", "c", "d"]
    many = [(str(i), (0, x)) for i, x in enumerate([0, 9, 1, 8, 2, 7, 3, 6, 4, 5])]
    o = shortest(many)
    assert sum(km(many[a][1], many[b][1]) for a, b in zip(o, o[1:])) == pytest.approx(km((0, 0), (0, 9)), rel=0.01)


# ------------------------------------------------------------------ days
def test_an_itinerary_keeps_each_day_in_one_area_and_works_offline(say, tmp_path):
    """Sights are planned around what is booked, exported, and still planned when the internet is gone.

    Args:
        say: The helper.
        tmp_path: A temporary folder.
    """
    say("plan a trip to Goa from 3 to 5 January")
    say("I booked a flight AI 542 from Chennai to Goa on 3 January at 6:40 am, arriving 9:30 am, PNR ABC123")
    assert "I planned" in say("make an itinerary for my Goa trip")
    say.web.down = True
    assert "I planned" in say("make an itinerary for my Goa trip")
    assert "can't" not in say("export my itinerary")
    page, cal = (Path(f).read_text(encoding="utf-8") for f in say.data["files"])
    assert "Fort Aguada" in page and "ABC123" in page and "BEGIN:VEVENT" in cal and "DTSTART:20270103T064000" in cal
    near, far = {"lat": 15.5, "lon": 73.9}, {"lat": 17.0, "lon": 74.0}
    assert spread([dict(near, name="1"), dict(far, name="3"), dict(near, name="2")], [2, 2]) == [[dict(near, name="1"), dict(near, name="2")], [dict(far, name="3")]]


# ------------------------------------------------------------------ papers
def test_visa_rules_name_their_source_and_age(say):
    """The rule comes with where it is from, when it was fetched, and a word of caution.

    Args:
        say: The helper.
    """
    r = say("do I need a visa for Thailand")
    assert "no visa for up to 60 days" in r and "Passport Index data, fetched" in r and "embassy" in r
    assert "need a visa before you leave" in say("do I need a visa for France")
    say.web.down = True
    assert "no visa for up to 60 days" in say("do I need a visa for Thailand")
    assert "couldn't reach" in say("do I need a visa for Italy")


def test_a_passport_that_runs_out_too_soon_is_noticed(say):
    """Before six months after the trip counts as too soon, at planning time and in the background.

    Args:
        say: The helper.
    """
    say("my passport number is Z1234567 and expires on 3 June 2027")
    assert "less than six months after" in say("plan a trip to Bangkok from 10 to 15 February")
    say.engine.run_background_jobs()
    assert any("passport" in a for a in say.alerts)
    short = say("show my passport")
    assert "…4567" in short and "Z1234567" not in short


def test_document_numbers_are_encrypted_when_that_is_on(say, tmp_path):
    """With encryption at rest the number isn't readable in the file, but Charon can still show it.

    Args:
        say: The helper.
        tmp_path: A temporary folder.
    """
    from cryptography.fernet import Fernet
    crypto_store.configure(enabled=True, key_material=Fernet.generate_key().decode())
    try:
        assert "is encrypted" in say("my passport number is Z1234567 and expires on 3 June 2031")
        assert say.engine.store.rows("travel_documents")[0]["number"] == "Z1234567"
        raw = say.engine.store._conn.execute("SELECT number FROM travel_documents").fetchone()[0]
        assert "Z1234567" not in raw
    finally:
        crypto_store.reset()


def test_the_checklist_knows_what_is_missing(say):
    """Nights without a bed, the visa and the insurance are listed.

    Args:
        say: The helper.
    """
    say("plan a trip to Paris from 1 to 4 May")
    say("I booked a hotel: Grand Palace Hotel in Paris from 1 to 3 May for 300 EUR")
    say("what documents do I need for my Paris trip")
    todo = " ".join(say.data["todo"])
    assert "for 1 night: Mon 3 May" in todo and "France: you need a visa" in todo and "travel insurance" in todo and "passport" in todo


# ------------------------------------------------------------------ money
def test_shared_costs_and_budget(say):
    """Expenses count against the budget, go to Pluto when you paid, and are settled in few payments.

    Args:
        say: The helper.
    """
    say("plan a trip to Goa from 3 to 8 January with Riya and Arjun")
    say("set the budget for my Goa trip to 10000")
    say("I paid 3000 for dinner on the Goa trip, split with everyone")
    assert say.asked[0][0] == "pluto_log_expense" and say.asked[0][1]["amount"] == 3000
    say("Riya paid 6000 for the scooter on the Goa trip, split with everyone")
    assert len(say.asked) == 1
    say("who owes what for the Goa trip")
    assert sorted(say.data["payments"]) == [("Arjun", "Riya", 3000.0)]
    r = say("I spent 20 USD on lunch during the Goa trip")
    assert "about ₹1,800" in r and "over the budget" in r
    assert "₹800 over" in say("how much have I spent on my Goa trip")


# ------------------------------------------------------------------ looking ahead
def test_the_days_before_a_flight(say):
    """Check-in and a delay found on the web are told once; a page about another flight isn't believed.

    Args:
        say: The helper.
    """
    say("plan a trip to Goa from 3 to 8 January")
    say("I booked a flight 6E 2134 from Chennai to Goa on 3 January at 11 am, PNR XX9KLM")
    say.now, say.flight = datetime(2027, 1, 2, 12), "AI 101 delayed until 14:00"
    say.engine.run_background_jobs()
    assert any("goindigo" in a for a in say.alerts) and not any("web search" in a for a in say.alerts)
    say.now, say.flight = datetime(2027, 1, 2, 13), "6E 2134 Delayed. Departs 13:10"
    say.engine.run_background_jobs()
    say.engine.run_background_jobs()
    assert sum("web search says" in a for a in say.alerts) == 1


def test_changed_travel_advice_is_told_once(say):
    """The first look is quiet; a newer version of the advice raises one alert.

    Args:
        say: The helper.
    """
    say("plan a trip to Bangkok from 10 to 15 January")
    say.engine.run_background_jobs()
    assert not any("advice" in a for a in say.alerts)
    say.web.advice_text, say.web.advice_date = "New information about floods.", "2026-12-27T10:00:00Z"
    say.engine.store._conn.execute("UPDATE travel_cache SET at=0 WHERE key LIKE 'advice:%'")
    say.engine.run_background_jobs()
    say.engine.run_background_jobs()
    assert sum("floods" in a for a in say.alerts) == 1


def test_facts_about_a_place(say):
    """Season, weather, safety, customs and sights each say where they come from.

    Args:
        say: The helper.
    """
    assert "January, February, March and October" in say("when is the best time to visit Goa")
    assert re.search(r"avoid all travel to parts.*gov\.uk", say("is it safe to travel to Thailand"), re.S)
    assert "Wikivoyage" in say("local customs in Goa") and "smoking bans" in say("local customs in Bangkok")
    say("plan a trip to Goa from 3 to 8 January")
    assert "50% chance of rain" in (r := say("weather for my Goa trip")) and "umbrella" in r
    assert "1669" in say("emergency numbers in Bangkok")


def test_loyalty_and_statistics(say):
    """Points add up and can't go below zero; past trips are counted.

    Args:
        say: The helper.
    """
    say("add my IndiGo BluChip membership 123456789, gold, with 5000 points")
    assert "5,500 points" in say("I earned 500 IndiGo BluChip points expiring 1 February 2027")
    assert "only 5,500" in say("I redeemed 9000 IndiGo BluChip points")
    say("plan a trip to Hampi from 2026-10-02 to 2026-10-05")
    assert "1 trip, 4 days away" in say("show my travel statistics")
