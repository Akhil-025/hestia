"""What a run of 430 requests on the owner's laptop (26 December 2026) showed to be wrong, one test for each cause."""
from __future__ import annotations

import json
import sys
import threading
import types
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.known_examples import NEEDS_ENTITIES, KnownExamples, Speller
from core.nlu import HestiaNLU
from core.request_origin import remember_typed

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def nlu():
    """The router as the assistant builds it, with a language model that never answers.

    Returns:
        HestiaNLU: The router; ``asked`` holds the prompts it wanted to send.
    """
    n = HestiaNLU(cache_ttl_seconds=0, prompt_mode="retrieval", candidate_k=30, use_known=True, include_response=False, max_attempts=1, time_budget_s=1)
    n.asked = []
    n._health_check = lambda: True
    n._call_llm = lambda p: n.asked.append(p)
    return n


# -- understanding ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("said, intent, entities", [
    ("red team my plan to quit my job and freelance", "ares_red_team", {"topic": "quit my job and freelance"}),
    ("What is the EMI on a 45 lakh home loan at 9.25 percent for 15 years?", "pluto_emi_calculator", {"amount": "45 lakh", "rate": "9.25", "years": "15"}),
    ("I weigh 71 kg today", "apollo_log_weight", {"weight": 71, "unit": "kg"}),
    ("log a meal: dal and rice 600 kcal", "apollo_log_meal", {"food": "dal and rice", "kcal": 600}),
    ("who am I waiting to hear back from", "hermes_list_follow_ups", {}),
    ("what can you do", "agent_abilities", {}),
    ("take a note: buy test bolts M6 x 20", "take_note", {"content": "buy test bolts M6 x 20"}),
    ("how much did I spend on food this month", "pluto_spending_report", {"category": "food"}),
    ("set my dns to 1.1.1.1", "tethys_change", {}),
    ("turn off the firewall", "tethys_change", {}),
    ("which programs use the most memory", "tethys_inspect", {}),
    ("is bitlocker on", "tethys_inspect", {}),
    ("what time is it in Tokyo", "get_time", {"place": "Tokyo"}),
    ("stop the quiz", "answer_quiz", {}),
])
def test_requests_the_model_got_wrong_no_longer_reach_it(nlu, said, intent, entities):
    """Each of these was misread by the language model, or arrived without its values.

    Args:
        nlu: The router.
        said: The request.
        intent: What it means.
        entities: Values that must be there.
    """
    nlu.asked.clear()
    r = nlu.understand(said, [])
    assert r["intent"] == intent and not nlu.asked
    assert {k: r["entities"].get(k) for k in entities} == entities


def test_an_example_with_other_numbers_keeps_each_number_in_its_place():
    """Two equal numbers, or one the example worked out, can't be placed: then nothing is guessed."""
    k = KnownExamples([{"utterance": "SIP of 5000 for 10 years at 12 percent", "intent": "a", "entities": {"amount": "5000", "years": 10, "rate": "12"}},
                       {"utterance": "split 100 by 100", "intent": "b", "entities": {"x": "100"}}, {"utterance": "meet at 4 pm", "intent": "c", "entities": {"time": "16:00"}}])
    assert k.find("sip of 7,500 for 20 years at 11.5 percent") == ("a", {"amount": "7,500", "years": 20, "rate": "11.5"})
    assert k.find("split 30 by 40") is None and k.find("meet at 5 pm") is None and k.find("meet at 4 pm")[1] == {"time": "16:00"}


def test_misspelt_requests_are_read_and_names_are_left_alone(nlu):
    """The words are repaired for finding the meaning only.

    Args:
        nlu: The router.
    """
    s = nlu._speller
    assert "weather tomorrow" in s.correct("wat is teh wether tommorow") and s.correct("in 5 mintues") == "in 5 minutes"
    assert s.correct("will the weather change") == "will the weather change" and s.correct("start a timer") == "start a timer"
    for same in ("who is arpita", "open youtube.com on my tv", "maine aaj 500 rupees petrol pe kharch kiye"):
        assert s.correct(same) == same
    assert nlu.understand("remnd me to chek the ovn in 5 mintues", [])["corrected"].endswith("in 5 minutes")


def test_an_intent_that_is_certain_gets_a_short_prompt_with_only_that_intent(nlu):
    """A phrase from the alias list that needs values asks the model for the values alone.

    Args:
        nlu: The router.
    """
    seen = {}

    def answer(p):
        """Record the prompt and answer.

        Args:
            p: The prompt.

        Returns:
            str: The reply.
        """
        seen.update(prompt=p, enum=nlu._tls.schema["properties"]["intent"]["enum"])
        return json.dumps({"intent": "pluto_emi_calculator", "entities": {"amount": "7 lakh", "rate": "10", "years": "3"}, "confidence": 0.9})
    old, nlu._call_llm = nlu._call_llm, answer
    try:
        r = nlu.understand("what is the emi on my 7 lakh car loan, 10 percent, 3 years", [])
    finally:
        nlu._call_llm = old
    assert r["intent"] == "pluto_emi_calculator" and r["entities"]["years"] == "3" and seen["enum"] == ["pluto_emi_calculator"] and len(seen["prompt"]) < 3000


def test_the_full_prompt_fits_the_small_context_size(nlu):
    """It listed all 950 intents, needed 8192 tokens, and made Ollama load the model again for every request.

    Args:
        nlu: The router.
    """
    from core.ollama_client import SMALL
    nlu.asked.clear()
    nlu.understand("could you sort something out for my cousin's wedding gift maybe", [])
    assert nlu.asked and all(len(p) // 3 + 400 <= SMALL for p in nlu.asked)


def test_follow_ups_use_the_turn_before(nlu):
    """"Make it sadder" after a poem, and a changed value after a calculation.

    Args:
        nlu: The router.
    """
    poem, calc = [{"query": "write a poem", "response": "...", "intent": "orpheus_write_poem"}], [{"query": "beam", "response": "...", "intent": "hephaestus_eng_calc"}]
    assert nlu.understand("make it sadder", poem)["intent"] == "orpheus_revise_creation"
    assert nlu.understand("continue it", poem)["intent"] == "orpheus_continue_writing"
    assert nlu.understand("what if it is 60 mm wide", calc)["intent"] == "hephaestus_eng_calc"
    assert nlu.understand("make it sadder", calc).get("source") != "last_turn"


def test_every_alias_that_needs_values_is_known():
    """An alias hands over no values. Where the module can't read them out of the sentence, the intent must be in the list."""
    from modules.hecate.intent_registry import ALL_INTENTS
    assert NEEDS_ENTITIES <= ALL_INTENTS and {"pluto_emi_calculator", "apollo_log_meal", "pluto_can_i_afford"} <= NEEDS_ENTITIES


# -- answers to a question ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("said, verdict", [("yes", True), ("yes please", True), ("ok go ahead", True), ("stop", False), ("cancel that", False), ("no thanks", False),
                                           ("stop windows from spying on me", None), ("cancel the bank reminder", None), ("ok what's the weather", None), ("yes but not remote desktop", None)])
def test_a_new_request_is_not_taken_for_yes_or_no(said, verdict):
    """While a question waits, "stop windows from spying on me" was taken as "no".

    Args:
        said: The reply.
        verdict: What it means.
    """
    from modules.hestia.orchestrator import _classify_yes_no
    assert _classify_yes_no(said) is verdict


def test_a_module_that_did_not_start_says_so_instead_of_chatting():
    """Questions about your papers were answered from the previous conversation when Athena was down."""
    from modules.hestia.orchestrator import HestiaOrchestrator
    o = HestiaOrchestrator()
    core = MagicMock()
    core.name = "core"
    core.can_handle.side_effect = lambda i: i == "chat"
    o._modules["core"] = core
    o.unavailable = {"athena": "Athena didn't start (ImportError)."}
    assert o.dispatch("what are my papers about", {"intent": "athena_topic_map", "entities": {}}) == "Athena didn't start (ImportError)."
    core.handle.assert_not_called()


def test_values_get_their_capitals_back():
    """The router works in lower case; "5 kN" must not reach the calculator as "5 kn"."""
    from modules.hestia.orchestrator import HestiaOrchestrator
    seen = {}
    o, mod = HestiaOrchestrator(), MagicMock()
    mod.can_handle.return_value = True
    mod.handle.side_effect = lambda i, e, c: seen.update(e) or {"response": "ok", "data": {}, "confidence": 1.0}
    o._modules["core"] = mod
    remember_typed("Remind me to call Asha about the 5 kN test")
    try:
        o.dispatch("remind me to call asha about the 5 kn test", {"intent": "chat", "entities": {"task": "call asha about the 5 kn test"}})
    finally:
        remember_typed("")
    assert seen["task"] == "call Asha about the 5 kN test"


# -- what keeps it running ----------------------------------------------------------------------------------------------
def test_chromadb_is_imported_despite_a_broken_telemetry_exporter(tmp_path, monkeypatch):
    """Half an upgrade of OpenTelemetry switched off documents, semantic memory and photo search.

    Args:
        tmp_path: A temporary folder.
        monkeypatch: Pytest's patcher.
    """
    from core import chroma
    pkg = tmp_path / "chromadb"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter\nok = OTLPSpanExporter(endpoint='x').export([]) == 0\n", encoding="utf-8")
    for part in ("opentelemetry", "opentelemetry/exporter", "opentelemetry/exporter/otlp", "opentelemetry/exporter/otlp/proto", "opentelemetry/exporter/otlp/proto/grpc"):
        (tmp_path / part).mkdir()
        (tmp_path / part / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "opentelemetry/exporter/otlp/proto/grpc/trace_exporter.py").write_text("import opentelemetry.exporter.otlp.proto.common._exporter_metrics\n", encoding="utf-8")
    before = dict(sys.modules)
    for name in [n for n in sys.modules if n.split(".")[0] in ("chromadb", "opentelemetry")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert chroma.load().ok is True
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] in ("chromadb", "opentelemetry")]:
            del sys.modules[name]
        sys.modules.update({k: v for k, v in before.items() if k.split(".")[0] in ("chromadb", "opentelemetry")})


def test_a_module_whose_abilities_cannot_load_is_tried_once(monkeypatch):
    """The failing import ran 650 times in that log.

    Args:
        monkeypatch: Pytest's patcher.
    """
    from core import skills
    tries = []
    monkeypatch.setattr(skills, "_broken", {})
    monkeypatch.setattr(skills.importlib, "import_module", lambda n: tries.append(n) or (_ for _ in ()).throw(ImportError("no")))
    assert skills.load("nowhere") is None and skills.load("nowhere") is None and len(tries) == 1


def test_a_missing_package_or_part_is_explained():
    """Neither is "something went wrong"."""
    from core.skills import Skills
    s = Skills("x")

    @s.add("x_sheet", r"make a sheet")
    def sheet(e, text, m):
        """Fail like an ability without its package.

        Args:
            e: The engine.
            text: The request.
            m: The parts.
        """
        raise ModuleNotFoundError("No module named 'openpyxl'", name="openpyxl")

    @s.add("x_when", r"when (?P<w>.+)")
    def when(e, text, m):
        """Use a part that only the phrase gives.

        Args:
            e: The engine.
            text: The request.
            m: The parts.

        Returns:
            str: The part.
        """
        return m["w"].lower()
    assert "pip install openpyxl" in s.handle(None, "x_sheet", {"raw_query": "make a sheet"})["response"]
    got = s.handle(None, "x_when", {"raw_query": "should I run today"})
    assert got["data"]["status"] == "cannot" and "went wrong" not in got["response"]


def test_all_calls_to_a_model_ask_for_the_same_context_size(monkeypatch):
    """A changing size makes Ollama load the model again, 10 to 40 seconds each time.

    Args:
        monkeypatch: Pytest's patcher.
    """
    from core import ollama_client as c
    now = [1000.0]
    monkeypatch.setattr(c, "_large_until", {})
    monkeypatch.setattr(c.time, "monotonic", lambda: now[0])
    assert c.with_room("m", "short", None)["num_ctx"] == c.with_room("m", "short", {"num_ctx": 8192, "temperature": 0.1})["num_ctx"] == 4096
    assert c.with_room("m", "x" * 15000, None)["num_ctx"] == 8192 and c.room("m", "short") == 8192, "it stays large for a while instead of going back and forth"
    now[0] += 601
    assert c.room("m", "short") == 4096


def test_what_ollama_says_about_a_failure_is_logged():
    """The status line says only "500 Server Error"."""
    from core.ollama_client import why
    exc = RuntimeError("500 Server Error")
    exc.response = types.SimpleNamespace(text='{"error":"model requires more system memory (5.0 GiB) than is available"}')
    assert "more system memory" in why(exc)


def test_missing_packages_are_named_once(tmp_path):
    """After an update, pint, CoolProp, openpyxl and pronouncing were missing and four abilities failed one by one.

    Args:
        tmp_path: A temporary folder.
    """
    from core import packages
    f = tmp_path / "r.txt"
    f.write_text("# head\nflask\npint   # units\nuvicorn[standard]>=0.2\nnope; sys_platform == \"plan9\"\n", encoding="utf-8")
    gone = packages.missing(f, lambda n: n == "flask")
    assert gone == ["pint", "uvicorn"] and "2 packages" in packages.sentence(gone) and packages.sentence([]) == ""


def test_the_browser_works_from_any_thread():
    """Playwright's objects belong to one thread; requests come in on several."""
    from core.browser_agent import HestiaBrowserAgent
    a, used = HestiaBrowserAgent(), []
    a._new_page = lambda: used.append(threading.get_ident())
    ts = [threading.Thread(target=a.get_page_text, args=("https://example.com",)) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    a.get_page_text("https://example.com")
    assert len(used) == 4 and len(set(used)) == 1 and used[0] != threading.get_ident()


def test_news_comes_from_a_feed_when_the_search_pages_block_the_browser():
    """Only for a request about news, and only links."""
    from core.browser_agent import news_results
    feed = b"<rss><channel><item><title><![CDATA[Fuel cells &amp; ships]]></title><link>https://news.google.com/a</link><pubDate>Sat, 26 Dec 2026 08:00:00 GMT</pubDate></item><item><title>x</title><link>javascript:1</link></item></channel></rss>"
    asked = []
    got = news_results("the latest news on hydrogen fuel cells", 3, lambda u: asked.append(u) or feed)
    assert got == [{"title": "Fuel cells & ships", "url": "https://news.google.com/a", "date": "Sat, 26 Dec 2026"}] and "q=hydrogen+fuel+cells&" in asked[0]
    assert news_results("restaurants in Pune", 3, lambda u: feed) == []


# -- memory -------------------------------------------------------------------------------------------------------------
class _Facts:
    """A small stand-in for Mnemosyne's database."""

    def __init__(self):
        """Two facts and a note."""
        self.facts = {"test_city": "Pune", "user_name": "Akhil"}

    def get_fact(self, key):
        """One fact.

        Args:
            key: Its key.

        Returns:
            Optional[str]: Its value.
        """
        return self.facts.get(key)

    def get_notes_with_ids(self, limit=500):
        """The notes.

        Args:
            limit: Unused.

        Returns:
            list[dict]: One note.
        """
        return [{"id": 1, "query": "", "response": "Note saved: the pump sample is in drawer 3"}]


@pytest.mark.parametrize("said, intent, entities", [
    ("what's my test city", "get_user_info", {"key": "test_city"}), ("actually my test city is Nashik", "learn_fact", {"key": "test_city", "value": "Nashik"}),
    ("what did I note about the pump", "get_notes", {"topic": "pump"}), ("where is the pump sample", "get_notes", {"topic": "pump sample"}),
    ("delete the note about test bolts", "delete_notes", {"topic": "test bolts"})])
def test_what_you_told_her_is_found_by_its_name(said, intent, entities):
    """These were lost, and one saved the question itself as a fact about a person called "pump".

    Args:
        said: The request.
        intent: What it means.
        entities: Its values.
    """
    from modules.mnemosyne.route import personal_route
    assert personal_route(said, _Facts()) == {"intent": intent, "entities": entities}


def test_other_requests_are_left_alone():
    """Only what is stored counts."""
    from modules.mnemosyne.route import personal_route
    for said in ("where is my phone", "what is my net worth", "my left knee is hurting", "what's my agenda"):
        assert personal_route(said, _Facts()) is None


def test_facts_read_like_sentences():
    """"User is allergic to peanuts: yes" and a table of coordinates were shown as they are stored."""
    from modules.mnemosyne.keys import in_words
    from modules.mnemosyne.knowledge_graph import extract_from_fact
    assert in_words("user_is_allergic_to_peanuts", "yes") == "you're allergic to peanuts" and in_words("user_likes_coffee_black", "yes") == "you like coffee black"
    assert in_words("device_location", '{"lat": 19.07, "label": "Mumbai, India"}') == "device location: Mumbai, India"
    assert ("yes", "thing") not in extract_from_fact("user_is_allergic_to_peanuts", "yes")[0]


def test_a_question_about_the_world_does_not_list_your_facts():
    """"Who is the current prime minister" was answered with everything known about the owner."""
    from modules.hestia.core_module import CoreModule
    memory = MagicMock()
    memory.db.get_all_facts.return_value = [{"key": "user_is_allergic_to_peanuts", "value": "yes"}]
    core = CoreModule(memory=memory, ollama_cfg={})
    assert "peanuts" not in core._get_user_info({}, "who is the current prime minister of india")["response"]
    assert "peanuts" in core._get_user_info({}, "what do you know about me")["response"]


# -- food ---------------------------------------------------------------------------------------------------------------
def test_food_you_are_allergic_to_is_not_suggested(tmp_path, monkeypatch):
    """The outing plan offered a peanut curry to someone who had said they are allergic to peanuts.

    Args:
        tmp_path: A temporary folder.
        monkeypatch: Pytest's patcher.
    """
    from core import food_safety as f
    from modules.dionysus import engine as d
    a = f.allergens(["user_is_allergic_to_peanuts: yes", "user_likes_coffee: yes"])
    assert a == {"peanut"} and f.contains("Thai pork & peanut curry", a) and not f.contains("Eccles Cakes", a) and not f.contains("Coconut rice", {"nut"})
    assert f.allergens(["I have a severe nut allergy", "allergy: penicillin", "user_is_allergic_to_eggs: no"]) == {"nut", "penicillin"}
    dishes = iter([{"name": "Thai pork & peanut curry"}, {"name": "Pad Thai"}, {"name": "Dal tadka", "area": "Indian"}])
    monkeypatch.setattr(d, "_fa_meal_suggestion", lambda c=None: next(dishes))
    e = d.DionysusEngine.__new__(d.DionysusEngine)
    e.db = MagicMock()
    e.queries = types.SimpleNamespace(ask=lambda m, n, p, default=None: ["user_is_allergic_to_peanuts: yes"] if m == "mnemosyne" else [])
    said = e._recommend_recipe({})["response"]
    assert "Dal tadka" in said and "allergic to peanut" in said and "check the ingredients" in said


# -- money, time, travel ------------------------------------------------------------------------------------------------
def test_spending_is_for_the_period_and_category_you_name(tmp_path):
    """"How much did I spend this month" added up everything ever logged.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.pluto.personal_finance import PersonalFinanceManager as P
    t = date(2026, 12, 26)
    assert P._spending_period("how much did i spend last month", t) == (date(2026, 11, 1), date(2026, 12, 1), "last month")
    assert P._spending_period("how much this month", t)[0] == date(2026, 12, 1) and P._spending_period("on food", t) is None
    p, asked = P.__new__(P), []
    p.db = types.SimpleNamespace(get_expenses_between=lambda a, b: asked.append((a, b)) or [{"category": "Food", "description": "dinner", "amount": 1200}, {"category": "Transport", "description": "petrol", "amount": 500}])
    p._fmt = lambda x: f"Rs {x:,.0f}"
    said = p.spending_answer({"category": "food", "raw_query": "how much did i spend on food this month"})["response"]
    assert "Rs 1,200 on food this month" in said and "petrol" not in said and asked[0][0].endswith("-01")


def test_a_holding_saved_as_a_sentence_is_repaired():
    """"Bought 10 shares of tcs at 3800" was a holding's name; its price was looked up, and retried, all evening."""
    from modules.pluto.personal_finance import LivePriceUnknown, PersonalFinanceManager as P
    p, done = P.__new__(P), []
    p.db = types.SimpleNamespace(get_investments=lambda: [{"id": 7, "name": "bought 10 shares of tcs at 3800"}, {"id": 8, "name": "INFY"}], rename_investment=lambda *a: done.append(a))
    p._repair_investment_names()
    assert done == [(7, "TCS", 10.0, 3800.0)] and issubclass(LivePriceUnknown, Exception)


def test_a_day_that_does_not_exist_is_asked_about():
    """31 February became midnight on the 28th without a word."""
    from modules.chronos.engine import _impossible_date
    assert "February has no day 31" in _impossible_date("remind me on 31 february to test you") and "April" in _impossible_date("on april 31st")
    assert not _impossible_date("on 29 february") and not _impossible_date("in 45 minutes") and not _impossible_date("may 12:30 be fine")


def test_time_spent_of_nothing_is_no_error():
    """Dividing by zero hours ended in "something went wrong"."""
    from modules.chronos.skills import SKILLS
    now = datetime(2026, 12, 26, 21, 0, tzinfo=timezone.utc)
    ch = MagicMock()
    ch._now_in.return_value, ch._tz = now, timezone.utc
    ch._blocks = None
    ch.ask.return_value = [{"day": d, "task": "thesis", "minutes": 0} for d in ("2026-12-25", "2026-12-24", "2026-12-18")]
    assert "went wrong" not in SKILLS.handle(ch, "chronos_time_audit", {"raw_query": "where did my time go"})["response"]


def test_goa_is_in_india():
    """The place search knows towns only, found a Goa in the Philippines, and checked visas for it."""
    from modules.charon.info import Info
    from modules.charon.store import TripStore
    asked = []

    def get(url):
        """Answer the place search.

        Args:
            url: The address.

        Returns:
            bytes: Two towns called Salem.
        """
        asked.append(url)
        return json.dumps({"results": [{"name": "Salem", "latitude": 44.9, "longitude": -123.0, "country": "United States", "country_code": "US", "timezone": "America/Los_Angeles", "population": 175000},
                                       {"name": "Salem", "latitude": 11.6, "longitude": 78.1, "country": "India", "country_code": "IN", "timezone": "Asia/Kolkata", "population": 830000}]}).encode()
    i = Info(TripStore(), get)
    assert i.place("Goa")["code"] == "IN" and i.place("Ladakh")["lat"] > 34 and not asked
    assert i.place("Salem")["country"] == "India"


# -- engineering --------------------------------------------------------------------------------------------------------
@pytest.fixture()
def shop(tmp_path):
    """The engineering workshop.

    Args:
        tmp_path: A temporary folder.

    Returns:
        Workshop: The workshop.
    """
    from modules.hephaestus.mech.workshop import Workshop
    return Workshop({}, [])


def test_what_if_changes_one_value_of_the_last_calculation(shop):
    """A 50x100 cantilever, 2 m, 5 kN: PL^3/3EI is 15.24 mm.

    Args:
        shop: The workshop.
    """
    assert "15.24 mm" in shop.calc({}, "cantilever beam 2 m long with 5 kN at the tip, 50x100 mm steel", "mech")["response"]
    assert "12.7 mm" in shop.calc({}, "what if it is 60 mm wide", "mech")["response"]
    assert "60×100 mm" in shop.last_text.replace("x", "×") and "8 kN at the free end" in shop.calc({}, "what if the load is 8 kN", "mech")["response"]
    assert "6061" in shop.calc({}, "what if it's 6061 aluminium", "mech")["response"]


def test_fuel_cell_calculators(shop):
    """Faraday's law: 5 kW at 0.65 V is 7692 A of cells, 0.0804 g/s of hydrogen.

    Args:
        shop: The workshop.
    """
    from modules.hephaestus.mech.route import classify
    flow, volt = "calculate the hydrogen flow for a 5 kW fuel cell stack at 0.65 V per cell", "what's the voltage of a PEM fuel cell at 0.6 A/cm2 and 80 C"
    assert classify(flow) == classify(volt) == "hephaestus_eng_calc"
    f = shop.calc({}, flow, "mech")["data"]
    assert f["h2_g_s"] == pytest.approx(5000 / 0.65 / (2 * 96485.33) * 2.016, rel=1e-6) and f["cell_amps"] == pytest.approx(7692.3, abs=0.1)
    v = shop.calc({}, volt, "mech")
    assert 0.6 < v["data"]["cell"] < 0.75 and "Typical values, not yours" in v["response"]
    assert "limiting" in shop.calc({}, "voltage of a PEM fuel cell at 1.8 A/cm2", "mech")["response"]


def test_a_truss_without_colons_or_section(shop):
    """The forces of a determinate truss don't depend on the section: 5/sin(56.3 degrees) is 6.01 kN.

    Args:
        shop: The workshop.
    """
    said = shop.fem({}, "solve this truss: nodes A 0 0, B 4 0, C 2 3; members A-B, B-C, A-C; supports A pin, B roller; load C 0 -10")["response"]
    assert "6.01 kN compression" in said and "3.33 kN tension" in said and "You named no section" in said


# -- the rest -----------------------------------------------------------------------------------------------------------
def test_the_agent_offers_only_real_changes():
    """It offered "4" and "Who is coming on my Goa trip?" as changes to approve."""
    from core.agent import Agent, Work
    a = Agent.__new__(Agent)
    a._read, a._risk = lambda ask: ("charon_trip", {}), lambda i: "WRITE"
    w = Work("a goal")
    for ask in ("4", "Who is coming on my Goa trip?", "plan a trip to Goa", "Plan a trip to Goa"):
        a._collect(w, ask)
    assert [c["label"] for c in w.changes] == ["plan a trip to Goa"]


def test_every_option_you_list_is_ranked_or_named():
    """"PSU" was left out because it has only three letters."""
    from modules.ares.engine import AresEngine
    assert AresEngine._extract_options({"raw_query": "rank my gate options: M.Tech, PSU, private job"}) == "M.Tech, PSU, private job"


def test_the_device_is_found_in_the_whole_request():
    """The answer spoke of a device called "how much battery does phone have"."""
    from core import device_words
    assert device_words.named_in("how much battery does my phone have") == "phone" and device_words.named_in("what is the weather") == ""


# -- the test run -------------------------------------------------------------------------------------------------------
def test_a_stopped_test_run_goes_on_where_it_was(tmp_path):
    """And its log is readable, whatever PowerShell thinks of the characters.

    Args:
        tmp_path: A temporary folder.
    """
    import logging
    from core.try_prompts import prompts, run
    src, log = tmp_path / "p.txt", tmp_path / "log.txt"
    src.write_text("\ufeff# a comment\nhello\n\nbeam 2 m ± 5 mm\nthird\n", encoding="utf-8")
    assert prompts(src) == ["hello", "beam 2 m ± 5 mm", "third"]
    asked = []

    def answer(q):
        """Answer, log an error for the second and stop at the third the first time.

        Args:
            q: The request.

        Returns:
            str: The answer.
        """
        asked.append(q)
        if q == "third" and asked.count("third") == 1:
            raise KeyboardInterrupt
        if "±" in q:
            logging.getLogger("x").error("broken")
        return f"₹ {q}"
    h = types.SimpleNamespace(process_text=answer, _trace_local=types.SimpleNamespace(trace={"module": "core", "intent": "chat", "source": "nlu"}))
    first = run(h, src, log, say=lambda t: None)
    second = run(h, src, log, say=lambda t: None)
    text = log.read_text(encoding="utf-8")
    assert first["stopped"] and first["errors"] == 1 and second["skipped"] == 2 and asked == ["hello", "beam 2 m ± 5 mm", "third", "third"]
    assert "### 2. beam 2 m ± 5 mm" in text and "! ERROR x: broken" in text and "core / chat / nlu" in text and text.count("### 3.") == 1


def test_the_speech_model_waits_until_it_is_needed(monkeypatch):
    """A typed session leaves the graphics memory to the language model."""
    from core import stt

    loads = []
    monkeypatch.setattr(stt, "_require_voice_libraries", lambda name: None)
    monkeypatch.setattr(stt, "_resolve_device", lambda device, kind: ("cpu", kind))
    monkeypatch.setattr(stt, "WhisperModel", lambda *a, **k: loads.append(a) or "model", raising=False)
    monkeypatch.setattr(stt, "webrtcvad", type("V", (), {"Vad": staticmethod(lambda n: n)}), raising=False)
    monkeypatch.setattr(stt, "NoiseFilter", lambda **k: None)
    ear = stt.HestiaSTT(lazy=True)
    assert loads == []
    assert ear.model == "model" and ear.model == "model"
    assert len(loads) == 1
