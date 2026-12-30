from datetime import date, datetime
from unittest.mock import Mock, patch
from types import SimpleNamespace
from threading import Lock
import json
import time
import pytest

def test_consent():
    from modules.hestia.orchestrator import HestiaOrchestrator
    for text in ("yes, cancel it", "yes, actually no", "yes if free", "yes tomorrow", "yes?", "yes, stop", "yes"):
        h = SimpleNamespace(_lock=Lock(), _execute_confirmed=Mock(return_value="called"),
                            _pending=SimpleNamespace(created_at=time.time(), module="test", intent="test", label="test"))
        HestiaOrchestrator._resolve_pending(h, text)
        assert h._execute_confirmed.call_count == int(text == "yes")
        assert h._pending is None

def test_fem_boundaries():
    from modules.hephaestus.mech.fem import parse, solve, ModelError
    def run(load, support="A fixed"):
        return solve(parse(f"frame; nodes: A 0 0, B 2 0; members: A-B; supports: {support}; "
                           f"loads: {load}; section: E 200 GPa, A 3000 mm2, I 8e6 mm4, depth 200 mm"))
    for bad in ["B 0 -1 kN; Z 0 -8 kN", "B 0 -1 kN; udl A-B -2 N/mmx"]:
        with pytest.raises(ModelError):
            run(bad)
    assert run("B 0 -1 kN; udl A-B -2 MN/m")["reactions"]["A"][1:] == pytest.approx([4001000,4002000])
    both = run("udl A-B -1 N/mm", "A fixed, B fixed")
    for name in "AB":
        assert both["displacements"][name] == pytest.approx([0,0,0])
        assert both["reactions"][name][1] == pytest.approx(1000)
        assert abs(both["reactions"][name][2]) == pytest.approx(1000/3)
    assert both["members"][0]["max_disp"] == pytest.approx(1000*2**4/(384*200e9*8e-6))

def test_slots():
    from core.slot_extract import extract_slots as parse
    from core.known_routes import known_route
    assert parse("Take a notebook") is None
    assert parse("Take a note thatcher")["entities"]["content"] == "thatcher"
    assert parse("Add a habit together time")["entities"]["name"] == "together time"
    assert parse("Create an event called Discussion on FEM tomorrow at 5pm")["entities"] == dict(title="Discussion on FEM",time="tomorrow at 5pm")
    for amount, code in [("$20","USD"),("₹20","INR"),("20 USD","USD"),("1,23,456 INR","INR")]:
        assert parse(f"I spent {amount} on tea")["entities"]["currency"] == code
    assert parse("I spent 2,3,4 on tea")["entities"]["invalid_expense"]
    for period in ["last week","last year","today","yesterday"]:
        assert known_route("how much did i spend on tea "+period)["entities"]["period"] == period

def test_schedules():
    from modules.prometheus.nav.tasks import parse_schedule, next_run
    from modules.chronos.recurrence import _parse_cron
    assert parse_schedule("every day at noon") == "daily 12:00"
    for text in ["every 0 hours","every day at 9:75 pm","daily at 29:00"]:
        with pytest.raises(ValueError):
            parse_schedule(text)
    rule = parse_schedule("every Monday and Friday at 5pm")
    assert next_run(rule, datetime(2026,12,28,18)) == datetime(2027,1,1,17)
    for field in ["8","99","*/0"]:
        with pytest.raises(ValueError):
            _parse_cron("0 9 * * "+field)
    assert _parse_cron("0 9 * * */2").dows == {1,3,5,6}

def test_dates_and_times():
    from modules.apollo.schedule import hydration_status
    from modules.demeter.recipes import times
    from modules.charon.words import dates, times as clocks
    from modules.iris.query_filters import parse_photo_query
    now = date(2026,12,28)
    assert dates("tomorrow to 5 January 2027", now) == [date(2026,12,29), date(2027,1,5)]
    assert dates("29 February",now) == [date(2028,2,29)]
    assert clocks("flight at 9:75 pm") == []
    assert parse_photo_query("photos taken on my iPhone yesterday",now).camera == "iPhone"
    assert hydration_status(0,2000,720,420,60)["fraction_of_day"] == pytest.approx(5/18)
    for text, sec in [("1/2 hour",1800), ("1½ hours",5400), ("1 1/2 hours",5400)]:
        assert times(text)[0][1] == sec
    assert times("1/0 hour") == []

def test_memory_and_cache():
    from modules.mnemosyne.spaced_repetition import grade_recall
    from core.nlu_cache import NLUCache
    from modules.metis.analysis import words
    for answer, expected in [("-5","5"),("42","2"),("incorrect","correct"),("not true","true")]:
        assert grade_recall(answer,expected) < 3
    assert len(words("यह एक परीक्षण है")) == 4
    assert len(words("café naïve résumé 3.14")) == 4
    cache = NLUCache()
    result = dict(intent="save_name",confidence=.99,entities={"names":["A"]})
    cache.put("sample",result)
    result["entities"]["names"][0] = "B"
    cache.get("sample")["entities"]["names"].append("C")
    assert cache.get("sample")["entities"]["names"] == ["A"]

def test_goal():
    from modules.artemis.tracker import Goal
    from modules.artemis.engine import ArtemisEngine
    from modules.oracle.engine import OracleEngine
    from datetime import timezone
    g = Goal("sample", progress=.5, created_at="2026-12-01")
    artemis = SimpleNamespace(tracker=SimpleNamespace(get_goals=lambda:{"sample":g}))
    oracle = OracleEngine(clock=lambda:datetime(2026,12,28,tzinfo=timezone.utc))
    oracle.queries = SimpleNamespace(ask=lambda area, key, params, **kw: ArtemisEngine.query_active_goals(artemis,params))
    assert oracle.pace_forecasts()
    with patch("modules.artemis.tracker._utc_now",return_value="2026-12-29T09:00:00+00:00"):
        g.update_progress(1)
    g = Goal.from_dict("sample",g.to_dict())
    oracle._clock = lambda:datetime(2026,12,31,tzinfo=timezone.utc)
    assert not oracle.pace_forecasts()
    assert oracle.store.forecasts(resolved=True)[0]["actual"] == "2026-12-29"
    g.update_progress(.25)
    assert g.status == "active" and g.completed_at is None

def test_durable_buffer():
    from modules.tethys.app_time import Clock
    c = Clock(lambda:"mock-app")
    c.tick(60)
    with patch("modules.tethys.app_time.book",side_effect=OSError("store unavailable")), pytest.raises(OSError):
        c.save()
    assert sum(c._held.values()) == 60

def test_route_scores():
    from modules.hecate import HecateEngine
    from modules.hecate.intent_registry import INTENT_MODULE_MAP as registry
    engine = HecateEngine()
    active = sorted(set(registry.values()))
    for score in (None, float("nan"), float("inf"), 1.25, -1):
        for intent in registry:
            result = engine.decide("standard query",dict(intent=intent,confidence=score),active)
            assert 0 <= result["confidence"] <= 1
            json.dumps(result,allow_nan=False)
    engine.decide("test",dict(intent="platform_action",confidence=.98,entities=["test"]),active)

def test_bonds():
    import numpy as np
    from modules.pluto.fixed_income import bond_price,ytm
    with np.errstate(over="raise",invalid="raise",divide="raise"):
        for f in (1,2,4,12):
            for term in (1,10,30,50,100):
                for rate in (0,7,12):
                    price = bond_price(1000,7,rate,term,f)
                    assert abs(ytm(price,1000,7,term,f)-rate) < .0001

def test_solids():
    from modules.orpheus.solids import body, _scad
    for kind in ["prism","pyramid"]:
        part = dict(kind=kind,size=[10,10,20],sides=90)
        with pytest.raises(ValueError):
            body(part)
        with pytest.raises(ValueError):
            _scad({"parts":[part]})
