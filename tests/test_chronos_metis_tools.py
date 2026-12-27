"""Chronos (world clock, time-zone conversion, meeting planner, date maths, timers, stopwatch, countdowns, free
time, air quality, sunrise/sunset) and Metis (technical-writing checks, British/American spelling, verified diffs,
whole-file proofreading). Fixed clocks, fake HTTP and a fake copy editor: no network, no model, no waiting."""
from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from modules.chronos import clock as clk
from modules.chronos import sky
from modules.chronos.timers import CountdownBoard, Stopwatch, TimerBoard, say_clock, say_duration

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 19, 4, 0, tzinfo=timezone.utc)          # 09:30 IST, Saturday
TODAY = date(2026, 12, 19)


# ================================================================= clock maths
class TestPlaces:
    """Tests for places."""
    def test_cities_abbreviations_and_case(self):
        """Test cities abbreviations and case."""
        got = [(p.label, p.zone) for p in clk.find_places("time in Tokyo, New York and LA? not la la land, est.")]
        assert got == [("Tokyo", "Asia/Tokyo"), ("New York", "America/New_York"), ("LA", "America/Los_Angeles")]
        assert [p.zone for p in clk.find_places("9 am PST to IST")] == ["America/Los_Angeles", "Asia/Kolkata"]
        assert clk.find_places("Europe/Berlin")[0].zone == "Europe/Berlin"

    def test_world_time(self):
        """Test world time."""
        text = clk.world_time(clk.find_places("Tokyo and London"), NOW, IST)
        assert "Tokyo it's 1:00 PM" in text and "3 hours 30 minutes ahead" in text
        assert "London it's 4:00 AM" in text and "5 hours 30 minutes behind" in text


class TestConvert:
    """Tests for convert."""
    @pytest.mark.parametrize("q,expect", [
        ("what's 3 pm IST in London", "3:00 PM IST is 9:30 AM London (Sat 19 Dec)."),
        ("convert 9am PST to IST", "9:00 AM PST is 10:30 PM IST (Sat 19 Dec)."),        # already past there: next one
        ("what time is 6 pm New York here", "6:00 PM New York is 4:30 AM the next day your time (Sun 20 Dec)."),
        ("when it's 10 am in Tokyo what time is it for me", "10:00 AM Tokyo is 6:30 AM your time (Sun 20 Dec)."),
        ("call at 7:30 pm tomorrow in Pune, what time in Berlin", "7:30 PM Pune is 3:00 PM Berlin (Sun 20 Dec)."),
    ])
    def test_phrasings(self, q, expect):
        """Test phrasings.

        Args:
            q: The search query.
            expect: The expect.
        """
        assert clk.convert(q, NOW, IST)["text"] == expect

    def test_needs_time_and_place(self):
        """Check that it needs time and place."""
        assert clk.convert("what time is it", NOW, IST) is None
        assert clk.convert("3 pm", NOW, IST) is None


class TestMeeting:
    """Tests for meeting."""
    def test_overlap(self):
        """Test overlap."""
        r = clk.meeting_slots([("you", "Asia/Kolkata"), ("London", "Europe/London")], TODAY)
        assert r["level"] == "working hours" and r["windows"] == ["3:00 PM-6:00 PM you = 9:30 AM-12:30 PM London"]

    def test_no_working_overlap_falls_back(self):
        """Check behaviour with no working overlap falls back."""
        r = clk.meeting_slots([("you", "Asia/Kolkata"), ("London", "Europe/London"), ("NY", "America/New_York")], TODAY)
        assert r["level"].startswith("waking hours") and "8:30 AM-10:30 AM NY" in r["windows"][0]
        r = clk.meeting_slots([("you", "Asia/Kolkata"), ("LA", "America/Los_Angeles"), ("Auckland", "Pacific/Auckland")], TODAY)
        assert r["windows"]


class TestDates:
    """Tests for dates."""
    NAMED = staticmethod(lambda s: date(2027, 1, 20) if "thesis" in s.lower() else None)

    @pytest.mark.parametrize("q,expect", [
        ("how many days until 15 Jan 2027", "27 days (3 weeks 6 days) until 15 Jan 2027 (Friday 15 Jan 2027)."),
        ("how many days until christmas", "6 days until christmas (Friday 25 Dec 2026)."),
        ("how many working days until 31 Dec", "9 working days until 31 Dec (Thursday 31 Dec 2026)."),
        ("what day of the week is 15 August 2027", "15 August 2027 is a Sunday"),
        ("what's the date 45 days from today", "45 days from today is Tuesday, 02 February 2027."),
        ("100 days ago", "100 days ago was Thursday, 10 September 2026."),
        ("90 days after 1 Feb 2027", "90 days after 01 Feb 2027 is Sunday, 02 May 2027."),
        ("what date is it in 3 weeks", "In 3 weeks it will be Saturday, 09 January 2027."),
        ("is 2028 a leap year", "2028 is a leap year."),
        ("how many days in February 2027", "February 2027 has 28 days."),
        ("what week is it", "It's week 51 of 2026 (ISO)."),
        ("how many days left until my thesis defence", "32 days (4 weeks 4 days) until thesis defence"),
        ("how long ago was 3 March", "291 days (41 weeks 4 days, about 9.6 months) since Tuesday 03 Mar 2026."),
    ])
    def test_questions(self, q, expect):
        """Test questions.

        Args:
            q: The search query.
            expect: The expect.
        """
        assert clk.date_answer(q, TODAY, named=self.NAMED)["text"].startswith(expect)

    def test_between_and_age(self):
        """Test between and age."""
        assert clk.date_answer("days between 1 Jan 2026 and 19 Dec 2026", TODAY)["days"] == 352
        assert clk.date_answer("how old am I if I was born on 2 May 2003", TODAY)["age"] == [23, 7, 17]
        assert clk.age(date(2000, 1, 31), date(2000, 3, 1)) == (0, 1, 1)
        assert clk.age(date(2004, 2, 29), date(2026, 2, 28)) == (21, 11, 30)

    def test_working_days_and_holidays(self):
        """Test working days and holidays."""
        assert clk.working_days(date(2026, 12, 18), date(2026, 12, 25)) == 5
        assert clk.working_days(date(2026, 12, 18), date(2026, 12, 25), [date(2026, 12, 25)]) == 4

    def test_not_a_date_question(self):
        """Check behaviour with not a date question."""
        assert clk.date_answer("tell me a joke", TODAY) is None


class TestFreeTime:
    """Tests for free time."""
    def test_gaps(self):
        """Test gaps."""
        it = lambda h, m=0, dur=None: SimpleNamespace(when=datetime(2026, 12, 19, h, m, tzinfo=IST), all_day=False,
                                                      end=datetime(2026, 12, 19, h, m, tzinfo=IST) + timedelta(minutes=dur) if dur else None)
        items = [it(10, 0, 60), it(13, 0, 90), it(16)]
        now = datetime(2026, 12, 19, 9, 0, tzinfo=IST)
        slots = clk.free_slots(items, TODAY, IST, now, window=(9, 18), min_minutes=60)
        assert [(s.start.hour, s.start.minute, s.end.hour, s.end.minute) for s in slots] == \
            [(9, 0, 10, 0), (11, 0, 13, 0), (14, 30, 16, 0), (16, 30, 18, 0)]

    def test_starts_from_now(self):
        """Check that it starts from now."""
        now = datetime(2026, 12, 19, 15, 20, tzinfo=IST)
        slots = clk.free_slots([], TODAY, IST, now, window=(9, 18))
        assert slots[0].start == now and slots[0].end.hour == 18


# ================================================================= timers, stopwatch, countdowns
class Clock:
    """Clock."""
    def __init__(self, t=1_000_000.0):
        """Initialise the instance.

        Args:
            t (float): The t. Defaults to ``1000000.0``.
        """
        self.t = t

    def __call__(self):
        """Call the object.

        Returns:
            The result.
        """
        return self.t


class TestTimers:
    """Tests for timers."""
    def test_start_ring_and_list(self, tmp_path):
        """Check that it start ring and list.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        said, c = [], Clock()
        b = TimerBoard(tmp_path / "t.json", said.append, clock=c, arm=False)
        pasta = b.start(600, "pasta")
        b.start(1500, "")
        assert [t.label for t in b.list()] == ["pasta", "25 minutes"]
        c.t += 601
        assert [t.label for t in b.ring_due()] == ["pasta"]
        assert said == ["⏰ Time's up: your pasta timer (10 minutes) is done."]
        assert pasta.id not in {t.id for t in b.list()}

    def test_extend_pause_resume_cancel(self, tmp_path):
        """Test extend pause resume cancel.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        c = Clock()
        b = TimerBoard(tmp_path / "t.json", lambda s: None, clock=c, arm=False)
        t = b.start(600, "tea")
        b.extend(t, 300)
        assert t.left(c.t) == 900
        b.pause(t)
        c.t += 1000
        assert t.left(c.t) == 900 and b.ring_due() == []
        b.resume(t)
        assert t.left(c.t) == 900
        b.cancel(t)
        assert b.list() == []

    def test_survives_restart_and_reports_missed(self, tmp_path):
        """Check that it survives restart and reports missed.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        said, c = [], Clock()
        b = TimerBoard(tmp_path / "t.json", said.append, clock=c, arm=False)
        b.start(60, "eggs")
        b.start(3600, "laundry")
        c.t += 120
        b2 = TimerBoard(tmp_path / "t.json", said.append, clock=c, arm=False)
        assert [t.label for t in b2.list()] == ["laundry"]
        assert said == ["Your eggs timer ran out while I was off (1 minute ago)."]

    def test_real_thread_rings(self, tmp_path):
        """Test real thread rings.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        rang = threading.Event()
        b = TimerBoard(tmp_path / "t.json", lambda s: rang.set())
        b.start(0.05, "quick")
        assert rang.wait(2)
        b.close()

    def test_find(self, tmp_path):
        """Check that it find.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        b = TimerBoard(None, lambda s: None, clock=Clock(), arm=False)
        b.start(60, "pasta water")
        b.start(60, "oven")
        assert [t.label for t in b.find("the pasta timer")] == ["pasta water"]
        assert len(b.find("")) == 2

    def test_words(self):
        """Test words."""
        assert say_duration(5400) == "1 hour 30 minutes" and say_duration(75) == "1 minute 15 seconds"
        assert say_clock(83.45) == "1:23.4"


class TestStopwatchAndCountdowns:
    """Tests for stopwatch and countdowns."""
    def test_stopwatch(self):
        """Test stopwatch."""
        c = Clock(0.0)
        sw = Stopwatch(clock=c)
        sw.start()
        c.t = 10.0
        assert sw.lap() == (1, 10.0, 10.0)
        c.t = 25.0
        assert sw.lap() == (2, 15.0, 25.0)
        assert sw.stop() == 25.0
        c.t = 100.0
        assert sw.elapsed() == 25.0
        sw.reset()
        assert sw.elapsed() == 0.0

    def test_countdowns(self, tmp_path):
        """Test countdowns.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        b = CountdownBoard(tmp_path / "c.json")
        assert b.add("my Thesis Defence", date(2027, 1, 20)) == "thesis defence"
        assert CountdownBoard(tmp_path / "c.json").date_of("the thesis defence") == date(2027, 1, 20)
        assert b.match("defence") == "thesis defence" and b.match("birthday") is None
        assert b.remove("thesis defence") == "thesis defence" and b.items() == []


# ================================================================= air and sun
class TestSky:
    """Tests for sky."""
    def test_bands(self):
        """Test bands."""
        assert sky.india_band(25, 40) == "Good"
        assert sky.india_band(95, 80) == "Poor"
        assert sky.india_band(40, 380) == "Very Poor"
        assert sky.india_band(None, None) is None
        assert sky.us_band(42) == "Good" and sky.us_band(160) == "Unhealthy"

    def test_describe_air(self):
        """Test describe air."""
        now = datetime(2026, 12, 19, 9, 30, tzinfo=IST)
        hours = [f"2026-12-19T{h:02d}:00" for h in range(24)]
        pm = [120 if h < 12 else 45 if h < 18 else 150 for h in range(24)]
        data = {"current": {"pm2_5": 110.0, "pm10": 180.0, "us_aqi": 180},
                "hourly": {"time": hours, "pm2_5": pm}}
        text, info = sky.describe_air(data, "Pune", now)
        assert "Poor on India's scale" in text and "US AQI 180 (Unhealthy)" in text and "N95" in text
        assert "Cleanest in the next 18 hours: around 12 PM" in text and "worse around 6 PM" in text
        assert info["india_band"] == "Poor"
        assert "couldn't" in sky.describe_air({}, "Pune", now)[0]

    def test_describe_sun(self):
        """Test describe sun."""
        data = {"daily": {"time": ["2026-12-19", "2026-12-20"], "sunrise": ["2026-12-19T07:02", "2026-12-20T07:03"],
                          "sunset": ["2026-12-19T18:05", "2026-12-20T18:05"], "daylight_duration": [39780, 39720],
                          "uv_index_max": [6.4, 6.0]}}
        text, info = sky.describe_sun(data, "Pune", datetime(2026, 12, 19, 16, 0, tzinfo=IST))
        assert "rises at 7:02 AM and sets at 6:05 PM (11 h 3 min of daylight)" in text
        assert "Sunset is in 2 h 5 min; golden hour starts around 5:05 PM" in text and "high" in text
        late, _ = sky.describe_sun(data, "Pune", datetime(2026, 12, 19, 21, 0, tzinfo=IST))
        assert "Tomorrow's sunrise is at 7:03 AM" in late

    def test_no_platform_specific_formats(self):
        """Check behaviour with no platform specific formats."""
        src = Path(sky.__file__).read_text(encoding="utf-8") + Path(clk.__file__).read_text(encoding="utf-8")
        assert "%-I" not in src and "%-d" not in src


# ================================================================= Chronos engine
@pytest.fixture
def chronos(tmp_path):
    """Provide chronos for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The chronos.
    """
    from modules.chronos.engine import ChronosEngine
    said = []
    e = ChronosEngine(local_tz="Asia/Kolkata", notify=lambda t, **k: said.append(t), clock=lambda: NOW,
                      data_dir=str(tmp_path))
    e.said = said
    return e


def ask(e, intent, q):
    """Ask.

    Args:
        e: The exception that was raised.
        intent: Intent name.
        q: The search query.

    Returns:
        The result of ask.
    """
    return e.handle(intent, {"raw_query": q}, {})


class TestChronosEngine:
    """Tests for chronos engine."""
    def test_registered(self, chronos):
        """Test registered.

        Args:
            chronos: The Chronos time engine.
        """
        for i in ("convert_time", "meeting_planner", "date_math", "timer", "stopwatch", "countdown",
                  "find_free_time", "air_quality", "sun_times"):
            assert chronos.can_handle(i)

    def test_world_time_and_plain_time(self, chronos):
        """Check that world time and plain time.

        Args:
            chronos: The Chronos time engine.
        """
        assert "In Tokyo it's 1:00 PM" in ask(chronos, "get_time", "what time is it in Tokyo")["response"]
        assert ask(chronos, "get_time", "what time is it")["response"] == "It's 09:30 AM."
        assert ask(chronos, "get_time", "what time is it in Mumbai")["response"] == "It's 09:30 AM."   # home zone

    def test_convert_and_meeting(self, chronos):
        """Check that it convert and meeting.

        Args:
            chronos: The Chronos time engine.
        """
        assert ask(chronos, "convert_time", "what's 3 pm IST in London")["response"].startswith("3:00 PM IST is 9:30 AM London")
        r = ask(chronos, "meeting_planner", "best time for a call with London tomorrow")
        assert "Sunday 20 Dec" in r["response"] and "9:30 AM-12:30 PM London" in r["response"]
        assert ask(chronos, "meeting_planner", "best time for a call")["data"].get("needs_clarification")

    def test_countdown_feeds_date_maths(self, chronos, tmp_path):
        """Test countdown feeds date maths.

        Args:
            chronos: The Chronos time engine.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        r = ask(chronos, "countdown", "count down to my thesis defence on 20 January")
        assert "32 days" in r["response"]
        assert ask(chronos, "date_math", "how many days until my thesis defence")["data"]["days"] == 32
        assert "thesis defence: 32 days" in ask(chronos, "countdown", "show my countdowns")["response"]
        assert json.loads((tmp_path / "countdowns.json").read_text(encoding="utf-8")) == {"thesis defence": "2027-01-20"}
        assert "Removed" in ask(chronos, "countdown", "delete the thesis defence countdown")["response"]

    def test_timer_flow(self, chronos):
        """Test timer flow.

        Args:
            chronos: The Chronos time engine.
        """
        r = ask(chronos, "timer", "set a timer for 10 minutes for the pasta")
        assert r["response"] == "Timer set: pasta, 10 minutes (rings at 9:40:00 AM)."
        assert ask(chronos, "timer", "set a 25 minute timer")["response"].startswith("Timer set: 25 minutes")
        assert ask(chronos, "timer", "how long left on the pasta timer")["response"] == "pasta: 10 minutes left."
        assert "15 minutes left" in ask(chronos, "timer", "add 5 minutes to the pasta timer")["response"]
        assert ask(chronos, "timer", "cancel the timer")["data"].get("needs_clarification")      # two running
        assert ask(chronos, "timer", "cancel all timers")["data"]["cancelled"] == ["pasta", "25 min timer"]
        chronos._timers.close()

    def test_timers_restored_when_the_scheduler_starts(self, tmp_path):
        """Check that timers restored when the scheduler starts.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        from modules.chronos.engine import ChronosEngine
        said = []
        clock = [NOW]
        e = ChronosEngine(local_tz="Asia/Kolkata", notify=lambda t, **k: said.append(t), clock=lambda: clock[0],
                          data_dir=str(tmp_path))
        ask(e, "timer", "set a timer for 1 minute for the eggs")
        e._timers.close()
        clock[0] = NOW + timedelta(minutes=5)
        e2 = ChronosEngine(local_tz="Asia/Kolkata", notify=lambda t, **k: said.append(t), clock=lambda: clock[0],
                           data_dir=str(tmp_path))
        e2.start_scheduler()
        assert said and "eggs timer ran out while I was off" in said[-1]
        e2.stop_scheduler()

    def test_stopwatch(self, chronos):
        """Test stopwatch.

        Args:
            chronos: The Chronos time engine.
        """
        assert ask(chronos, "stopwatch", "start a stopwatch")["response"] == "Stopwatch running."
        assert ask(chronos, "stopwatch", "lap")["response"].startswith("Lap 1:")
        assert ask(chronos, "stopwatch", "stop the stopwatch")["response"].startswith("Stopwatch stopped at")
        assert ask(chronos, "stopwatch", "reset the stopwatch")["response"] == "Stopwatch reset."

    def test_free_time(self, chronos, monkeypatch):
        """Test free time.

        Args:
            chronos: The Chronos time engine.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from modules.chronos import agenda as agenda_mod
        busy = SimpleNamespace(when=datetime(2026, 12, 19, 13, 0, tzinfo=IST), end=datetime(2026, 12, 19, 14, 0, tzinfo=IST),
                               all_day=False)
        monkeypatch.setattr(agenda_mod, "build_agenda", lambda *a, **k: SimpleNamespace(items=[busy], notes=[]))
        r = ask(chronos, "find_free_time", "when am I free this afternoon for 2 hours")
        assert r["response"] == "Free afternoon today:\n- 2:00 PM to 5:00 PM (3 h 0 min)"
        r = ask(chronos, "find_free_time", "when am I free this afternoon for 4 hours")
        assert r["data"]["slots"] == [] and "No 240-minute gap" in r["response"]

    def test_air_and_sun_use_the_place(self, chronos, monkeypatch):
        """Check that air and sun use the place.

        Args:
            chronos: The Chronos time engine.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        seen = {}

        def fake_air(lat, lon, tz, http=None):
            """Stand-in for ``fake_air`` used by this test.

            Args:
                lat: Latitude in degrees.
                lon: Longitude in degrees.
                tz: Time zone to use.
                http: The http. Optional.

            Returns:
                The result of fake air.
            """
            seen["air"] = (round(lat, 1), round(lon, 1), tz)
            return {"current": {"pm2_5": 20.0, "pm10": 35.0, "us_aqi": 60}, "hourly": {}}
        monkeypatch.setattr(sky, "fetch_air", fake_air)
        r = ask(chronos, "air_quality", "how's the air in Delhi")
        assert "Good on India's scale" in r["response"] and seen["air"][:2] == (28.6, 77.2)
        monkeypatch.setattr(sky, "fetch_sun", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline")))
        assert "couldn't fetch sunrise" in ask(chronos, "sun_times", "when is sunset")["response"]


# ================================================================= Metis: checks
from modules.metis import checks


class TestUnits:
    """Tests for units."""
    def test_issues_and_fixes(self):
        """Test issues and fixes."""
        text = "Tested at 2kN and 10 Mpa in 25mm plates at 3.5 KW and 80 °C, 5 % slip, Figure 2A, 2.3 Kg."
        kinds = [i.message for i in checks.unit_issues(text)]
        assert any("MPa" in m for m in kinds) and any("kW" in m for m in kinds) and any("kg" in m for m in kinds)
        assert any("'2kN'" in m for m in kinds) and any("'25mm'" in m for m in kinds)
        fixed, n = checks.fix_units(text)
        assert fixed == "Tested at 2 kN and 10 MPa in 25 mm plates at 3.5 kW and 80 °C, 5 % slip, Figure 2A, 2.3 kg."
        assert n == 5

    def test_mixed_systems_and_precision(self):
        """Test mixed systems and precision."""
        msgs = [i.message for i in checks.unit_issues("At 50 psi and 3 MPa the flow was 12.345678 mm per second.")]
        assert any("imperial" in m for m in msgs) and any("8 significant figures" in m for m in msgs)
        assert not any("significant" in i.message for i in checks.unit_issues("Flow 12.35 mm in 0.0012 s"))


class TestAcronymsReferencesCitations:
    """Tests for acronyms references citations."""
    def test_acronyms(self):
        """Test acronyms."""
        t = ("The PEMFC ran well. A proton exchange membrane fuel cell (PEMFC) is efficient. SEM images showed "
             "pores. The NOTE about CO2 and H2 and Fe2O3 under IEEE rules. Section II. "
             "A gas diffusion layer (GDL) was used.")
        msgs = [i.message for i in checks.acronym_issues(t)]
        assert any(m.startswith("PEMFC is used on line 1, before") for m in msgs)
        assert any(m.startswith("SEM is never spelled out") for m in msgs)
        assert any(m.startswith("GDL is defined but never used again") for m in msgs)
        assert not any(w in " ".join(msgs) for w in ("NOTE", "CO2", "H2", "Fe2O3", "IEEE", "II "))

    def test_references(self):
        """Test references."""
        t = "As Fig. 2 and Figure 4 show, and Table 1.\nFigure 1: Layout\nFigure 2: Curve\nTable 1. Materials\n"
        msgs = [i.message for i in checks.reference_issues(t)]
        assert "Figure 4 is referred to but there's no figure 4 caption" in msgs
        assert "Figure 1 is never referred to in the text" in msgs
        assert any("'Fig.' and 'Figure' are both used" in m for m in msgs)
        assert checks.reference_issues("See Fig. 3 for details.") == []        # an excerpt with no captions: say nothing

    def test_citations(self):
        """Test citations."""
        t = "Shown in [3] and [1], [2] and (Smith, 2020).\nReferences\n[1] A.\n[2] B.\n[4] D.\n"
        msgs = [i.message for i in checks.citation_issues(t)]
        assert any("mixed" in m for m in msgs) and any("[3] appears before [1]" in m for m in msgs)
        assert any("not in the reference list: [3]" in m for m in msgs) and any("never cited: [4]" in m for m in msgs)
        assert checks.citation_issues("As shown [1], [2-4] and [5].") == []


class TestStyle:
    """Tests for style."""
    def test_style(self):
        """Test style."""
        t = ("1 Introduction\n5 samples were tested. It was very very good and quite obviously fine. We can't stop. "
             "As shown in Fig. 2 the results agree.")
        msgs = [i.message for i in checks.style_issues(t)]
        assert sum("start with a numeral" in m for m in msgs) == 1          # not the heading, not "Fig. 2 the"
        assert any("repeated word 'very'" in m for m in msgs)
        assert any("'very' ×2" in m for m in msgs) and any("contraction" in m for m in msgs)
        assert not any("contraction" in m for m in (i.message for i in checks.style_issues(t, formal=False)))

    def test_long_sentences_and_sentence_split(self):
        """Check that long sentences and sentence split."""
        assert any("long sentence" in i.message for i in checks.style_issues(" ".join(["word"] * 40) + "."))
        assert [s for _, s in checks.split_sentences("See Fig. 2 for e.g. the curve. Next one.")] == \
            ["See Fig. 2 for e.g. the curve.", "Next one."]


class TestSpelling:
    """Tests for spelling."""
    def test_to_uk_and_back(self):
        """Test to uk and back."""
        out, ch = checks.convert_spelling("We Analyzed the COLOR of aluminum centers, optimizing the modeling.", "uk")
        assert out == "We Analysed the COLOUR of aluminium centres, optimising the modelling."
        back, _ = checks.convert_spelling(out, "us")
        assert back == "We Analyzed the COLOR of aluminum centers, optimizing the modeling."

    def test_leaves_ambiguous_and_code_alone(self):
        """Check that it leaves ambiguous and code alone."""
        out, ch = checks.convert_spelling("Check the program; see color.py and https://x.org/color and `color`.", "uk")
        assert out == "Check the program; see color.py and https://x.org/color and `color`." and ch == []
        assert checks.convert_spelling("size and prize", "uk")[1] == []

    def test_mix_detected(self):
        """Test mix detected."""
        assert "mixed" in checks.spelling_issues("The colour and the color.")[0].message
        assert checks.spelling_issues("The colour and the centre.") == []

    def test_diff(self):
        """Test diff."""
        d = checks.word_diff("Teh cat sat on the the mat.", "The cat sat on the mat.")
        assert checks.format_diff(d) == "“Teh” → “The”; removed “the”"

    def test_report(self):
        """Check that it report."""
        assert checks.format_report([]).startswith("No technical-writing problems")
        r = checks.format_report(checks.technical_check("The PEMFC ran at 5kN."))
        assert "Units (1)" in r and "Acronyms (1)" in r and "fix the units" in r


# ================================================================= Metis: files and engine
docx = pytest.importorskip("docx")
from modules.metis import document as mdoc


def _make_docx(path: Path) -> Path:
    """Build a docx.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        Path: The docx.
    """
    d = docx.Document()
    d.add_heading("Results", 1)
    d.add_paragraph("In teh first test, teh stack produced 0.82 W/cm2 at 80 °C, which matched the model.")
    p = d.add_paragraph("Mixed formatting: teh ")
    p.add_run("bold part").bold = True
    p.add_run(" of teh sentence is here.")
    d.add_paragraph("At 10 MPa teh membrane held, as shown in Fig. 2 and reported in [3].")
    d.add_paragraph("REWRITE this paragraph please because it is long enough to be checked.")
    d.add_heading("References", 1)
    d.add_paragraph("[1] Smith, teh fuel cell book, 2020, with a long enough title here.")
    d.save(str(path))
    return path


def _fake_correct(text):
    """Fake correct.

    Args:
        text: The text to work on.

    Returns:
        The result of fake correct.
    """
    if text.startswith("REWRITE"):
        return "An entirely different paragraph that is far longer than the original one ever was. " * 3
    return text.replace("teh", "the").replace("10 MPa", "12 MPa")


class TestProofreader:
    """Tests for proofreader."""
    def test_safe_correction(self):
        """Test safe correction."""
        assert mdoc.safe_correction("The cell ran at 5 kN.", "The cell ran at 5 kN!") == (True, "")
        assert not mdoc.safe_correction("Ran at 5 kN [2].", "Ran at 6 kN [2].")[0]
        assert not mdoc.safe_correction("Shown in Fig. 2.", "Shown in Fig. 3.")[0]
        assert mdoc.safe_correction("same", "same") == (False, "unchanged")

    def test_docx(self, tmp_path):
        """Test docx.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        src = _make_docx(tmp_path / "chapter3.docx")
        before = src.read_bytes()
        said = []
        pr = mdoc.Proofreader(_fake_correct, said.append)
        job = pr.start(src, background=False)
        assert (job.applied, job.suggested, job.rejected, job.total) == (1, 1, 2, 4)
        assert src.read_bytes() == before                           # original untouched
        texts = [p.text for p in docx.Document(str(job.out_file)).paragraphs]
        assert texts[1].startswith("In the first test, the stack")
        assert texts[2] == "Mixed formatting: teh bold part of teh sentence is here."     # formatting kept
        assert "10 MPa teh" in texts[3]                                    # refused: would change a number
        assert "teh fuel cell book" in texts[-1]                           # reference list isn't edited
        report = job.report.read_text(encoding="utf-8")
        assert "suggested only (mixed formatting kept)" in report and "would have changed a number" in report
        assert said and "Your original is unchanged" in said[0]

    def test_markdown(self, tmp_path):
        """Test markdown.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        src = tmp_path / "notes.md"
        src.write_text("# Title\n\nThis is teh first paragraph of notes, long enough.\n\n```\nteh code stays\n```\n\nShort.\n",
                       encoding="utf-8")
        job = mdoc.Proofreader(_fake_correct).start(src, background=False)
        out = job.out_file.read_text(encoding="utf-8")
        assert "This is the first paragraph" in out and "teh code stays" in out and out.startswith("# Title")

    def test_find_path(self, tmp_path):
        """Check that it find path.

        Args:
            tmp_path: Pytest fixture giving a temporary directory.
        """
        f = tmp_path / "my chapter.docx"
        f.write_bytes(b"x")
        assert mdoc.find_path(f'proofread "{f}" please') == f.resolve()
        assert mdoc.find_path("proofread my chapter.docx", roots=(str(tmp_path),)) == f
        assert mdoc.find_path("proofread nothing.docx") is None


class _LLM:
    """LLM."""
    def generate(self, prompt, **k):
        """Generate the ``_LLM``.

        Args:
            prompt: Prompt sent to the language model.
            **k: Extra keyword arguments, passed through.

        Returns:
            The generated result.
        """
        t = prompt.split("Text:\n", 1)[1].split("\n\nRespond", 1)[0]
        return json.dumps({"corrected": _fake_correct(t), "changes": []})


@pytest.fixture
def metis(tmp_path):
    """Provide metis for the tests.

    Args:
        tmp_path: Pytest fixture giving a temporary directory.

    Returns:
        The metis.
    """
    from modules.metis.engine import MetisEngine
    return MetisEngine(db_path=tmp_path / "m.db", llm=_LLM())


class TestMetisEngine:
    """Tests for metis engine."""
    def test_registered(self, metis):
        """Test registered.

        Args:
            metis: The Metis writing engine.
        """
        for i in ("technical_check", "convert_spelling", "proofread_file"):
            assert metis.can_handle(i)

    def test_correct_shows_real_changes(self, metis):
        """Check that correct shows real changes.

        Args:
            metis: The Metis writing engine.
        """
        r = metis.handle("correct_text", {"text": "teh samples ran"}, {})
        assert r["data"]["edits"] == [{"op": "replace", "old": "teh", "new": "the"}]
        assert r["response"].count("teh") == 1                       # listed once, not twice
        assert "No errors found" in metis.handle("correct_text", {"text": "fine as is"}, {})["response"]

    def test_check_then_fix_units(self, metis):
        """Test check then fix units.

        Args:
            metis: The Metis writing engine.
        """
        r = metis.handle("technical_check", {"raw_query": "check this: The cell ran at 5kN and 10 Mpa today."}, {})
        assert "Units (2)" in r["response"]
        r = metis.handle("technical_check", {"raw_query": "fix the units"}, {})
        assert r["data"]["fixed"] == "The cell ran at 5 kN and 10 MPa today."

    def test_spelling_text_and_file(self, metis, tmp_path):
        """Test spelling text and file.

        Args:
            metis: The Metis writing engine.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        r = metis.handle("convert_spelling", {"raw_query": "convert to British English: We analyzed the color."}, {})
        assert r["data"]["converted"] == "We analysed the colour."
        r = metis.handle("convert_spelling", {"raw_query": "make it American: The colour of the centre."}, {})
        assert r["data"]["converted"] == "The color of the center."
        f = _make_docx(tmp_path / "c.docx")
        d = docx.Document(str(f))
        d.add_paragraph("We analyzed the color.")
        d.save(str(f))
        r = metis.handle("convert_spelling", {"raw_query": f"convert {f} to British spelling"}, {})
        out = Path(r["data"]["file"])
        assert out.name == "c (British spelling).docx" and "We analysed the colour." in [p.text for p in docx.Document(str(out)).paragraphs]

    def test_check_a_file(self, metis, tmp_path):
        """Test check a file.

        Args:
            metis: The Metis writing engine.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        f = _make_docx(tmp_path / "ch.docx")
        r = metis.handle("technical_check", {"raw_query": f"check {f}"}, {})
        assert r["response"].startswith("ch.docx:") and r["data"]["file"] == str(f.resolve())

    def test_proofread_file_and_status(self, metis, tmp_path):
        """Test proofread file and status.

        Args:
            metis: The Metis writing engine.
            tmp_path: Pytest fixture giving a temporary directory.
        """
        f = _make_docx(tmp_path / "chapter3.docx")
        r = metis.handle("proofread_file", {"raw_query": f"proofread {f}", "wait": True}, {})
        assert "Finished proofreading chapter3.docx" in r["response"]
        assert "Finished" in metis.handle("proofread_file", {"raw_query": "how's the proofreading going"}, {})["response"]
        assert metis.handle("proofread_file", {"raw_query": "proofread missing.docx"}, {})["data"].get("needs_clarification")

    def test_background_proofread(self, metis, tmp_path, monkeypatch):
        """Test background proofread.

        Args:
            metis: The Metis writing engine.
            tmp_path: Pytest fixture giving a temporary directory.
            monkeypatch: Pytest fixture for patching attributes and environment variables.
        """
        from core.event_bus import bus
        heard = []
        monkeypatch.setattr(bus, "emit", lambda topic, data: heard.append(data["text"]))
        f = _make_docx(tmp_path / "bg.docx")
        r = metis.handle("proofread_file", {"raw_query": f"proofread {f}"}, {})
        assert r["data"]["status"] == "started" and r["data"]["paragraphs"] == 4
        metis._proof._thread.join(10)
        assert heard and "Finished proofreading bg.docx" in heard[0]
