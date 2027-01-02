"""The tools added from the list of 96 repositories: advanced cycles, loops, solar yield, weighted comparison, fund statements, the phone's
screen, workout files, FSRS and Zotero."""
from __future__ import annotations

import json
import math
import random
import subprocess
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace as NS

import numpy as np
import pytest

from core.skills import classify


# ------------------------------------------------------------------ cycles
def test_an_efficiency_is_never_a_temperature_or_a_ratio():
    """The pressure ratio before the word turbine was once taken for its efficiency."""
    from modules.hephaestus.power_skills import efficiency
    say = "brayton cycle pressure ratio 12 turbine inlet 1300 C"
    assert efficiency(say, "turbine", 1.0) == 1.0
    assert efficiency(say + " turbine efficiency 0.9", "turbine", 1.0) == 0.9
    assert efficiency(say + " turbine efficiency 0.9", "compressor", 1.0) == 1.0, "the turbine's isn't the compressor's"
    assert efficiency(say + " efficiency 88%", "compressor", 1.0) == pytest.approx(0.88)
    assert efficiency("85% turbine, pump 70%", "turbine", 1.0) == pytest.approx(0.85)
    assert efficiency("85% turbine, pump 70%", "pump", 1.0) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        efficiency("turbine efficiency 140%", "turbine", 1.0)


def test_brayton_answers_the_example_that_failed():
    """The ideal machine at 12:1 and 1300 °C reaches about 48%."""
    pytest.importorskip("CoolProp")
    from modules.hephaestus.power_skills import cycle
    _, d = cycle(None, "brayton cycle pressure ratio 12 turbine inlet 1300 C", {"k": "brayton"})
    assert 0.46 < d["efficiency"] < 0.50


def test_orc_keeps_the_books_and_the_pinch():
    """Energy is conserved, the second law holds, and the streams never come closer than asked."""
    P = pytest.importorskip("CoolProp.CoolProp").PropsSI
    from modules.hephaestus.plant_skills import orc_on
    r = orc_on("R245fa", "Water", 393.15, 308.15, 8.0)
    assert r["efficiency"] < 1 - 308.15 / 393.15 and 0 < r["use"] < 1
    p = max(3e5, 1.5 * P("P", "T", 393.15, "Q", 0, "Water"))
    given = P("H", "P", p, "T", 393.15, "Water") - P("H", "P", p, "T", r["t_out"], "Water")
    assert given == pytest.approx(r["flow"] * (r["h3"] - r["h2"]), rel=1e-6)
    at_boiling = P("T", "P", p, "H", P("H", "P", p, "T", 393.15, "Water") - r["flow"] * (r["h3"] - r["hf"]), "Water")
    assert at_boiling - r["t_evap"] >= 8 - 0.01 and r["t_out"] - r["t2"] >= 8 - 0.01


def test_orc_says_when_it_burns():
    """Cyclopentane is best on hot gas, and that it burns belongs to the answer."""
    pytest.importorskip("CoolProp")
    from modules.hephaestus.plant_skills import orc
    say, d = orc(None, "orc on exhaust gas 300 C", {})
    assert d["fluid"] == "cyclopentane" and "burns" in say and d["power_kw"] == pytest.approx(max(d["all"].values()), abs=1e-3)


def test_recompression_beats_the_plain_cycle_as_in_the_literature():
    """Dostal's case (550 °C, 200 bar, 32 °C) is known to reach 45 to 47% before pressure losses."""
    pytest.importorskip("CoolProp")
    from modules.hephaestus.plant_skills import best_co2
    more, plain = best_co2(823.15, 200e5), best_co2(823.15, 200e5, recompress=False)
    assert 0.44 < more["efficiency"] < 0.48 and 0.37 < plain["efficiency"] < 0.42
    for c in (more, plain):
        assert c["heat"] - c["cooler"] == pytest.approx(c["net"], rel=2e-3) and c["gap"] > 4.3


def test_the_combined_plant_adds_up():
    """A bottoming cycle can only add, and the sum stays under Carnot."""
    pytest.importorskip("CoolProp")
    from modules.hephaestus.plant_skills import combined
    say, d = combined(None, "orc behind a gas turbine 1100 C pressure ratio 10", {})
    assert d["gas"] < d["efficiency"] < 1 - 288.15 / 1373.15 and d["co2_kj_kg"] is None and "points more" in say


# ------------------------------------------------------------------ the impeller
def test_an_impeller_has_the_size_of_a_real_one_and_can_be_printed():
    """100 m³/h at 32 m and 2900 rpm is a catalogue pump with an impeller of about 170 mm; every solid is closed."""
    from collections import Counter
    from modules.hephaestus.impeller_skills import design, model
    d = design(100 / 3600, 32, 2900)
    assert 0.16 < d["d2"] < 0.18 and 0.75 < d["eta"] < 0.85 and d["head"] == pytest.approx(32, rel=1e-3) and 18 <= d["beta2"] <= 35
    assert d["power"] == pytest.approx(9810 * 100 / 3600 * 32 / d["eta"])
    parts = model(d)
    assert len(parts) == 7
    for _, _, t in parts[:3]:
        edges = Counter((tuple(a[i]), tuple(a[(i + 1) % 3])) for a in np.round(t, 6) for i in range(3))
        assert all(edges[(q, p)] == n for (p, q), n in edges.items()), "no hole"
        assert np.einsum("ij,ij->", t[:, 0], np.cross(t[:, 1], t[:, 2])) > 0, "and not inside out"
    with pytest.raises(ValueError, match="too low"):
        design(1 / 3600, 100, 1450)
    with pytest.raises(ValueError, match="axial"):
        design(1.0, 3, 1450)


# ------------------------------------------------------------------ loops
def test_gain_limits_are_the_textbook_ones():
    """1/(s(s+2)(s+4)) swings at K = 48 with √8 rad/s; 1/(s+1)³ at 8 with √3."""
    from modules.hephaestus.dynamics_skills import transfer
    from modules.hephaestus.locus_skills import crossings, stable_gains
    n, d = transfer("1/(s(s+2)(s+4))")
    assert [pytest.approx(x, abs=1e-6) for x in crossings(n, d)[-1]] == [48, math.sqrt(8)] and stable_gains(n, d)[0][1] == pytest.approx(48)
    n, d = transfer("1/(s+1)^3")
    assert crossings(n, d)[-1] == (pytest.approx(8), pytest.approx(math.sqrt(3)))
    n, d = transfer("(s+3)/(s^2-1)")
    assert stable_gains(n, d) == [(pytest.approx(1 / 3), math.inf)]


# ------------------------------------------------------------------ sun
def test_solar_year_is_plausible_and_the_back_helps(monkeypatch):
    """A cloudless Pune gives under 2,100 kWh a kWp; two-sided panels over a white roof gain more than over grass."""
    pytest.importorskip("pvlib")
    from modules.hephaestus.sun_skills import clear_year, yearly
    t = clear_year(18.52, 73.86)
    flat = yearly(t, 18.52, 73.86, 1, 18, 180)
    north = yearly(t, 18.52, 73.86, 1, 40, 0)
    assert 1600 < flat["year"] < 2100 and north["year"] < flat["year"] and len(flat["months"]) == 12
    grass, roof = (yearly(t, 18.52, 73.86, 1, 18, 180, bifacial=True, albedo=a) for a in (0.2, 0.65))
    assert 0.03 < grass["gain"] < roof["gain"] < 0.4


def test_solar_year_reads_pvgis_and_says_when_it_can_not(monkeypatch, tmp_path):
    """The service's own layout is read, and without it the answer calls itself an upper limit."""
    pytest.importorskip("pvlib")
    import pandas as pd
    from modules.hephaestus import sun_skills as s
    monkeypatch.chdir(tmp_path)
    c = s.clear_year(18.52, 73.86)
    rows = [{"time(UTC)": (w.replace(year=2005 + w.month)).strftime("%Y%m%d:%H00"), "T2m": 27, "RH": 50, "G(h)": g * 0.8, "Gb(n)": b * 0.7, "Gd(h)": d, "IR(h)": 1, "WS10m": 2, "WD10m": 1, "SP": 1} for w, g, b, d in zip(c.index, c["ghi"], c["dni"], c["dhi"])]
    seen = []
    monkeypatch.setattr(s.hub, "get", lambda name, url, params, **k: seen.append((name, params)) or {"outputs": {"tmy_hourly": rows}})
    say, d = s.solar_year(None, "pv output at 18.5234 N 73.8567 E 5 kW tilt 20", {})
    assert not d["clear_sky"] and "typical year" in say and seen[0][1]["lat"] == 18.52, "the place is rounded to about a kilometre"
    monkeypatch.setattr(s.hub, "get", lambda *a, **k: (_ for _ in ()).throw(ValueError("no internet")))
    say, e = s.solar_year(None, "pv output at 18.5 N 73.9 E 5 kW tilt 20", {})
    assert e["clear_sky"] and "upper limit" in say and e["kwh"] > d["kwh"]


# ------------------------------------------------------------------ comparing
def test_topsis_matches_a_second_calculation_and_the_answer_turns():
    """The closeness is worked out by hand here; the better-paid job with the long way loses when the way counts."""
    from modules.ares.criteria_skills import compare, topsis
    x, w, up = np.array([[12.0, 40], [15, 90], [11, 20]]), np.array([0.75, 0.25]), np.array([True, False])
    v = x / np.sqrt((x ** 2).sum(0)) * w
    best, worst = [v[:, 0].max(), v[:, 1].min()], [v[:, 0].min(), v[:, 1].max()]
    hand = [math.dist(r, worst) / (math.dist(r, worst) + math.dist(r, best)) for r in v]
    assert topsis(x, w, up) == pytest.approx(hand)
    say, d = compare(None, "compare job offers: Pune: salary 12 lakh, commute 40; Chennai: salary 15 lakh, commute 90; weights: salary 20, commute 1", {"q": "Pune: salary 12 lakh, commute 40; Chennai: salary 15 lakh, commute 90; weights: salary 20, commute 1"})
    assert d["ranking"][0] == "Chennai" and "less is better" in say and "commute" in say
    _, d = compare(None, "", {"q": "Pune: salary 12 lakh, commute 40; Chennai: salary 15 lakh, commute 90; weights: salary 1, commute 1"})
    assert d["ranking"][0] == "Pune"


def test_comparing_without_numbers_shows_how_and_bad_input_is_named():
    """Without numbers comes a line to fill in with your own criteria; a missing value is named."""
    from modules.ares.criteria_skills import compare, read
    hit = classify("I want to compare universities by fees, ranking and location")
    assert hit == "ares_compare_criteria"
    say, d = compare(None, "I want to compare universities by fees, ranking and location", {"r": "by fees, ranking and location"})
    assert d["criteria"] == ["fees", "ranking", "location"] and len(read(say.split("these: ")[1].split("\n")[0])[0]) == 2, "its own example can be read"
    with pytest.raises(ValueError, match="B has no fees"):
        compare(None, "", {"q": "A: fees 3, rank 1; B: rank 4"})


# ------------------------------------------------------------------ fund statements
def _statement():
    """A statement as the library returns it, with the things that must not be kept.

    Returns:
        SimpleNamespace: The statement.
    """
    s = lambda name, amfi, units, nav, cost: NS(scheme=name, amfi=amfi, close=units, valuation=NS(nav=nav, cost=cost, value=units * nav, date="2026-12-30"))
    return NS(parse_warnings=[], investor_info=NS(name="A Person", mobile="9999999999"), folios=[
        NS(folio="123/45", PAN="ABCDE1234F", schemes=[s("PP001-Parag Parikh Flexi Cap Fund - Direct Growth (formerly PPFAS Long Term)", "122639", 100, 80, 6000), s("Empty Fund", "111111", 0, 10, 0)]),
        NS(folio="678/90", PAN="ABCDE1234F", schemes=[s("PP001-Parag Parikh Flexi Cap Fund - Direct Growth", "122639", 50, 80, 3500)])])


def test_a_statement_is_added_once_and_without_who_you_are(tmp_path):
    """Folios of one fund are summed, a second import replaces, and nothing personal is in the database."""
    from modules.pluto.db import PlutoDB
    from modules.pluto.fund_statement import changes, holdings, save
    db = PlutoDB(str(tmp_path / "p.db"))
    funds, notes = holdings(_statement())
    assert [(f.units, f.paid, f.code) for f in funds] == [(150, 9500, "122639")] and not notes
    assert save(db, changes(db, funds)["new"]) == 1
    row = db.get_investments()[0]
    assert row["type"] == "mutual_fund" and row["quantity"] == 150 and row["buy_price"] == pytest.approx(9500 / 150, abs=1e-5)
    assert changes(db, funds)["same"] and not changes(db, funds)["new"]
    funds[0].units = 160
    save(db, changes(db, funds)["changed"])
    assert [r["quantity"] for r in db.get_investments()] == [160]
    raw = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert b"ABCDE1234F" not in raw and b"123/45" not in raw and b"A Person" not in raw


def test_a_fund_is_priced_by_its_number(monkeypatch):
    """Only the number of the fund goes out."""
    from modules.pluto import fund_statement as f
    from core import api_hub
    asked = []
    monkeypatch.setattr(api_hub, "get", lambda name, url, *a, **k: asked.append(url) or {"data": [{"date": "30-12-2026", "nav": "81.5"}]})
    assert f.latest_value("Parag Parikh Flexi Cap Fund - Direct Growth (122639)") == 81.5 and asked == ["https://api.mfapi.in/mf/122639/latest"]


def test_the_password_never_goes_through_the_chat():
    """The ability only explains; the script asks without showing."""
    from modules.pluto.statement_skills import statement
    say, _ = statement(NS(pf_manager=NS(db=NS(get_investments=lambda: []))), "import my mutual fund statement", {})
    assert "import_funds.py" in say and "Don't type the password" in say


# ------------------------------------------------------------------ the phone's screen
def test_phone_screen_names_the_next_step(monkeypatch):
    """No program, no phone, and a phone that still asks: each has its own sentence."""
    from modules.tethys import phone_screen as p
    te = NS()
    monkeypatch.setattr(p, "program", lambda n: None)
    with pytest.raises(ValueError, match="winget install"):
        p.phone_screen(te, "mirror my phone", {})
    monkeypatch.setattr(p, "program", lambda n: f"/opt/{n}")
    monkeypatch.setattr(p, "phones", lambda adb: [])
    with pytest.raises(ValueError, match="USB debugging"):
        p.phone_screen(te, "mirror my phone", {})
    monkeypatch.setattr(p, "phones", lambda adb: [("X1", "unauthorized")])
    with pytest.raises(ValueError, match="press Allow"):
        p.phone_screen(te, "mirror my phone", {})
    out = NS(stdout="List of devices attached\nR58\tdevice\n192.168.1.4:5555\tunauthorized\n")
    assert p.__dict__["phones"] and [("R58", "device"), ("192.168.1.4:5555", "unauthorized")] == _phones(out)


def _phones(out):
    """Read adb's list with the real function.

    Args:
        out: What adb printed.

    Returns:
        list: The phones.
    """
    import importlib
    from modules.tethys import phone_screen as p
    spec = importlib.util.spec_from_file_location("phone_again", p.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.phones("adb", run=lambda *a, **k: out)


def test_phone_screen_starts_once_and_stops(monkeypatch):
    """The options follow the words, a second request doesn't open a second window, and it can be ended."""
    from modules.tethys import phone_screen as p
    started = []

    class Window:
        """A program that runs until it is stopped."""
        done = None

        def poll(self):
            """Whether it ended.

            Returns:
                Optional[int]: None while it runs.
            """
            return self.done

        def terminate(self):
            """End it."""
            self.done = 0

        def wait(self, t):
            """Wait for the end.

            Args:
                t: Seconds.
            """
    monkeypatch.setattr(p, "program", lambda n: f"/opt/{n}")
    monkeypatch.setattr(p, "phones", lambda adb: [("R58", "device")])
    monkeypatch.setattr(p.subprocess, "Popen", lambda a, **k: started.append(a) or Window())
    monkeypatch.setattr(p.time, "sleep", lambda s: None)
    te = NS()
    p.phone_screen(te, "mirror my phone with the screen off", {})
    assert "--turn-screen-off" in started[0] and "already" in p.phone_screen(te, "mirror my phone", {})[0] and len(started) == 1
    assert "Closed" in p.phone_screen(te, "stop mirroring my phone", {"stop": "x"})[0]
    assert "No phone" in p.phone_screen(te, "stop mirroring my phone", {"stop": "x"})[0]


# ------------------------------------------------------------------ workouts
def _gpx(path, minutes=30, pace=300, rest=0):
    """Write a run along a straight line.

    Args:
        path: The file.
        minutes: How long.
        pace: Seconds a kilometre.
        rest: Seconds of standing in the middle.

    Returns:
        Path: The file.
    """
    t0, rows = datetime(2026, 12, 30, 1, 0, tzinfo=timezone.utc), []
    for i in range(0, minutes * 60 + 1, 5):
        lat, at = 18.5 + i / pace * 1000 / 111195.08, t0 + timedelta(seconds=i + (rest if i > minutes * 30 else 0))
        rows.append(f'<trkpt lat="{lat:.7f}" lon="73.8"><ele>{550 + i / 60:.1f}</ele><time>{at:%Y-%m-%dT%H:%M:%SZ}</time><extensions><hr>{140 + i // 300}</hr></extensions></trkpt>')
    path.write_text(f'<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><name>Morning</name><type>running</type><trkseg>{"".join(rows)}</trkseg></trk></gpx>', encoding="utf-8")
    return path


def test_a_run_is_measured_and_logged_once(tmp_path, monkeypatch):
    """Six kilometres in half an hour, the rest isn't counted, a second import adds nothing, and no place is stored."""
    from modules.apollo.db import ApolloDB
    from modules.apollo import track_skills as t
    monkeypatch.chdir(tmp_path)
    f = _gpx(tmp_path / "morning.gpx", rest=300)
    ap = NS(db=ApolloDB(str(tmp_path / "h.db")))
    say, d = t.import_workout(ap, f"import my run from {f}", {"f": str(f)})
    assert d["kind"] == "running" and d["km"] == pytest.approx(6, abs=0.02) and d["moving"] == pytest.approx(30, abs=0.3) and "stood still" in say
    assert d["best"]["1"] == pytest.approx(300, abs=3) and d["added"] and d["climb"] == pytest.approx(30, abs=3.1)
    again, e = t.import_workout(ap, f"import my run from {f}", {"f": str(f)})
    assert not e["added"] and "already" in again and len(ap.db.get_workouts(3650)) == 1
    assert "18.5" not in str(ap.db.get_workouts(3650)) and "73.8" not in str(ap.db.get_workouts(3650))


def test_odd_workout_files_are_refused(tmp_path):
    """A file that could explode, a route without times, and a broken one."""
    from modules.apollo.track_skills import read
    f = tmp_path / "a.gpx"
    f.write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><gpx>&a;</gpx>', encoding="utf-8")
    with pytest.raises(ValueError, match="ordinary"):
        read(f)
    f.write_text('<gpx><trk><trkseg><trkpt lat="1" lon="2"/></trkseg></trk></gpx>', encoding="utf-8")
    with pytest.raises(ValueError, match="no times"):
        read(f)
    f.write_text("<gpx><trk>", encoding="utf-8")
    with pytest.raises(ValueError, match="broken"):
        read(f)


def test_tcx_and_fit_are_read(tmp_path, monkeypatch):
    """A TCX file as Garmin writes it, and a FIT file through its official library."""
    from modules.apollo import track_skills as t
    rows = "".join(f"<Trackpoint><Time>2026-12-30T01:{i // 60:02d}:{i % 60:02d}Z</Time><DistanceMeters>{i * 6}</DistanceMeters><HeartRateBpm><Value>150</Value></HeartRateBpm></Trackpoint>" for i in range(0, 600, 10))
    f = tmp_path / "x.tcx"
    f.write_text(f'<TrainingCenterDatabase xmlns="http://www.garmin.com/xmlschemas/TrainingCenterDatabase/v2"><Activities><Activity Sport="Biking"><Lap><Track>{rows}</Track></Lap></Activity></Activities></TrainingCenterDatabase>', encoding="utf-8")
    kind, pts, said = t.read(f)
    r = t.figures(pts, said)
    assert kind == "cycling" and r["km"] == pytest.approx(3.54) and r["pulse"] == 150
    sdk = pytest.importorskip("garmin_fit_sdk")
    bad = tmp_path / "x.fit"
    bad.write_bytes(b"not a fit file at all")
    with pytest.raises(ValueError, match="isn't a FIT"):
        t.read(bad)
    at = datetime(2026, 12, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(sdk.Decoder, "is_fit", lambda self: True)
    monkeypatch.setattr(sdk.Decoder, "read", lambda self: ({"session_mesgs": [{"sport": "running", "total_distance": 5000.0, "total_timer_time": 1500.0}], "record_mesgs": [{"timestamp": at + timedelta(seconds=i), "distance": i * 3.3, "heart_rate": 150} for i in range(0, 1500, 5)]}, []))
    kind, pts, said = t.read(bad)
    assert kind == "running" and t.figures(pts, said)["km"] == 5 and t.figures(pts, said)["moving"] == 25


# ------------------------------------------------------------------ FSRS
def test_fsrs_equals_the_reference_library():
    """Three hundred random histories give the same days as the official package."""
    fsrs = pytest.importorskip("fsrs")
    from modules.mnemosyne.spaced_repetition import fsrs_update
    rng = random.Random(3)
    rate = {1: fsrs.Rating.Again, 3: fsrs.Rating.Hard, 4: fsrs.Rating.Good, 5: fsrs.Rating.Good}
    for _ in range(300):
        book, card, t = fsrs.Scheduler(learning_steps=(), relearning_steps=(), enable_fuzzing=False), fsrs.Card(), datetime(2026, 1, 1, tzinfo=timezone.utc)
        s = d = None
        gap = 0
        for _ in range(12):
            q = rng.choice([1, 3, 4, 4, 5])
            card, _log = book.review_card(card, rate[q], t)
            u = fsrs_update(s, d, gap, q)
            s, d = u["stability"], u["difficulty"]
            assert s == pytest.approx(card.stability, rel=1e-9) and d == pytest.approx(card.difficulty, abs=1e-9) and u["interval_days"] == (card.due - t).days
            gap = rng.choice([0, 1, 2, u["interval_days"], u["interval_days"] * 2])
            t += timedelta(days=gap)


def test_cards_from_before_keep_their_progress(tmp_path):
    """An old database gets the two columns, and a card known for 30 days isn't treated as new."""
    import sqlite3
    from modules.mnemosyne.spaced_repetition import StudyStore
    p = str(tmp_path / "m.db")
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE study_cards (fact_key TEXT PRIMARY KEY, subject TEXT, ease REAL DEFAULT 2.5, interval_days INTEGER DEFAULT 0, reps INTEGER DEFAULT 0, lapses INTEGER DEFAULT 0, due_date TEXT, last_reviewed TEXT, created_at TEXT)")
    c.execute("INSERT INTO study_cards VALUES ('entropy', 'thermo', 2.5, 30, 4, 0, '2026-12-31', '2026-12-01', '2026-09-01')")
    c.commit()
    c.close()
    s = StudyStore(p)
    r = s.review("entropy", 4, date(2026, 12, 31))
    assert r["interval_days"] > 45 and r["stability"] > 45 and r["reps"] == 5
    low = s.review("entropy", 1, date(2027, 3, 1))
    assert low["interval_days"] < 15 and low["lapses"] == 1
    StudyStore(p)                                                  # opening it again changes nothing


# ------------------------------------------------------------------ Zotero
def test_zotero_is_searched_and_closed_doors_are_explained(monkeypatch, tmp_path):
    """Entries become lines, notes are left out, and a refusal says where to tick the box."""
    from modules.athena import zotero_skills as z
    monkeypatch.chdir(tmp_path)
    asked = []

    def get(self, url, params=None, **k):
        """Zotero's answer.

        Args:
            url: The address.
            params: The query.
            **k: The rest.

        Returns:
            SimpleNamespace: The answer.
        """
        asked.append((url, params, self.trust_env))
        if params.get("format") == "bibtex":
            return NS(status_code=200, text="@article{a,\n}\n@book{b,\n}\n")
        return NS(status_code=200, json=lambda: [{"data": {"itemType": "journalArticle", "title": "Water in membranes", "date": "2019-03", "DOI": "10.1/x", "creators": [{"creatorType": "author", "lastName": n} for n in ("Rao", "Lee", "Kim")]}}, {"data": {"itemType": "note"}}])
    monkeypatch.setattr(z.requests.Session, "get", get)
    i = classify("find membrane humidity in my zotero library")
    say, d = z.zotero(None, "", {"q": "membrane humidity"})
    assert i == "athena_zotero" and d["n"] == 1 and "Rao et al. (2019) Water in membranes. doi:10.1/x" in say
    assert asked[0][0].startswith("http://127.0.0.1:23119/") and asked[0][2] is False, "never through a proxy"
    assert z.zotero(None, "", {"bib": "bibtex", "q4": "membranes"})[1]["n"] == 2
    monkeypatch.setattr(z.requests.Session, "get", lambda self, url, **k: NS(status_code=403))
    with pytest.raises(ValueError, match="Allow other applications"):
        z.zotero(None, "", {})
    monkeypatch.setattr(z.requests.Session, "get", lambda self, url, **k: (_ for _ in ()).throw(z.requests.ConnectionError()))
    with pytest.raises(ValueError, match="isn't open"):
        z.zotero(None, "", {})


# ------------------------------------------------------------------ everyday words
@pytest.mark.parametrize("said, intent", [
    ("what should I revise today", "review_study"), ("how long did I study today", "focus_stats"), ("split 12000 among 7 people for the kerala trip", "pluto_split_bill"),
    ("forecast my expenses next month", "pluto_forecast_spending"), ("check the grammar of this: he go to school", "metis_correct_text"), ("how did I use my laptop today", "tethys_app_time")])
def test_everyday_words_have_one_meaning(said, intent):
    """These reached only the language model before.

    Args:
        said: The request.
        intent: Its ability.
    """
    from core.everyday import certain
    assert certain(said)["intent"] == intent


@pytest.mark.parametrize("said, known", [
    ("back up hestia", "make an encrypted backup"), ("make a study timetable for GATE until 7 february", "make a study plan for GATE by 7 february"),
    ("make a study schedule for thermodynamics with 10 hours", "plan my study week for thermodynamics with 10 hours"), ("make me a study timetable", "plan my study week")])
def test_everyday_words_become_known_ones(said, known):
    """The other wording is one that an ability knows.

    Args:
        said: The request.
        known: The other wording.
    """
    from core.everyday import known_as
    assert known_as(said) == known and classify(known)


def test_a_bill_is_split_from_the_words_alone(tmp_path):
    """Without a language model the numbers come from the sentence.

    Args:
        tmp_path: A folder.
    """
    from modules.pluto.db import PlutoDB
    from modules.pluto.everyday import EverydayManager
    e = EverydayManager(PlutoDB(str(tmp_path / "p.db")), "₹")
    assert "1,714" in e.split_bill({"raw_query": "split 12000 among 7 people for the kerala trip"})["response"]
    assert "500" in e.split_bill({"raw_query": "split 2k between 4"})["response"]


# ------------------------------------------------------------------ opening programs
def test_any_installed_program_is_opened(monkeypatch):
    """Only eight programs were known by name; now whatever the Start menu has, and a request with more in it isn't swallowed."""
    from core import start_menu as s
    from core.everyday import certain
    monkeypatch.setattr(s, "_entries", [("WhatsApp", "5319275A.WhatsApp!App"), ("SimScale Viewer", "x!y"), ("Uninstall WhatsApp", "u")])
    ran = []
    monkeypatch.setattr(s.subprocess, "Popen", lambda a, **k: ran.append(a))
    for said in ("open whatsapp", "open calculator.", "open youtube'", "launch the simscale viewer app"):
        assert certain(said)["intent"] == "hephaestus_open_app", said
    for said in ("open the file extoller.", "open calculator and add 45 and 55", "open. watch out.", "start a timer"):
        assert (certain(said) or {}).get("intent") != "hephaestus_open_app", said
    from modules.hephaestus.engine import HephaestusEngine
    say = HephaestusEngine().handle("open_app", {"raw_query": "open whatsapp"}, {})
    assert say["response"] == "Opening WhatsApp." and ran == [["explorer.exe", "shell:AppsFolder\\5319275A.WhatsApp!App"]]


def test_pieces_of_the_format_are_no_details():
    """A small model filled the details with {"": "..."} and {"}}} {": "} {"}, and both went on to the modules."""
    from core.nlu import HestiaNLU
    clean = lambda e: HestiaNLU._normalize_entities(None, "chat", e)
    assert clean({"": "you", "}}} {": "} {"}) == {} and clean({"glasses": 2, "": "x"}) == {"glasses": 2} and clean("x") == {}


@pytest.mark.parametrize("said, known", [
    ("nudge me about the dentist at half past four", "remind me to the dentist at half past four"), ("remind me about my exam tomorrow at 9", "remind me to my exam tomorrow at 9"), ("my scale showed 71 this morning", "I weigh 71 kg this morning"),
    ("where did all my money go lately", "show me my spending report"), ("what have i got lined up", "what's on my plate today")])
def test_free_wordings_from_the_speed_test_have_a_plain_form(said, known):
    """Those that the small model placed wrongly.

    Args:
        said: The request.
        known: The other wording.
    """
    from core.everyday import known_as
    assert known_as(said) == known


def test_a_slow_light_browser_steps_aside(monkeypatch, tmp_path):
    """When most of five pages took longer than Chromium would, the next goes straight to Chromium."""
    from core import light_browser as lb
    b = lb.LightBrowser(tmp_path / "x")
    monkeypatch.setattr(lb.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    b._recent = [16.0, 15.0, 14.0, 2.0, 2.0]
    assert b._ask("https://a.example/", "1") is None and len(b._recent) == 5 and b._recent[0] == 16.0, "not even tried"
    b._recent = [2.0, 15.0, 2.0, 2.0, 2.0]
    b._ask("https://a.example/", "1")
    assert b._recent[-1] < 1


def test_formula_one_works_before_the_first_race_of_a_year(monkeypatch):
    """On 1 January "current" is a season without a race: its results aren't there, and last year's count."""
    from modules.dionysus import api_skills as a
    asked = []

    def get(name, url, *b, **k):
        """Nothing for this season.

        Args:
            name: The service.
            url: The address.
            *b: The rest.
            **k: The rest.

        Returns:
            Optional[dict]: The answer.
        """
        asked.append(url)
        if "/current/" in url:
            return None if "results" in url else {"MRData": {"StandingsTable": {"StandingsLists": []}}}
        who = {"Driver": {"givenName": "A", "familyName": "B"}, "position": "1", "points": "9", "Constructor": {"name": "C"}}
        return {"MRData": {"StandingsTable": {"StandingsLists": [{"season": "2026", "round": "24", "DriverStandings": [who]}]}} if "standings" in url else {"RaceTable": {"Races": [{"raceName": "Last GP", "date": "2026-12-06", "Results": [who]}]}}}
    monkeypatch.setattr(a.hub, "get", get)
    assert "2026 after 24 races" in a._f1("f1 standings")[0] and "Last GP" in a._f1("f1 last result")[0]


def test_a_speaker_test_that_heard_nothing_says_so():
    """The figures from a real laptop: her voice was still loading while the microphone listened."""
    from core import mic_calibration as mc
    noise = [10.0] * 90 + [81.6] * 10
    rec = mc.recommend_settings(noise, [211.6] * 60, [18.9] * 60)
    assert any("didn't hear Hestia" in n for n in rec.notes) and not rec.echo_loud
    assert not any("didn't hear Hestia" in n for n in mc.recommend_settings(noise, [2000.0] * 60, [300.0] * 60).notes)
