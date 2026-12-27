"""Tests for the modules' deeper abilities. Each is checked against an answer known beforehand: a textbook case, a planted pattern, or a simple brute force."""
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.skills import load  # noqa: E402

TODAY = date.today()


def ask(engine, area, text):
    """Ask a module as Hestia would.

    Args:
        engine: The module, or a stand-in.
        area: Its folder.
        text: The request.

    Returns:
        dict: The response.
    """
    s = load(area)
    hit = s.match(text)
    assert hit, text
    return s.handle(engine, hit[0].intent, {"raw_query": text})


# ------------------------------------------------------------------ Mnemosyne, Athena
def test_exam_plan_beats_cramming(tmp_path):
    """The plan keeps to the days, saves some work for the end, and lifts recall well above doing nothing.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.mnemosyne.spaced_repetition import StudyStore
    st = StudyStore(str(tmp_path / "s.db"))
    for i in range(24):
        st.add_card(f"thermo_{i}", "thermodynamics")
    when = TODAY + timedelta(days=21)
    r = ask(NS(study_store=st), "mnemosyne", f"prepare me for my thermodynamics exam on {when.day} {when:%B}")
    d = r["data"]
    assert len(d["days"]) == 21 and d["after"] > 0.85 > d["before"] + 0.2 and sum(map(len, d["days"][-3:])) > 0
    assert "no study cards about history" in ask(NS(study_store=st), "mnemosyne", "prepare me for my history exam tomorrow")["response"]


def test_knowledge_map_finds_themes_and_bridges():
    """Two groups joined by one thing give two themes and that bridge."""
    from modules.mnemosyne.skills import bridges, clusters, pagerank
    a, b = ["a1", "a2", "a3", "a4"], ["b1", "b2", "b3", "b4"]
    links = [(x, y, 1.0) for g in (a, b) for i, x in enumerate(g) for y in g[i + 1:]] + [("a1", "hub", 1.0), ("hub", "b1", 1.0)]
    nodes = a + b + ["hub"]
    groups = clusters(nodes, links)
    assert len(groups) in (2, 3) and any(set(a) <= set(g) for g in groups) and any(set(b) <= set(g) for g in groups)
    assert "hub" in bridges(nodes, links) and "a2" not in bridges(nodes, links)
    rank = pagerank(nodes, links)
    assert abs(sum(rank.values()) - 1) < 1e-6 and rank["a1"] > rank["a2"]


def test_a_claim_is_supported_and_contradicted_by_its_sentences():
    """Wording, opposites, negation and figures all count, and the reply names file and page."""
    rows = [{"text": "Raising the platinum loading increased the power density of the cell. The cells were tested at 80 C.", "file_name": "lee.pdf", "page_number": 4},
            {"text": "In our cells a higher platinum loading decreased the power density, because the layer became thick.", "file_name": "rao.pdf", "page_number": 9}]
    at = NS(search_sources=lambda q, n: rows)
    r = ask(at, "athena", "check this claim against my papers: higher platinum loading increases the power density")
    assert "disagree" in r["response"] and "lee.pdf, page 4" in r["response"] and "rao.pdf, page 9" in r["response"]
    r = ask(NS(search_sources=lambda q, n: [{"text": "The peak power density reached 0.92 W/cm2 at this loading.", "file_name": "x.pdf", "page_number": 1}]), "athena", "do my papers support that the peak power density reached 1.4 W/cm2 at this loading")
    assert r["data"]["contradicts"] and not r["data"]["supports"]


def test_topics_separate_unlike_documents():
    """Fuel cell papers and cooking notes end up apart."""
    from modules.athena.skills import topics
    fuel = "membrane hydration platinum catalyst cathode oxygen humidity electrode current stack "
    cook = "onion garlic simmer butter pepper sauce tomato basil oven roast "
    docs = {f"fuel{i}": (fuel * 6 + " ".join(fuel.split()[i:i + 4]) * 3) for i in range(5)} | {f"cook{i}": (cook * 6 + " ".join(cook.split()[i:i + 4]) * 3) for i in range(4)}
    got = topics(docs, 2)
    assert {frozenset(t["documents"]) for t in got} == {frozenset(f"fuel{i}" for i in range(5)), frozenset(f"cook{i}" for i in range(4))}


# ------------------------------------------------------------------ Iris, Hermes
def test_photo_events_and_best_shots(tmp_path):
    """Two outings stay apart, and the sharp frame of a burst wins over the blurred and the dark one.

    Args:
        tmp_path: A temporary folder.
    """
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(0)
    sharp = Image.fromarray(rng.integers(40, 215, (80, 120), dtype=np.uint8)).resize((960, 640), Image.NEAREST)
    kinds = [sharp.filter(ImageFilter.GaussianBlur(9)), sharp, sharp.point(lambda v: v // 9)]
    rows = []
    for i, im in enumerate(kinds):
        im.save(tmp_path / f"{i}.png")
        rows.append({"id": i + 1, "file_path": str(tmp_path / f"{i}.png"), "file_type": "image", "date_taken": f"2026-03-01 10:00:{10 * i:02d}"})
    rows += [{"id": 10 + i, "file_path": "x.png", "file_type": "image", "date_taken": f"2026-03-01 10:{10 + 9 * i}:00", "location_name": "Goa, India"} for i in range(5)]
    rows += [{"id": 20 + i, "file_path": "x.png", "file_type": "image", "date_taken": f"2026-03-09 18:{10 + 7 * i}:00"} for i in range(6)]
    ir = NS(db=NS(get_all_files=lambda limit=0: rows))
    ev = ask(ir, "iris", "find the events in my photos")["data"]["events"]
    assert [e["photos"] for e in ev] == [6, 8] and ev[1]["places"] == ["Goa"]
    best = ask(ir, "iris", "pick the best shots")["data"]["groups"]
    assert best[0]["keep"] == 2 and set(best[0]["weaker"]) == {1, 3}


def test_meeting_brief_and_commitments():
    """The brief picks the right meeting and its mail; promises get their day, and pleasantries are ignored."""
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Kolkata")
    at = datetime.now(tz) + timedelta(days=1)
    ev = lambda t, h, d="": NS(title=t, start=(at + timedelta(hours=h)).isoformat(), end=(at + timedelta(hours=h + 1)).isoformat(), location="", description=d)     # noqa: E731
    mail = lambda i, who, s, body: NS(message_id=i, sender=who, subject=s, snippet=body, date="Fri, 25 Dec 2026 10:00:00 +0530")     # noqa: E731
    asked = []
    g = NS(is_authenticated=lambda: True, search_emails=lambda q, max_results=10: (asked.append(q), [mail("1", "Priya Rao <priya@x.com>", "Gearbox", "Could you send the tolerance sheet by Monday? See you there.")] if "in:sent" not in q else
                                                                                   [mail("2", "Me <me@x.com>", "Drawings", "I'll share the drawings by Friday. I'll be there.")])[1])
    he = NS(_google=g, _is_ready=lambda: True, _tz=tz, _events_in_window=lambda a, b: [ev("Standup", 0), ev("Gearbox review with Priya", 2, "priya@x.com")], _resolve_recipient=lambda w: None)
    r = ask(he, "hermes", "prepare me for my meeting with Priya")["response"]
    assert r.startswith("Gearbox review with Priya") and "tolerance sheet" in r and any("priya@x.com" in q for q in asked)
    d = ask(he, "hermes", "what did I promise people by email")["data"]
    assert [p["text"] for p in d["promised"]] == ["I'll share the drawings by Friday"] and d["promised"][0]["due"] and "tolerance" in d["asked"][0]["text"]


# ------------------------------------------------------------------ Chronos, Artemis
def test_the_week_plan_keeps_every_rule():
    """No overlap, nothing after its deadline, repeated things on different days, and an impossible load is admitted."""
    from modules.chronos.skills import parse_jobs, solve
    now = datetime(2026, 12, 28, 9, 0)
    jobs = parse_jobs("thesis 6 hours by Friday, gym 3 times 1 hour, important report 4 hours by Wednesday, call the bank 20 minutes", now)
    assert [(j.name, j.minutes, j.times) for j in jobs] == [("thesis", 360, 1), ("gym", 60, 3), ("report", 240, 1), ("call the bank", 30, 1)]
    slots = [(now + timedelta(days=d, hours=a), now + timedelta(days=d, hours=b)) for d in range(7) for a, b in ((0, 3), (6, 9))]
    blocks, left = solve(jobs, slots)
    assert not any(left) and all(b[1] <= c[0] for b, c in zip(blocks, blocks[1:]))
    assert all(any(s <= a and b <= e for s, e in slots) for a, b, _ in blocks) and all(b <= jobs[j].due for _, b, j in blocks if jobs[j].due)
    assert len({a.date() for a, _, j in blocks if j == 1}) == 3
    assert solve(parse_jobs("report 9 hours by Tuesday, x 1 hour", now), slots[:4])[1][0] > 0


def test_critical_path_is_right_and_dates_are_honest():
    """The longest chain decides, slack is right, and a wide estimate gives a later safe date than a likely one."""
    from modules.artemis.skills import critical, order, parse_steps
    rows = order(parse_steps("test 3 days after print and parts; design 5 days; CAD 4 days after design; parts 10 days after design; print 2 days after CAD"))
    total, start, spare = critical(rows, {r["name"]: r["likely"] for r in rows})
    assert total == 18 and start["test"] == 15 and {n for n, s in spare.items() if s < 1e-9} == {"design", "parts", "test"} and spare["CAD"] == 4
    with pytest.raises(ValueError, match="circle"):
        order(parse_steps("a 1 day after b; b 1 day after a"))
    saved = {}
    ar = NS(tracker=NS(today=lambda: date(2026, 12, 28), add_goal=lambda n, **k: saved.update({n: k})))
    r = ask(ar, "artemis", "plan project gearbox: design 5 days; CAD 3 to 9 days after design; print 2 days after CAD and save it")
    assert r["data"]["p50"] < r["data"]["p85"] and saved["gearbox"]["milestones"] == ["design", "CAD", "print"]


def test_habit_pattern_is_read_from_history(tmp_path):
    """A habit skipped on Sundays shows Sunday as the weak day.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.artemis.tracker import Habit
    today = date(2026, 12, 26)
    days = [today - timedelta(days=i) for i in range(1, 71)]
    h = Habit("read", history=[d.isoformat() for d in days if d.weekday() != 6], history_since=days[-1].isoformat(), total_completions=60)
    d = ask(NS(tracker=NS(today=lambda: today, get_habits=lambda: {"read": h})), "artemis", "analyse my read habit")["data"]["habits"][0]
    assert d["worst"] == "Sunday" and 0.75 < d["rate"] < 0.95


# ------------------------------------------------------------------ Hephaestus
def test_column_buckles_about_its_weaker_axis():
    """Euler's load for a 15 x 80 bar is that of the 15 mm side, however the sides are given."""
    from modules.hephaestus.skills import _solve
    want = math.pi ** 2 * 210e9 * 0.08 * 0.015 ** 3 / 12 / 9
    for size in ("15x80", "80x15"):
        assert _solve(f"steel column 3 m long, pinned both ends, {size} mm, 50 kN load")["euler_N"] == pytest.approx(want, rel=1e-6)


def test_rainflow_matches_the_standard():
    """The worked example of ASTM E1049."""
    from collections import Counter
    from modules.hephaestus.skills import damage, rainflow
    c = Counter()
    for r, _, n in rainflow([-2, 1, -3, 5, -1, 3, -4, 4, -2]):
        c[r] += n
    assert dict(c) == {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}
    assert damage([(2 * 100.0, 0.0, 1.0)], 400.0, 100.0)[0][0] == pytest.approx(1e-6)      # at the endurance limit: a million cycles


def test_tolerances_follow_the_textbook():
    """Stress goes with 1/h², so 2% on h gives about 4% on stress, and the wider input gets the blame."""
    from modules.hephaestus.skills import simulate
    s = simulate("cantilever beam 2 m long with 5 kN ± 10% at the tip, 50x100 mm steel", runs=400)
    y = s["rows"]["stress_Pa"]
    assert y.std() / y.mean() == pytest.approx(0.05, abs=0.006)
    r = ask(NS(), "hephaestus", "cantilever beam 2 m ± 1 mm long with 5 kN ± 10% at the tip, 50x100 mm steel")
    assert r["data"]["causes"][0][0] == "5 kN" and r["data"]["causes"][0][1] > 0.95


def test_the_lightest_shaft_is_the_first_that_holds():
    """It meets the safety factor, and the next smaller stock size doesn't."""
    from modules.hephaestus.skills import _ROUND, _solve
    b = ask(NS(), "hephaestus", "find the lightest shaft for 500 N·m torque in steel, safety factor 2")["data"]["best"][0]
    d = int(b["section"][1:].split()[0])
    less = _ROUND[_ROUND.index(d) - 1]
    assert b["safety_factor"] >= 2 > _solve(f"shaft for 500 N·m torque, Ø{less} mm diameter shaft steel")["safety_factor"]


def test_topology_keeps_the_material_and_writes_a_closed_part(tmp_path):
    """The amount is kept, the part is stiffer than an even spread, and the STL is watertight.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.hephaestus.mech.geometry import check, load as load_mesh, mass_properties
    from modules.hephaestus.skills import topology
    rho, _, full = topology(40, 20, 0.4, rounds=30)
    assert rho.mean() == pytest.approx(0.4, abs=0.01) and full > 0
    he = NS(_workshop=None, _engineering_cfg={"output_dir": str(tmp_path)}, _repo_roots=None)
    d = ask(he, "hephaestus", "topology optimise a cantilever 40x20x5 mm with 40% material")["data"]
    tris = load_mesh(Path(d["stl"]))
    tris = tris[0] if isinstance(tris, tuple) else tris
    assert mass_properties(tris)["volume"] == pytest.approx(d["kept"] * 40 * 20 * 5, rel=0.02) if "volume" in mass_properties(tris) else check(tris)
    assert 0.3 < d["stiffness"] < 1


# ------------------------------------------------------------------ Pluto, Apollo
def test_cash_flow_adds_up_and_warns():
    """With fixed spending the course is exact arithmetic; with too little money it warns with a day."""
    from modules.pluto.skills import allocate, simulate
    p = simulate(10000, 40, date(2026, 12, 26), [(1, 50000), (5, -20000)], np.full(30, 500.0), runs=50)
    assert p[0, -1] == 10000 + 2 * 50000 - 20000 - 40 * 500 or p[0, -1] == 10000 + 50000 - 20000 - 40 * 500
    parts, left = allocate(40000, 60000, [{"name": "Card", "balance": 90000, "annual_rate": 36}], [{"name": "Car", "sip": 20000, "left_years": 3}, {"name": "House", "sip": 20000, "left_years": 9}], 11)
    assert [x["name"] for x in parts] == ["safety cushion", "extra on Card", "Car", "House"] and sum(x["amount"] for x in parts) + left == pytest.approx(40000)
    assert parts[2]["amount"] == pytest.approx(parts[3]["amount"])


def test_cash_flow_from_a_real_ledger(tmp_path):
    """Bills, income and spending come from Pluto's own records.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.pluto.db import PlutoDB
    from modules.pluto.everyday import EverydayManager
    db = PlutoDB(str(tmp_path / "p.db"))
    ev = EverydayManager(db=db, currency="INR")
    db.set_setting("monthly_income", "30000")
    db.upsert_bill("Rent", 25000, 5)
    for i in range(1, 40):
        db.log_expense(400, "lunch", "Food", (TODAY - timedelta(days=i)).isoformat() + " 12:00:00")
    r = ask(NS(everyday=ev), "pluto", "show my cash flow for 60 days with 9000")
    assert r["data"]["short"] > 0.9 and "Chance of running short" in r["response"] and "1 bill" in r["response"]
    assert ask(NS(everyday=ev), "pluto", "show my cash flow for 60 days with 900000")["data"]["short"] == 0


@pytest.fixture
def apollo(tmp_path):
    """Provide Apollo with six weeks of steady sleep and running.

    Args:
        tmp_path: A temporary folder.

    Returns:
        ApolloEngine: The module.
    """
    from modules.apollo import ApolloEngine
    a = ApolloEngine(db_path=tmp_path / "a.db")
    now = datetime.now()
    for i in range(1, 43):
        at = (now - timedelta(days=i)).strftime("%Y-%m-%d 06:30:00")
        a.db.log_sleep(7.5 + 0.2 * (i % 3), "", "", logged_at=at)
        if i % 2:
            a.db.log_workout("running", 30, "", logged_at=at)
    return a


def test_readiness_and_load_move_the_right_way(apollo):
    """A bad night and a sudden jump in training lower readiness and raise the warning.

    Args:
        apollo: The module.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    apollo.db.log_sleep(7.7, "", "", logged_at=now)
    good = ask(apollo, "apollo", "how ready am I today")["data"]["score"]
    assert "steady" in ask(apollo, "apollo", "am I training too much")["response"]
    apollo.db._conn.execute("UPDATE sleep_logs SET hours=4 WHERE id=(SELECT max(id) FROM sleep_logs)")
    for i in range(6):
        apollo.db.log_workout("hard intervals", 80, "", logged_at=(datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d %H:%M:%S"))
    assert ask(apollo, "apollo", "how ready am I today")["data"]["score"] < good - 20
    assert "jumped" in ask(apollo, "apollo", "am I training too much")["response"]


def test_training_plan_grows_safely(apollo):
    """No week adds more than about 8% to the best one before, every fourth is easier, and it ends with a taper.

    Args:
        apollo: The module.
    """
    w = [x["minutes"] for x in ask(apollo, "apollo", "make me a 12 week running plan")["data"]["weeks"]]
    assert len(w) == 12 and all(b <= max(w[:i + 1]) * 1.08 + 5 for i, b in enumerate(w[1:])) and w[3] < w[2] and w[7] < w[6] and w[-1] < 0.7 * max(w)


# ------------------------------------------------------------------ Dionysus, Ares
def test_taste_and_marathon():
    """A liked genre isn't confused with a neutral one, and the marathon is the best that fits."""
    from itertools import combinations
    from modules.dionysus.skills import choose, learn
    _, eff = learn([(5, ["genre:Sci-Fi", "genre:Drama"]), (5, ["genre:Sci-Fi"]), (4.5, ["genre:Sci-Fi", "genre:Action"]), (2, ["genre:Action"]), (3, ["genre:Drama"]), (2.5, ["genre:Action", "genre:Drama"])])
    assert eff["genre:Sci-Fi"][0] > 0.5 > eff["genre:Drama"][0] and eff["genre:Action"][0] < 0
    items = [{"title": str(i), "minutes": m, "worth": w} for i, (m, w) in enumerate([(155, 8), (116, 7.9), (170, 8.3), (96, 8.3), (142, 9.3), (88, 7)])]
    best = max((c for n in range(1, 7) for c in combinations(items, n) if sum(x["minutes"] for x in c) + 15 * (n - 1) <= 360), key=lambda c: sum(x["worth"] for x in c))
    assert sum(x["worth"] for x in choose(items, 360, 15)) == pytest.approx(sum(x["worth"] for x in best))


def test_decision_mathematics():
    """Expected value, the value of information, weights, Bayes and stable outcomes, each worked out by hand."""
    d = ask(None, "ares", "value these options: launch now: 60% gain 10 lakh, 40% lose 2 lakh; wait: gain 3 lakh")["data"]
    assert {o["option"]: o["mean"] for o in d["options"]} == {"launch now": pytest.approx(520000), "wait": pytest.approx(300000)} and d["information"] == pytest.approx(200000)
    w = ask(None, "ares", "rank my priorities: a is 2 times as important as b, b is 2 times as important as c, a is 4 times as important as c")["data"]
    assert w["weights"] == {"a": pytest.approx(4 / 7), "b": pytest.approx(2 / 7), "c": pytest.approx(1 / 7)} and w["misfit"] < 1e-6
    assert "don't quite fit" in ask(None, "ares", "rank my priorities: a is 2 times as important as b, b is 2 times as important as c, c is 2 times as important as a")["response"]
    b = ask(None, "ares", "update my belief: I was 1% sure; if it is, 90% of the time, if not, 9%")["data"]
    assert b["after"] == pytest.approx(0.009 / (0.009 + 0.0891))
    g = ask(None, "ares", "game theory: I x, they l: 3, 1; I x, they r: 0, 2; I y, they l: 1, 2; I y, they r: 2, 1")["data"]
    p, q = g["mixed"][0]
    assert not g["stable"] and p == [pytest.approx(0.5), pytest.approx(0.5)] and q == [pytest.approx(0.5), pytest.approx(0.5)]
    assert "add up to 110%" in ask(None, "ares", "value these options: a: 60% gain 10, 50% lose 2; b: gain 3")["response"]


# ------------------------------------------------------------------ Metis, Orpheus
def test_deep_review_and_comparison(tmp_path):
    """A planted figure, number, phrase and claim are found, and a moved and a changed paragraph are told apart.

    Args:
        tmp_path: A temporary folder.
    """
    from modules.metis import MetisEngine
    me = MetisEngine(db_path=tmp_path / "m.db")
    para = "The stack was assembled in the laboratory and tested on three separate days by two people. "
    body = ("# Abstract\n\nThe cell reached 512 mW at full load, which is the highest value we measured in this work on small stacks for vehicles.\n\n# Methods\n\n" + para * 3 + "It is important to note that the pump ran slowly. It is important to note that the fan was off. It is important to note that air was dry.\n\n"
            "Figure 1: The test bench.\n\nFigure 2: The polarisation curve.\n\n# Results\n\nFigure 2 shows the curve, and Table 7 lists the values. This clearly proves that the design is better than all others. " + para * 2 + "The highest power was 480 mW.\n\n# Conclusion\n\n" + para * 3)
    f = tmp_path / "thesis.md"
    f.write_text(body, encoding="utf-8")
    r = ask(me, "metis", f"do a deep review of {f}")
    d = r["data"]
    assert d["unmentioned"] == ["Figure 1"] and d["missing"] == ["Table 7"] and "512" in r["response"] and "important to note that" in r["response"] and "clearly" in r["response"]
    a, b = tmp_path / "old.md", tmp_path / "new.md"
    one, two, three, four = (f"Paragraph about {x} with enough words in it to be told apart from every other one here." for x in ("pumps", "fans", "valves", "seals"))
    a.write_text("\n\n".join([one, two, three, "The flow rate was 12 litres a minute in every test that we ran."]), encoding="utf-8")
    b.write_text("\n\n".join([three, one, two, "The flow rate was 15 litres a minute in every test that we ran.", four + " And quite different words follow after it."]), encoding="utf-8")
    d = ask(me, "metis", f"compare {a} with {b}")["data"]
    assert d["moved"] == [three] and d["figures"][0][0].startswith("12") and d["figures"][0][1].startswith("15") and len(d["added"]) == 1 and not d["removed"]


def test_metre_and_rhyme():
    """Shakespeare's line is iambic pentameter, prose isn't, and rhymes go by sound, not spelling."""
    pytest.importorskip("pronouncing")
    orp = NS(db=NS(get_all=lambda n: [], get_recent=lambda t, n: []))
    d = ask(orp, "orpheus", "scan the metre of this: Shall I compare thee to a summer's day? / Thou art more lovely and more temperate / Rough winds do shake the darling buds of May")["data"]
    assert d["metre"] == "iambic" and d["feet"] == 5
    r = ask(orp, "orpheus", "what rhymes with though")["data"]["rhymes"]
    assert "snow" in r[1] and "cough" not in r[1] and "tough" not in r[1]


def test_story_arc_sees_the_climax():
    """The violent scene is the peak and a character who leaves is missed."""
    calm = "Mira walked along the quiet river and watched the slow boats drift by in the soft evening light while Tomas carried the basket home. " * 6
    loud = "Mira ran! The enemy fired. Blood. She screamed. Run! The knife broke. Death was near. They fought in the dark. " * 7
    body = "\n\n* * *\n\n".join([calm, calm, calm.replace("Tomas", "the boy"), loud, calm.replace("Tomas", "the boy")])
    orp = NS(db=NS(get_recent=lambda t, n: [{"content": body}]))
    r = ask(orp, "orpheus", "check the pacing of my last story")
    t = [p["tension"] for p in r["data"]["parts"]]
    assert len(t) == 5 and t.index(max(t)) == 3 and "Tomas isn't seen again" in r["response"]


# ------------------------------------------------------------------ Oracle
def _oracle(data):
    """The Oracle with planted daily data.

    Args:
        data: Metric -> day -> value.

    Returns:
        OracleEngine: The module.
    """
    from modules.oracle.engine import OracleEngine
    o = OracleEngine()
    o.queries = NS(ask=lambda m, n, p=None, default=None: {k: {d.isoformat(): v for d, v in x.items()} for k, x in data.items()} if n == "daily_metrics" else default)
    return o


def test_oracle_finds_what_is_there_and_little_else():
    """A planted link and a planted change are found; pure noise gives almost no findings."""
    rng = np.random.default_rng(4)
    days = [_oracle({})._today() - timedelta(days=i) for i in range(90, 0, -1)]
    sleep = dict(zip(days, rng.normal(7, 1, 90)))
    o = _oracle({"sleep": sleep, "mood": {d: float(0.6 * (sleep[d] - 7) + rng.normal(0, 0.6)) for d in days}, "steps": dict(zip(days, np.r_[rng.normal(8000, 1200, 60), rng.normal(4500, 1200, 30)]))})
    assert [f["what"] for f in ask(o, "oracle", "what drives my mood")["data"]["found"]] == ["sleep"]
    c = ask(o, "oracle", "what has changed lately")["data"]["changes"]
    assert [x["what"] for x in c] == ["steps"] and abs((date.fromisoformat(c[0]["since"]) - days[60]).days) <= 3
    false = 0
    for s in range(12):
        r = np.random.default_rng(100 + s)
        n = _oracle({k: dict(zip(days, r.normal(0, 1, 90))) for k in ("mood", "sleep", "water", "steps")})
        false += bool(ask(n, "oracle", "what drives my mood")["data"]["found"])
    assert false <= 2


def test_an_experiment_from_start_to_result():
    """Half of the days are on, one in every pair; a real effect is found, a missing one isn't, and medicine is refused."""
    from modules.oracle.skills import outcome, schedule
    o = _oracle({})
    assert "medicine" in ask(o, "oracle", "start an experiment: skipping my insulin, measure mood, for 20 days")["response"]
    plan = ask(o, "oracle", "start an experiment: no coffee after 2 pm, measure sleep, for 20 days")["data"]["schedule"]
    ds = sorted(plan)
    assert len(ds) == 20 and all(plan[a] + plan[b] == 1 for a, b in zip(ds[::2], ds[1::2]))
    assert "already have one running" in ask(o, "oracle", "start an experiment: x and y, measure mood")["response"]
    assert "leave that pair" in ask(o, "oracle", "I didn't follow my experiment today")["response"]
    p, rng = schedule(date(2026, 1, 1), 20, 1), np.random.default_rng(2)
    y = {date.fromisoformat(d) + timedelta(days=1): 7 + 0.9 * on + rng.normal(0, 0.3) for d, on in p.items()}
    r = outcome(p, [], y, 1)
    assert r["effect"] == pytest.approx(0.9, abs=0.3) and r["p"] < 0.01 and r["low"] < 0.9 < r["high"] + 0.2
    assert outcome(p, [], {d: float(rng.normal(7, 1)) for d in y}, 1)["p"] > 0.05 and outcome(p, sorted(p)[:14], y, 1) is None


# ------------------------------------------------------------------ Tethys, Charon, Aeolus
def test_diagnosis_connects_the_checks():
    """Findings are ordered, every suggested fix is a request Tethys understands, and nothing is changed."""
    from modules.tethys import TethysEngine
    from modules.tethys.catalog import CATALOG, READ, parse
    from modules.tethys.skills import findings
    out = {"events.resources": [{"memory_used": "91%", "commit_used": "88%"}], "process.list": [{"ProcessName": "chrome", "MemoryMB": 5200}, {"ProcessName": "code", "MemoryMB": 1400}],
           "startup.list": [{"Name": f"App{i}"} for i in range(17)], "thermal.show": [{"speed": "60%", "limited_to": "55%", "throttled": True}, {"zone": "a", "celsius": 97}],
           "power.plans": ["Power Scheme GUID: x  (Power saver) *"], "disks.volumes": [{"DriveLetter": "C", "Size": 5e11, "SizeRemaining": 1.5e10, "HealthStatus": "Healthy"}],
           "events.drivers": [{"source": "disk", "message": "bad block"}], "firewall.show": [{"Name": "Public", "Enabled": False}], "events.crashes": [{"message": "Faulting application name: foo.exe, version"}] * 4,
           "events.shutdown": [{"Id": 41}], "power.battery": [{"health": "48%", "cycles": 900}], "hw.problems": [{"Name": "Webcam"}], "defender.status": [{"AntivirusEnabled": True, "RealTimeProtectionEnabled": False}]}
    rows = findings(out)
    assert [f["weight"] for f in rows] == sorted((f["weight"] for f in rows), reverse=True) and len(rows) >= 12
    for f in rows:
        assert not f["fix"] or parse(f["fix"]), f["fix"]
    ran = []

    def run(script, params, **kw):
        """Answer a check.

        Args:
            script: The PowerShell.
            params: Its values.
            **kw: Options.

        Returns:
            dict: The result.
        """
        op = next(o for o in CATALOG.values() if o.script == script)
        ran.append(op)
        return {"ok": True, "output": out.get(op.id, []), "error": ""}
    te = TethysEngine(runner=NS(run=run), windows=lambda: True)
    r = ask(te, "tethys", "why is my laptop so slow")["response"]
    assert "chrome (5.1 GB)" in r and "Most likely" in r and all(o.risk == READ and not o.admin for o in ran)
    assert "isn't Windows" in ask(TethysEngine(windows=lambda: False), "tethys", "diagnose my laptop")["response"]


def test_a_drive_that_fills_up():
    """Losing 2 GB a day with 60 GB free means about a month, whatever one big clean-up did in between."""
    from modules.tethys import TethysEngine
    from modules.tethys import skills as sk
    import time
    te = TethysEngine(windows=lambda: False)
    for i in range(20, 0, -1):
        free = 60e9 + 2e9 * i + (9e9 if i == 10 else 0)
        te.store._conn.execute("INSERT INTO disk_space VALUES ('/', ?, ?, ?)", (time.time() - i * 86400, int(free), int(5e11)))
    keep = sk.measure
    sk.measure = lambda t: keep(t, lambda d: NS(free=int(60e9), total=int(5e11)))
    try:
        d = ask(te, "tethys", "when will my disk be full")["data"]["drives"][0]
    finally:
        sk.measure = keep
    assert d["free"] / -d["per_day"] == pytest.approx(30, abs=2)


def test_best_dates_and_jet_lag():
    """The dry, mild month wins and a trip already planned is avoided; the body clock moves the right way."""
    from modules.charon.info import Info
    from modules.charon.skills import shift_plan
    good = {"high": 27, "low": 18, "rain": 5, "wet": 1}
    bad = {"high": 38, "low": 29, "rain": 300, "wet": 22}
    y = TODAY.year + 1
    ch = NS(_today=lambda: TODAY, _place=lambda n: {"name": n, "timezone": {"New York": "America/New_York", "Tokyo": "Asia/Tokyo"}.get(n, "Asia/Kolkata")}, home_city="Chennai", queries=NS(ask=lambda *a, **k: None),
            info=NS(climate=lambda p: {str(m): good if m in (1, 2, 12) else bad for m in range(1, 13)}, comfort=Info.comfort), _trips=lambda: [{"name": "Pune", "starts": f"{y}-02-01", "ends": f"{y}-02-28", "status": "planned"}])
    o = ask(ch, "charon", "when should I go to Goa for 5 days between January and June")["data"]["options"]
    first = date.fromisoformat(o[0]["start"])
    assert first.month in (1, 2) and not o[0]["clash"] and o[0]["leave"] <= 3
    assert [r["moved"] for r in shift_plan(3.5, 420, 1380, 3)] == [1, 2, 3] and shift_plan(3.5, 420, 1380, 1)[0]["bed"] == 1320      # Tokyo: earlier
    assert shift_plan(-9.5, 420, 1380, 1)[0]["bed"] == (1380 + 90) % 1440                                                            # New York: later
    assert "harder direction" in ask(ch, "charon", "make me a jet lag plan for Tokyo")["response"] and "easier direction" in ask(ch, "charon", "make me a jet lag plan for New York")["response"]


@pytest.fixture
def home(monkeypatch, tmp_path):
    """Provide the stand-in house of tests/test_aeolus.py with two weeks of history.

    Args:
        monkeypatch: Pytest's patcher.
        tmp_path: A temporary folder.

    Returns:
        AeolusEngine: The module.
    """
    from modules.aeolus.bridge import HomeAssistant
    from modules.aeolus.engine import AeolusEngine
    from modules.aeolus.store import HomeStore
    from tests.test_aeolus import House
    monkeypatch.setenv("HOME_ASSISTANT_TOKEN", "good")
    h = House()
    a = AeolusEngine(HomeStore(str(tmp_path / "a.db")), [HomeAssistant("home", "http://10.0.0.5:8123", http=h)], {"my_name": "Arjun"}, lambda: h.now)
    a.now = h.now
    return a


def test_an_automation_is_tried_on_the_past(home):
    """Motion at 20:00 and at 3:00 every day: the condition keeps the nights out.

    Args:
        home: The module.
    """
    for d in range(1, 11):
        day = (home.now - timedelta(days=d)).replace(hour=0)
        for hour in (3, 20):
            t = (day + timedelta(hours=hour)).timestamp()
            home.store.add_change("home", "binary_sensor.hall", t, "off", "on")
            home.store.add_change("home", "binary_sensor.hall", t + 60, "on", "off")
    r = ask(home, "aeolus", "simulate automation: when motion is detected in the hall, turn on the hall light")
    assert len(r["data"]["runs"]) == 20 and "between midnight and 6" in r["response"]
    r = ask(home, "aeolus", "simulate automation: when motion is detected in the hall, turn on the hall light, only after 7 pm")
    assert len(r["data"]["runs"]) == 10 and r["data"]["stopped"] == 10
    assert not ask(home, "aeolus", "simulate automation: when motion is detected in the hall for 5 minutes, turn on the hall light")["data"]["runs"]
    assert not home.hubs["home"]._http.sent and not home.store.automations()


def test_a_room_is_learned_from_its_readings(home):
    """With a planted cooling law the time to a temperature comes out within a few minutes.

    Args:
        home: The module.
    """
    leak, pull, out, dt, T, on = 0.25, -4.0, 34.0, 1 / 12, 30.0, False
    t = home.now - timedelta(days=6)
    rng = np.random.default_rng(0)
    while t < home.now:
        want = t.hour in (1, 2, 14, 15, 22, 23)
        if want != on:
            home.store.add_change("home", "climate.bed", t.timestamp(), "cool" if on else "off", "cool" if want else "off")
            on = want
        home.store.add_readings("home", [("sensor.temp", T + float(rng.normal(0, 0.03)))], t.timestamp())
        T += (leak * (out - T) + pull * on) * dt
        t += timedelta(minutes=5)
    d = ask(home, "aeolus", "how long does the bedroom take to cool to 24")["data"]
    end = out + pull / leak
    assert d["minutes"] == pytest.approx(-math.log((24 - end) / (26 - end)) / leak * 60, rel=0.15) and d["leak"] == pytest.approx(leak, rel=0.15)
    assert "settles at" in ask(home, "aeolus", "how long does the bedroom take to cool to 16")["response"]


def test_standby_power_and_lights_left_on(home, monkeypatch):
    """200 watts that never stop are found, and so are lights burning in an empty house.

    Args:
        home: The module.
        monkeypatch: Pytest's patcher.
    """
    t, v = home.now - timedelta(days=15), 0.0
    while t < home.now:
        home.store.add_readings("home", [("sensor.energy", v)], t.timestamp())
        v += 0.2 + (1.0 if 18 <= t.hour < 22 else 0)
        t += timedelta(hours=1)
    for p in ("person.riya", "person.me"):
        home.store.add_change("home", p, (home.now - timedelta(days=2)).timestamp(), "home", "not_home")
        home.store.add_change("home", p, (home.now - timedelta(days=1)).timestamp(), "not_home", "home")
    d = ask(home, "aeolus", "where am I wasting electricity")["data"]
    assert d["always_on_watts"] == pytest.approx(200, abs=5) and d["left_on"]["Bed Light"] == pytest.approx(24, abs=0.5)
