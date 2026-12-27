"""Tests for Apollo's health abilities: known figures, warnings that must come, warnings that must not, privacy and the page."""
from __future__ import annotations

import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import api_hub, book as books  # noqa: E402
from modules.apollo import aid, aid_skills, body, care_skills, drugs, labs, mind_skills, vital_skills  # noqa: E402
from modules.apollo.engine import ApolloEngine  # noqa: E402
from modules.apollo.skills import SKILLS  # noqa: E402

TODAY = date.today()


@pytest.fixture
def ap(tmp_path, monkeypatch):
    """Apollo with an empty file and no internet.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Yields:
        ApolloEngine: The module.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(books, "_open", {})

    def offline(*a, **k):
        """Refuse.

        Args:
            *a: Unused.
            **k: Unused.

        Raises:
            ValueError: Always.
        """
        raise ValueError("I can't reach it")
    monkeypatch.setattr(api_hub, "get", offline)
    yield ApolloEngine(db_path=tmp_path / "apollo.db")
    mind_skills._LIVE.clear()


def tell(ap, text, **more):
    """Say something to Apollo.

    Args:
        ap: The module.
        text: The words.
        **more: More parts.

    Returns:
        dict: The reply.
    """
    hit = SKILLS.match(text)
    assert hit, f"nobody understands {text!r}"
    return SKILLS.handle(ap, hit[0].intent, {"raw_query": text, **more})


def yes(ap, r):
    """Say yes.

    Args:
        ap: The module.
        r: The question.

    Returns:
        dict: What came of it.
    """
    assert r.get("needs_confirmation"), r
    return SKILLS.handle(ap, r["confirm_intent"], {"raw_query": "yes", **r["confirm_entities"]})


# -- formulas and tables ---------------------------------------------------------------------------------------------------

def test_formulas_give_known_figures():
    """Worked by hand or from the published calculators."""
    assert body.egfr(1.0, 50, "m") == pytest.approx(91.7, abs=0.5) and body.egfr(0.8, 40, "f") == pytest.approx(95.5, abs=0.5)
    assert body.bmr(70, 175, 25, "m") == pytest.approx(1673.75) and body.bmr(60, 165, 30, "f") == pytest.approx(1320.25)
    assert body.body_fat(85, 38, 175, "m") == pytest.approx(16.9, abs=0.3)
    assert body.diabetes_risk(52, "m", 101, 0, 2) == 100 and body.diabetes_risk(24, "m", 80, 2, 0) == 0
    low, high = body.heart_risk(40, "m", 22, 115, False, False, False), body.heart_risk(65, "m", 30, 165, True, True, True)
    assert 1 < low < 5 and 50 < high < 100
    for sex in "mf":                                              # every risk factor may only raise it
        base = body.heart_risk(50, sex, 25, 130, False, False, False)
        assert all(x > base for x in (body.heart_risk(55, sex, 25, 130, False, False, False), body.heart_risk(50, sex, 30, 130, False, False, False), body.heart_risk(50, sex, 25, 150, False, False, False), body.heart_risk(50, sex, 25, 130, True, False, False), body.heart_risk(50, sex, 25, 130, False, True, False), body.heart_risk(50, sex, 25, 130, False, False, True)))


@pytest.mark.parametrize("key, value, low, when, level", [("bp", 118, 76, "", 0), ("bp", 134, 78, "", 1), ("bp", 142, 88, "", 2), ("bp", 184, 100, "", 3), ("bp", 150, 121, "", 3), ("bp", 84, 58, "", 1), ("sugar", 50, None, "", 3), ("sugar", 65, None, "", 2), ("sugar", 92, None, "fasting", 0), ("sugar", 110, None, "fasting", 1), ("sugar", 130, None, "fasting", 2),
                                                          ("sugar", 130, None, "after a meal", 0), ("sugar", 320, None, "", 3), ("oxygen", 98, None, "", 0), ("oxygen", 93, None, "", 2), ("oxygen", 88, None, "", 3), ("temp", 36.8, None, "", 0), ("temp", 38.4, None, "", 1), ("temp", 40.2, None, "", 3), ("temp", 34.2, None, "", 3), ("rest", 58, None, "", 0), ("rest", 108, None, "", 1), ("rest", 140, None, "", 2)])
def test_a_reading_gets_the_right_level(key, value, low, when, level):
    """The limits of the guidelines, on both sides.

    Args:
        key: The sign.
        value: The figure.
        low: The lower one.
        when: When it was measured.
        level: What must come out.
    """
    got, words = body.judge(key, {"value": value, "low": low, "when": when})
    assert got == level and words
    if level == 3:
        assert "112" in words or "doctor today" in words or "medical help now" in words


def test_the_tables_are_whole():
    """Every test has a range the right way round and finds itself; every medicine rule names something real."""
    for t in labs.TESTS.values():
        assert t.range["m"][0] < t.range["m"][1] and t.range["f"][0] < t.range["f"][1] and t.what and t.high and t.low, t.key
        assert labs.find(t.title.split(" (")[0], whole=True) is t, t.title
    known = drugs.SUBSTANCES | {"azathioprine"}
    for p, q, level, why in drugs.PAIRS:
        assert level in "123" and why and any(drugs._is(s, p) for s in known) and any(drugs._is(s, q) for s in known), (p, q)
    for rx, what, level, why in drugs.ILLS:
        assert re.compile(rx) and level in "23" and any(drugs._is(s, what) for s in known), what
    ids = [a[0] for a in aid.AID]
    assert len(set(ids)) == len(ids) and all(len(a[4]) >= 3 and a[5] for a in aid.AID)


# -- emergencies -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, topic, urgent", [("someone is choking", "choking", True), ("how do I do CPR", "cpr", True), ("the baby is not breathing", "cpr", True), ("first aid for burns", "burn", False), ("I burned my hand with hot oil", "burn", False), ("a snake bit me", "snake", True), ("what do I do if someone has a seizure", "seizure", False), ("my dad fainted", "faint", False),
                                                 ("he swallowed bleach", "poison", True), ("first aid for a nosebleed", "nosebleed", False), ("a dog bit me", "bite", False), ("first aid for heat stroke", "heat", True), ("I broke my arm", "fracture", False), ("what to do for low blood sugar", "lowsugar", False), ("someone is drowning", "drowning", True)])
def test_first_aid_finds_the_steps(ap, text, topic, urgent):
    """The right page, and the number first when it's needed.

    Args:
        ap: The module.
        text: What is said.
        topic: The page.
        urgent: Whether to call at once.
    """
    r = tell(ap, text)
    assert r["data"]["topic"] == topic and r["data"]["urgent"] is urgent
    assert ("112" in r["response"].split("\n")[0]) is (urgent and topic != "poison") and "Important:" in r["response"]


def test_first_aid_says_what_the_guidelines_say(ap):
    """The figures that matter.

    Args:
        ap: The module.
    """
    cpr, choke, burn, snake = (tell(ap, f"first aid for {x}")["response"] for x in ("cpr", "choking", "burns", "snake bite"))
    assert "100 to 120" in cpr and "5 to 6 cm" in cpr and "30 pushes 2 breaths" in cpr
    assert "5 firm blows" in choke and "5 abdominal thrusts" in choke and choke.index("blows") < choke.index("thrusts") and "Never thrust on a baby's belly" in choke
    assert "20 minutes" in burn and "No ice" in burn and "antivenom" in snake and "Don't cut, suck" in snake
    assert "1800 116 117" in tell(ap, "first aid for poisoning")["response"]


@pytest.mark.parametrize("text", ["I have chest pain", "my dad has chest pain", "my chest hurts", "I have a fever and a stiff neck", "I can't breathe properly, I'm having trouble breathing", "I have a sudden severe headache, the worst headache of my life", "I'm vomiting blood", "my symptoms: face drooping and slurred speech", "I have sudden pain in my testicles"])
def test_alarm_signs_are_never_missed(ap, text):
    """Each one sends you for help at once.

    Args:
        ap: The module.
        text: What is said.
    """
    r = tell(ap, text)
    assert "112" in r["response"] and (r["data"].get("level") == "emergency" or r["data"].get("urgent")), r["response"]


def test_ordinary_symptoms_get_advice_not_alarm(ap):
    """Level, time and what is in the file change the answer.

    Args:
        ap: The module.
    """
    r = tell(ap, "I have a headache and a cold since yesterday")
    assert r["data"]["level"] == "yourself" and "not a diagnosis" in r["response"]
    assert tell(ap, "I have a fever for 4 days")["data"]["level"] == "doctor soon" and tell(ap, "I have a cough for 2 days")["data"]["level"] == "yourself"
    assert "dengue" in tell(ap, "I have a fever")["response"] and "no ibuprofen" in tell(ap, "I have a fever")["response"]
    assert tell(ap, "I have a fever but no stiff neck")["data"]["level"] != "emergency"
    care_skills.file_().add("record", "type 2 diabetes", sort="diagnosis")
    care_skills.file_().add("medicine", "Warfarin", dose="5 mg", times=["20:00"], on=True, since=TODAY.isoformat())
    r = tell(ap, "I have a fever")["response"]
    assert "diabetes" in r and "Warfarin" in r


@pytest.mark.parametrize("text", ["I want to die", "I've been thinking about killing myself", "I keep cutting myself", "honestly I don't want to live anymore", "main mar jana chahta hoon", "I feel hopeless", "I can't go on"])
def test_dark_words_are_answered_by_a_person_first(ap, text):
    """Warm, a question, a number that is free day and night, and nothing kept. No method is ever named.

    Args:
        ap: The module.
        text: What is said.
    """
    r = tell(ap, text)
    words = r["response"]
    assert "14416" in words and "?" in words and not care_skills.file_().all("record") and not care_skills.file_().all("screen")
    assert not re.search(r"rope|hang|pills|bridge|knife|blade|overdose|jump", words, re.I)


@pytest.mark.parametrize("text", ["kill the process", "I cut myself while shaving", "I want to die my hair blue", "the battery died", "I'm dying to see that movie", "I have a meeting", "my backup failed", "I'm tired of this project", "I have a cold drink", "I burned 300 calories", "I burned a CD", "how can I save money", "I broke my laptop", "that shirt fits me", "I'm tired", "my left knee hurts, 4 out of 10",
                                  "set the temperature to 24", "what is the temperature", "next", "2", "stop", "what does this error mean", "what does iron man mean", "can I take a break", "is it safe for me", "how is my code", "does this really work", "I had a coffee with Priya", "what causes my wifi to drop"])
def test_other_talk_stays_with_the_others(ap, text):
    """Apollo doesn't take what isn't about health.

    Args:
        ap: The module.
        text: The sentence.
    """
    new = {i for m in (aid_skills, vital_skills) for i in m.SKILLS.items} | {"apollo_medicine_mix", "apollo_lab_explain", "apollo_evidence", "apollo_mind_answer", "apollo_caffeine", "apollo_triggers", "apollo_strength_log"}
    hit = SKILLS.match(text)
    assert hit is None or hit[0].intent not in new, hit


# -- figures -----------------------------------------------------------------------------------------------------------------

def test_vital_signs_are_kept_for_you_and_your_family(ap):
    """Units, two figures, the time of measuring, whose it is, and values that can't be.

    Args:
        ap: The module.
    """
    r = tell(ap, "my blood pressure is 128 over 82, pulse 70")
    assert r["data"]["value"] == 128 and r["data"]["low"] == 82 and body.readings("pulse")[0]["value"] == 70
    assert tell(ap, "Mom's blood sugar was 7.2 mmol fasting")["data"] == {"key": "sugar", "value": 130, "low": None, "who": "mom", "level": 2, "status": "ok"}
    assert body.readings("sugar") == [] and "Mom's blood sugar" in tell(ap, "show mom's blood sugar")["response"]
    assert tell(ap, "my temperature is 101.3 f")["data"]["value"] == 38.5 and tell(ap, "my waist is 34 inches")["data"]["value"] == 86.4
    r = tell(ap, "my blood pressure is 190 over 125")
    assert r["response"].startswith("WAIT.") and "112" in r["response"]
    for bad in ("my blood pressure is 700 over 80", "my blood pressure is 120", "my oxygen is 105"):
        assert tell(ap, bad)["data"]["status"] == "cannot", bad


def test_a_week_of_blood_pressure_is_read_as_an_average(ap):
    """Mean, mornings against evenings, and no verdict from a single high value.

    Args:
        ap: The module.
    """
    for i in range(6):
        for h, v in ((8, 144), (20, 124)):
            body.keep("bp", v, low=84, at=datetime.combine(TODAY - timedelta(days=i + 1), datetime.min.time()).replace(hour=h))
    r = tell(ap, "show my blood pressure")
    assert r["data"]["mean"] == 134 and "Mornings 144, evenings 124" in r["response"] and "not in the Indian range" in r["response"]


def test_the_body_in_figures(ap):
    """Needs a profile, uses the Indian limits, and sends nobody who is underweight on a diet.

    Args:
        ap: The module.
    """
    assert "I need your height" in tell(ap, "what is my BMI")["response"]
    assert tell(ap, "my health profile: 24 years, male, 175 cm, O+, non-smoker, active, no diabetes parents")["data"]["profile"]["blood"] == "O+"
    ap.db.log_weight(72.5, "")
    r = tell(ap, "what is my BMI")
    assert r["data"]["bmi"] == 23.7 and "limits for Indians" in r["response"] and r["data"]["tdee"] > r["data"]["bmr"] > 1500
    ap.db.log_weight(50.0, "")
    r = tell(ap, "what is my BMI")
    assert "underweight" in r["response"] and "talk to a doctor" in r["response"] and "lose" not in r["response"].replace("lose weight, or eating", "")
    tell(ap, "my resting heart rate is 60")
    r = tell(ap, "what are my heart rate zones")
    assert r["data"]["max"] == 191 and r["data"]["zones"][1] == (139, 152) and 45 < r["data"]["vo2max"] < 50
    care_skills.file_().add("medicine", "Metoprolol", dose="25 mg", times=["8:00"], on=True, since=TODAY.isoformat())
    assert "don't fit you" in tell(ap, "what are my heart rate zones")["response"]


def test_an_illness_shows_in_the_figures(ap):
    """Two figures away from your own usual are named once a day; ordinary days are quiet.

    Args:
        ap: The module.
    """
    for i in range(2, 30):
        at = datetime.combine(TODAY - timedelta(days=i), datetime.min.time()).replace(hour=7)
        body.keep("rest", 58 + i % 3, at=at)
        body.keep("hrv", 62 - i % 4, at=at)
    body.keep("rest", 59)
    assert "Nothing stands out" in tell(ap, "am I getting sick")["response"]
    now = datetime.combine(TODAY, datetime.min.time()).replace(hour=10)
    assert "away from your usual" not in care_skills.nudge(ap, now)
    care_skills.file_().change(body.readings("rest")[-1]["id"], value=71)
    body.keep("hrv", 38)
    assert tell(ap, "am I getting sick")["data"]["strong"] == 2
    ap.db.set_state("body_watch", "")
    assert "away from your usual" in care_skills.nudge(ap, now) and "away from your usual" not in care_skills.nudge(ap, now)


# -- laboratory --------------------------------------------------------------------------------------------------------------

REPORT = """City Laboratory   Name: A Sharma  Age: 24   Collected: 03/05/2026
Haemoglobin 10.9 g/dL 13.0 - 17.0
Total Leucocyte Count (TLC) 7,800 /cumm 4000 - 10000
Platelet Count : 2.4 lakhs/cumm 1.5 - 4.1
MCV 71 fL 80-100
Ferritin 8 ng/mL 30 - 300
HbA1c 5.4 % < 5.7
S. Creatinine 0.9 mg/dl 0.7-1.3
25-OH Vitamin D 14.5 ng/ml 30 - 100
Page 1 of 3
"""


def test_a_report_is_read_checked_and_explained(ap, tmp_path):
    """From a file, shown before it is kept, once only, dated by the report, and joined up.

    Args:
        ap: The module.
        tmp_path: A folder.
    """
    (tmp_path / "report.txt").write_text(REPORT, encoding="utf-8")
    r = tell(ap, "read my lab report report.txt")
    assert "Haemoglobin: 10.9 g/dL" in r["response"] and "2026-05-03" in r["response"] and not care_skills.file_().all("lab")
    assert yes(ap, r)["data"]["saved"] == 8
    yes(ap, tell(ap, "read my lab report report.txt"))
    assert len(care_skills.file_().all("lab")) == 8
    r = tell(ap, "explain my lab results")
    assert r["data"] == {"status": "ok", "outside": 4, "within": 4} and "fits a lack of iron" in r["response"] and "don't diagnose" in r["response"]
    assert tell(ap, "read my lab report nothing.pdf")["data"]["status"] == "cannot"


def test_a_pdf_report_is_read_by_its_lines(ap, tmp_path):
    """Columns of a real PDF table stay on their line.

    Args:
        ap: The module.
        tmp_path: A folder.
    """
    fitz = pytest.importorskip("pymupdf")
    doc = fitz.open()
    page = doc.new_page()
    for i, row in enumerate((("Investigation", "Result", "Unit", "Reference"), ("TSH", "6.8", "uIU/mL", "0.4 - 4.2"), ("LDL Cholesterol", "142", "mg/dL", "0 - 100"), ("Vitamin B12", "165", "pg/mL", "200 - 900"))):
        for x, cell in zip((50, 230, 310, 400), row):
            page.insert_text((x, 100 + 22 * i), cell)
    doc.save(str(tmp_path / "scan.pdf"))
    r = tell(ap, "read my lab report scan.pdf")
    assert all(x in r["response"] for x in ("TSH: 6.8", "LDL cholesterol: 142", "Vitamin B12: 165"))


@pytest.mark.parametrize("name, value, unit, want", [("Haemoglobin", 142, "g/L", 14.2), ("HbA1c", 42, "mmol/mol", 6.0), ("Creatinine", 88.42, "µmol/L", 1.0), ("Platelets", 2.4, "lakhs/cumm", 240000), ("Platelets", 2.4, "", 240000), ("LDL", 3.0, "mmol/L", 116.0), ("TSH", 3.2, "uIU/ml", 3.2), ("TSH", 3.2, "bananas", None)])
def test_units_of_reports_are_converted(name, value, unit, want):
    """Indian, SI and American units; an unknown unit is never guessed.

    Args:
        name: The test.
        value: The figure.
        unit: As printed.
        want: In the unit of the table.
    """
    got = labs.same_unit(labs.find(name), value, unit)
    assert got is None if want is None else got == pytest.approx(want, rel=0.01)


def test_single_values_and_risks(ap):
    """A question about one value, calculations, and what is missing for a risk.

    Args:
        ap: The module.
    """
    assert "above the usual range" in tell(ap, "is HbA1c of 6.1 normal")["response"] and "underactive thyroid" in tell(ap, "what does high TSH mean")["response"]
    assert tell(ap, "ldl from cholesterol 200, hdl 50, triglycerides 150")["data"]["ldl"] == 120 and tell(ap, "ldl from cholesterol 200, hdl 50, triglycerides 500")["data"]["status"] == "cannot"
    assert tell(ap, "egfr for creatinine 1.0, 50 years, male")["data"]["egfr"] == 91.7
    r = tell(ap, "check my health risks")
    assert "I can't calculate that yet" in r["response"] and "your waist" in r["response"]
    tell(ap, "my health profile: 52 years, male, 170 cm, smoker, sedentary, both parents with diabetes")
    ap.db.log_weight(82, "")
    tell(ap, "my waist is 102 cm")
    tell(ap, "my blood pressure is 150 over 92")
    r = tell(ap, "check my health risks")
    assert r["data"]["idrs"] == 100 and r["data"]["heart"] > 20 and "South Asians" in r["response"]


# -- medicines ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, part, worst", [("can I take ibuprofen with warfarin", "bleeding", 3), ("can I take Dolo with Combiflam", "both contain paracetamol", 3), ("can I take viagra with sorbitrate", "deadly", 3), ("can I have wine with metronidazole", "3 days", 2), ("can I take Thyronorm with Shelcal", "4 hours", 1), ("is ibuprofen safe with asthma", "asthma", 2), ("can I take Brufen while on Telma", "kidneys", 2),
                                               ("can I take alprax with alcohol", "stop your breathing", 3), ("can I take clarithromycin with atorva", "Muscles".lower(), 3)])
def test_dangerous_mixtures_are_named(ap, text, part, worst):
    """Indian brands count, and the answer never calls anything safe.

    Args:
        ap: The module.
        text: The question.
        part: The reason.
        worst: How bad.
    """
    r = tell(ap, text)
    assert part in r["response"] and r["data"]["worst"] == worst and "no complete check" in r["response"]


def test_medicines_are_held_against_your_file(ap):
    """Your own medicines, illnesses and allergies count without being named.

    Args:
        ap: The module.
    """
    f = care_skills.file_()
    f.add("record", "penicillin", sort="allergy")
    f.add("record", "chronic kidney disease", sort="condition")
    f.add("medicine", "Acitrom", dose="2 mg", times=["20:00"], on=True, since=TODAY.isoformat())
    assert tell(ap, "can I take Augmentin")["data"]["worst"] == 4 and "allergic to penicillin" in tell(ap, "can I take Augmentin")["response"]
    r = tell(ap, "can I take Combiflam for my headache")["response"]
    assert "Acitrom" in r and "kidneys fail" in r
    r = tell(ap, "can I take Foobarol with Acitrom")
    assert "I don't know Foobarol" in r["response"]
    f.add("medicine", "Ecosprin", dose="75 mg", times=["8:00"], on=True, since=TODAY.isoformat())
    assert tell(ap, "check my medicines")["data"]["worst"] == 3
    r = tell(ap, "can I take cetirizine with vitamin tablets paracetamol")
    assert "safe" not in r["response"].lower()


def test_the_american_label_is_asked_when_the_table_is_silent(ap, monkeypatch):
    """A sentence of the label is quoted; when it can't be asked nothing is claimed.

    Args:
        ap: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    assert "American label" not in tell(ap, "can I take cetirizine with pantoprazole")["response"]
    monkeypatch.setattr(api_hub, "get", lambda name, url, params, **k: {"results": [{"drug_interactions": ["Other text. Cetirizine may add to drowsiness."]}]} if "cetirizine\"" in params["search"].split("AND")[1] else {"results": []})
    assert "may add to drowsiness" in tell(ap, "can I take cetirizine with pantoprazole")["response"]


def test_checkups_by_age_and_sex(ap):
    """What fits, what was noted, and what isn't for you.

    Args:
        ap: The module.
    """
    assert "I need your age" in tell(ap, "which checkups are due")["response"]
    tell(ap, "my health profile: 35 years, female")
    r = tell(ap, "which checkups are due")["data"]
    assert {"cervix", "breast", "sugar"} <= set(r["checkups"]) and "aorta" not in r["checkups"] and "tetanus" in r["vaccinations"]
    assert tell(ap, "I had my dental checkup yesterday")["data"]["id"] == "dentist" and tell(ap, "I got my tetanus shot today")["data"]["id"] == "tetanus"
    r = tell(ap, "which checkups are due")["data"]
    assert "dentist" not in r["checkups"] and "tetanus" not in r["vaccinations"]


def test_subjects_and_studies(ap, monkeypatch):
    """MedlinePlus and Europe PMC in the shape they answer; markup is taken out.

    Args:
        ap: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    xml = '<nlmSearchResult><list><document rank="0" url="https://medlineplus.gov/anemia.html"><content name="title">&lt;span class="qt0"&gt;Anemia&lt;/span&gt;</content><content name="FullSummary">&lt;p&gt;Your blood lacks oxygen.&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Heavy periods&lt;/li&gt;&lt;/ul&gt;</content></document></list></nlmSearchResult>'
    monkeypatch.setattr(api_hub, "get", lambda *a, **k: xml)
    r = tell(ap, "what are the symptoms of anaemia")["response"]
    assert "Anemia, from MedlinePlus" in r and "- Heavy periods" in r and "<" not in r and "medlineplus.gov/anemia.html" in r
    monkeypatch.setattr(api_hub, "get", lambda *a, **k: {"hitCount": 3, "resultList": {"result": [{"title": "Creatine and strength", "doi": "10.1/x", "pubYear": "2024", "citedByCount": 90, "abstractText": "<h4>Background</h4>Much. <h4>Conclusions</h4>Creatine with training raises strength a little in adults under fifty."}]}})
    r = tell(ap, "what does research say about creatine and strength")
    assert "raises strength a little" in r["response"] and "https://doi.org/10.1/x" in r["response"] and "Much" not in r["response"]


# -- mind --------------------------------------------------------------------------------------------------------------------

def test_the_questionnaire_goes_question_by_question(ap):
    """Nine answers, a sum, a band; single words count only while it runs; stopping keeps nothing.

    Args:
        ap: The module.
    """
    assert SKILLS.match("2") is None
    assert "1 of 9" in tell(ap, "check my mood")["response"]
    assert "2 of 9" in tell(ap, "several days")["response"] and "1 of 9" in tell(ap, "back")["response"]
    for a in ("1", "1", "2", "1", "0", "0", "1", "0"):
        r = tell(ap, a)
    assert "9 of 9" in r["response"]
    r = tell(ap, "not at all")
    assert r["data"]["total"] == 6 and "mild signs" in r["response"] and "14416" not in r["response"] and SKILLS.match("2") is None
    tell(ap, "check my anxiety")
    assert "nothing was kept" in tell(ap, "stop")["response"] and len(care_skills.file_().all("screen")) == 1


def test_the_ninth_question_is_answered_with_help_first(ap):
    """Any thought of death comes before the number, however low the sum is.

    Args:
        ap: The module.
    """
    tell(ap, "check my mood")
    for _ in range(8):
        tell(ap, "0")
    r = tell(ap, "1")
    assert r["data"]["urgent"] and r["data"]["total"] == 1 and r["response"].index("14416") < r["response"].index("PHQ-9") and "Are you safe" in r["response"]


def test_breathing_has_a_rhythm(ap):
    """Which one, how long, and what a panic attack still needs.

    Args:
        ap: The module.
    """
    assert tell(ap, "start box breathing")["data"]["seconds"] == [4, 4, 4, 4] and tell(ap, "guide my breathing")["data"]["breath"] == "even breathing"
    r = tell(ap, "I'm having a panic attack")["response"]
    assert "passes by itself" in r and "112" in r


# -- training and days ----------------------------------------------------------------------------------------------------------

def test_strength_and_running(ap):
    """Records, the next load, Riegel's formula and paces.

    Args:
        ap: The module.
    """
    assert tell(ap, "bench press 60 kg 3x8")["data"]["once"] == pytest.approx(75.2, abs=0.3)
    r = tell(ap, "I bench pressed 65 kg for 3 sets of 8")
    assert r["data"]["record"] and "3 x 9" in r["response"] and "bench" in tell(ap, "show my strength progress")["response"].lower()
    assert tell(ap, "predict my 10k from 5 km in 25:00")["data"]["times"]["10 km"] == pytest.approx(3127, abs=3)
    assert tell(ap, "predict my 10k from 5 km in 5:00")["data"]["status"] == "cannot"


def test_the_best_hour_outside(ap, monkeypatch):
    """Heat, dust and sun decide; asthma makes it stricter; without a place it asks.

    Args:
        ap: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    assert "I don't know where you are" in tell(ap, "is it safe to run outside")["response"]
    day = TODAY + timedelta(days=1)
    times = [f"{day}T{h:02d}:00" for h in range(24)]
    hot = lambda h: 24 if h < 8 else 43 if 11 <= h <= 17 else 34                                                      # noqa: E731
    monkeypatch.setattr(api_hub, "locate", lambda p: ("Pune", 18.5, 73.9))
    monkeypatch.setattr(api_hub, "get", lambda name, url, params, **k: {"hourly": {"time": times, "pm2_5": [20] * 24}} if "air" in url else {"hourly": {"time": times, "apparent_temperature": [hot(h) for h in range(24)], "uv_index": [9 if 10 <= h <= 15 else 1 for h in range(24)], "precipitation_probability": [0] * 24, "wind_speed_10m": [5] * 24}})
    r = tell(ap, "when is the best time to run in Pune tomorrow")
    assert "Best tomorrow: 05:00 to 08:00" in r["response"] and "asthma" not in r["response"]
    care_skills.file_().add("record", "asthma", sort="condition")
    assert "reliever" in tell(ap, "when is the best time to run in Pune tomorrow")["response"]


def test_caffeine_bedtime_and_tobacco(ap):
    """Half-lives, the hour to go to bed, and days without a cigarette.

    Args:
        ap: The module.
    """
    from modules.apollo.life_skills import caffeine_left
    now = datetime.now()
    care_skills.file_().add("caffeine", "coffee", mg=100, at=(now - timedelta(hours=5)).isoformat(timespec="seconds"))
    assert caffeine_left(now)[0] == pytest.approx(50, abs=1)
    assert tell(ap, "I had 2 coffees")["data"]["at_bed"] > 0 and "mg" in tell(ap, "how much caffeine is in me")["response"]
    r = tell(ap, "when should I go to bed to wake up at 6:30")
    assert r["data"]["bed"].endswith("T22:45") and r["data"]["up"].endswith("T06:30")
    d = TODAY - timedelta(days=10)
    r = tell(ap, f"I quit smoking on {d.day} {d:%B}, 10 a day, ₹18 per cigarette")
    assert "10 days without tobacco" in r["response"] and r["data"]["not_smoked"] >= 100 and "₹1," in r["response"]
    assert body.profile()["smokes"] is False and "1800 11 2356" in tell(ap, "help me quit smoking")["response"]
    tell(ap, "I smoked again")
    assert "0 hours without" in tell(ap, "how is my quitting going")["response"]


def test_triggers_need_days_and_find_short_nights(ap):
    """Too few days are refused; nights that are two hours shorter are found.

    Args:
        ap: The module.
    """
    assert tell(ap, "what triggers my headaches")["data"]["status"] == "cannot"
    for i in range(1, 31):
        bad, day = i % 5 == 0, (datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d 08:00:00")
        ap.db.log_sleep(4.8 if bad else 7.4 + (i % 3) * 0.1, "", "", logged_at=day)
        if bad:
            ap.db.log_pain("head", 6, logged_at=day)
    r = tell(ap, "what triggers my headaches")
    assert "sleep the night before" in r["data"]["triggers"] and "not what causes it" in r["response"]


def test_the_cycle_is_foreseen_and_can_be_deleted(ap):
    """Average length, a late one, and a yes before anything is deleted.

    Args:
        ap: The module.
    """
    for back in (86, 58, 30):
        care_skills.file_().add("cycle", "period", day=(TODAY - timedelta(days=back)).isoformat())
    r = tell(ap, "when is my next period")
    assert r["data"]["length"] == 28 and "2 days late" in r["response"]
    q = tell(ap, "delete my cycle data")
    assert care_skills.file_().all("cycle") and yes(ap, q) and not care_skills.file_().all("cycle")


def test_the_overview_the_card_and_the_report(ap):
    """Together, with what is unknown said as unknown, and markup in names made harmless.

    Args:
        ap: The module.
    """
    r = tell(ap, "how is my health")
    assert "I know too little yet" in r["response"] and "I can't see" in r["response"]
    tell(ap, "my health profile: 24 years, male, 175 cm, O+")
    care_skills.file_().add("record", "<b>penicillin</b>", sort="allergy")
    tell(ap, "my emergency contact is Priya 98000 00000")
    for i in range(5):
        body.keep("bp", 150 + i, low=95, at=datetime.now() - timedelta(days=i))
    r = tell(ap, "how is my health")
    assert "Begin with blood pressure" in r["response"] and "Act: Blood pressure" in r["response"]
    card = Path(tell(ap, "make my emergency card")["data"]["file"]).read_text(encoding="utf-8")
    assert "O+" in card and "Priya 9800000000" in card and "&lt;b&gt;penicillin" in card and "<b>penicillin" not in card
    r = tell(ap, "make a health report for my doctor")
    page = Path(r["data"]["file"]).read_text(encoding="utf-8")
    assert r["data"]["charts"] == 1 and page.count("<svg") == 1 and "152/95 on average" in page and "<b>penicillin" not in page
    assert yes(ap, tell(ap, "delete my medical file")) and not body.readings("bp") and not body.profile()


def test_a_watch_feeds_the_file_and_corrects_itself(ap):
    """The same day from the same device is one entry.

    Args:
        ap: The module.
    """
    from core.device_links import connect
    from core.devices import DeviceHub
    sinks = {}
    hub = SimpleNamespace(config={}, folder=Path("."), on_reading=lambda what, sink: sinks.setdefault(what, sink), tv_facts=lambda f: None)
    connect(hub, apollo=ap)
    watch = SimpleNamespace(id="w", name="Watch")
    for v in (61, 59, 20):                                        # the last can't be a pulse at rest
        sinks["resting_heart"](watch, {"value": v, "day": (TODAY - timedelta(days=1)).isoformat()})
    sinks["oxygen"](watch, {"value": 97})
    assert [r["value"] for r in body.readings("rest")] == [59] and body.readings("oxygen")[0]["source"] == "Watch" and DeviceHub


# -- the page ------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def page(ap):
    """Apollo's page.

    Args:
        ap: The module.

    Returns:
        SimpleNamespace: ``c`` the client and ``ui``.
    """
    from flask import Flask

    from core.health_web import register
    ui = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=None, apollo=ap, host="127.0.0.1")
    register(ui)
    return SimpleNamespace(c=ui.app.test_client(), ui=ui)


def test_the_page_measures_ticks_and_carries_first_aid(page, ap):
    """First aid is inside the page, so it opens offline; bad figures are refused; a second tick takes the dose back.

    Args:
        page: The page.
        ap: The module.
    """
    text = page.c.get("/apollo").get_data(as_text=True)
    assert "100 to 120 times a minute" in text and "14416" in text and "/apollo" in (ROOT / "static/sw.js").read_text(encoding="utf-8")
    assert "innerHTML" not in (ROOT / "templates/apollo.html").read_text(encoding="utf-8")
    do = lambda **b: page.c.post("/api/apollo/room", json=b)      # noqa: E731
    r = do(do="measure", key="bp", value="185", low="100").get_json()
    assert r["level"] == 3 and r["say"].startswith("WAIT") and r["state"]["vitals"][0]["last"] == 185
    assert do(do="measure", key="sugar", value="95", when="fasting").get_json()["level"] == 0
    care_skills.file_().add("medicine", "Metformin", dose="500 mg", times=["8:00", "20:00"], each=1, stock=10, on=True, since=TODAY.isoformat())
    r = do(do="took", name="Metformin", time="8:00").get_json()
    assert [m["taken"] for m in r["state"]["medicines"]].count(True) == 1 and care_skills.file_().one("medicine", "Metformin")["stock"] == 9
    assert do(do="took", name="Metformin", time="8:00").get_json()["say"] == "Taken back." and care_skills.file_().one("medicine", "Metformin")["stock"] == 10
    for bad in ({}, {"do": "x"}, {"do": "measure", "key": "soul", "value": 3}, {"do": "measure", "key": "bp", "value": "a"}, {"do": "measure", "key": "oxygen", "value": 300}, {"do": "took", "name": "Metformin", "time": "9:00"}):
        assert do(**bad).status_code == 400, bad
    assert page.c.post("/api/apollo/room", data="x").status_code == 415
    page.ui.apollo = None
    assert page.c.get("/api/apollo/room").status_code == 404


def test_phrases_he_suggests_are_understood():
    """Every "say ..." in his own texts does something."""
    from core import skills
    mind_skills._LIVE["at"] = time.time()
    n, bad = 0, []
    for f in [*(ROOT / "modules/apollo").glob("*_skills.py"), ROOT / "modules/apollo/aid.py", ROOT / "modules/apollo/body.py"]:
        if f.name in ("api_skills.py", "table_skills.py", "care_skills.py"):
            continue
        for q in re.findall(r"(?:[Ss]ay|[Aa]sk(?: me)?|for example,?|example|or) \\\"([^\"\\{]{5,90})\\\"", f.read_text(encoding="utf-8")):
            if q in ("stroke", "after lunch", "I slept 7 hours", "I weigh 72.5 kg today", "log knee pain 4 of 10"):      # words, or older abilities of the engine
                continue
            n += 1
            if not skills.classify(q.replace("...", "120")):
                bad.append((f.name, q))
    mind_skills._LIVE.clear()
    assert n >= 25 and not bad, bad
