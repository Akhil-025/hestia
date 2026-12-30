"""Step 5: one dataset from readings to an email draft, corrected, interrupted at every boundary, and never sent."""
import csv
import email
import json
import random
import subprocess
import sys
from email import policy
from pathlib import Path

import pytest

from core import pv_project as pv
from core.jobs import Jobs
from modules.hephaestus import pv_analysis as calc

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("figure", "workbook", "report", "slides", "report pdf", "slides pdf", "draft")


def readings(path, sessions=("S1", "S2"), mixed=False):
    """Write synthetic readings: Flat is 5 % and Curved 10 % above Bare.

    Args:
        path: The CSV file.
        sessions: The measuring days.
        mixed: Give every setup a day of its own.

    Returns:
        Path: The file.
    """
    rnd = random.Random(3)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "time", "setup", "tilt_deg", "Pm_W", "G_W_m2", "fault"])
        for n, (name, k) in enumerate((("Bare", 0.125), ("Flat", 0.13125), ("Curved", 0.1375))):
            for s in ([f"D{n}"] if mixed else sessions):
                for tilt in (10, 30):
                    for h in range(4):
                        g = 700 + 250 * rnd.random()
                        w.writerow([s, f"{9 + h}:{tilt}", name, tilt, f"{g * k * rnd.gauss(1, 0.004):.3f}", f"{g:.2f}", ""])
        w.writerow([sessions[0], "15:00", "Bare", 10, 0, 0, ""])
        w.writerow([sessions[0], "15:10", "Flat", 30, 100, 820, "yes"])
        w.writerow([sessions[0], "15:20", "=1+1", 10, 100, 9000, ""])
    return path


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Work in an empty folder.

    Args:
        tmp_path: A temporary folder.
        monkeypatch: Pytest's patcher.

    Returns:
        Path: The folder.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


def do(project, folder):
    """Make a revision as a job.

    Args:
        project: The record.
        folder: Where the queue is.

    Returns:
        tuple: The job and the project's new record.
    """
    jobs = Jobs(str(folder / "jobs.db"), workers=1)
    jobs.kind("pv", pv.work)
    n = jobs.add("pv", "x", tries=1, id=project["id"], revision=project["revision"])
    jobs.run_one()
    return jobs.get(n), pv.load()


def rows(path):
    """The table in a file.

    Args:
        path: The CSV.

    Returns:
        list: Its rows.
    """
    return list(csv.reader(open(path, encoding="utf-8", newline="")))


# -- the calculation --------------------------------------------------------------------------------------
def test_known_answer_units_and_counts(tmp_path):
    """120 W at 800 W/m² is 0.15 m²; every record is accounted for with a reason."""
    got = calc.study([["setup", "tilt_deg", "Pm_W", "G_W_m2"], ["Bare", "10", "120", "800"], ["Bare", "10", "136", "800"], ["Bare", "10", "5", "0"], ["Bare", "95", "5", "800"], ["", "10", "5", "800"], ["Bare", "10", "x", "800"], ["Bare", "10", "100", "2000"]])
    g = got["groups"][0]
    assert g["n"] == 2 and g["mean"] == pytest.approx(0.16) and g["sd"] == pytest.approx(0.02 / 2 ** 0.5)
    assert got["counts"] == {"Included": 2, "Excluded": 4, "Check": 1} and all(r["why"] for r in got["records"] if r["state"] != "Included")


def test_known_differences_are_recovered(tmp_path):
    """The built-in 5 % and 10 % come back inside their ranges."""
    rows_ = calc.study(rows(readings(tmp_path / "r.csv")))["compare"]["rows"]
    for r in rows_:
        truth = {"Flat": 5, "Curved": 10}[r["setup"]]
        assert r["low"] - 0.5 < truth < r["high"] + 0.5 and r["verdict"] == "higher"


def test_a_setup_with_its_own_day_is_never_called_better(tmp_path):
    """When reflector and day can't be separated, that is said and nothing is conclusive."""
    got = calc.study(rows(readings(tmp_path / "r.csv", mixed=True)))
    assert not got["compare"]["conclusive"] and any("can't separate" in x for x in got["compare"]["limits"])
    assert "isn't proof" in pv._finding(got)


@pytest.mark.parametrize("without", [{"column": "session", "values": ["S9"]}, {"column": "nothing", "values": ["x"]}, {"records": [999]}])
def test_an_exclusion_that_matches_nothing_is_refused(tmp_path, without):
    """A typing mistake must not look like a correction."""
    with pytest.raises(ValueError):
        calc.study(rows(readings(tmp_path / "r.csv")), [without])


# -- the documents ----------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """One finished project, made once.

    Args:
        tmp_path_factory: Makes folders.

    Yields:
        tuple: The folder and the record.
    """
    pytest.importorskip("uno")
    import os
    folder, old = tmp_path_factory.mktemp("pv"), os.getcwd()
    os.chdir(folder)
    try:
        p = pv.create(readings(folder / "bench.csv"), "Reflector test", "guide@example.com")
        job, record = do(p, folder)
        assert job["state"] == "done", job
        yield folder, record
    finally:
        os.chdir(old)


def test_calc_and_python_agree_and_formulas_are_live(made):
    """The workbook holds formulas, not pasted numbers; Calc's results were compared; setup names are never formulas."""
    from odf import opendocument, table
    _, p = made
    book = p["history"]["1"]["files"]["workbook"]
    assert book["info"]["checked"] and book["info"]["difference"] < 1e-9 and book["info"]["cells"] == 6 * 3 + 51
    doc = opendocument.load(book["file"])
    formulas = [c.getAttribute("formula") for c in doc.spreadsheet.getElementsByType(table.TableCell) if c.getAttribute("formula")]
    assert sum("AVERAGEIFS" in f for f in formulas) == 6 and sum("STDEV" in f for f in formulas) == 6
    assert not any("1+1" in f for f in formulas)


def test_the_pdfs_are_complete(made):
    """Seven slides, a report, no empty page and nothing that runs off."""
    _, p = made
    files = p["history"]["1"]["files"]
    assert files["slides pdf"]["info"] == {"pages": 7, "issues": []}
    assert files["report pdf"]["info"]["pages"] >= 2 and not files["report pdf"]["info"]["issues"] and p["history"]["1"]["issues"] == []


def test_the_email_is_an_unsent_draft_with_the_right_files(made):
    """The draft opens for sending in a mail program; its attachments are the files that were made."""
    _, p = made
    files = p["history"]["1"]["files"]
    m = email.message_from_bytes(Path(files["draft"]["file"]).read_bytes(), policy=policy.default)
    assert m["To"] == "guide@example.com" and m["X-Unsent"] == "1"
    import hashlib
    assert [hashlib.sha256(a.get_content()).hexdigest() for a in m.iter_attachments()] == [files[k]["sha256"] for k in ("report pdf", "slides pdf", "workbook")]
    assert p["history"]["1"]["finding"] in m.get_body().get_content().replace("\r\n", "\n")


def test_no_code_on_the_way_can_send():
    """Neither the project nor its words mention a way to send."""
    for f in ("core/pv_project.py", "core/odf_report.py", "modules/hestia/project_skills.py", "modules/tethys/office/pv_book.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not any(w in text for w in ("smtplib", "send_email", "import requests", "urllib"))


def test_a_correction_makes_a_new_revision_and_reuses_the_rest(made):
    """Eight slides change only the deck; leaving out a session changes all; the first revision stays as it was."""
    folder, first = made
    before = {k: (f["file"], f["sha256"]) for k, f in first["history"]["1"]["files"].items()}
    p = pv.correct(pv.load(), slides=8)
    _, second = do(p, folder)
    again = {k for k, f in second["history"]["2"]["files"].items() if f["revision"] == 1}
    assert again == {"figure", "workbook", "report", "report pdf"} and second["history"]["2"]["files"]["slides pdf"]["info"]["pages"] == 8
    p = pv.correct(second, without=[{"column": "session", "values": ["S2"], "why": "you excluded session S2"}])
    _, third = do(p, folder)
    assert all(f["revision"] == 3 for f in third["history"]["3"]["files"].values()) and third["history"]["3"]["counts"]["Included"] == 24
    assert all(pv.digest(Path(f)) == d for f, d in before.values())
    with pytest.raises(ValueError, match="nothing changes"):
        pv.correct(third, slides=8)
    with pytest.raises(ValueError):
        pv.correct(third, slides=40)


def test_without_libreoffice_it_says_so(home, monkeypatch):
    """No PDFs and an unchecked workbook are reported, not hidden."""
    from core import odf_tools
    from modules.tethys import office_skills
    monkeypatch.setattr(odf_tools, "soffice", lambda: None)
    monkeypatch.setattr(office_skills, "_python", lambda: (_ for _ in ()).throw(ValueError("I can't find LibreOffice's Python")))
    job, p = do(pv.create(readings(home / "r.csv")), home)
    assert job["state"] == "done" and len(p["history"]["1"]["issues"]) == 3 and "Calc didn't check" in job["result"]["say"]
    assert "were not checked in Calc" in __import__("odf.teletype", fromlist=["x"]).extractText(__import__("odf.opendocument", fromlist=["x"]).load(p["history"]["1"]["files"]["report"]["file"]).text)


def test_a_disagreement_stops_the_project(home, monkeypatch):
    """When Calc and Python differ there is no report to believe."""
    from modules.tethys import office_skills

    def differs(*args):
        """Pretend that Calc found another number.

        Args:
            *args: Unused.

        Raises:
            ValueError: Always.
        """
        raise ValueError("Not done: mean of Bare at 10.0 is 0.2 in Calc and 0.125 in Python")
    monkeypatch.setattr(office_skills, "run_in_office", differs)
    job, p = do(pv.create(readings(home / "r.csv")), home)
    assert job["state"] == "failed" and "disagree" in job["error"] and not p["done"] and not list(home.rglob("*.odt"))


@pytest.mark.parametrize("stage", STAGES)
def test_killed_anywhere_it_finishes_once(tmp_path, stage):
    """The process is killed after each file; the next one goes on and leaves one set of files."""
    pytest.importorskip("uno")
    readings(tmp_path / "r.csv")
    code = f"""
import os, sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from core import pv_project as pv
from core.jobs import Jobs
j = Jobs("jobs.db", workers=1); j.kind("pv", pv.work)
if sys.argv[1] != "-":
    pv.checkpoint = lambda n: os._exit(9) if n == sys.argv[1] else None
    p = pv.create(Path("r.csv")); j.add("pv", "x", tries=3, id=p["id"], revision=1)
else:
    j._db.execute("UPDATE job_queue SET beat=0"); j._db.commit()
j.run_one()
"""
    assert subprocess.run([sys.executable, "-W", "ignore", "-c", code, stage], cwd=tmp_path, capture_output=True).returncode == 9
    record = next(tmp_path.glob("data/hephaestus/pv/*/project.json"))
    assert json.loads(record.read_text(encoding="utf-8"))["done"] == 0                   # no false completion
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code, "-"], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
    p = json.loads(record.read_text(encoding="utf-8"))
    assert p["done"] == 1, done.stderr[-800:]
    assert len(list((record.parent / "r1").iterdir())) == 7 == len(p["history"]["1"]["files"])


# -- the words --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("words,want", [("records 1 to 3 and 7", {"records": [1, 2, 3, 7]}), ("session S2", {"column": "session", "values": ["S2"]}), ("the flat setup", {"column": "setup", "values": ["flat"]}), ("readings from 9:00 to 9:30 in S1", {"records": [1, 5, 17, 21, 33, 37]})])
def test_exclusions_in_words(home, words, want):
    """Plain words lead to the right readings."""
    from modules.hestia.project_skills import _records
    got = _records(pv.create(readings(home / "r.csv")), words)
    assert {k: got[k] for k in want} == want


def test_an_unclear_exclusion_asks(home):
    """Guessing which readings a fault covers isn't allowed."""
    from modules.hestia.project_skills import _records
    p = pv.create(readings(home / "r.csv"))
    for words in ("the sensor-fault interval", "the odd ones", "records 1 to 900"):
        with pytest.raises(ValueError):
            _records(p, words)


def test_the_wide_request_names_the_file_first(home, monkeypatch):
    """"Find my latest readings" shows which file it found and waits for a yes."""
    from core.skills import classify
    from modules.hestia import project_skills as ps
    said = "Find my latest bifacial PV readings, compare the three reflector setups, prepare the workbook, paper and presentation, then draft an email to my supervisor. Don't send it."
    assert classify(said) == "pv_project_run"
    path = readings(home / "bench.csv")
    (home / "other.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(ps, "homes", lambda: [home])
    r = ps.SKILLS.handle(object(), "pv_project_run", {"raw_query": said})
    assert r["needs_confirmation"] and str(path) in r["response"] and "send nothing" in r["response"]


@pytest.mark.parametrize("text", ["show the pv project", "run the pv project on r.csv", "in the pv project exclude session S2"])
def test_a_shared_speaker_hears_nothing_about_it(home, text, monkeypatch):
    """Your results aren't read out to a room."""
    from core.request_origin import request_from, shared_speakers
    from modules.hestia.project_skills import SKILLS
    monkeypatch.setitem(shared_speakers, "alexa", lambda module, intent: False)
    pv.create(readings(home / "r.csv"))
    with request_from("alexa", "alexa"):
        assert "private" in SKILLS.handle(object(), SKILLS.match(text)[0].intent, {"raw_query": text})["response"]
