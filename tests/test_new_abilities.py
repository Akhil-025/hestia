"""Tests for the abilities in the modules' ``*_skills.py`` files, with made-up data and scripted services."""
from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.error
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np
import pytest

from core import book, skills

ROOT = Path(__file__).resolve().parents[1]
TODAY = date.today()


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """Every test works in its own folder.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})


def ask(area: str, text: str, me=None, yes: bool = True) -> str:
    """Say something to a module, and yes when it asks.

    Args:
        area (str): The module.
        text (str): The request.
        me: The engine. Optional.
        yes (bool): Whether to agree. Defaults to ``True``.

    Returns:
        str: The last answer.
    """
    s = skills.load(area)
    hit = s.match(text)
    assert hit, f"nothing understands: {text}"
    r = s.handle(me, hit[0].intent, {"raw_query": text})
    assert not r.get("error"), r
    if r.get("needs_confirmation") and yes:
        r = s.handle(me, r["confirm_intent"], {**r["confirm_entities"], "raw_query": text})
    ask.last = r
    return r["response"]


# -- mathematics and engineering --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q,a", [("integrate x^2 from 0 to 3", "= 9"), ("derivative of x^3 with respect to x", "3*x^2"), ("solve x^2-5x+6=0", "x = 2 or x = 3"), ("solve cos(x)=x", "0.739085"), ("solve y''+4y=0, y(0)=1, y'(0)=0", "cos(2*x)"),
                                 ("limit of sin(x)/x as x goes to 0", "is 1"), ("eigenvalues of [[2,1],[1,2]]", "3"), ("laplace transform of exp(-2t)", "1/(s + 2)"), ("factor x^2-9", "(x - 3)*(x + 3)"),
                                 ("enthalpy of steam at 200 C and 10 bar", "2828"), ("boiling point of water at 5 bar", "151.8"), ("check the units of F = m*a with F in N, m in kg and a in m/s^2", "The units fit"),
                                 ("check the units of P = m*a with P in W, m in kg and a in m/s^2", "don't fit"), ("minimise x^2+y^2 subject to x+y>=1 for x 0 to 5, y 0 to 5", "gives 0.5"), ("sensitivity of F*L^3/(3*E*I) at F=100, L=2, E=2e11, I=1e-6", "L: 1% more changes it by +3.00%")])
def test_calculations(q, a):
    """Known results.

    Args:
        q: The request.
        a: Part of the answer.
    """
    assert a in ask("hephaestus", q)


@pytest.mark.parametrize("bad", ["integrate __import__('os').system('x') from 0 to 1", "plot (lambda x: x)(1) + x from 0 to 1", "solve eval(x)=1"])
def test_formulas_cannot_run_code(bad):
    """A formula is only ever a formula.

    Args:
        bad: Something else.
    """
    s = skills.load("hephaestus")
    hit = s.match(bad)
    if hit:
        r = s.handle(None, hit[0].intent, {"raw_query": bad})
        assert r["data"].get("status") == "cannot" or r.get("error") is None and "=" in r["response"]


def test_mesh_convergence_recovers_a_known_order():
    """Second-order results give order 2 and the exact value; growing steps are called diverging."""
    from modules.hephaestus.science_skills import gci
    r = gci([1 + 0.4 * h * h for h in (4, 2, 1)], 2)
    assert abs(r["order"] - 2) < 1e-9 and abs(r["exact"] - 1) < 1e-9
    assert gci([1.0, 1.1, 1.3])["kind"] == "diverging" and gci([1.0, 1.2, 1.1])["kind"] == "oscillating"


def test_data_is_described_and_fitted():
    """A line is found again with its range, and an outlier is named rather than hidden."""
    r = np.random.default_rng(1)
    x = np.linspace(1, 10, 30)
    Path("run.csv").write_text("Current (A),Voltage (V)\n" + "\n".join(f"{a:.3f},{1.1 - 0.05 * a + r.normal(0, .004):.4f}" for a in x) + "\n5,9.9\n", encoding="utf-8")
    assert "Possible outliers" in ask("hephaestus", "analyse the data in run.csv")
    said = ask("hephaestus", "fit voltage vs current in run.csv")
    assert "1 point lies far" in said and abs(ask.last["data"]["parameters"][0] + 0.05) < 0.002
    ask("hephaestus", "plot voltage vs current from run.csv")
    assert Path(ask.last["data"]["file"]).stat().st_size > 5000


def test_an_openfoam_case_is_complete():
    """Every file that simpleFoam needs is there, and the Reynolds number is right."""
    ask("hephaestus", "make an openfoam case for a channel 1 m by 50 mm at 2 m/s with water")
    home = Path(ask.last["data"]["folder"])
    assert all((home / f).exists() for f in ("0/U", "0/p", "0/k", "0/omega", "0/nut", "system/blockMeshDict", "system/fvSolution", "constant/transportProperties", "Allrun")) and ask.last["data"]["reynolds"] == pytest.approx(200000)
    assert all(t.read_text(encoding="utf-8").count("{") == t.read_text(encoding="utf-8").count("}") for t in home.rglob("*") if t.is_file())


# -- software ------------------------------------------------------------------------------------------------------------------
def test_code_review_finds_known_weak_spots():
    """Typical mistakes are found, and harmless code isn't."""
    Path("shop").mkdir()
    Path("shop/a.py").write_text("import os, pickle\nimport subprocess\n\ndef f(x, rows=[]):\n    try:\n        subprocess.run('del ' + x, shell=True)\n    except:\n        pass\n    return pickle.load(open(x, 'rb'))\n    print(1)\n", encoding="utf-8")
    Path("shop/b.py").write_text("def g(x: int) -> int:\n    with open('f') as f:\n        return x + len(f.read())\n", encoding="utf-8")
    from modules.hephaestus.software_skills import review, tree
    said = " ".join(w for _, _, w in review(Path("shop/a.py"), tree(Path("shop/a.py"))))
    assert all(w in said for w in ("default value", "given to the shell", "bare except", "runs code from the data", "never be reached", "os is imported"))
    assert review(Path("shop/b.py"), tree(Path("shop/b.py"))) == []


def test_import_circles_and_known_holes():
    """Circles are found; the same hole from two databases counts once."""
    from modules.hephaestus.software_skills import advisories, circles
    assert circles({"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": {"a"}}) == [["a", "b", "c"]]

    def fake(req, timeout=0):
        """The database.

        Args:
            req: The request.
            timeout: Unused.

        Returns:
            The answer.
        """
        if "querybatch" in req.full_url:
            return _Answer({"results": [{"vulns": [{"id": "GHSA-1"}, {"id": "PYSEC-1"}]}]})
        return _Answer({"summary": "bad", "aliases": ["CVE-1"], "affected": [{"package": {"name": "x"}, "ranges": [{"type": "ECOSYSTEM", "events": [{"fixed": "2.0"}]}]}]})
    got = advisories([{"name": "x", "version": "1.0", "eco": "PyPI"}], fake)
    assert len(got["x 1.0"]) == 1 and got["x 1.0"][0]["fixed"] == ["2.0"]


class _Answer(io.BytesIO):
    """A web answer."""

    def __init__(self, doc) -> None:
        """Hold it.

        Args:
            doc: JSON or text.
        """
        super().__init__((doc if isinstance(doc, str) else json.dumps(doc)).encode())

    def __exit__(self, *a) -> None:
        """Nothing to close.

        Args:
            *a: Unused.
        """


# -- files ------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def loose(tmp_path):
    """A folder with loose files that are old enough to move.

    Args:
        tmp_path: A folder.

    Returns:
        Path: It.
    """
    home = tmp_path / "x" / "Loose"
    home.mkdir(parents=True)
    old = time.time() - 9999
    for n, b in {"a.pdf": b"x" * 2000, "b.pdf": b"x" * 2000, "c.jpg": b"y" * 3000, "d.crdownload": b"z"}.items():
        (home / n).write_bytes(b)
        os.utime(home / n, (old, old))
    return home


def test_sorting_shows_the_plan_first_and_goes_back(loose):
    """Nothing moves without a yes, unfinished downloads stay, and everything can go back.

    Args:
        loose: The folder.
    """
    before = sorted(p.name for p in loose.rglob("*"))
    ask("tethys", f'organise the files in "{loose}" by type', yes=False)
    assert sorted(p.name for p in loose.rglob("*")) == before
    ask("tethys", f'organise the files in "{loose}" by type')
    assert (loose / "PDFs/a.pdf").exists() and (loose / "d.crdownload").exists()
    ask("tethys", "put the files back")
    assert sorted(p.name for p in loose.rglob("*")) == before


def test_a_yes_cannot_be_made_up(loose):
    """Only an answer to a question that was really asked counts as a yes, once.

    Args:
        loose: The folder.
    """
    s = skills.load("tethys")
    r = s.handle(None, "tethys_organise", {"raw_query": f'organise "{loose}"', "f": str(loose), "sure": "yes"})
    assert r.get("needs_confirmation") and (loose / "a.pdf").exists()
    e = {**r["confirm_entities"], "raw_query": "x"}
    assert "moved" in s.handle(None, r["confirm_intent"], e)["response"]
    ask("tethys", "put the files back")
    assert s.handle(None, r["confirm_intent"], e).get("needs_confirmation")


def test_copies_and_protected_folders(loose):
    """Identical files are found; system and project folders aren't touched; another device may not change files.

    Args:
        loose: The folder.
    """
    from core.request_origin import request_from
    result = ask("tethys", f'find duplicate files in "{loose}"')
    assert any(pair in result for pair in ("a.pdf and b.pdf", "b.pdf and a.pdf")), result
    (loose / ".git").mkdir()
    assert "won't move" in ask("tethys", f'organise the files in "{loose}" by type')
    (loose / ".git").rmdir()
    with request_from("web"):
        assert "at the computer itself" in ask("tethys", f'organise the files in "{loose}" by type')


# -- office -------------------------------------------------------------------------------------------------------------------------
def test_a_workbook_is_checked_and_made():
    """Odd formulas are found, and a new sheet calculates."""
    import openpyxl
    wb = openpyxl.Workbook()
    w = wb.active
    w.append(["item", "qty", "price", "total"])
    for i in range(2, 12):
        w.append([f"i{i}", i, 10, f"=B{i}*C{i}"])
    w["D6"], w["D8"], w["B4"], w["D12"] = 99, "=B7*C8", "7", "=SUM(D2:D9)"
    wb.save("a.xlsx")
    said = ask("metis", "check the spreadsheet a.xlsx")
    assert all(x in said for x in ("D6", "D8", "B4", "D12")) and "D7" not in said
    ask("metis", "make a spreadsheet with columns part, quantity, unit cost, total cost = quantity * unit cost")
    s = openpyxl.load_workbook(ask.last["data"]["file"]).active
    assert s["D2"].value == '=IF(COUNT(B2,C2)=0,"",B2 * C2)' and s["D32"].value == "=SUM(D2:D31)"
    assert "may only use" in ask("metis", "make a spreadsheet with columns a, b = cmd(a)")


def test_an_invoice_adds_up_to_the_paisa():
    """Quantities, Indian amounts, GST and running numbers."""
    assert "Rs 7,08,590.00" in ask("metis", "make an invoice for Asha Engineering: 3 x design review at 2,00,000, 1 x drawing at 500, GST 18%")
    assert ask.last["data"]["number"].endswith("001")
    ask("metis", "make an invoice for B: 1 x a at 10")
    assert ask.last["data"]["number"].endswith("002")


def test_documents_have_real_structure():
    """Headings, lists and tables survive in Word and slides."""
    import docx
    from pptx import Presentation
    ask("metis", "make a word document about gears:\n# Gears\nSome **bold** text\n- a\n| a | b |\n|---|---|\n| 1 | 2 |")
    d = docx.Document(ask.last["data"]["file"])
    assert d.paragraphs[0].style.name == "Heading 1" and d.tables[0].cell(1, 1).text == "2" and any(r.bold for p in d.paragraphs for r in p.runs)
    ask("metis", "make slides about gears:\n## Types\n- spur\n- helical")
    assert len(Presentation(ask.last["data"]["file"]).slides) == 2


# -- research ------------------------------------------------------------------------------------------------------------------------------
def test_references_are_checked(monkeypatch):
    """Right, wrong year, retracted and invented references are told apart.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    from modules.athena import scholar_skills as s
    rec = {"title": ["Fuel cell stack modelling"], "author": [{"given": "A", "family": "Rao"}], "issued": {"date-parts": [[2019]]}, "DOI": "10.1016/x"}

    def fake(req, timeout=0):
        """The catalogue.

        Args:
            req: The request.
            timeout: Unused.

        Returns:
            The answer.

        Raises:
            urllib.error.HTTPError: For an unknown DOI.
        """
        u = req.full_url
        if "works/10.1016/gone" in u:
            return _Answer({"message": {**rec, "update-to": [{"type": "retraction"}]}})
        if "works/10.1016" in u:
            return _Answer({"message": rec})
        if "works?" in u:
            return _Answer({"message": {"items": [rec]}})
        raise urllib.error.HTTPError(u, 404, "", {}, None)
    monkeypatch.setattr(s, "opener", fake)
    ask("athena", 'check these references:\n[1] A. Rao, "Fuel cell stack modelling," J, 2019.\n[2] B. Fake, "A thing that never existed at all," J, 2018.\n[3] A. Rao, "Fuel cell stack modelling," J, 2012, doi:10.1016/x\n[4] A. Rao, "Fuel cell stack modelling," J, 2019, doi:10.1016/gone')
    assert [r["state"] for r in ask.last["data"]["references"]] == ["ok", "missing", "differs", "retracted"]
    assert "doesn't exist" in ask("athena", "is 10.9999/nothere real")


def test_papers_from_several_catalogues_are_joined(monkeypatch):
    """The same paper counts once, and a silent catalogue is named.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    from modules.athena import scholar_skills as s

    def fake(req, timeout=0):
        """The catalogues.

        Args:
            req: The request.
            timeout: Unused.

        Returns:
            The answer.

        Raises:
            OSError: For one that is down.
        """
        u = req.full_url
        if "openalex" in u:
            return _Answer({"results": [{"title": "Fuel Cell Stack Modelling", "authorships": [], "publication_year": 2019, "doi": "https://doi.org/10.1016/x", "cited_by_count": 5}]})
        if "crossref" in u:
            return _Answer({"message": {"items": [{"title": ["Fuel cell stack modelling"], "author": [{"given": "A", "family": "Rao"}], "issued": {"date-parts": [[2019]]}, "DOI": "10.1016/X"}]}})
        raise OSError("down")
    monkeypatch.setattr(s, "opener", fake)
    rows, silent = s.find("fuel cell stack")
    assert len(rows) == 1 and rows[0]["authors"] == ["A Rao"] and set(silent) == {"arXiv", "Semantic Scholar"}


def test_experiments_can_be_repeated():
    """A changed file is noticed."""
    Path("s.csv").write_text("a", encoding="utf-8")
    ask("athena", "log experiment: polarization test with temperature=70, data in s.csv")
    n = ask.last["data"]["number"]
    ask("athena", f"result of experiment {n}: 0.62 V")
    assert "unchanged" in ask("athena", f"show experiment {n}")
    Path("s.csv").write_text("b", encoding="utf-8")
    assert "CHANGED" in ask("athena", f"show experiment {n}") and "\\frac{a}{b}" in ask("athena", "write the equation y = a/b in latex")


# -- money ----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def pluto(tmp_path):
    """Pluto with some months of entries.

    Args:
        tmp_path: A folder.

    Returns:
        The engine's part that the abilities use.
    """
    import modules.pluto.db as pdb
    from modules.pluto.everyday import EverydayManager
    store = next(c for c in vars(pdb).values() if isinstance(c, type) and hasattr(c, "log_expense"))
    db = store(str(tmp_path / "p.db"))
    for k in range(7):
        db.log_expense(649 if k == 0 else 499, "Netflix", "Entertainment", f"{TODAY - timedelta(days=30 * k + 5)} 05:00:00")
    db.log_expense(250, "lunch swiggy", "Food", f"{TODAY - timedelta(days=1)} 05:00:00")
    return N(everyday=EverydayManager(db=db))


def test_a_statement_is_compared_and_completed(pluto):
    """Matching payments aren't added twice, missing ones are, and a double payment is pointed out.

    Args:
        pluto: Pluto.
    """
    d = lambda n: f"{TODAY - timedelta(days=n):%d/%m/%y}"
    Path("st.csv").write_text(f"MY BANK\n\nDate,Narration,Ref,Withdrawal Amt.,Deposit Amt.,Balance\n{d(6)},ACH NETFLIX COM 1,1,649.00,,1\n{d(1)},UPI-SWIGGY-swiggy@icici-4,2,250.00,,1\n{d(1)},UPI-UBER INDIA-uber@x-9,3,\"1,310.50\",,1\n{d(0)},UPI-UBER INDIA-uber@x-1,3,\"1,310.50\",,1\n{d(0)},SALARY,4,,85000.00,1\n", encoding="utf-8")
    first = ask("pluto", "reconcile my expenses with st.csv", pluto, yes=False)
    assert "2 match" in first and "paid twice" in first and "85,000" in first
    ask("pluto", "reconcile my expenses with st.csv", pluto)
    assert "4 match" in ask("pluto", "reconcile my expenses with st.csv", pluto) and not ask.last.get("needs_confirmation")


def test_subscriptions_and_overview(pluto):
    """A price rise is seen, and the overview counts this month.

    Args:
        pluto: Pluto.
    """
    said = ask("pluto", "review my subscriptions", pluto)
    assert "Netflix" in said and "It was ₹499 before" in said
    assert "Your money today" in ask("pluto", "show my money dashboard", pluto)


# -- health -----------------------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def apollo(tmp_path):
    """Apollo's store.

    Args:
        tmp_path: A folder.

    Returns:
        The engine's part that the abilities use.
    """
    from modules.apollo.db import ApolloDB
    return N(db=ApolloDB(str(tmp_path / "a.db")))


def test_medicines_are_reminded_counted_and_never_doubled(apollo):
    """A reminder comes once for each time, a second dose isn't recorded as normal, and an allergy is pointed out.

    Args:
        apollo: Apollo.
    """
    from modules.apollo.care_skills import nudge
    ask("apollo", "add allergy: penicillin", apollo)
    assert ask("apollo", "i take penicillin 250 mg at 9:00", apollo).startswith("WAIT")
    ask("apollo", "i no longer take penicillin", apollo)
    ask("apollo", "i take metformin 500 mg at 8:00, have 6 tablets", apollo)
    at = datetime.combine(TODAY, datetime.min.time()).replace(hour=8, minute=1)
    assert "metformin" in nudge(apollo, at) and "time for" not in nudge(apollo, at + timedelta(minutes=5))
    assert "Only enough for 5" in ask("apollo", "i took my metformin", apollo)
    assert "extra one" in ask("apollo", "i took my metformin", apollo)
    assert "refill" in nudge(apollo, at + timedelta(minutes=6))
    assert "deleted" in ask("apollo", "delete metformin from my medical file", apollo) and "empty" not in ask("apollo", "show my medical file", apollo)
    ask("apollo", "delete my medical file", apollo)
    assert "is empty" in ask("apollo", "show my medical file", apollo)


def test_lab_values_keep_their_range_and_unit(apollo):
    """The range from the report is used again; another unit is refused.

    Args:
        apollo: Apollo.
    """
    ask("apollo", "add lab result HbA1c 5.4 % (normal 4 to 5.6) on 3 march 2026", apollo)
    assert "above the range" in ask("apollo", "add lab result HbA1c 6.1 %", apollo)
    assert "same unit" in ask("apollo", "add lab result HbA1c 43 mmol/mol", apollo)
    assert "up 13%" in ask("apollo", "show my lab results", apollo) and "5.4 (2026-03-03)" in ask("apollo", "show my HbA1c trend", apollo)


def test_a_workout_respects_pain_and_sleep(apollo):
    """What hurts is left out, and a short night makes it easier.

    Args:
        apollo: Apollo.
    """
    apollo.db.log_sleep(4.5, "bad", "")
    apollo.db.log_pain("knee", 6)
    said = ask("apollo", "give me a 30 minute home workout", apollo)
    assert "lighter than usual" in said and "knee" in said and "squat" not in said and "lunge" not in said


def test_nutrition_adds_up(apollo):
    """Amounts in grams are exact, others are called estimates.

    Args:
        apollo: Apollo.
    """
    said = ask("apollo", "how much protein is in 100 g paneer and 200 g rice", apollo)
    assert "24 g protein" in said and "estimated" not in said and "estimated" in ask("apollo", "how much protein is in 2 eggs", apollo)


# -- the house -------------------------------------------------------------------------------------------------------------------------------------
def test_the_sun_stands_where_it_should():
    """Noon heights at known places and days."""
    from modules.aeolus.power_skills import sun
    assert sun(51.5, 0, datetime(2026, 6, 21, 12, 2))[0] == pytest.approx(61.9, abs=0.5)
    up, az = sun(18.52, 73.86, datetime(2026, 3, 20, 7, 12))
    assert up == pytest.approx(71.4, abs=0.6) and az == pytest.approx(180, abs=3)


def test_the_battery_plan_is_physical_and_cheaper():
    """Energy is conserved, limits hold, it isn't left emptier, and it saves money."""
    from modules.aeolus.power_skills import battery
    load, solar = [0.5] * 24, [0.0] * 8 + [1.5] * 8 + [0.0] * 8
    price = [5.0] * 6 + [8.0] * 12 + [12.0] * 5 + [5.0]
    r = battery(load, solar, price, 5, 2.5, 0.5)
    lvl = r["level"]
    assert r["cost"] < r["without"] and lvl.min() > 0.0999 and lvl.max() < 1.0001 and lvl[-1] >= 0.499 and max(r["charge"]) <= 2.5001
    assert not np.any((r["charge"] > 1e-3) & (r["give"] > 1e-3))


def test_machines_are_seen_in_the_total():
    """Two machines on top of a base load are found with their power and time."""
    from modules.aeolus.power_skills import cycles, edges
    rows = [(60.0 * i, 150 + (100 if i % 50 < 20 else 0) + (2000 if 300 <= i < 320 else 0)) for i in range(1000)]
    runs = edges(rows)
    big = [r for r in runs if r["watts"] > 1500]
    assert len(big) == 1 and big[0]["watts"] == pytest.approx(2000, abs=110) and big[0]["hours"] == pytest.approx(1 / 3, abs=0.05)
    assert 17 <= sum(80 < r["watts"] < 120 for r in runs) <= 20
    assert len(cycles([(60.0 * i, 90.0 if i % 50 < 20 else 1.0) for i in range(500)], 30)) == 10


def test_a_climate_plan_reaches_the_temperature():
    """The room is right when it is wanted, and costs less than all day."""
    from modules.aeolus.power_skills import cooling
    m = {"leak": 0.2, "rest": 0, "pull": -4}
    r = cooling(m, 31, [33] * 24, [26 if i > 12 else None for i in range(24)], [8] * 24, 1.5)
    assert r["miss"] < 0.01 and max(r["temp"][13:]) <= 26.71 and r["cost"] < cooling(m, 31, [33] * 24, [26] * 24, [8] * 24, 1.5)["cost"]


# -- planning, mail and memory -------------------------------------------------------------------------------------------------------------------------
def test_objectives_show_whether_you_are_on_course():
    """Key results move with the numbers you report."""
    ask("artemis", f"objective: finish the thesis by {TODAY + timedelta(days=100):%d %B}: chapters written to 6, papers read from 12 to 40")
    assert "29%" in ask("artemis", "papers read is now 20") and "on course" in ask("artemis", "show my okrs")
    assert skills.load("artemis").match("the kettle is now 20") is None


def test_mail_is_sorted_by_what_it_wants():
    """Requests, bills, fraud and advertising are told apart."""
    from modules.hermes.triage_skills import sort_mail
    f = lambda *a: sort_mail(*a, TODAY, False)["box"]
    assert f("Priya <p@x.com>", "Report", "Could you please send the report by Monday?") == "reply" and f("SBI Bank <x@sbi-kyc.top>", "KYC", "Your account will be blocked. Click here to verify") == "fraud"
    assert f("MSEDCL <b@mahadiscom.in>", "Bill", "Amount due 1200, pay by 30 Dec") == "pay" and f("Shop <newsletter@s.com>", "50% off", "sale") == "skip" and f("Bob <b@b.com>", "Hi", "Photos from the trip") == "read"


def test_memory_knows_then_and_now_and_keeps_secrets(tmp_path):
    """Old values stay known, secrets never reach a prompt, private facts only when asked about and never for a guest.

    Args:
        tmp_path: A folder.
    """
    from core import request_origin
    from tests.test_mnemosyne import make_engine
    mn, _ = make_engine(str(tmp_path))
    for v in ("Kothrud", "Baner"):
        mn.learn("address", v)
    mn.learn("wifi_password", "hunter22")
    mn.learn("blood_group", "O+")
    store = mn.knowledge
    with store._lock, store._conn:
        store._conn.execute("UPDATE fact_history SET changed_at=? WHERE new_value='Kothrud'", ("2026-01-05T10:00:00",))
        store._conn.execute("UPDATE fact_history SET changed_at=? WHERE new_value='Baner'", ("2026-09-05T10:00:00",))
    assert "Kothrud" in ask("mnemosyne", "what was my address in march 2026", mn)
    for q in ("what is my wifi password", "tell me about blood", "hello"):
        assert "hunter22" not in mn.personal_context(q)
    assert "O+" in mn.personal_context("what is my blood group") and "O+" not in mn.personal_context("what is the weather") and "O+" not in mn.get_top_facts_for_context()
    old = request_origin.guest_check
    request_origin.guest_check = lambda user: True
    try:
        assert "O+" not in mn.personal_context("what is my blood group")
    finally:
        request_origin.guest_check = old


def test_mastery_grows_with_results_and_fades():
    """One good result isn't proof, several are, and time wears it down."""
    from modules.mnemosyne.memory_skills import mastery
    one, more = [{"day": TODAY.isoformat(), "share": 1.0}], [{"day": TODAY.isoformat(), "share": 1.0}] * 4
    assert mastery(one, TODAY) < mastery(more, TODAY) and mastery(more, TODAY + timedelta(days=60)) < mastery(more, TODAY) and mastery([], TODAY) == 0


# -- media --------------------------------------------------------------------------------------------------------------------------------------------
def test_voices_are_told_apart():
    """Two voices taking turns are two people; one voice is one."""
    from modules.iris.media_skills import who
    sr, rng = 16000, np.random.default_rng(1)

    def voice(f0: float, form: float, n: float) -> np.ndarray:
        """A made-up voice.

        Args:
            f0 (float): Its pitch.
            form (float): Its colour.
            n (float): Seconds.

        Returns:
            np.ndarray: The sound.
        """
        t = np.arange(int(sr * n)) / sr
        x = sum(np.sin(2 * np.pi * f0 * k * t) * (np.exp(-((f0 * k - form) / 500) ** 2) + 0.3 / k) for k in range(1, 30))
        return (x / np.abs(x).max() * 0.5 * (0.6 + 0.4 * np.sin(6 * np.pi * t)) + rng.normal(0, .003, len(t))).astype(np.float32)
    parts, segs, t = [], [], 0.0
    for i in range(10):
        n = 2 + rng.random()
        parts.append(voice(*((110, 700) if i % 2 else (220, 1800)), n))
        segs.append({"start": t, "end": t + n, "text": "x"})
        t += n
    assert who(np.concatenate(parts), segs) == ["Speaker 1", "Speaker 2"] * 5


@pytest.mark.skipif(not __import__("shutil").which("tesseract"), reason="needs Tesseract")
def test_a_table_is_read_from_a_picture():
    """Cells land in the right place, numbers as numbers."""
    import openpyxl
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (900, 320), "white")
    d, f = ImageDraw.Draw(im), ImageFont.load_default(26)
    for i, r in enumerate([["Part", "Qty", "Cost"], ["Shaft", "24", "450.50"], ["Bearing", "41", "1200"], ["Gear", "15", "890"]]):
        for j, c in enumerate(r):
            d.text((60 + 280 * j, 40 + 65 * i), c, fill="black", font=f)
    for i in range(5):
        d.line((40, 25 + 65 * i, 880, 25 + 65 * i), fill="black", width=3)
    for j in range(4):
        d.line((40 + 280 * j, 25, 40 + 280 * j, 285), fill="black", width=3)
    im.save("tab.png")
    ask("iris", "read the table in tab.png")
    s = openpyxl.load_workbook(ask.last["data"]["file"]).active
    assert s["A2"].value == "Shaft" and s["C2"].value == 450.5 and s.max_row == 4 and math.isclose(s["C3"].value, 1200)


def test_the_screen_is_only_looked_at_from_the_computer():
    """Another device can't read the screen this way."""
    from core.request_origin import request_from
    with request_from("web"):
        assert "at the computer itself" in ask("iris", "what is on my screen")
