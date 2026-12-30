"""Real LibreOffice tests for modules/tethys/office/calc_job.py."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("uno")
from modules.tethys.office import calc_job as job  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def book(tmp_path):
    path = tmp_path / "readings.ods"
    with job.office() as desktop:
        doc = desktop.loadComponentFromURL("private:factory/scalc", "_blank", 0, job._props(Hidden=True))
        sheet = doc.Sheets.getByIndex(0)
        sheet.Name = "Data"
        for cell, value in {"A1": 120, "B1": 800}.items():
            sheet.getCellRangeByName(cell).setValue(value)
        sheet.getCellRangeByName("C1").setFormula("=A1+B1")
        doc.storeToURL(path.as_uri(), job._props(FilterName="calc8"))
        doc.close(True)
    return path


def made(out):
    return sorted(p.suffix for p in out.iterdir())


def go(book, out, formula="=A1/B1"):
    return job.run(book, "Data", {"C1": formula}, out)


def test_run_repeat_and_undo(book, tmp_path):
    out, before = tmp_path / "out", job.digest(book)
    first = go(book, out)
    assert first["status"] == "verified" and first["changes"][0]["result"] == "0.15"
    assert go(book, out)["status"] == "already_done"
    assert made(out) == [".json", ".ods", ".odt"] and job.digest(book) == before
    job.undo(Path(first["undo"]))
    assert made(out) == [] and job.digest(book) == before


@pytest.mark.parametrize("step", ["after_workbook", "after_summary"])
def test_interrupted_then_resumed(book, tmp_path, step):
    out = tmp_path / "out"
    code = ("import os,sys\nfrom modules.tethys.office import calc_job as j\n"
            f"j.checkpoint=lambda n: os._exit(9) if n=={step!r} else None\n"
            "j.run(sys.argv[1],'Data',{'C1':'=A1/B1'},sys.argv[2])")
    assert subprocess.run([sys.executable, "-c", code, str(book), str(out)], cwd=ROOT).returncode == 9
    assert not list(out.glob("*.json"))          # no false completion
    assert go(book, out)["status"] == "verified"
    assert len(list(out.glob("*.ods"))) == len(list(out.glob("*.odt"))) == 1


@pytest.mark.parametrize("formula", ["=A1/0", "=A1+B1", "=nosuch("])
def test_bad_formula_creates_nothing(book, tmp_path, formula):
    with pytest.raises(job.JobError):
        go(book, tmp_path / "out", formula)
    assert not list((tmp_path / "out").glob("*.od*"))


def test_undo_keeps_newer_edits(book, tmp_path):
    result = go(book, tmp_path / "out")
    Path(result["summary"]).write_bytes(b"my edit")
    with pytest.raises(job.JobError):
        job.undo(Path(result["undo"]))
    assert Path(result["workbook"]).exists()
    with pytest.raises(job.JobError):
        go(book, tmp_path / "out")


def test_chat_route_confirm_run_and_undo(book, tmp_path, monkeypatch):
    from core.skills import classify
    from modules.tethys.engine import TethysEngine
    from modules.tethys.store import TethysStore

    say = f"in {book} sheet Data set C1 to =A1/B1"
    assert classify(say) == "tethys_calc_edit"
    monkeypatch.chdir(tmp_path)
    engine = TethysEngine(store=TethysStore(":memory:"))

    def ask(intent, text):
        first = engine.handle(intent, {"raw_query": text}, {})
        assert first["needs_confirmation"], first
        return engine.handle(first["confirm_intent"], {**first["confirm_entities"], "raw_query": text}, {})

    done = ask("tethys_calc_edit", say)
    assert "C1 is now 0.15" in done["response"], done
    assert Path(done["data"]["workbook"]).is_file()
    undone = ask("tethys_calc_undo", "undo the last workbook change")
    assert undone["data"]["status"] == "undone" and not Path(done["data"]["workbook"]).exists()


def test_splitting_several_changes():
    from modules.tethys.office_skills import _edits
    assert _edits("C1 to =SUM(A1;B1) and C2 =A2/B2") == {"C1": "=SUM(A1;B1)", "C2": "=A2/B2"}
