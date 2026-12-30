import hashlib
import zipfile
from pathlib import Path

import pytest
from core.plans import _succeeded
from core.odf_tools import make
from modules.hecate.strengths import STRENGTHS
from modules.hecate.intent_registry import module_for_intent, ALL_INTENTS
from modules.metis.office_skills import SKILLS


@pytest.mark.parametrize("bad", [{},None,{"response":"Waiting for approval"}, {"status":"failed"},
                                 {"data":{"status":"pending"},"response":"Processing"}, {"success":False}])
def test_ambiguous(bad):
    assert not _succeeded(bad)


def test_providers():
    assert {module_for_intent(i) for i in ALL_INTENTS} == {w.module for s in STRENGTHS.values() for w in s.ways}


def test_calc(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    query = 'create a LibreOffice Calc spreadsheet called Runs: id,voltage,note\n001,1.25,"=SUM(1,2)"'
    result = SKILLS.handle(None, "metis_make_file", {"raw_query":query})
    p = Path(result["data"]["file"])
    assert p.suffix == ".ods" and hashlib.sha256(p.read_bytes()).hexdigest()==result["data"]["sha256"]
    with zipfile.ZipFile(p) as archive:
        xml = archive.read("content.xml")
        assert b'office:value="1.25"' in xml and b'001' in xml and b'=SUM(1,2)' in xml and b'table:formula' not in xml
    assert make("ods","Runs","x,y\n2,3")["file"] != str(p)
    with pytest.raises(ValueError):
        make("ods","Bad","x,y\n3")


def test_pv_exclusions_and_grouping():
    from modules.hephaestus.pv_analysis import analyse
    from core.odf_tools import csv_rows
    sheets, report = analyse(csv_rows("setup,tilt_deg,Pm_W,G_W_m2\nA,10,100,800\nA,10,117,900\nA,10,2,0\nB,20,NaN,800"))
    assert sheets["Summary"][1][2:4] == [2,"0.1275"]
    assert "2 excluded" in report
    with pytest.raises(ValueError):
        analyse([["G_W_m2"]])
