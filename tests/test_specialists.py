"""Step 4: Hecate reaches the other specialists, and reading stays reading."""
import pytest

from core.autonomy import risk_of
from modules.hecate.strengths import STRENGTHS, called_for
from tests.test_team import box, team, used  # noqa: F401  (fixtures and helper)

NEW = ("workstation", "house", "devices", "alexa", "protection", "pantry", "games", "office", "kitchen", "leisure", "evidence")


@pytest.mark.parametrize("key", NEW)
def test_every_way_only_reads(key):
    assert all(risk_of(w.intent) == "READ" for w in STRENGTHS[key].ways)


@pytest.mark.parametrize("goal,key", [
    ("is my laptop ready for the demo", "workstation"), ("turn my evening around: what about the lights at home", "house"),
    ("is my computer secure", "protection"), ("use the groceries I have", "pantry"), ("check my workbook before the review", "office"),
    ("plan dinner around my week", "kitchen"), ("I want to unwind", "leisure"), ("fact check that claim from my notes", "evidence")])
def test_plain_goals_call_the_specialist(goal, key):
    assert key in called_for(goal)


def ask(module, cls, name, params, **have):
    import importlib
    engine = getattr(importlib.import_module(module), cls)
    me = type("E", (), have)()
    assert engine.QUERIES[name] == f"query_{name}"
    return getattr(engine, f"query_{name}")(me, params)


def test_calculation_review():
    got = ask("modules.hephaestus.engine", "HephaestusEngine", "calculation_review", {"values": [
        {"value": 0.15, "expected": 0.15, "tolerance": 0.001, "unit": "m2"}, {"value": 2, "expected": 1, "tolerance": 0.1, "unit": "m"},
        {"value": 1, "expected": 1, "tolerance": 0.1}]})
    assert len(got["approved"]) == 1 and len(got["failed"]) == 2


def test_decision_constraints_never_picks_an_infeasible_option():
    got = ask("modules.ares.engine", "AresEngine", "decision_constraints", {
        "options": [{"name": "cheap", "values": {"price": 1, "power": 1}}, {"name": "good", "values": {"price": 5, "power": 9}}],
        "constraints": [{"field": "power", "op": ">=", "value": 5}], "weights": {"power": 1}})
    assert got["best"] == "good" and got["infeasible"][0]["name"] == "cheap"


@pytest.mark.parametrize("to,kind,verdict", [("local", "health", "no_concern"), ("tv", "private", "review"),
                                             ("email", "secret", "do_not_send"), ("", "", "review")])
def test_destination_review(to, kind, verdict):
    got = ask("modules.soteria.engine", "SoteriaEngine", "destination_review", {"destination": to, "data_class": kind})
    assert got["verdict"] == verdict


def test_itinerary_has_no_reference_numbers():
    rows = [{"status": "booked", "starts": "2027-01-03", "ends": "", "kind": "flight", "ref": "SECRET", "number": "X1"}]
    store = type("S", (), {"rows": lambda s, t: rows})()
    got = ask("modules.charon.engine", "CharonEngine", "itinerary_constraints", {}, store=store)
    assert got["unavailable"] == [{"starts": "2027-01-03", "ends": "2027-01-03", "kind": "flight"}]


def test_pantry_availability():
    got = ask("modules.demeter.engine", "DemeterEngine", "pantry_availability", {"ingredients": ["rice", "eggs"]},
              have=lambda self, food, name: [1] if name == "rice" else [])
    assert got["in_stock"] == ["rice"] and got["missing"] == ["eggs"]


def test_missing_sources_say_so_and_do_not_invent():
    class Empty:
        def forecasts(self, resolved=None):
            return []
    got = ask("modules.oracle.engine", "OracleEngine", "schedule_risk", {}, store=Empty(), collisions=lambda self, d: [])
    assert got["state"] == "unknown"
    got = ask("modules.aeolus.engine", "AeolusEngine", "endpoint_capabilities", {}, devices=lambda self: [])
    assert got["state"] == "unavailable"
    got = ask("modules.iris.iris_engine", "IrisEngine", "export_review", {"paths": ["/etc/passwd"]})
    assert got["pages"][0]["issues"] == ["not a file under data/"]


def test_evidence_bundle_keeps_document_and_page():
    found = type("F", (), {"documents": ["text", "orphan"], "metadatas": [{"file_name": "a.pdf", "page": 3}, {}]})()
    rag = type("R", (), {"search": lambda s, q, n_results: found})()
    got = ask("modules.athena.engine", "AthenaEngine", "evidence_bundle", {"query": "heat"}, rag=rag)
    assert [(i["document"], i["page"]) for i in got["items"]] == [("a.pdf", 3)]


def test_office_check(tmp_path, monkeypatch):
    from core.odf_tools import make
    monkeypatch.chdir(tmp_path)
    path = make("ods", "Runs", "a,b\n1,2")["file"]
    got = ask("modules.tethys.engine", "TethysEngine", "office_artifact_check", {"path": path})
    assert got["state"] == "ok" and got["sheets"] >= 1 and got["formula_errors"] == 0
    assert ask("modules.tethys.engine", "TethysEngine", "desktop_capabilities", {})["live_documents"] is False


@pytest.mark.parametrize("module", ["tethys", "hephaestus", "athena", "iris", "ares", "oracle", "aeolus", "soteria", "charon", "dionysus", "demeter"])
def test_queries_are_published(module):
    import yaml
    names = {"desktop_capabilities", "office_artifact_check", "calculation_review", "evidence_bundle", "export_review", "decision_constraints",
             "schedule_risk", "endpoint_capabilities", "destination_review", "itinerary_constraints", "activity_options", "pantry_availability"}
    with open(f"modules/{module}/manifest.yaml", encoding="utf-8") as handle:
        assert names & {q["name"] for q in yaml.safe_load(handle)["queries_exposed"]}


@pytest.mark.parametrize("goal,intent", [
    ("team: use the groceries I have to plan dinner", "demeter_pantry_show"), ("team: check my workbook and my laptop readiness", "tethys_office_check"),
    ("team: I want to unwind with something fun tonight", "dionysus_what_fits")])
def test_a_team_request_reaches_them_and_changes_nothing(team, goal, intent):
    c = team(answers={i: "Here is what I found for you." for i in (w.intent for k in NEW for w in STRENGTHS[k].ways)})
    run = c.start(goal, wait=20)
    asked = used(c)
    assert intent in asked, (asked, run.answer)
    assert all(risk_of(i) == "READ" for i in asked) and not run.changes
