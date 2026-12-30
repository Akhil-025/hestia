"""Tests for the pages Work, Board and Live, for files in pieces, the shared clipboard, the plugin kit and the tools around it."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import time
import types
import wave
from pathlib import Path

import pytest

from core import skills
from core.devices import DeviceHub
from core.platform import Platform

ROOT = Path(__file__).resolve().parents[1]
AWAY = {"REMOTE_ADDR": "192.168.1.30"}


@pytest.fixture
def page(tmp_path):
    """The web page with a hub and a platform.

    Args:
        tmp_path: A folder.

    Yields:
        The web UI.
    """
    from web_ui import HestiaWebUI
    hub = DeviceHub(str(tmp_path / "devices"))
    memory = types.SimpleNamespace(db=types.SimpleNamespace(get_recent_interactions=lambda n: [], get_all_facts=lambda: []), set_device_location=lambda *a, **k: None)
    ui = HestiaWebUI(memory=memory, process_fn=lambda t: t, devices=hub, session_key_file=str(tmp_path / "s.key"))
    ui.platform = Platform({}, understand=lambda t: {"intent": "note" if "note" in t else "look", "entities": {}}, call=lambda i, e, r: {"response": "ok"}, risk=lambda i: "WRITE" if i == "note" else "READ", tell=lambda t: None, root=str(tmp_path))
    yield ui
    ui.platform.stop()


def key(hub, scope="owner", kind="phone", **info) -> tuple:
    """A device with its key.

    Args:
        hub: The hub.
        scope: Its access.
        kind: What it is.
        **info: What it reported.

    Returns:
        tuple: The device and the request headers.
    """
    d, t = hub.add("Box" + scope + kind, kind, scope)
    if info:
        hub.update(d.id, info=info)
    return hub.get(d.id), {"Authorization": "Bearer " + t}


def test_pages_open_only_for_you(page):
    """You see the pages; a stranger, a TV and an automation don't get at the work or the list.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    for u in ("/work", "/board", "/live", "/screen"):
        assert c.get(u).status_code == 200
    for scope in ("tv", "sync", "ask"):
        _, h = key(page.devices, scope)
        for u in ("/api/work", "/api/metrics"):
            assert c.get(u, headers=h, environ_base=AWAY).status_code == 403
        assert c.post("/api/work/stop", json={"resume": True}, headers=h, environ_base=AWAY).status_code == 403
        assert c.post("/api/board", json={}, headers=h, environ_base=AWAY).status_code == 403
    assert c.get("/api/work", environ_base=AWAY).status_code in (401, 403)


def test_a_workflow_is_made_checked_and_approved_on_the_page(page):
    """The page says what a workflow changes, and an approval counts for the text you saw.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    doc = {"name": "tea", "steps": [{"id": "a", "do": "look"}, {"do": "note {{a}}"}]}
    p = lambda **b: c.post("/api/work/flows", json=b)
    assert p(do="check", doc=doc).get_json() == {"problems": [], "changes": [{"ask": "note {{a}}", "intent": "note", "risk": "WRITE"}]}
    assert p(do="check", doc={"name": "x"}).get_json()["problems"] and p(do="save", doc={"name": "x"}).status_code == 400
    p(do="save", doc=doc)
    w = c.get("/api/work").get_json()["workflows"]["tea"]
    assert not w["approved"] and w["changes"]
    assert p(do="approve", name="tea", mark="old").status_code == 400 and p(do="approve", name="tea", mark=w["mark"]).status_code == 200
    n = p(do="run", name="tea").get_json()["job"]
    assert any(j["id"] == n for j in c.get("/api/work").get_json()["jobs"])
    assert c.post(f"/api/work/jobs/{n}", json={"do": "cancel"}).get_json()["ok"] and p(do="delete", name="tea").status_code == 200


def test_the_stop_button(page):
    """It stops, stays, and goes on again; the log has both.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    assert c.post("/api/work/stop", json={}).get_json()["stopped"] and page.platform.policy.stopped
    assert not c.post("/api/work/stop", json={"resume": True}).get_json()["stopped"]
    d = c.get("/api/work").get_json()
    assert {"safety_stop", "safety_resume"} <= {x["action"] for x in d["log"]} and d["log_ok"]["ok"]
    assert "hestia_jobs_waiting" in c.get("/api/metrics").get_data(as_text=True)


def test_the_list_is_exchanged(page):
    """A device gives its changes and gets the others.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    row = lambda i, s: {"item": i, "field": "text", "value": i, "stamp": s, "on": ""}
    a = c.post("/api/board", json={"rows": [row("milk", "1000-0-a")], "seen": {}}).get_json()
    b = c.post("/api/board", json={"rows": [row("tea", "1001-0-b")], "seen": {}}).get_json()
    assert {r["item"] for r in b["rows"]} == {"milk", "tea"} and set(b["seen"]) == {"a", "b"}
    assert c.post("/api/board", json={"rows": [], "seen": b["seen"]}).get_json()["rows"] == [] and a["seen"] == {"a": "1000-0-a"}
    assert c.post("/api/board", json={"rows": [{"item": "x"}], "seen": {}}).status_code == 400


def _wav(seconds: float = 0.5) -> bytes:
    """A silent recording.

    Args:
        seconds (float): Its length. Defaults to ``0.5``.

    Returns:
        bytes: The file.
    """
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * int(16000 * seconds))
    return b.getvalue()


def test_captions_grow(page):
    """Certain words stay; the language is passed on; a model that can't do it says so.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    assert c.post("/api/captions?id=x", data=_wav()).status_code == 503
    said, asked = iter(["the pump", "the pump is loud", "the pump is loud now"]), []
    page.stt = types.SimpleNamespace(transcribe_audio=lambda a: "", transcribe_in=lambda a, lang: (asked.append(lang), next(said))[1])
    r = [c.post(f"/api/captions?id=x&lang=mr{e}", data=_wav()).get_json() for e in ("", "", "&end=1")]
    assert r[1] == {"sure": "the pump", "maybe": "is loud"} and r[2]["sure"] == "the pump is loud" and asked == ["mr"] * 3

    def no(a, lang):
        """Refuse.

        Args:
            a: Unused.
            lang: Unused.

        Raises:
            ValueError: Always.
        """
        raise ValueError("only understands English")
    page.stt.transcribe_in = no
    assert "English" in c.post("/api/captions?id=y&lang=hi", data=_wav()).get_json()["error"]


def test_the_camera_answers_and_keeps_nothing(page, tmp_path):
    """The question goes to the local model with the picture, which is gone afterwards.

    Args:
        page: The web UI.
        tmp_path: A folder.
    """
    seen = []
    page.iris = types.SimpleNamespace(analyser=types.SimpleNamespace(vision_prompt=lambda p, q: (seen.append((p, q, Path(p).exists())), "A gear.")[1]))
    c = page.app.test_client()
    r = c.post("/api/see", data={"picture": (io.BytesIO(b"\xff\xd8jpg"), "a.jpg"), "question": "what is this"})
    assert r.get_json()["answer"] == "A gear." and seen[0][1:] == ("what is this", True) and not Path(seen[0][0]).exists()
    assert c.post("/api/see", data={}).status_code == 400


# -- between computers ---------------------------------------------------------------------------------------------------------
def test_a_large_file_arrives_in_pieces(page):
    """After the last piece it is on the shelf, whole; others can't add to it.

    Args:
        page: The web UI.
    """
    c, body = page.app.test_client(), bytes(range(256)) * 40
    _, h = key(page.devices, "sync", "desktop")
    _, h2 = key(page.devices, "sync", "laptop")
    q = f"/api/device/part?name=big.bin&size={len(body)}&mark=1"
    assert c.get(q, headers=h).get_json() == {"have": 0}
    assert c.post(q + "&at=0", data=body[:5000], headers=h).get_json() == {"have": 5000}
    assert c.get(q, headers=h2).get_json() == {"have": 0} and c.get(q, headers=h).get_json() == {"have": 5000}
    r = c.post(q + "&at=5000", data=body[5000:], headers=h).get_json()
    assert page.devices.drop_file(r["id"]).read_bytes() == body and c.get(q).status_code in (401, 403)
    assert c.get("/api/device/part?name=x&size=99999999999", headers=h).status_code == 413


def test_the_clipboard_is_shared_only_by_those_who_allow_it(page):
    """Text goes once to each other computer that allows it.

    Args:
        page: The web UI.
    """
    c = page.app.test_client()
    ok = {"companion": True, "actions": ["clipboard_sync"]}
    _, a = key(page.devices, "sync", "desktop", **ok)
    _, b = key(page.devices, "sync", "laptop", **ok)
    _, no = key(page.devices, "sync", "tablet", companion=True, actions=[])
    p = lambda h, t=None: c.post("/api/device/clip", json={"text": t}, headers=h)
    assert p(no).status_code == 403
    p(a, "hello")
    assert p(a).get_json() == {} and p(b).get_json() == {"text": "hello"} and p(b).get_json() == {}


@pytest.fixture
def companion(tmp_path, monkeypatch):
    """The companion program with its own home.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Returns:
        The module.
    """
    monkeypatch.setenv("HESTIA_COMPANION_HOME", str(tmp_path / "comp"))
    spec = importlib.util.spec_from_file_location("companion_under_test", ROOT / "companion/hestia_companion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("text,yes", [("Tr0ub4dor&3xyz", True), ("482913", True), ("4111 1111 1111 1111", True), ("sk-abcdefgh12345678901", True), ("-----BEGIN PRIVATE KEY-----", True), ("Buy coolant and two filters", False), ("https://example.com/A-b?x=1", False), ("omkar@example.com", False), ("hello", False)])
def test_passwords_never_leave_through_the_clipboard(companion, text, yes):
    """What looks like a secret stays on the computer.

    Args:
        companion: The program.
        text: What was copied.
        yes: Whether it is a secret.
    """
    assert companion.private(text) is yes


def test_the_screen_needs_two_permissions(companion, monkeypatch):
    """It is off until allowed on the computer, and then the person is asked each time.

    Args:
        companion: The program.
        monkeypatch: Pytest's monkeypatch.
    """
    shot = []
    monkeypatch.setattr(companion, "screenshot", lambda: shot.append(1))
    with pytest.raises(OSError, match="allow screen"):
        companion.do(None, {}, "screen", {})
    monkeypatch.setattr(companion, "permitted", lambda what: False)
    with pytest.raises(OSError, match="said no"):
        companion.do(None, {"allowed": ["screen"]}, "screen", {})
    assert not shot


def test_a_broken_connection_continues_where_it_stopped(companion, page, tmp_path, monkeypatch):
    """The companion sends a large file through a line that breaks, and every byte arrives once.

    Args:
        companion: The program.
        page: The web UI.
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    c = page.app.test_client()
    _, h = key(page.devices, "sync", "desktop")
    monkeypatch.setattr(companion, "PIECE", 1000)
    monkeypatch.setattr(companion.time, "sleep", lambda s: None)
    calls = []

    class Line:
        """A hub at the end of a bad line."""

        def json(self, path, data=None, stream=None, **k):
            """Every third call breaks, half of them after the piece has arrived.

            Args:
                path: The path.
                data: Unused.
                stream: The piece.
                **k: Unused.

            Returns:
                The answer.

            Raises:
                OSError: When it breaks.
            """
            calls.append(path)
            if len(calls) % 6 == 3:
                raise OSError("broken")
            r = c.post(path, data=stream.read(), headers=h) if stream is not None else c.get(path, headers=h)
            if len(calls) % 6 == 0:
                raise OSError("broken")
            return r.get_json()
    f = tmp_path / "big.bin"
    f.write_bytes(bytes(range(251)) * 60)
    r = companion.send_file(Line(), f)
    assert page.devices.drop_file(r["id"]).read_bytes() == f.read_bytes()


# -- the plugin kit and the tools --------------------------------------------------------------------------------------------------
@pytest.fixture
def kit(monkeypatch):
    """Leaves no plugin behind.

    Args:
        monkeypatch: Pytest's monkeypatch.

    Yields:
        None: Nothing.
    """
    from modules.hecate import intent_registry as reg
    old, risk = dict(reg.INTENT_MODULE_MAP), dict(reg._RISK_OVERRIDES)
    monkeypatch.setattr(skills, "PLUGINS", [])
    yield
    for now, was in ((reg.INTENT_MODULE_MAP, old), (reg._RISK_OVERRIDES, risk)):
        now.clear()
        now.update(was)


def test_a_new_plugin_works_at_once(kit, tmp_path):
    """The scaffolder's file is found, understood and answered; its risk is known.

    Args:
        kit: Cleans up.
        tmp_path: A folder.
    """
    from core.module_loader import discover_skills
    from modules.hecate.intent_registry import module_for_intent, risk_for
    from scripts.new_skill import main
    assert main(["coin_flip", "--say", "juggle three balls", "--root", str(tmp_path)]) == 0 and main(["coin_flip", "--root", str(tmp_path)]) == 1
    assert main(["--check", "--root", str(tmp_path)]) == 0
    me = discover_skills(tmp_path / "skills")[0]
    assert skills.classify("Juggle three balls") == "coin_flip_run" and module_for_intent("coin_flip_run") == "coin_flip" and risk_for("coin_flip_run") == "READ"
    assert me.handle("coin_flip_run", {"raw_query": "juggle three balls"}, {})["response"] == "It works."


@pytest.mark.parametrize("change,word", [('"api": 1|"api": 9', "version 9"), ('"READ"|"HARMLESS"', "risk must say"), ('SKILLS.add("x_run"|SKILLS.add("send_email"', "must start with"), ('Skills("x")|Skills("pluto")', "same in PLUGIN")])
def test_unfit_plugins_are_skipped(kit, tmp_path, caplog, change, word):
    """A plugin for another version, without a risk or with someone else's name doesn't load.

    Args:
        kit: Cleans up.
        tmp_path: A folder.
        caplog: Pytest's log.
        change: What is wrong with it.
        word: Part of the reason.
    """
    from core.module_loader import discover_skills
    from scripts.new_skill import main
    main(["x", "--root", str(tmp_path)]) if False else main(["xx", "--root", str(tmp_path)])
    f = tmp_path / "skills/xx.py"
    a, b = change.replace("x_run", "xx_run").replace('Skills("x")', 'Skills("xx")').split("|")
    text = f.read_text(encoding="utf-8")
    assert a in text
    f.write_text(text.replace(a, b), encoding="utf-8")
    assert discover_skills(tmp_path / "skills") == [] and word in caplog.text


def test_the_benchmark_notices_what_got_worse():
    """A lower share of right answers and a much longer time count; noise doesn't."""
    from scripts.benchmark import compare
    old = {"a": {"right": 1.0, "ms": 10.0}, "b": {"false_writes": 0.0}}
    assert compare({"a": {"right": 0.995, "ms": 12.0}, "b": {"false_writes": 0.0}}, old) == []
    assert len(compare({"a": {"right": 0.9, "ms": 40.0}, "b": {"false_writes": 0.1}}, old)) == 3


def test_training_data_leaves_private_things_out(tmp_path):
    """Health, money, notes, corrected answers and names don't get into the file.

    Args:
        tmp_path: A folder.
    """
    import sqlite3

    from scripts.export_training import answers, understanding
    db = tmp_path / "h.db"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE interaction_log (id INTEGER PRIMARY KEY, user_text TEXT, hestia_response TEXT, intent TEXT)")
    long = "A heat exchanger moves heat between two streams without mixing them."
    c.executemany("INSERT INTO interaction_log (user_text, hestia_response, intent) VALUES (?,?,?)", [("what is a heat exchanger", long, "chat"), ("what is my salary", long, "chat"), ("explain entropy", long, "chat"), ("no, that's wrong", long, "chat"), ("tell Priya about gears", long, "chat"), ("a note", long, "take_note")])
    c.commit()
    c.close()
    said = json.dumps(answers(db, ["Priya"]))
    assert "heat exchanger" in said and "salary" not in said and "entropy" not in said and "Priya" not in said and "a note" not in said
    assert len(understanding()) > 500


def test_the_companion_still_needs_nothing_but_python():
    """It compiles for Python 3.9 and imports only what Python brings."""
    import ast
    t = ast.parse((ROOT / "companion/hestia_companion.py").read_text(encoding="utf-8"), feature_version=(3, 9))
    names = {a.name.split(".")[0] for n in ast.walk(t) if isinstance(n, ast.Import) for a in n.names} | {(n.module or "").split(".")[0] for n in ast.walk(t) if isinstance(n, ast.ImportFrom)}
    assert names <= set(sys.stdlib_module_names)
    assert subprocess.run([sys.executable, str(ROOT / "companion/hestia_companion.py"), "--help"], capture_output=True).returncode == 0
    assert time.time() > 0


def test_every_god_has_the_same_mark_on_the_site_and_the_big_screen():
    """The marks of the home page use the big screen's colours, and nobody is missing."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "static"
    marks = dict(re.findall(r"^\s+(\w+): \['(#[0-9a-f]{6})', '<", (root / "marks.js").read_text(encoding="utf-8"), re.M))
    screen = dict(re.findall(r"(\w+): \['\w+', '(#[0-9a-f]{6})'", (root / "gods.js").read_text(encoding="utf-8")))
    home = {n.lower() for n in re.findall(r'^\s+\["(\w+)", "', (root / "olympus.js").read_text(encoding="utf-8"), re.M)}
    assert marks == screen and home == set(marks)


def test_no_page_asks_for_a_file_that_is_not_there():
    """Pictures, styles, scripts and fonts named by a page or a style are all in the static folder."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    files = [*(root / "templates").glob("*.html"), *(root / "static").glob("*.css"), *(root / "static").glob("*.js")]
    wanted = {m for f in files for m in re.findall(r"/static/[\w./-]+\.(?:css|js|webp|png|woff2)", f.read_text(encoding="utf-8"))}
    assert [w for w in sorted(wanted) if not (root / w[1:]).is_file()] == []
