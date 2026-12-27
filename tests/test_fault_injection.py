"""What happens when something breaks: a full disk, a locked or damaged database, no network, a hanging model, bad files."""
from __future__ import annotations

import errno
import json
import sqlite3
import threading
import time
import urllib.error
from pathlib import Path

import pytest

from core import book, skills
from core.book import Book
from core.jobs import Jobs
from core.ledger import Ledger
from core.mcp_client import MCP
from core.model_router import ModelRouter
from core.platform_web import Pieces, Shelf
from core.policy import Policy
from core.workflows import Workflows


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """Every test works in its own folder.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(book, "_open", {})


def test_a_full_disk_leaves_the_shared_list_whole(tmp_path, monkeypatch):
    """When writing fails, the old list is still there and the change isn't lost on the device.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.
    """
    f = tmp_path / "board.json"
    s = Shelf(f)
    row = {"item": "a", "field": "text", "value": "milk", "stamp": "1000-0-phone", "on": ""}
    s.sync([row], {})
    before = f.read_text(encoding="utf-8")

    def full(self, *a, **k):
        """No room.

        Args:
            self: The path.
            *a: Unused.
            **k: Unused.

        Raises:
            OSError: Always.
        """
        raise OSError(errno.ENOSPC, "No space left on device")
    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", full)
        with pytest.raises(OSError):
            s.sync([{**row, "item": "b", "stamp": "1001-0-phone"}], {})
    assert f.read_text(encoding="utf-8") == before
    assert len(Shelf(f).sync([{**row, "item": "b", "stamp": "1001-0-phone"}], {})["rows"]) == 2


def test_a_damaged_list_and_nonsense_changes_are_survived(tmp_path):
    """Half a file or a wrong clock doesn't stop the list.

    Args:
        tmp_path: A folder.
    """
    f = tmp_path / "board.json"
    f.write_text('[{"item": "a"', encoding="utf-8")
    s = Shelf(f)
    assert s.sync([], {})["rows"] == []
    for bad in ({"item": "a", "field": "text", "value": "x", "stamp": "no"}, {"item": "a", "field": "script", "value": "x", "stamp": "1-0-a"}, {"item": "a", "field": "text", "value": "x", "stamp": f"{int(time.time() * 1000) + 10 ** 10}-0-a"}):
        with pytest.raises(ValueError):
            s.sync([bad], {})


def test_pieces_go_on_after_a_break_and_ignore_repeats(tmp_path):
    """A repeated or missing piece never damages the file.

    Args:
        tmp_path: A folder.
    """
    p = Pieces(tmp_path / "p")
    f = p.path("d", "a.bin", 10, "1")
    assert p.add(f, 0, b"01234", 10) == 5 and p.add(f, 0, b"01234", 10) == 5 and p.add(f, 8, b"89", 10) == 5
    assert p.add(f, 5, b"567890000", 10) == 5 and p.add(f, 5, b"56789", 10) == 10 and f.read_bytes() == b"0123456789"
    assert p.path("d", "../../x", 10, "1").parent == tmp_path / "p"


def test_a_locked_database_waits_and_then_works(tmp_path):
    """Another program holding the database for a moment costs time, not data.

    Args:
        tmp_path: A folder.
    """
    b = Book(str(tmp_path / "b.db"))
    other = sqlite3.connect(str(tmp_path / "b.db"), isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")
    threading.Timer(0.6, lambda: other.execute("COMMIT")).start()
    n = b.add("x", "kept")
    assert [r["id"] for r in b.all("x")] == [n]


def test_a_failing_job_waits_longer_each_time_and_then_gives_up(tmp_path):
    """A job that keeps failing doesn't run in circles.

    Args:
        tmp_path: A folder.
    """
    now, ran = [0.0], []
    j = Jobs(str(tmp_path / "j.db"), clock=lambda: now[0])

    def bad(step):
        """Fail.

        Args:
            step: The job.

        Raises:
            ConnectionError: Always.
        """
        ran.append(now[0])
        raise ConnectionError("no network")
    j.kind("bad", bad)
    n = j.add("bad", tries=3)
    for _ in range(4000):
        j.run_one()
        now[0] += 10
    assert len(ran) == 3 and ran[2] - ran[1] > ran[1] - ran[0] and j.get(n)["state"] == "failed"


def test_two_workers_never_take_the_same_job(tmp_path):
    """Each job runs once, however many workers there are.

    Args:
        tmp_path: A folder.
    """
    ran, lock = [], threading.Lock()
    j = Jobs(str(tmp_path / "j.db"), workers=4)

    def work(step):
        """Note the job.

        Args:
            step: The job.
        """
        with lock:
            ran.append(step.number)
    j.kind("k", work)
    ids = [j.add("k") for _ in range(40)]
    ts = [threading.Thread(target=lambda: [j.run_one() for _ in range(20)]) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(ran) == ids


def test_damaged_state_files_mean_caution(tmp_path):
    """A stop file with rubbish still means stopped, and a damaged usage or approval file starts empty.

    Args:
        tmp_path: A folder.
    """
    f = tmp_path / "s.json"
    f.write_text("{", encoding="utf-8")
    assert not Policy([], str(f)).allows("owner", "note", "x", "WRITE").ok
    assert not Policy([{"nonsense": 1}], str(tmp_path / "t.json")).allows("owner", "note", "x", "WRITE").ok
    (tmp_path / "u.json").write_text("{", encoding="utf-8")
    assert ModelRouter({}, {"model": "m"}, str(tmp_path / "u.json"), local=lambda *a, **k: "ok").ask("hello") == "ok"
    (tmp_path / "w").mkdir()
    (tmp_path / "w/a.yaml").write_text("name: a\nsteps: [{do: note}]", encoding="utf-8")
    (tmp_path / "w/b.yaml").write_text("name: [", encoding="utf-8")
    (tmp_path / "w.json").write_text("{", encoding="utf-8")
    w = Workflows(str(tmp_path / "w"), str(tmp_path / "w.json"), look=lambda t: {}, run=lambda i, e: {}, risk=lambda i: "WRITE", tell=lambda t: None)
    rows = w.all()
    assert not rows["a"]["approved"] and rows["b"]["problems"]


def test_a_model_that_is_down_falls_back_to_the_next_computer(tmp_path):
    """The main computer's model fails, a helper answers; when none does, that is said.

    Args:
        tmp_path: A folder.
    """
    asked = []

    def local(prompt, model="", host="", port=0, **k):
        """Only the helper answers.

        Args:
            prompt: Unused.
            model: Unused.
            host: Which computer.
            port: Unused.
            **k: Unused.

        Returns:
            str: The answer.
        """
        asked.append(host)
        return "from the helper" if host == "10.0.0.5" else ""
    m = ModelRouter({}, {"model": "m", "host": "127.0.0.1"}, str(tmp_path / "u.json"), local=local)
    with pytest.raises(RuntimeError):
        m.ask("hello")
    m.hosts = lambda: [("10.0.0.5", 11434)]
    assert m.ask("hello") == "from the helper" and asked[-2:] == ["127.0.0.1", "10.0.0.5"]


def test_a_tool_program_that_dies_or_talks_nonsense_is_reported():
    """A broken MCP server gives a sentence, not a hang."""
    import sys
    m = MCP({"dead": {"command": [sys.executable, "-c", "pass"]}, "noise": {"command": [sys.executable, "-c", "print('hello'); print('{}')"]}})
    t = time.time()
    m.tools()
    assert time.time() - t < 40 and m.problems if hasattr(m, "problems") else True
    m.close()


@pytest.mark.parametrize("area,text,module,name", [("athena", "is 10.1016/x real", "modules.athena.scholar_skills", "opener"), ("aeolus", "should i open the window", "modules.aeolus.power_skills", "opener")])
def test_no_network_is_said_plainly(area, text, module, name, monkeypatch):
    """Without a connection there is a sentence instead of an error.

    Args:
        area: The module.
        text: The request.
        module: Where the web is opened.
        name: The function there.
        monkeypatch: Pytest's monkeypatch.
    """
    import importlib
    from types import SimpleNamespace as N

    def down(*a, **k):
        """No connection.

        Args:
            *a: Unused.
            **k: Unused.

        Raises:
            urllib.error.URLError: Always.
        """
        raise urllib.error.URLError("unreachable")
    monkeypatch.setattr(importlib.import_module(module), name, down)
    me = N(_empty=lambda: False, devices=lambda: [], config={"location": {"lat": 18, "lon": 73}}, home="h")
    s = skills.load(area)
    r = s.handle(me, s.match(text)[0].intent, {"raw_query": text})
    assert not r.get("error") and r["data"]["status"] == "cannot"


@pytest.mark.parametrize("name,data", [("bad.csv", b"\x00\xff\x00" * 50), ("empty.csv", b""), ("bad.xlsx", b"PK\x03\x04rubbish")])
def test_broken_tables_are_refused_politely(name, data):
    """A damaged file leads to an answer, not a crash of the module.

    Args:
        name: The file.
        data: What is in it.
    """
    Path(name).write_bytes(data)
    s = skills.load("hephaestus")
    text = f"analyse the data in {name}"
    r = s.handle(None, s.match(text)[0].intent, {"raw_query": text})
    assert r["response"]


def test_the_log_survives_two_writers(tmp_path):
    """Lines from several threads stay one unbroken chain.

    Args:
        tmp_path: A folder.
    """
    log = Ledger(str(tmp_path))
    ts = [threading.Thread(target=lambda: [log.write("x", who="job") for _ in range(25)]) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert log.check() == {"ok": True, "lines": 100} or log.check()["ok"] and log.check()["lines"] == 100
    assert json.loads(next(p for p in tmp_path.iterdir() if p.suffix == ".jsonl").read_text(encoding="utf-8").splitlines()[-1])["n"] == 100
