"""Step 6: plans and jobs after a crash, a restart and a laptop that slept."""
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from core.jobs import Halted, Jobs, Step
from core.plans import PlanRunner, PlanStore

ROOT = Path(__file__).resolve().parents[1]
CODE = """
import os, sys
sys.path.insert(0, {root!r})
from pathlib import Path
from core.plans import PlanRunner, PlanStore
def execute(module, intent, args, context):
    with open("log", "a") as f: f.write(args["n"] + "\\n")
    if args["n"] == sys.argv[1]: os._exit(9)
    return {{"response": "ok", "data": {{"status": "done"}}}}
r = PlanRunner(execute, store=PlanStore(Path("plans.db")))
p = r.create("t", [{{"intent": i, "args": {{"n": str(n)}}}} for n, i in enumerate(["get_goals", "take_note", "get_goals", "take_note"])], origin="user")
for n in range(4): r.approve(p.id, n)
r.run(p.id)
"""


@pytest.mark.parametrize("at", ["0", "1", "2", "3"])
def test_a_plan_killed_in_any_step_repeats_no_write(tmp_path, at):
    """Finished steps are remembered. A read is done again; a write in progress waits for your word."""
    assert subprocess.run([sys.executable, "-c", CODE.format(root=str(ROOT)), at], cwd=tmp_path, capture_output=True).returncode == 9
    ran = []
    r = PlanRunner(lambda m, i, a, c: ran.append(a["n"]) or {"response": "ok", "data": {"status": "done"}}, store=PlanStore(tmp_path / "plans.db"))
    p = r.store.list()[0]
    assert p.cursor == int(at)
    p = r.run(p.id)
    if at in "13":
        assert p.status == "needs_check" and not ran and f"step {int(at) + 1}" in p.error
        r.settle(p.id, True)
        p = r.run(p.id)
    assert p.status == "done"
    log = (tmp_path / "log").read_text(encoding="utf-8").split() + ran
    assert log.count("1") == 1 and log.count("3") == 1


def test_a_worker_that_slept_cannot_write_over_its_successor(tmp_path):
    """The laptop sleeps longer than the lease, another worker takes over, and the first one wakes up."""
    now, log, go, there = [1000.0], [], threading.Event(), threading.Event()
    a, b = (Jobs(str(tmp_path / "j.db"), clock=lambda: now[0]) for _ in range(2))
    told = []
    a.tell = b.tell = told.append

    def first(s):
        """The worker that sleeps.

        Args:
            s: Its step.
        """
        s.once("one", lambda: log.append("a1"))
        there.set()
        go.wait(5)
        s.once("two", lambda: log.append("a2"))
        return {"say": "a"}

    def second(s):
        """The one that takes over.

        Args:
            s: Its step.

        Returns:
            dict: Its result.
        """
        s.once("one", lambda: log.append("b1"))
        go.set()
        t.join(5)
        s.once("two", lambda: log.append("b2"))
        return {"say": "b"}
    a.kind("k", first)
    b.kind("k", second)
    n = a.add("k", "t", tries=3)
    t = threading.Thread(target=a.run_one)
    t.start()
    assert there.wait(5)
    now[0] += 500
    b.run_one()
    assert log == ["a1", "b2"] and a.get(n)["result"] == {"say": "b"} and told == ["b"]


def test_a_late_result_is_refused_at_the_moment_of_saving(tmp_path):
    """Being taken over while a step runs loses that step's result, not the new worker's."""
    now = [1000.0]
    j = Jobs(str(tmp_path / "j.db"), clock=lambda: now[0])
    j.kind("k", lambda s: None)
    n = j.add("k", "t", tries=3)
    old = j._take()
    now[0] += 500
    j.recover()
    new = j._take()
    assert new["id"] == n and new["turn"] == old["turn"] + 1
    with pytest.raises(Halted):
        j._save(n, "x", "late", old["turn"])
    Step(j, n, {}, new["turn"]).once("x", lambda: "right")
    assert j._saved(n, "x") == ("right",) and not j._end(n, "done", "late", turn=old["turn"]) and j.get(n)["state"] == "running"


def test_a_queue_from_before_still_opens(tmp_path):
    """The new column is added to an existing file, and its jobs go on."""
    from core import jobs as module
    from core.migrations import migrate
    from core.safe_sqlite import SafeConnection
    import sqlite3
    db = sqlite3.connect(tmp_path / "j.db", factory=SafeConnection)
    migrate(db, module.LAYOUT[:1])
    db.execute("INSERT INTO job_queue (kind, title, data, most, due, made) VALUES ('k', 't', '{}', 2, 0, 0)")
    db.commit()
    db.close()
    j = Jobs(str(tmp_path / "j.db"))
    j.kind("k", lambda s: "ok")
    assert j.run_one() == 1 and j.get(1)["result"] == "ok"
