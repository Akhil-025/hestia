"""One test or more for each coordination risk (B1 to B10)."""
import time

import pytest

from core import outcome as o
from core.jobs import GiveUp, Jobs
from core.plans import PlanRunner, PlanStore
from modules.hecate.dependencies import ready, validate


class T:
    def __init__(self, key, state="waiting", after=(), optional=(), alternatives=()):
        self.id, self.state, self.after = key, state, list(after)
        self.optional, self.alternatives = list(optional), [list(a) for a in alternatives]


class Board:
    def __init__(self, *tasks):
        self.tasks = {t.id: t for t in tasks}

    def get(self, key):
        return self.tasks.get(key)


def test_b1_one_failed_requirement_blocks():
    c = T("c", after=["a", "b"])
    assert ready(c, Board(T("a", "failed"), T("b", "done"), c))[0] == "blocked"


def test_b2_and_b3_missing_and_cyclic_links_are_rejected():
    with pytest.raises(ValueError, match="Missing"):
        validate([T("a", after=["nobody"])], 12)
    with pytest.raises(ValueError, match="cycle"):
        validate([T("a", after=["b"]), T("b", after=["a"])], 12)


def test_b4_file_waits_for_its_requirement():
    f = T("file", after=["calc"])
    assert ready(f, Board(T("calc", "failed"), f))[0] == "blocked"


def test_b8_over_budget_is_an_error_not_a_silent_drop():
    with pytest.raises(ValueError, match="limit"):
        validate([T(str(n)) for n in range(13)], 12)


@pytest.mark.parametrize("raw,state", [
    ({}, o.UNKNOWN), ({"response": "Waiting for the phone"}, o.PENDING), ({"data": {"status": "queued"}}, o.PENDING),
    ({"response": "x", "data": {"status": "refused"}}, o.FAILED), ({"needs_confirmation": True}, o.CONFIRM),
    ({"response": "Removed.", "data": {"status": "undone"}}, o.DONE), ({"response": "ok", "data": {"status": "odd"}}, o.DONE)])
def test_b5_states(raw, state):
    assert o.outcome(raw) == state


def test_b5_proof_and_writes():
    assert o.outcome({"response": "I sent it."}, proof=True) == o.UNKNOWN
    assert o.outcome({"response": "Sent.", "data": {"status": "sent"}}, proof=True) == o.DONE
    assert o.outcome({"response": "x", "data": {"status": "odd"}}, writes=True) == o.UNKNOWN


@pytest.mark.parametrize("words,state", [
    ("I can't reach the finance database right now.", o.FAILED), ("I couldn't save that expense. Please try again.", o.FAILED), ("When? For example: \"block 2 to 4 tomorrow\".", o.FAILED), ("Something went wrong while reading that photo.", o.FAILED),
    ("There's no free time before Friday for the report.", o.FAILED), ("Time blocks aren't available right now.", o.FAILED), ("Which reminder do you mean?", o.FAILED), ("I couldn't confirm whether it was sent.", o.UNKNOWN),
    ("Blocked 9 to 11 for the lab.", o.DONE), ("Note saved.", o.DONE), ("Didn't you say 5? Logged 5.", o.DONE), ("Reminder set: 'no sugar' tomorrow.", o.DONE)])
def test_b5_excuses_and_questions_are_not_done(words, state):
    assert o.outcome({"response": words, "data": {}}, writes=True) == state


def test_b5_a_step_that_did_nothing_stops_the_plan(tmp_path):
    replies = [{"response": "I couldn't save that expense.", "data": {}}, {"response": "Note saved."}]
    r = make(tmp_path, lambda *a: replies.pop(0))
    plan = r.create("t", [{"intent": "pluto_log_expense", "args": {}}, {"intent": "take_note", "args": {}}], origin="user")
    r.approve(plan.id, 0), r.approve(plan.id, 1)
    assert r.run(plan.id).status == "failed" and len(replies) == 1


def make(tmp_path, execute):
    return PlanRunner(execute, lambda name: None, store=PlanStore(tmp_path / "plans.db"))


def send(runner, on_fail="stop"):
    plan = runner.create("Send", [{"intent": "send_email", "args": {}, "on_fail": on_fail}], origin="user")
    runner.approve(plan.id)
    return runner.run(plan.id)


def boom():
    raise TimeoutError("no reply")


@pytest.mark.parametrize("answer", [boom, lambda: {"response": "I think so."}, lambda: {"data": {"status": "queued"}, "response": "Queued"}])
def test_b6_unclear_send_is_never_repeated(tmp_path, answer):
    calls = []

    def execute(*args):
        calls.append(1)
        return answer()

    r = make(tmp_path, execute)
    plan = send(r, "skip")
    assert plan.status == "needs_check" and "step happened" in plan.error
    r.approve(plan.id)
    r.run(plan.id)
    assert len(calls) == 1
    assert r.settle(plan.id, True).status == "done" and len(calls) == 1


def test_b6_did_not_happen_allows_another_try(tmp_path):
    replies = [{"response": "?"}, {"response": "Sent.", "data": {"status": "sent"}}]
    r = make(tmp_path, lambda *a: replies.pop(0))
    plan = send(r)
    assert r.settle(plan.id, False).status == "paused"
    assert r.run(plan.id).status == "done"


def test_b6_restart_in_the_middle_of_a_send(tmp_path):
    r = make(tmp_path, lambda *a: {"response": "x"})
    plan = r.create("Send", [{"intent": "send_email", "args": {}}], origin="user")
    plan.status = "running"
    r.store.save(plan)
    assert r.run(plan.id).status == "needs_check"


def test_b6_job_step_is_not_started_twice(tmp_path):
    from core.jobs import Step
    step = Step(Jobs(str(tmp_path / "jobs.db")), 1, {})
    step.begin("send")
    with pytest.raises(GiveUp):
        step.begin("send")


def test_b7_workflow_send_without_proof_is_not_retried():
    from core.workflows import Workflows
    me = type("W", (), {"_risk": lambda s, i: "EXTERNAL", "_run": lambda s, i, e: {"response": ""}, "_look": None})()
    with pytest.raises(GiveUp):
        Workflows._act(me, "w", {"intent": "send_email"}, {}, True, {"EXTERNAL"})


def test_b9_work_built_on_private_results_is_private():
    from modules.hecate.conductor import Conductor, Run, Task
    before, after = Task("a", "A", private=True), Task("b", "B", after=["a"])
    board = type("R", (), {"get": lambda s, k: before if k == "a" else None})()
    assert Conductor._tainted(board, after)


def test_b10_undo_says_what_cannot_be_called_back(tmp_path):
    r = make(tmp_path, lambda *a: {"response": "Sent.", "data": {"status": "sent"}})
    plan = send(r)
    assert plan.status == "done" and plan.results[0]["recovery"] == "final"
    assert r.undo_plan(plan.id)["final_steps"] == [1]


@pytest.mark.parametrize("said", ["plan 3f2a9c step happened", "plan 3f2a9c step did not happen"])
def test_b6_settle_command_is_understood(said):
    from core.nlu import _FAST_INTENTS
    assert [i for p, i in _FAST_INTENTS.items() if p.match(said)] == ["plan_settle"]


def test_b7_team_writes_wait_for_a_yes():
    from modules.hecate.conductor import Conductor, Run, Task
    asked = []
    box = type("B", (), {"allowed": lambda s, i: True, "risk": lambda s, i: "EXTERNAL", "plain": lambda s, t: (None, None)})()
    me = type("C", (), {})()
    me._understand = lambda said: {"intent": "send_email"}
    me.toolbox, me._guard = box, __import__("threading").Lock()
    me._ask_module = lambda *a: asked.append(a)
    me._tainted = Conductor._tainted
    run = type("R", (), {"changes": [], "aim": type("A", (), {"kind": "open", "makes": "", "goal": "send it"})()})()
    task = Task("t", "T", ask="email Sam", state="working")
    Conductor._do_words(me, run, task)
    assert task.state == "offered" and not asked and run.changes[0]["intent"] == "send_email"


def test_b5_a_send_that_raised_is_unclear_and_one_never_tried_is_not_done():
    from modules.hermes.engine import _proven, _unclear
    assert o.outcome(_unclear("Couldn't confirm it.")) == o.UNKNOWN
    assert o.outcome(_proven({"response": "Which address?", "data": {}}), proof=True) == o.FAILED
