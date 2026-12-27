"""Tests for Tethys, the laptop administration module. Nothing here runs a real Windows command."""
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.request_origin import as_typed, remote_origin, request_from, stream_from, web_origin  # noqa: E402
from modules.tethys import inventory  # noqa: E402
from modules.tethys.catalog import CATALOG, READ, RISKY, BadValue, example, match, parse  # noqa: E402
from modules.tethys.engine import TethysEngine, show  # noqa: E402
from modules.tethys.route import classify, understand  # noqa: E402
from modules.tethys.runner import PROLOGUE, PowerShellRunner, RunnerError, build, readable  # noqa: E402
from modules.tethys.store import TethysStore  # noqa: E402

# How many bullet points each section of the Tethys specification has.
SPEC = {1: 18, 2: 16, 3: 17, 4: 17, 5: 16, 6: 14, 7: 16, 8: 18, 9: 14, 10: 14, 11: 14, 12: 13, 13: 13, 14: 18, 15: 13, 16: 12, 17: 12, 18: 14}
# Covered by the engine (history, undo, snapshots, reports, scripts, routines) and not by one operation: the phrase that does it.
BY_ENGINE = {
    "11.7": "compare laptop snapshots", "11.8": "show my laptop changes", "13.12": "take a laptop snapshot", "13.13": "what changed on my laptop",
    "16.11": "run laptop routine tidy", "16.12": "undo the last laptop change", "17.2": "save laptop routine tidy: enable dark mode",
    "17.3": "run powershell: Get-Date", "17.4": "save laptop script clean: Get-Date", "17.5": "enable dark mode and show file extensions",
    "17.8": "show laptop change 1", "17.10": "show my laptop changes", "18.7": "show my laptop changes", "18.9": "what changed on my laptop",
    "18.10": "what changed on my laptop", "18.12": "check for unauthorized changes", "18.13": "make a laptop report", "18.14": "show my laptop changes",
}


class FakeRunner:
    """Records what it was asked to run and gives prepared answers."""

    def __init__(self, **answers):
        """Set up the runner.

        Args:
            **answers: Fields of every result, such as ``ok=False``.
        """
        self.calls, self.answers, self.fail_on = [], answers, ""

    def run(self, script, params, **kw):
        """Pretend to run a script.

        Args:
            script: The PowerShell.
            params: Its values.
            **kw: The other runner arguments.

        Returns:
            dict: The result.
        """
        self.calls.append({"script": script, "params": params, **kw})
        r = {"ok": True, "before": {"old": 1} if kw.get("before") else None, "output": [], "after": None, "error": "", **self.answers}
        if self.fail_on and self.fail_on in script:
            r.update(ok=False, error="Access is denied.")
        return r


@pytest.fixture
def runner():
    """Provide a runner that runs nothing.

    Returns:
        FakeRunner: The runner.
    """
    return FakeRunner()


@pytest.fixture
def tethys(runner, tmp_path):
    """Provide a Tethys that believes it is on Windows.

    Args:
        runner: The fake runner.
        tmp_path: A temporary folder.

    Returns:
        TethysEngine: The module.
    """
    return TethysEngine(store=TethysStore(str(tmp_path / "t.db")), runner=runner, config={"data_dir": str(tmp_path)}, windows=lambda: True)


def ask(t, text):
    """Send a request.

    Args:
        t: The module.
        text: The request.

    Returns:
        dict: The reply.
    """
    return t.handle("change", {"raw_query": text}, {})


def yes(t, reply):
    """Approve a plan the way the orchestrator does.

    Args:
        t: The module.
        reply: The question.

    Returns:
        dict: The result.
    """
    return t.handle(reply["confirm_intent"], {**reply["confirm_entities"], "_confirmed": True}, {})


# ------------------------------------------------------------------ the catalogue
def test_every_phrase_reaches_its_own_operation():
    """Each phrase, filled with sample values, is understood as the operation it belongs to."""
    wrong = []
    for o in CATALOG.values():
        for p in o.phrases:
            m = match(example(p))
            if m is None or m.op.id != o.id:
                wrong.append((o.id, example(p), m and m.op.id))
    assert not wrong


def test_every_feature_in_the_specification_is_covered():
    """All 269 bullet points have an operation or an engine feature behind them."""
    want = {f"{s}.{n}" for s, count in SPEC.items() for n in range(1, count + 1)}
    have = {c for o in CATALOG.values() for c in o.covers}
    assert have <= want, f"unknown feature numbers: {have - want}"
    assert want - have == set(BY_ENGINE)
    for phrase in BY_ENGINE.values():
        assert classify(phrase), phrase


def test_scripts_only_use_values_their_phrases_capture():
    """A script never reads a value that no phrase of its operation can supply."""
    for o in CATALOG.values():
        used = {v for t in (o.script, o.before, o.undo, o.verify) for v in re.findall(r"\$P\.(\w+)", t)}
        can = {v for p in o.phrases for v in re.findall(r"\{(\w+)[:}]", p)}
        assert used - can <= {"when"}, o.id
        assert "$B" not in o.undo or o.before, f"{o.id} undoes from a state it never saves"
        assert o.risk != READ or not o.undo, o.id


def test_text_you_type_is_never_part_of_the_script():
    """A hostile name travels as data: it appears nowhere in the PowerShell that runs."""
    nasty = "x'; Remove-Item C:\\ -Recurse; '"
    s = match(f"start the {nasty} service")
    full = build(s.op.script, s.params)
    assert "Remove-Item C:" not in full.replace(PROLOGUE, "")
    assert s.op.script in full


@pytest.mark.parametrize("text", ["set the ip of Wi-Fi to 999.1.1.1/24 gateway 1.1.1.1", "copy C:\\a\\..\\b to D:\\x", "allow tcp port 70000"])
def test_bad_values_are_refused(tethys, text):
    """A value that can't be right is explained, and nothing runs.

    Args:
        tethys: The module.
        text: The request.
    """
    assert "can't do that" in ask(tethys, text)["response"]
    assert not tethys._runner.calls


@pytest.mark.parametrize("text", [
    "open downloads", "copy that to my notes", "undo that", "show my scripts", "show my tasks", "stop the timer", "kill the lights", "suspend my gym habit",
    "freeze my spending", "delete the note about the drive", "remind me to restart my laptop", "how's my laptop doing", "compare 6061 and 7075",
    "search for software engineering jobs", "if it rains, remind me to take an umbrella", "what should I watch", "",
])
def test_everyday_requests_are_left_to_other_modules(text):
    """Requests that only resemble laptop administration aren't taken.

    Args:
        text: The request.
    """
    assert classify(text) is None


def test_no_phrase_of_another_module_is_taken():
    """No alias or training example of another module reaches Tethys."""
    import yaml
    from core.skills import classify as skill
    taken = []
    for intent, phrases in yaml.safe_load((ROOT / "config/intent_aliases.yaml").read_text(encoding="utf-8")).items():
        taken += [(p, intent) for p in phrases or [] if isinstance(p, str) and classify(p)]
    for f in ("nlu_examples.yaml", "nlu_examples_extra.yaml"):
        for e in yaml.safe_load((ROOT / "config" / f).read_text(encoding="utf-8"))["examples"]:
            q = e["utterance"]
            if skill(q):                                   # a deeper ability takes it first
                continue
            if classify(q) and not e["intent"].startswith("tethys_"):
                taken.append((q, e["intent"]))
            if e["intent"].startswith("tethys_"):
                assert classify(q) == e["intent"], q
    assert not taken


# ------------------------------------------------------------------ approval
def test_looking_is_immediate(tethys, runner):
    """A request that only looks runs at once.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    runner.answers["output"] = [{"Name": "C", "SizeRemaining": 5 << 30}]
    r = ask(tethys, "show my installed programs")
    assert "5.0 GB" in r["response"] and not r.get("needs_confirmation")
    assert len(runner.calls) == 1


def test_a_change_waits_for_yes_and_shows_the_command(tethys, runner):
    """Nothing runs before the yes, and the question holds the command.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    r = ask(tethys, "restart the Print Spooler service")
    assert r["needs_confirmation"] and "Restart-Service" in r["response"] and "administrator" in r["response"]
    assert not runner.calls
    done = yes(tethys, r)
    assert done["data"]["status"] == "done" and runner.calls[0]["admin"] is True
    assert tethys.store.change(1)["state"] == "done"


def test_nothing_else_can_approve_a_change(tethys, runner):
    """``_confirmed`` alone, a made-up token and a used token all do nothing.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    r = tethys.handle("change", {"raw_query": "enable dark mode", "_confirmed": True}, {})
    assert r["needs_confirmation"] and not runner.calls
    assert "no longer valid" in tethys.handle("change", {"tethys_plan": "plan-guess", "_confirmed": True}, {})["response"]
    assert "haven't approved" in tethys.handle("change", dict(r["confirm_entities"]), {})["response"]
    r = ask(tethys, "enable dark mode")
    yes(tethys, r)
    n = len(runner.calls)
    assert "no longer valid" in yes(tethys, r)["response"] and len(runner.calls) == n


def test_an_old_approval_expires(tethys, runner, monkeypatch):
    """A yes long after the question does nothing.

    Args:
        tethys: The module.
        runner: The fake runner.
        monkeypatch: Pytest's patcher.
    """
    r = ask(tethys, "enable dark mode")
    now = time.monotonic()
    monkeypatch.setattr("modules.tethys.engine.time.monotonic", lambda: now + 10_000)
    assert "no longer valid" in yes(tethys, r)["response"] and not runner.calls


def test_a_destructive_operation_needs_its_exact_phrase(tethys, runner):
    """Yes isn't enough to destroy data, and nor is a near miss.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    risky = [o for o in CATALOG.values() if o.risk == RISKY]
    assert {"clean.recycle", "defender.off"} <= {o.id for o in risky}
    for typed, runs in (("yes", 0), ("empty", 0), ("EMPTY", 1)):
        r = ask(tethys, "empty the recycle bin")
        assert "type exactly: EMPTY" in r["response"] and not r.get("needs_confirmation")
        e = {**r["data"]["slot_entities"], r["data"]["missing_slot"]: typed, "_confirmed": True}
        tethys.handle("change", e, {})
        assert len(runner.calls) == runs


def test_a_destructive_operation_cannot_hide_in_a_list(tethys, runner):
    """Joined with other steps, it is refused.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    r = ask(tethys, "enable dark mode and empty the recycle bin")
    assert "ask for it on its own" in r["response"] and not r.get("needs_confirmation")


def test_other_devices_can_look_but_not_change(tethys, runner):
    """From Telegram a change is refused, even one that was asked for at the laptop.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    local = ask(tethys, "enable dark mode")
    with request_from("telegram"):
        for text in ("enable dark mode", "run powershell: Get-Date", "undo the last laptop change", "save laptop script x: Get-Date"):
            assert "at the laptop itself" in ask(tethys, text)["response"]
        assert "at the laptop itself" in yes(tethys, local)["response"]
        assert not runner.calls
        ask(tethys, "show my installed programs")
        assert len(runner.calls) == 1
        tethys.config["allow_remote_changes"] = True
        assert ask(tethys, "enable dark mode")["needs_confirmation"]


def test_it_refuses_on_anything_but_windows(runner):
    """On Linux or macOS it says so and runs nothing.

    Args:
        runner: The fake runner.
    """
    t = TethysEngine(runner=runner, windows=lambda: False)
    for text in ("enable dark mode", "show my installed programs", "run powershell: Get-Date", "take a laptop snapshot"):
        assert "isn't Windows" in ask(t, text)["response"]
    assert not runner.calls


def test_an_unknown_request_changes_nothing_and_suggests(tethys, runner):
    """A request without an operation is never improvised.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    r = ask(tethys, "overclock the graphics firewall")
    assert "changed nothing" in r["response"] and r["data"]["suggestions"] and not runner.calls


# ------------------------------------------------------------------ plans
def test_several_steps_are_one_plan_and_stop_at_the_first_failure(tethys, runner):
    """Steps run in order; after a failure the rest are left alone.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    r = ask(tethys, "enable dark mode, then clear the dns cache and then show file extensions")
    assert "1. " in r["response"] and "3. " in r["response"]
    runner.fail_on = "Clear-DnsClientCache"
    done = yes(tethys, r)
    assert len(runner.calls) == 2 and "Access is denied" in done["response"] and "didn't do the other 1" in done["response"]
    assert [c["state"] for c in tethys.store.changes()] == ["failed", "done"]


@pytest.mark.parametrize("answer, runs", [([True], 2), ([False], 1), ([], 1)])
def test_a_condition_is_checked_first(tethys, runner, answer, runs):
    """"If ..., ..." changes something only when the check says true.

    Args:
        tethys: The module.
        runner: The fake runner.
        answer: What the check returns.
        runs: How many scripts run in total.
    """
    r = ask(tethys, "if drive C has less than 20 GB free, enable dark mode")
    assert "First I check" in r["response"]
    runner.answers["output"] = answer
    yes(tethys, r)
    assert len(runner.calls) == runs and runner.calls[0]["params"]["size"] == 20 << 30


def test_a_long_change_runs_in_the_background_and_reports(tethys, runner):
    """A slow operation answers at once, blocks a second one, and raises an alert when it ends.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    gate, tethys.events, tethys.wait_seconds = threading.Event(), MagicMock(), 0.01
    plain = runner.run
    runner.run = lambda *a, **k: gate.wait(5) and plain(*a, **k)
    assert yes(tethys, ask(tethys, "repair the system files"))["data"]["status"] == "started"
    assert "still busy" in yes(tethys, ask(tethys, "enable dark mode"))["response"]
    assert "still running" in ask(tethys, "show my laptop changes")["response"]
    gate.set()
    tethys._thread.join(5)
    assert tethys.events.publish.call_args[0][0] == "alert.raised"
    assert tethys.store.change(1)["state"] == "done" and not tethys._running


def test_an_interrupted_change_is_not_called_done(tmp_path):
    """If Hestia closes in the middle, the change is marked as unknown at the next start.

    Args:
        tmp_path: A temporary folder.
    """
    s = TethysStore(str(tmp_path / "t.db"))
    n = s.begin("p", "x", "X", {}, "x", "x", False)
    assert TethysStore(str(tmp_path / "t.db")).change(n)["state"] == "unknown"


# ------------------------------------------------------------------ undo
def test_undo_puts_back_the_saved_state(tethys, runner):
    """Undoing passes the state from before the change, asks first, and works once.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    yes(tethys, ask(tethys, "enable dark mode"))
    r = ask(tethys, "undo the last laptop change")
    assert r["needs_confirmation"] and "RegRestore" in r["response"]
    assert "Undone" in yes(tethys, r)["response"]
    assert runner.calls[-1]["state"] == {"old": 1} and "RegRestore $B" in runner.calls[-1]["script"]
    assert "no change of mine to undo" in ask(tethys, "undo the last laptop change")["response"]
    assert "undone since" in ask(tethys, "show my laptop changes")["response"]


def test_undo_takes_back_a_whole_plan_newest_first(tethys, runner):
    """The steps of one request are undone together, in reverse.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    yes(tethys, ask(tethys, "enable dark mode and show file extensions"))
    yes(tethys, ask(tethys, "undo the last laptop change"))
    assert [c["params"]["do"] for c in runner.calls[-2:]] == ["show", "enable"]
    assert all(c["undone_at"] for c in tethys.store.changes() if c["op"] != "undo")


def test_what_cannot_be_undone_is_said_before_and_after(tethys):
    """An operation without an undo says so when it asks, and again when you try.

    Args:
        tethys: The module.
    """
    r = ask(tethys, "clear the dns cache")
    assert "can't undo" in r["response"]
    yes(tethys, r)
    assert "can't undo" in ask(tethys, "undo laptop change 1")["response"]


# ------------------------------------------------------------------ your own scripts and routines
def test_your_own_powershell_is_shown_in_full_and_passed_as_data(tethys, runner):
    """What you typed runs exactly as shown, only after a yes.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    code = "Get-ChildItem C:\\ | Where-Object { $_.Name -like 'a*' } # and then some"
    r = ask(tethys, f"run powershell as admin: {code}")
    assert code in r["response"] and "administrator" in r["response"] and not runner.calls
    yes(tethys, r)
    assert runner.calls[0]["params"] == {"code": code} and code not in runner.calls[0]["script"] and runner.calls[0]["admin"]
    assert "too long" in ask(tethys, "run powershell: " + "x" * 6500)["response"]


def test_saved_scripts_and_routines(tethys, runner):
    """Saving runs nothing; running shows the content; a routine with an unknown line isn't saved.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    assert "Saved" in ask(tethys, "save laptop script tidy: Get-Date")["response"]
    assert "Get-Date" in ask(tethys, "run laptop script tidy")["response"]
    assert "2:30" in ask(tethys, "schedule laptop script tidy every day at 2:30 am")["response"].replace("02:30", "2:30")
    assert "isn't an operation" in ask(tethys, "save laptop routine evening: enable dark mode; make tea")["response"]
    assert "Saved" in ask(tethys, "save laptop routine evening: enable dark mode; clear the dns cache")["response"]
    assert not runner.calls
    yes(tethys, ask(tethys, "run laptop routine evening"))
    assert len(runner.calls) == 2
    assert "evening" in ask(tethys, "list my laptop routines")["response"]
    assert "Deleted" in ask(tethys, "delete laptop script tidy")["response"]
    assert "no script called tidy" in ask(tethys, "run laptop script tidy")["response"]


# ------------------------------------------------------------------ snapshots and reports
def test_snapshots_show_what_changed_and_who_did_it(tethys, runner):
    """A comparison lists differences, and the unauthorised list leaves out Tethys's own.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    key = r"HKCU\Software\X\Dark"
    data = {s: {"a": "1"} for s in inventory.SECTIONS}
    runner.answers["output"] = [data]
    assert "Took the snapshot" in ask(tethys, "take a laptop snapshot called clean")["response"]
    assert "nothing changed" in ask(tethys, "what changed on my laptop")["response"]
    n = tethys.store.begin("p", "settings.dark_mode", "Dark mode", {"do": "enable"}, "", "", False)
    tethys.store.finish(n, "done", {"before": {"path": r"HKCU\Software\X", "name": "Dark", "exists": False}, "after": None, "output": []})
    runner.answers["output"] = [{**data, "registry": {"a": "1", key: "0"}, "administrators": {"a": "1", "LAPTOP\\ghost": "User"},
                                 "drivers": {"(could not read)": "denied"}}]
    r = ask(tethys, "what changed on my laptop")
    assert "ghost" in r["response"] and "(I did this)" in r["response"] and "drivers" not in r["data"]["differences"]
    r = ask(tethys, "check for unauthorized changes")
    assert set(r["data"]["differences"]) == {"administrators"} and "not proof" in r["response"]
    assert "already a snapshot" in ask(tethys, "take a laptop snapshot called clean")["response"]


def test_restoring_a_snapshot_undoes_changes_made_since(tethys, runner):
    """Only Tethys's own later changes are taken back.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    yes(tethys, ask(tethys, "enable dark mode"))
    runner.answers["output"] = [{"services": {"a": "1"}}]
    ask(tethys, "take a laptop snapshot called base")
    runner.answers["output"] = []
    assert "nothing to take back" in ask(tethys, "restore laptop snapshot base")["response"]
    yes(tethys, ask(tethys, "show file extensions"))
    r = ask(tethys, "restore laptop snapshot base")
    assert "Undo change 2" in r["response"] and "Undo change 1" not in r["response"]
    yes(tethys, r)
    assert tethys.store.change(2)["undone_at"] and not tethys.store.change(1)["undone_at"]


def test_the_report_holds_history_and_inventory(tethys, runner):
    """The report is a file with every change and the last inventory.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    runner.answers["output"] = [{"services": {"Spooler": "Auto"}}]
    ask(tethys, "take a laptop snapshot")
    yes(tethys, ask(tethys, "enable dark mode"))
    text = Path(ask(tethys, "make a laptop report")["data"]["path"]).read_text(encoding="utf-8")
    assert "Spooler: Auto" in text and "dark mode" in text
    assert "Spooler" in ask(tethys, "show laptop inventory of services")["response"]


def test_it_can_say_what_it_does(tethys):
    """The list of areas and one area's phrases.

    Args:
        tethys: The module.
    """
    assert str(len(CATALOG)) in ask(tethys, "what can tethys do")["response"]
    assert "firewall" in ask(tethys, "what can tethys do about firewall")["response"]


def test_output_is_readable():
    """Rows become lines, sizes get units and long lists are cut."""
    assert show([{"a": "x", "size": 3 << 30, "n": None}]) == "- x; size: 3.0 GB"
    assert show(["l"] * 50).endswith("... and 10 more.")


# ------------------------------------------------------------------ inside Hestia
def test_the_whole_conversation_through_the_orchestrator(tethys, runner):
    """Ask, yes, undo, yes; then a typed phrase, through the real router and orchestrator.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    from modules.hecate.engine import HecateEngine
    from modules.hestia.orchestrator import HestiaOrchestrator
    o = HestiaOrchestrator()
    o.register_hecate(HecateEngine())
    o.register(tethys)

    def say(text):
        """Send one message.

        Args:
            text: The message.

        Returns:
            str: The reply.
        """
        return o.dispatch(text, {"intent": classify(text) or "chat", "entities": {}, "confidence": 0.97})
    assert "Say yes" in say("restart the Print Spooler service and enable dark mode")
    assert not runner.calls
    assert "Change 2" in say("yes") and len(runner.calls) == 2
    assert "Say yes" in say("undo the last laptop change")
    say("no")
    assert len(runner.calls) == 2
    assert "type exactly" in say("empty the recycle bin")
    assert "changed nothing" in say("yes") and len(runner.calls) == 2
    say("empty the recycle bin")
    assert "Done" in say("EMPTY") and len(runner.calls) == 3


def test_capitals_survive_the_way_in(tethys, runner):
    """Hestia lower-cases requests, but a script and a confirmation phrase arrive as typed.

    Args:
        tethys: The module.
        runner: The fake runner.
    """
    from main import _clean_input
    low = _clean_input("run powershell: Write-Output 'Hello World'")
    assert low == low.lower()
    yes(tethys, ask(tethys, low))
    assert runner.calls[-1]["params"]["code"] == "Write-Output 'Hello World'"
    r = ask(tethys, _clean_input("empty the recycle bin"))
    done = tethys.handle("change", {**r["data"]["slot_entities"], "typed": _clean_input("EMPTY")}, {})
    assert "Done" in done["response"]
    assert as_typed("something else") == "something else"


def test_the_mark_follows_a_request_through_a_stream_and_a_proxy():
    """A stream is marked in the thread that reads it, and a tunnel doesn't look like this computer."""
    seen = []

    def fn(text):
        """Yield the origin twice.

        Args:
            text: Unused.

        Yields:
            str: The origin.
        """
        yield remote_origin()
        yield remote_origin()
    t = threading.Thread(target=lambda: seen.extend(stream_from("web", fn)("x")))
    t.start()
    t.join()
    assert seen == ["web", "web"] and remote_origin() == ""
    assert web_origin("127.0.0.1", {}) == "" and web_origin("::ffff:127.0.0.1", {}) == ""
    assert web_origin("192.168.1.9", {}) == "web" and web_origin("127.0.0.1", {"X-Forwarded-For": "8.8.8.8"}) == "web"


# ------------------------------------------------------------------ the runner
def test_the_approval_text_shows_the_real_values():
    """The command you approve holds your values, with quotes doubled."""
    assert readable("Get-Item -LiteralPath $P.x; \"at $($P.x)\"", {"x": "a'b"}) == "Get-Item -LiteralPath 'a''b'; \"at a'b\""


@pytest.mark.parametrize("code, words", [(75, "still running"), (76, "nothing was changed"), (77, "changed after you approved")])
def test_the_runner_explains_a_refusal(monkeypatch, code, words):
    """A closed permission prompt, a time-out and a tampered script each get their own explanation.

    Args:
        monkeypatch: Pytest's patcher.
        code: The exit code.
        words: Words the message must hold.
    """
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: MagicMock(returncode=code, stderr=b""))
    with pytest.raises(RunnerError, match=words):
        PowerShellRunner("powershell").run("1", {}, admin=True)


_PWSH = shutil.which("pwsh") or shutil.which("powershell")


@pytest.mark.skipif(not _PWSH, reason="needs PowerShell")
def test_every_script_is_valid_powershell(tmp_path):
    """PowerShell's own parser finds no syntax error in any script.

    Args:
        tmp_path: A temporary folder.
    """
    scripts = {f"{o.id}/{k}": getattr(o, k) for o in CATALOG.values() for k in ("script", "before", "undo", "verify") if getattr(o, k)}
    scripts["inventory"], scripts["prologue"] = inventory.SCRIPT, PROLOGUE
    f, ps = tmp_path / "s.json", tmp_path / "p.ps1"
    f.write_text(json.dumps([{"id": k, "t": v} for k, v in scripts.items()]), encoding="utf-8")
    ps.write_text("(Get-Content -LiteralPath $args[0] -Raw -Encoding UTF8 | ConvertFrom-Json) | ForEach-Object { $e = $null; "
                  "[void][Management.Automation.Language.Parser]::ParseInput($_.t, [ref]$null, [ref]$e); foreach ($x in $e) { \"$($_.id): $($x.Message)\" } }", encoding="utf-8")
    done = subprocess.run([_PWSH, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps), str(f)], capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
    assert done.returncode == 0 and not done.stdout.strip(), done.stdout + done.stderr


@pytest.mark.skipif(not _PWSH, reason="needs PowerShell")
def test_the_runner_really_runs_and_keeps_text_as_text():
    """One real, harmless run: the values come back unchanged, and an error is reported as one."""
    r = PowerShellRunner(_PWSH)
    nasty = "a'; exit 9 # ’ $(1) \" é"
    out = r.run("$P.x; [pscustomobject]@{ n = 1 }", {"x": nasty}, before="'was'", verify="'is'")
    assert out["ok"] and out["output"] == [nasty, {"n": 1}] and (out["before"], out["after"]) == ("was", "is")
    assert r.run("throw 'no'", {})["error"] == "no"
    assert r.run("& ([ScriptBlock]::Create($P.code))", {"code": "'a' # note"})["output"] == ["a"]


def test_parse_wants_every_part():
    """A sentence that is only half about the laptop isn't half understood."""
    assert parse("enable dark mode and call my mother") == []
    assert len(parse("enable dark mode and show file extensions")) == 2
    with pytest.raises(BadValue):
        understand("allow tcp port 99999")
