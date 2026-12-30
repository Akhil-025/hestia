"""
modules/tethys/engine.py

Tethys looks after this Windows laptop: services, disks, files, drivers, programs, security, network, power,
start-up, development tools and the rest of ``modules/tethys/ops/``.

The rules it never breaks:

* The language model doesn't write commands. A request matches an operation in the catalogue or nothing runs. The one
  exception is PowerShell you type yourself ("run powershell: ...").
* Looking is immediate. A change is shown first, with the exact command, and runs only after your yes. A change that
  can destroy something needs a phrase typed exactly.
* The yes is tied to the plan you saw by a one-time token, so nothing else in Hestia can approve a change.
* A request from Telegram or from another device can look but not change anything, unless ``tethys.allow_remote_changes``.
* Every change is recorded before it starts, with the state it replaced, and most can be undone.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import sys
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from core.request_origin import as_typed, remote_origin
from modules.base import BaseModule
from modules.tethys import inventory, readback
from modules.tethys.catalog import CATALOG, READ, RISKY, BadValue, Op, Step, example, suggestions
from modules.tethys.route import Request, understand
from modules.tethys.runner import PowerShellRunner, RunnerError, on_windows, readable
from modules.tethys.store import TethysStore

logger = logging.getLogger(__name__)

_PLAN_SECONDS = 600
_LONG = 300                             # an operation that may take longer than this moves to the background if it does
_MAX_ROWS = 40
_UNSEEN = "Windows reported no error, but the change wasn't there when I looked."
_CODE = Op(id="script.run", title="Run your PowerShell", phrases=(), script="& ([ScriptBlock]::Create($P.code))", timeout=3600,
           note="I can't undo a script you wrote.")
_SCHEDULE = Op(
    id="script.schedule", title="Run your script {name} every day at {time}", phrases=(), timeout=60, note="It runs with your own rights, not as administrator.",
    script="$f = Join-Path $P.folder \"$($P.file).ps1\"; New-Item -ItemType Directory -Path $P.folder -Force | Out-Null; [IO.File]::WriteAllText($f, $P.code, (New-Object Text.UTF8Encoding $true)); "
           "$a = New-ScheduledTaskAction -Execute \"$env:SystemRoot\\System32\\WindowsPowerShell\\v1.0\\powershell.exe\" -Argument \"-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `\"$f`\"\"; "
           "Register-ScheduledTask -TaskPath '\\Tethys\\' -TaskName $P.file -Action $a -Trigger (New-ScheduledTaskTrigger -Daily -At $P.time) -Force | Out-Null",
    undo="Unregister-ScheduledTask -TaskPath '\\Tethys\\' -TaskName $P.file -Confirm:$false; Remove-Item -LiteralPath (Join-Path $P.folder \"$($P.file).ps1\")")
_UNSCHEDULE = Op(id="script.unschedule", title="Stop running your script {name} every day", phrases=(), script=_SCHEDULE.undo, timeout=60)


@dataclass
class _Plan:
    """A change that is waiting for your yes."""

    steps: list[Step]
    request: str
    check: Optional[dict] = None
    undo: list[dict] = field(default_factory=list)
    typed: str = ""
    made: float = field(default_factory=time.monotonic)


def _ok(text: str, **data: Any) -> dict:
    """A reply.

    Args:
        text (str): What to say.
        **data (Any): Structured details.

    Returns:
        dict: The response envelope.
    """
    return {"response": text, "data": data, "confidence": 0.95}


def _when(t: float) -> str:
    """A time to show.

    Args:
        t (float): Seconds since 1970.

    Returns:
        str: Such as ``26 Dec 2026, 14:05``.
    """
    return datetime.fromtimestamp(t).strftime("%d %b %Y, %H:%M")


_SIZE_KEY = re.compile(r"size|memory|capacity|free|length|remaining|used|bytes", re.I)


def _value(key: str, v: Any) -> str:
    """One value to show; a big number under a size-like name becomes MB, GB or TB.

    Args:
        key (str): Its name.
        v (Any): The value.

    Returns:
        str: The text.
    """
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)) and v >= 1 << 20 and _SIZE_KEY.search(key):
        for unit, n in (("TB", 1 << 40), ("GB", 1 << 30), ("MB", 1 << 20)):
            if v >= n:
                return f"{v / n:.1f} {unit}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_value(k, x)}" for k, x in v.items() if x not in (None, "", []))
    if isinstance(v, list):
        return ", ".join(_value(key, x) for x in v)
    return str(v)


def show(output: Any, limit: int = _MAX_ROWS) -> str:
    """What an operation returned, as readable text.

    Args:
        output (Any): Rows, lines or one value.
        limit (int): How many rows. Defaults to ``40``.

    Returns:
        str: The text.
    """
    rows = output if isinstance(output, list) else [output]
    flat: list[Any] = []
    for r in rows:
        flat.extend(r if isinstance(r, list) else [r])
    lines = []
    for r in flat:
        if r in (None, ""):
            continue
        if isinstance(r, dict):
            parts = [(k.replace("_", " "), _value(k, v)) for k, v in r.items() if v not in (None, "", [], {})]
            if parts:
                lines.append("- " + parts[0][1] + ("; " + "; ".join(f"{k}: {v}" for k, v in parts[1:]) if len(parts) > 1 else ""))
        else:
            lines.append(_value("", r))
    more = len(lines) - limit
    return "\n".join(lines[:limit]) + (f"\n... and {more} more." if more > 0 else "")


class TethysEngine(BaseModule):
    """The laptop administration module."""
    SKILLS = "modules.tethys.skills"

    name = "tethys"
    QUERIES = {"desktop_capabilities": "query_desktop_capabilities", "office_artifact_check": "query_office_artifact_check"}
    wait_seconds = 20.0                 # how long a slow change may take before it moves to the background
    _INTENTS = frozenset({"inspect", "change", "run_script", "scripts", "history", "undo", "snapshot", "compare", "restore", "report", "capabilities"})

    def __init__(self, store: Optional[TethysStore] = None, runner: Any = None, config: Optional[dict] = None,
                 windows: Optional[Callable[[], bool]] = None, llm: Any = None) -> None:
        """Create the module.

        Args:
            store (Optional[TethysStore]): Where changes are recorded; in memory when omitted. Optional.
            runner (Any): Runs the PowerShell; Windows PowerShell when omitted. Optional.
            config (Optional[dict]): The ``tethys`` settings (``allow_remote_changes``, ``data_dir``). Optional.
            windows (Optional[Callable[[], bool]]): Tells whether this is Windows; for tests. Optional.
            llm (Any): The language model on this computer, which works out steps on the screen. Optional.
        """
        self.llm = llm
        self.devices: Any = None                            # your other devices (core/devices.py); main.py sets it
        self.config = dict(config or {})
        self.store = store or TethysStore()
        self._runner = runner or PowerShellRunner()
        self._windows = windows or on_windows
        self._plans: dict[str, _Plan] = {}
        self._lock = threading.Lock()
        self._busy = threading.Lock()                       # one change at a time
        self._running = ""
        self._thread: Optional[threading.Thread] = None

    def run_background_jobs(self, now: Optional[float] = None) -> dict:
        """Note how full the drives are, for the forecast of when they will be full.

        Args:
            now (Optional[float]): Unused; part of the background calling convention. Optional.

        Returns:
            dict: How many drives were read.
        """
        from modules.tethys.skills import measure
        return {"drives": len(measure(self))}

    def can_handle(self, intent: str) -> bool:
        """Whether this module has the intent.

        Args:
            intent (str): Intent name, with or without the ``tethys_`` prefix.

        Returns:
            bool: True if so.
        """
        return intent.removeprefix("tethys_") in self._INTENTS

    # ------------------------------------------------------------------ entry point
    def query_desktop_capabilities(self, params: dict) -> dict:
        """Which office tools are here and what can be edited.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        import shutil
        from importlib.util import find_spec
        office = shutil.which("soffice") or shutil.which("libreoffice")
        return answer(platform=sys.platform, libreoffice=office, uno_in_this_python=find_spec("uno") is not None,
                      editable=["ods (existing formulas, on a copy)"], creatable=["odt", "ods", "odp", "odg"], live_documents=False)

    def query_office_artifact_check(self, params: dict) -> dict:
        """Reopens a file Hestia made and counts its sheets or pages and formula errors.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        from modules.tethys.office_check import check
        path = inside_data(params.get("path"))
        if path is None:
            return answer(UNAVAILABLE, "Only files under data/ can be checked")
        try:
            return answer(**check(path))
        except ValueError as exc:
            return answer(UNKNOWN, str(exc))

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer a request.

        What you said decides what happens, not the intent the router chose, so a wrong guess there can't start
        anything.

        Args:
            intent (str): Intent name.
            entities (dict): ``raw_query``; for a confirmed plan also its token.
            context (dict): Conversation context, unused.

        Returns:
            dict: The response envelope.
        """
        e = entities or {}
        token = str(e.get("tethys_plan") or "")
        if token:
            return self._approve(token, e)
        text = as_typed(str(e.get("raw_query") or e.get("text") or ""))
        try:
            req = understand(text)
        except BadValue as exc:
            return _ok(f"I can't do that: {exc}", status="bad_value")
        if req is None:
            return self._unknown(text)
        if req.intent in ("change", "run_script", "undo", "restore") or req.intent == "scripts" and req.action.startswith(("save", "delete")):
            refusal = self._refusal()
            if refusal:
                return refusal
        elif req.intent in ("inspect", "snapshot") and not self._windows():
            return _ok("I can only look after a Windows laptop, and this isn't Windows.", status="not_windows")
        try:
            return getattr(self, f"_do_{req.intent}")(req, text)
        except RunnerError as exc:
            return _ok(str(exc), status="failed")
        except BadValue as exc:
            return _ok(f"I can't do that: {exc}", status="bad_value")

    def _refusal(self) -> Optional[dict]:
        """Why a change can't be made from here, if it can't.

        Returns:
            Optional[dict]: The reply, or None when it's fine.
        """
        if not self._windows():
            return _ok("I can only change a Windows laptop, and this isn't Windows.", status="not_windows")
        if remote_origin() and not self.config.get("allow_remote_changes", False):
            return _ok("I only change the laptop when you ask at the laptop itself. From here I can look things up. "
                       "To allow it, set tethys.allow_remote_changes to true in the config.", status="remote")
        return None

    @staticmethod
    def _unknown(text: str) -> dict:
        """Say that no operation matched, with the closest ones.

        Args:
            text (str): The request.

        Returns:
            dict: The reply.
        """
        near = suggestions(text)
        s = "I don't have an operation for that, so I changed nothing."
        if near:
            s += " The closest I have:\n" + "\n".join(f"- {n}" for n in near)
        return _ok(s + "\nSay \"what can tethys do\" for everything, or \"run powershell: ...\" to run a command you write yourself.",
                   status="unknown", suggestions=near)

    # ------------------------------------------------------------------ looking
    def _do_inspect(self, req: Request, text: str) -> dict:
        """Run operations that only look.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: What was found.
        """
        out, data = [], []
        for s in req.steps:
            r = self._runner.run(s.op.script, s.params, admin=s.op.admin, timeout=max(s.op.timeout, 180))
            body = show(r["output"]) if r["ok"] else f"I couldn't: {r['error']}"
            out.append(f"{s.title}:\n{body or 'Nothing.'}")
            data.append({"op": s.op.id, "ok": r["ok"], "output": r["output"], "error": r["error"]})
        return _ok("\n\n".join(out), status="ok" if all(d["ok"] for d in data) else "failed", results=data)

    # ------------------------------------------------------------------ asking first
    def _do_change(self, req: Request, text: str) -> dict:
        """Show a change and ask.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The question.
        """
        steps, check = req.steps, req.check
        if req.action == "routine":
            body = self.store.script("routine", req.args["name"])
            if body is None:
                return self._missing("routine", req.args["name"])
            steps = self._routine_steps(body)
        risky = [s for s in steps if s.op.risk == RISKY]
        if risky and len(steps) > 1:
            return _ok(f"\"{risky[0].title}\" can destroy data, so ask for it on its own, not together with other steps.", status="risky_in_chain")
        return self._ask(_Plan(steps, text, check=check))

    def _routine_steps(self, body: str) -> list[Step]:
        """The operations of a saved routine.

        Args:
            body (str): One request per line.

        Returns:
            list[Step]: The operations in order.

        Raises:
            BadValue: If a line is no longer something Tethys can do.
        """
        steps: list[Step] = []
        for line in body.split("\n"):
            r = understand(line)
            if r is None or r.action != "steps" or r.check:
                raise BadValue(f"\"{line}\" isn't an operation I know.")
            steps += r.steps
        return steps

    @staticmethod
    def _command(step: Step) -> str:
        """The PowerShell to show for approval.

        Args:
            step (Step): The step.

        Returns:
            str: The command; your own script in full.
        """
        if step.op.id.startswith("script."):
            return str(step.params.get("code") or readable(step.op.script, step.params))
        s = readable(step.op.script, step.params)
        return s if len(s) <= 700 else s[:700] + " ..."

    def _ask(self, plan: _Plan) -> dict:
        """Keep a plan and ask for your yes, or for the exact phrase when it can destroy something.

        Args:
            plan (_Plan): What would be done.

        Returns:
            dict: The question, in the form the orchestrator needs to hold it.
        """
        for step in plan.steps:                             # an operation's title may leave an optional value empty
            if re.search(r"\{\w+\}", step.title):
                raise BadValue("Something is missing from that request.")
        token = "plan-" + secrets.token_hex(12)
        many = len(plan.steps) > 1
        parts = []
        if plan.check:
            parts.append(f"First I check that {plan.check['title']}. If it isn't, I change nothing.")
        for n, s in enumerate(plan.steps, 1):
            parts.append(f"{f'{n}. ' if many else ''}{s.title}\n```powershell\n{self._command(s)}\n```")
        if any(s.op.admin for s in plan.steps):
            parts.append("Windows will ask for administrator permission.")
        if not plan.undo:
            stuck = [s for s in plan.steps if s.op.risk != READ and not s.op.undo]
            parts.append(("Some of this can't be undone from here." if many else "I can't undo this for you.") if stuck else "You can undo this.")
        risky = next((s for s in plan.steps if s.op.risk == RISKY), None)
        with self._lock:
            now = time.monotonic()
            self._plans = {k: p for k, p in self._plans.items() if now - p.made < _PLAN_SECONDS}
            self._plans[token] = plan
        if risky:
            plan.typed = re.sub(r"\{(\w+)\}", lambda m: str(risky.params.get(m.group(1), "")), risky.op.typed)
            data = {"needs_clarification": True, "missing_slot": "typed", "slot_entities": {"tethys_plan": token}, "status": "needs_phrase", "phrase": plan.typed}
            if risky.op.note:
                parts.append(risky.op.note)
            return {"response": "\n".join(parts) + f"\nThis can destroy data. To go ahead, type exactly: {plan.typed}\nAnything else cancels it.",
                    "data": data, "confidence": 0.95}
        label = plan.steps[0].title if not many else f"do these {len(plan.steps)} things"
        return {"response": "\n".join(parts) + "\nSay yes to go ahead, or no to cancel.", "data": {"status": "needs_yes", "steps": [s.op.id for s in plan.steps]},
                "confidence": 0.95, "needs_confirmation": True, "confirm_intent": "change", "confirm_entities": {"tethys_plan": token},
                "confirm_label": label[:1].lower() + label[1:]}

    def _approve(self, token: str, entities: dict) -> dict:
        """Carry out a plan you approved. Each plan can be used once.

        Args:
            token (str): The plan's token.
            entities (dict): ``_confirmed`` from the orchestrator, or the phrase you typed.

        Returns:
            dict: A dictionary with the details.
        """
        with self._lock:
            plan = self._plans.pop(token, None)
        if plan is None or time.monotonic() - plan.made > _PLAN_SECONDS:
            return _ok("That approval is no longer valid, so I changed nothing. Ask me again.", status="expired")
        refusal = self._refusal()
        if refusal:
            return refusal
        if plan.typed:
            if as_typed(str(entities.get("typed") or "")).strip() != plan.typed:
                return _ok(f"That isn't exactly \"{plan.typed}\", so I changed nothing.", status="cancelled")
        elif entities.get("_confirmed") is not True:
            return _ok("You haven't approved that, so I changed nothing.", status="cancelled")
        if not self._busy.acquire(blocking=False):
            return _ok(f"I'm still busy with: {self._running}. Ask again when it's done.", status="busy")
        long = max([s.op.timeout for s in plan.steps] + [0]) > _LONG
        self._running = plan.steps[0].title
        if not long:
            try:
                return self._carry_out(plan)
            finally:
                self._running = ""
                self._busy.release()

        box: dict = {"result": None, "left": False}

        def work() -> None:
            """Carry out the plan; raise an alert with the result if nobody is waiting for it any more."""
            try:
                r = self._carry_out(plan)
            except Exception:
                logger.exception("Tethys: a long change failed.")
                r = _ok("Something went wrong in the middle of that. \"Show my laptop changes\" says how far it got.", status="failed")
            finally:
                self._running = ""
                self._busy.release()
            with self._lock:
                box["result"] = r
                left = box["left"]
            if left:
                self.events.publish("alert.raised", {"text": r["response"][:600], "urgency": "normal", "kind": "laptop_change"})
        self._thread = threading.Thread(target=work, name="tethys-change", daemon=False)
        self._thread.start()
        self._thread.join(self.wait_seconds)
        with self._lock:
            if box["result"] is not None:
                return box["result"]
            box["left"] = True
        return _ok(f"Started: {plan.steps[0].title}. This can take a while; I'll tell you when it's done. "
                   "\"Show my laptop changes\" gives its state.", status="started")

    # ------------------------------------------------------------------ doing
    def _carry_out(self, plan: _Plan) -> dict:
        """Run the steps in order and stop at the first that fails.

        Args:
            plan (_Plan): The approved plan.

        Returns:
            dict: What happened.
        """
        if plan.undo:
            return self._carry_out_undo(plan.undo, plan.request)
        if plan.check:
            c = self._runner.run(plan.check["script"], plan.check["params"], timeout=60)
            if not c["ok"]:
                return _ok(f"I couldn't check that, so I changed nothing: {c['error']}", status="failed")
            if c["output"] != [True]:
                return _ok(f"It isn't true that {plan.check['title']}, so I changed nothing.", status="condition_false")
        group, lines, done = secrets.token_hex(6), [], []
        for n, s in enumerate(plan.steps):
            ok, line, number = self._step(s, group, plan.request)
            lines.append(line)
            if number:
                done.append(number)
            if not ok:
                left = len(plan.steps) - n - 1
                if left:
                    lines.append(f"I stopped there and didn't do the other {left}.")
                if n:
                    lines.append("The steps before it are done. Say \"undo the last laptop change\" to take them back.")
                row = (self.store.change(number) if number else None) or {}
                unclear = row.get("state") == "unknown" or row.get("error") == _UNSEEN      # something may have happened: never repeat it blindly
                return _ok("\n".join(lines), status="unknown" if unclear else "failed", changes=done)
        return _ok("\n".join(lines), status="done", changes=done)

    def _step(self, s: Step, group: str, request: str) -> tuple[bool, str, int]:
        """Run one operation and record it.

        Args:
            s (Step): The operation.
            group (str): The plan it belongs to.
            request (str): What you said.

        Returns:
            tuple[bool, str, int]: Whether it worked, what to say, and the change's number (0 for a look).
        """
        o = s.op
        if o.risk == READ:
            r = self._runner.run(o.script, s.params, admin=o.admin, timeout=o.timeout)
            return r["ok"], f"{s.title}:\n{show(r['output'])}" if r["ok"] else f"{s.title}: {r['error']}", 0
        number = self.store.begin(group, o.id, s.title, s.params, request, self._command(s), o.admin)
        try:
            r = self._runner.run(o.script, s.params, before=o.before, verify=o.verify, admin=o.admin, window=o.window, timeout=o.timeout, check=readback.check(o))
        except RunnerError as exc:
            unsure = "didn't" not in str(exc) and "isn't where" not in str(exc)
            self.store.finish(number, "unknown" if unsure else "failed", error=str(exc))
            return False, f"{s.title}: {exc}", number
        self.store.finish(number, "done" if r["ok"] else "failed", r, _UNSEEN if r["ok"] and r.get("held") is False else r["error"])
        if not r["ok"]:
            return False, f"{s.title} failed: {r['error']}", number
        if r.get("held") is False:
            return False, (f"Windows reported no error for \"{s.title}\", but when I looked, it wasn't so. Don't count on it. (Change {number}.)"
                           + (f" \"Undo change {number}\" takes back whatever did happen." if o.undo else "")), number
        look = readback.manual(o.id)
        if r.get("held"):
            line = f"Done and checked: {s.title}. (Change {number}.)"
        else:
            line = f"Done, but not checked: {s.title}. (Change {number}.)" + (f" {look}." if look else " I couldn't read the result back.")
        body = show(r["output"], 15)
        if body:
            line += "\n" + body
        if r.get("after") not in (None, "", []):
            line += f"\nNow: {show(r['after'], 5).removeprefix('- ')}"
        return True, line + (f"\n{o.note}" if o.note else ""), number

    # ------------------------------------------------------------------ your own scripts and routines
    @staticmethod
    def _missing(kind: str, name: str) -> dict:
        """Say that a saved thing doesn't exist.

        Args:
            kind (str): What it is.
            name (str): Its name.

        Returns:
            dict: The reply.
        """
        return _ok(f"There is no {kind} called {name}.", status="missing")

    def _do_run_script(self, req: Request, text: str) -> dict:
        """Run, schedule or unschedule PowerShell you wrote, after showing it in full.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The question.
        """
        a, name = req.args, req.args.get("name", "")
        code = a.get("code") or self.store.script("script", name)
        if req.action != "unschedule":
            if code is None:
                return self._missing("script", name)
            if len(code) > 6000:
                return _ok("That script is too long to show you in full, so I won't run it. Save it as a file and run it yourself.", status="too_long")
        file = re.sub(r"[^\w-]+", "-", name.lower()).strip("-")
        params = {"name": name, "file": file, "folder": str(Path(self.config.get("data_dir", "data/tethys")).resolve() / "scripts"), "code": code, "time": a.get("time", "")}
        if req.action == "schedule":
            return self._ask(_Plan([Step(_SCHEDULE, params)], text))
        if req.action == "unschedule":
            return self._ask(_Plan([Step(_UNSCHEDULE, {**params, "code": ""})], text))
        o = Op(**{**_CODE.__dict__, "admin": bool(a.get("admin")), "title": f"Run your script {name}" if name else _CODE.title})
        return self._ask(_Plan([Step(o, {"code": code})], text))

    def _do_scripts(self, req: Request, text: str) -> dict:
        """Keep your scripts and routines. Saving one runs nothing.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The reply.
        """
        kind = "routine" if "routine" in req.action else "script"
        verb, name = req.action.split("_")[0], req.args.get("name", "")
        if verb == "save":
            body = req.args["code"]
            if kind == "routine":
                body = "\n".join(p.strip() for p in re.split(r"[;\n]", body) if p.strip())
                self._routine_steps(body)
            old = self.store.save_script(kind, name, body)
            return _ok(f"{'Replaced' if old else 'Saved'} the {kind} {name}. Say \"run my laptop {kind} {name}\" to use it.", status="saved")
        if verb == "list":
            names = self.store.scripts(kind)
            return _ok(f"Your laptop {kind}s: {', '.join(names)}." if names else f"You have no laptop {kind}s.", names=names)
        if verb == "delete":
            return _ok(f"Deleted the {kind} {name}.", status="deleted") if self.store.delete_script(kind, name) else self._missing(kind, name)
        body = self.store.script(kind, name)
        return self._missing(kind, name) if body is None else _ok(f"{name}:\n```\n{body}\n```", body=body)

    # ------------------------------------------------------------------ history and undo
    def _do_history(self, req: Request, text: str) -> dict:
        """Show past changes.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The changes.
        """
        if req.action == "one":
            c = self.store.change(int(req.args["id"]))
            if c is None:
                return self._missing("change", req.args["id"])
            s = f"Change {c['id']}, {_when(c['started_at'])}: {c['title']} ({self._state(c)}).\nYou said: {c['request']}\n```powershell\n{c['script']}\n```"
            for k, v in (("Before", c["before"]), ("After", c["after"]), ("Output", c["output"])):
                if v not in (None, "", []):
                    s += f"\n{k}: {show(v, 10)}"
            return _ok(s + (f"\nError: {c['error']}" if c["error"] else ""), change=c)
        rows = self.store.changes()
        if not rows:
            return _ok("I haven't changed anything on this laptop.", changes=[])
        return _ok("My changes, newest first:\n" + "\n".join(f"{c['id']}. {_when(c['started_at'])}: {c['title']} ({self._state(c)})" for c in rows)
                   + "\nSay \"show laptop change 3\" for the details of one, or \"undo laptop change 3\".", changes=[c["id"] for c in rows])

    @staticmethod
    def _state(c: dict) -> str:
        """A change's state in words.

        Args:
            c (dict): The change.

        Returns:
            str: Such as ``done, undone since``.
        """
        return {"done": "done", "failed": "failed", "running": "still running", "unknown": "I don't know how it ended"}[c["state"]] + (", undone since" if c["undone_at"] else "")

    def _undo_op(self, c: dict) -> Optional[Op]:
        """The operation behind a change, if it can be undone.

        Args:
            c (dict): The change.

        Returns:
            Optional[Op]: The operation, or None.
        """
        o = CATALOG.get(c["op"]) or {"script.schedule": _SCHEDULE}.get(c["op"])
        return o if o and o.undo else None

    def _do_undo(self, req: Request, text: str) -> dict:
        """Offer to undo a change.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The question.
        """
        if req.action == "one":
            c = self.store.change(int(req.args["id"]))
            if c is None:
                return self._missing("change", req.args["id"])
            if c["state"] != "done" or c["undone_at"]:
                return _ok(f"There is nothing to undo: change {c['id']} is {self._state(c)}.", status="nothing")
            return self._offer_undo([c], text)
        rows = self.store.last_plan()
        return self._offer_undo(rows, text) if rows else _ok("There is no change of mine to undo.", status="nothing")

    def _offer_undo(self, rows: list[dict], text: str) -> dict:
        """Show what undoing would do and ask.

        Args:
            rows (list[dict]): The changes, newest first.
            text (str): What you said.

        Returns:
            dict: The question.
        """
        good = [c for c in rows if self._undo_op(c)]
        bad = [c for c in rows if not self._undo_op(c)]
        cannot = "".join(f"\nI can't undo change {c['id']}: {c['title']}." for c in bad)
        if not good:
            note = (CATALOG[bad[0]["op"]].note if bad and bad[0]["op"] in CATALOG else "")
            return _ok(cannot.strip() + (f" {note}" if note else ""), status="cannot_undo")
        steps = []
        newer = self.store.changes(since=min(c["started_at"] for c in good), limit=500)
        ids, warn = {c["id"] for c in good}, ""
        for c in good:
            o = self._undo_op(c)
            steps.append(Step(Op(id="undo", title=f"Undo change {c['id']}: {c['title']}", phrases=(), script=o.undo, admin=o.admin, undo="-"), c["params"]))    # type: ignore[union-attr]
            if any(n["op"] == c["op"] and n["id"] > c["id"] and n["id"] not in ids and n["state"] == "done" and not n["undone_at"] for n in newer):
                warn = "\nI changed the same kind of setting again later; this may overwrite that newer change."
        r = self._ask(_Plan(steps, text, undo=good))
        r["response"] = r["response"].replace("\nSay yes", f"{cannot}{warn}\nSay yes")
        return r

    def _carry_out_undo(self, rows: list[dict], request: str) -> dict:
        """Put back what each change replaced, newest first.

        Args:
            rows (list[dict]): The changes.
            request (str): What you said.

        Returns:
            dict: What happened.
        """
        lines, group = [], secrets.token_hex(6)
        for c in rows:
            o = self._undo_op(c)
            title = f"Undo change {c['id']}: {c['title']}"
            number = self.store.begin(group, "undo", title, c["params"], request, o.undo, o.admin)          # type: ignore[union-attr]
            try:
                r = self._runner.run(o.undo, c["params"], state=c["before"], verify=o.verify, admin=o.admin, window=o.window, timeout=max(o.timeout, 120), check=readback.after_undo(o))    # type: ignore[union-attr]
            except RunnerError as exc:
                self.store.finish(number, "failed", error=str(exc))
                return _ok("\n".join([*lines, f"{title}: {exc}"]), status="failed")
            self.store.finish(number, "done" if r["ok"] else "failed", r, r["error"])
            if not r["ok"]:
                return _ok("\n".join([*lines, f"I couldn't undo change {c['id']}: {r['error']}"]), status="failed")
            if r.get("held") is False:
                return _ok("\n".join([*lines, f"I undid change {c['id']} without an error, but when I looked, the old state wasn't back. Look at it yourself: {c['title']}."]), status="unknown")
            self.store.mark_undone(c["id"])
            lines.append(f"Undone{' and checked' if r.get('held') else ', but not checked'}: {c['title']}.")
        return _ok("\n".join(lines), status="undone")

    # ------------------------------------------------------------------ snapshots and reports
    def _look(self) -> dict:
        """Read the laptop's current setup.

        Returns:
            dict: Section -> item -> value.

        Raises:
            RunnerError: If it couldn't be read.
        """
        r = self._runner.run(inventory.SCRIPT, {"watch": inventory.watched()}, timeout=600)
        if not r["ok"] or not r["output"] or not isinstance(r["output"][0], dict):
            raise RunnerError(f"I couldn't read the laptop's setup: {r['error'] or 'no result'}")
        return r["output"][0]

    def _do_snapshot(self, req: Request, text: str) -> dict:
        """Take or delete a snapshot.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The reply.
        """
        if req.action == "delete":
            return _ok(f"Deleted the snapshot {req.args['name']}.", status="deleted") if self.store.delete_snapshot(req.args["name"]) else self._missing("snapshot", req.args["name"])
        name = req.args.get("name") or datetime.now().strftime("%Y-%m-%d %H.%M.%S")
        data = self._look()
        try:
            self.store.save_snapshot(name, data)
        except ValueError as exc:
            return _ok(str(exc), status="exists")
        failed = [inventory.SECTIONS[s] for s in inventory.SECTIONS if "(could not read)" in (data.get(s) or {})]
        return _ok(f"Took the snapshot {name}: " + self._counts(data) + "." + (f" I couldn't read: {', '.join(failed)}." if failed else "")
                   + " It records settings; it is not a backup of your files.", status="taken", name=name)

    @staticmethod
    def _counts(data: dict) -> str:
        """How much a snapshot holds.

        Args:
            data (dict): Its sections.

        Returns:
            str: Such as ``Services 280, Drivers 140``.
        """
        return ", ".join(f"{t} {len(data[s])}" for s, t in inventory.SECTIONS.items() if data.get(s) and "(could not read)" not in data[s])

    def _do_compare(self, req: Request, text: str) -> dict:
        """List snapshots, or show what changed.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The differences.
        """
        if req.action == "list":
            rows = self.store.snapshots()
            return _ok("Snapshots, newest first:\n" + "\n".join(f"- {r['name']} ({_when(r['taken_at'])})" for r in rows) if rows else "There are no snapshots. Say \"take a laptop snapshot\".",
                       snapshots=[r["name"] for r in rows])
        old = self.store.snapshot(req.args.get("name", ""))
        if old is None:
            return self._missing("snapshot", req.args["name"]) if req.args.get("name") else _ok("There is no snapshot to compare with yet. Say \"take a laptop snapshot\" first.", status="missing")
        if req.action == "two":
            new = self.store.snapshot(req.args["other"])
            if new is None:
                return self._missing("snapshot", req.args["other"])
            if new["taken_at"] < old["taken_at"]:
                old, new = new, old
        else:
            if not self._windows():
                return _ok("I can only look at a Windows laptop, and this isn't Windows.", status="not_windows")
            new = {"name": "now", "taken_at": time.time(), "data": self._look()}
        diff = inventory.compare(old["data"], new["data"])
        mine = [c for c in self.store.changes(since=old["taken_at"], limit=1000) if c["state"] == "done" and c["started_at"] <= new["taken_at"]]
        if req.action == "unknown":
            diff = {s: d for s, items in diff.items() if (d := {k: v for k, v in items.items() if not inventory.explained(s, k, mine)})}
        head = f"Since {old['name']} ({_when(old['taken_at'])})" + (f" until {new['name']}" if new["name"] != "now" else "")
        if not diff:
            return _ok(f"{head}: {'nothing changed that I did not do myself' if req.action == 'unknown' else 'nothing changed'}.", differences={})
        lines = [head + (", these changed and I didn't do it:" if req.action == "unknown" else ":")]
        for s, items in diff.items():
            lines.append(f"{inventory.SECTIONS[s]} ({len(items)}):")
            for k, (a, b) in list(items.items())[:12]:
                mark = " (I did this)" if req.action != "unknown" and inventory.explained(s, k, mine) else ""
                lines.append(f"- {k[:120]}: " + (f"added, {b[:120]}" if a is None else f"removed, was {a[:120]}" if b is None else f"{a[:120]} -> {b[:120]}") + mark)
            if len(items) > 12:
                lines.append(f"- ... and {len(items) - 12} more")
        if req.action == "unknown":
            lines.append("Windows updates, installers and you yourself cause changes like these too, so this list is a starting point and not proof of tampering.")
        return _ok("\n".join(lines), differences=diff)

    def _do_restore(self, req: Request, text: str) -> dict:
        """Offer to undo everything Tethys changed since a snapshot.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The question.
        """
        snap = self.store.snapshot(req.args["name"])
        if snap is None:
            return self._missing("snapshot", req.args["name"])
        rows = [c for c in self.store.changes(since=snap["taken_at"], limit=1000) if c["state"] == "done" and not c["undone_at"] and c["op"] != "undo"]
        if not rows:
            return _ok("I have changed nothing since then, so there is nothing to take back. For changes made by something else, say "
                       f"\"compare my laptop with snapshot {snap['name']}\", or use a Windows restore point.", status="nothing")
        r = self._offer_undo(rows, text)
        r["response"] = f"This takes back my own changes since {snap['name']}, newest first. It doesn't touch what others changed.\n" + r["response"]
        return r

    def _do_report(self, req: Request, text: str) -> dict:
        """Show an inventory, or write a report.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The inventory, or where the report is.
        """
        snap = self.store.snapshot()
        if req.action == "inventory":
            if snap is None:
                return _ok("I have no inventory yet. Say \"take a laptop snapshot\" first.", status="missing")
            want = req.args.get("name", "").lower()
            if not want:
                return _ok(f"From {_when(snap['taken_at'])}: {self._counts(snap['data'])}. Say, for example, \"show laptop inventory of drivers\".", sections=list(snap["data"]))
            key = next((s for s, t in inventory.SECTIONS.items() if want in (s, t.lower())), None) or next((s for s, t in inventory.SECTIONS.items() if want in t.lower() or s in want), None)
            if key is None:
                return _ok("I keep: " + ", ".join(t.lower() for t in inventory.SECTIONS.values()) + ".", status="missing")
            return _ok(f"{inventory.SECTIONS[key]} on {_when(snap['taken_at'])}:\n" + show([{"item": k, "is": v} for k, v in snap["data"].get(key, {}).items()]), items=snap["data"].get(key))
        rows = self.store.changes(limit=1000)
        out = ["# Laptop administration report", "", f"Made {_when(time.time())}.", "", "## Changes made by Tethys", ""]
        out += [f"- {c['id']}. {_when(c['started_at'])}: {c['title']} ({self._state(c)})" + (f". Error: {c['error']}" if c["error"] else "") for c in rows] or ["None."]
        old = self.store.snapshots()
        if len(old) > 1:
            first, last = self.store.snapshot(old[-1]["name"]), self.store.snapshot(old[0]["name"])
            out += ["", f"## Differences between {first['name']} and {last['name']}", ""]                       # type: ignore[index]
            for s, items in inventory.compare(first["data"], last["data"]).items():                             # type: ignore[index]
                out += [f"### {inventory.SECTIONS[s]}", ""] + [f"- {k}: {a} -> {b}" for k, (a, b) in items.items()] + [""]
        if snap:
            for s, t in inventory.SECTIONS.items():
                if s != "permissions":
                    out += ["", f"## {t} ({_when(snap['taken_at'])})", ""] + [f"- {k}: {v}" for k, v in (snap["data"].get(s) or {}).items()]
        else:
            out += ["", "There is no snapshot yet, so this report has no inventory. Say \"take a laptop snapshot\" and ask again."]
        path = Path(self.config.get("data_dir", "data/tethys")) / "reports" / f"laptop-{datetime.now():%Y%m%d-%H%M%S}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        return _ok(f"The report is in {path.resolve()}: {len(rows)} changes" + (f", with the inventory from {_when(snap['taken_at'])}." if snap else ", without an inventory because there is no snapshot yet."), path=str(path))

    # ------------------------------------------------------------------ what it can do
    def _do_capabilities(self, req: Request, text: str) -> dict:
        """List what you can ask for.

        Args:
            req (Request): The request.
            text (str): What you said.

        Returns:
            dict: The areas, or the phrases of one area.
        """
        areas: dict[str, list[Op]] = {}
        for o in CATALOG.values():
            areas.setdefault(o.id.split(".")[0], []).append(o)
        want = (req.args.get("name") or req.args.get("other") or "").lower().strip()
        if not want:
            return _ok(f"I have {len(CATALOG)} operations, in these areas: {', '.join(areas)}. Say \"what can tethys do about disk\" for one of them. I also keep a history, "
                       "undo, snapshots, reports, and your own laptop scripts and routines.", areas={a: len(o) for a, o in areas.items()})
        if want in ("office", "libreoffice", "writer", "calc", "impress", "draw"):
            from core.odf_tools import soffice
            from importlib.util import find_spec
            native, pdf = find_spec("odf") is not None, bool(soffice())
            return _ok(("Editable ODT, ODS, ODP and ODG generation available. " if native else "Install odfpy for native files. ")
                       + ("LibreOffice executable found." if pdf else "LibreOffice executable not found."),
                       native_odf=native, libreoffice_detected=pdf)
        found = areas.get(want) or areas.get(want.rstrip("s")) or [o for o in CATALOG.values() if want.rstrip("s") in f"{o.id} {o.title}".lower()]
        if not found:
            return _ok(f"I have nothing about {want}. My areas are: {', '.join(areas)}.", status="missing")
        return _ok(f"About {want}:\n" + "\n".join(f"- {example(o.phrases[0])}" + ("" if o.risk != RISKY else " (needs a typed phrase)") for o in found[:60]), operations=[o.id for o in found])
