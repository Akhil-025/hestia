"""
core/plans.py

Plans: the only way one module gets other modules to *do* things.

A plan is a short, persisted list of steps that Hecate runs in order. Each step
names a registry intent and its arguments; arguments may refer to earlier
steps' results (``"{{steps.0.data.id}}"``, ``"{{steps.1.response}}"``).

* **Preview** first: :meth:`PlanRunner.preview` says what will happen, in order,
  and which steps will wait for a yes.
* **Policy**: a step whose intent is at autonomy level L0 or L1
  (``core/autonomy.py``), or that is marked ``needs_confirm``, stops the plan in
  ``awaiting_confirmation`` until the user approves that step. Plans a module
  *proposes* never run until the user approves them.
* **Persistence**: plans live in SQLite and survive a restart; ``resume``
  carries on from the step that was next.
* **Caps**: at most :data:`MAX_STEPS` steps and :data:`MAX_SECONDS` of running
  time per run.
* **Undo**: every step that writes shares one undo group (the plan id), so
  "undo that plan" reverses all of it, including rows the plan created.
* **Failure**: each step's ``on_fail`` is ``stop``, ``skip`` or ``compensate``
  (stop and undo everything the plan has done so far).

Modules never call this to act directly; they publish events or propose plans.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from core import trace
from core.safe_sqlite import SafeConnection

from core.outcome import PROVEN, consequential, outcome

logger = logging.getLogger(__name__)

MAX_STEPS = 20
MAX_SECONDS = 120.0
ON_FAIL = ("stop", "skip", "compensate")
ORIGINS = ("user", "heartbeat", "proposal", "rule")
STATUSES = ("proposed", "ready", "running", "paused", "awaiting_confirmation", "done", "failed", "cancelled",
            "undone")
_REF_RE = re.compile(r"\{\{\s*steps\.(\d+)\.([A-Za-z0-9_.]+)\s*\}\}")
_WRITE_RISKS = ("WRITE", "DESTRUCTIVE")


class PlanError(ValueError):
    """Raised for a plan that is malformed or asked to do something it may not."""


@dataclass
class PlanStep:
    """One step of a plan."""

    intent: str
    args: dict = field(default_factory=dict)
    module: Optional[str] = None
    on_fail: str = "stop"
    needs_confirm: bool = False
    label: str = ""

    def describe(self) -> str:
        """Return a one-line description of the step.

        Returns:
            str: The label, or the intent written as words.
        """
        return self.label or self.intent.replace("_", " ")


@dataclass
class Plan:
    """A plan and its progress."""

    id: str
    title: str
    steps: list[PlanStep]
    origin: str = "user"
    status: str = "ready"
    cursor: int = 0
    results: list[dict] = field(default_factory=list)
    approved: list[int] = field(default_factory=list)
    correlation_id: Optional[str] = None
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    error: str = ""

    def to_json(self) -> str:
        """Serialise the plan.

        Returns:
            str: JSON text.
        """
        return json.dumps(asdict(self), ensure_ascii=False, default=str)

    @classmethod
    def from_json(cls, text: str) -> "Plan":
        """Rebuild a plan from :meth:`to_json` output.

        Args:
            text (str): JSON text.

        Returns:
            Plan: The plan.
        """
        doc = json.loads(text)
        doc["steps"] = [PlanStep(**s) for s in doc.get("steps", [])]
        return cls(**doc)


class PlanStore:
    """Plans kept in SQLite (``:memory:`` when no path is given)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        """Open or create the store.

        Args:
            path (Optional[Path]): Database file. Optional; in memory when omitted.
        """
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False, factory=SafeConnection)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute("CREATE TABLE IF NOT EXISTS plans (id TEXT PRIMARY KEY, status TEXT, "
                               "updated REAL, doc TEXT NOT NULL)")

    def save(self, plan: Plan) -> None:
        """Insert or update *plan*.

        Args:
            plan (Plan): The plan to save.
        """
        plan.updated = time.time()
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO plans (id, status, updated, doc) VALUES (?,?,?,?)",
                               (plan.id, plan.status, plan.updated, plan.to_json()))

    def get(self, plan_id: str) -> Optional[Plan]:
        """Load one plan.

        Args:
            plan_id (str): The plan's name.

        Returns:
            Optional[Plan]: The plan, or None when it does not exist.
        """
        with self._lock:
            row = self._conn.execute("SELECT doc FROM plans WHERE id=?", (plan_id,)).fetchone()
        return Plan.from_json(row[0]) if row else None

    def list(self, status: Optional[str] = None, limit: int = 20) -> list[Plan]:
        """List plans, newest first.

        Args:
            status (Optional[str]): Only plans in this status. Optional.
            limit (int): Maximum number of plans to return. Defaults to ``20``.

        Returns:
            list[Plan]: The plans.
        """
        sql, args = "SELECT doc FROM plans", []
        if status:
            sql, args = sql + " WHERE status=?", [status]
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY updated DESC LIMIT ?", (*args, int(limit))).fetchall()
        return [Plan.from_json(r[0]) for r in rows]

    def close(self) -> None:
        """Close the database."""
        with self._lock:
            self._conn.close()


class PlanRunner:
    """Creates, previews, runs, pauses, resumes and undoes plans."""

    def __init__(self, execute: Callable[[str, str, dict, dict], Optional[dict]],
                 get_module: Callable[[str], Any] = lambda name: None,
                 policy: Any = None, store: Optional[PlanStore] = None, undo: Any = None,
                 max_steps: int = MAX_STEPS, max_seconds: float = MAX_SECONDS, clock=time.monotonic) -> None:
        """Create a runner.

        Args:
            execute (Callable[[str, str, dict, dict], Optional[dict]]): ``execute(module, intent, entities,
                context)`` runs one intent and returns the module's response dict (the orchestrator's
                ``call_module``).
            get_module (Callable[[str], Any]): Returns a module object by name, for undo snapshots.
                Defaults to a function returning None.
            policy (Any): An ``AutonomyPolicy``; a fresh default policy when omitted. Optional.
            store (Optional[PlanStore]): Where plans are kept; in memory when omitted. Optional.
            undo (Any): An ``UndoJournal``; the shared journal when omitted. Optional.
            max_steps (int): Most steps a plan may have. Defaults to ``MAX_STEPS``.
            max_seconds (float): Longest a single run may take. Defaults to ``MAX_SECONDS``.
            clock: Monotonic clock function. Defaults to ``time.monotonic``.
        """
        from core.autonomy import AutonomyPolicy
        from core.undo import UNDO
        self._execute = execute
        self._get_module = get_module
        self.policy = policy or AutonomyPolicy()
        self.store = store or PlanStore()
        self.undo = undo or UNDO
        self.max_steps, self.max_seconds, self._clock = int(max_steps), float(max_seconds), clock
        self._paused: set[str] = set()
        self._active: set = set()
        self._lock = threading.Lock()

    # -- creating --------------------------------------------------------------
    def create(self, title: str, steps: list, origin: str = "user") -> Plan:
        """Check and save a new plan. Nothing runs yet.

        Args:
            title (str): What the plan is for.
            steps (list): ``PlanStep`` objects or dicts with the same fields.
            origin (str): ``user``, ``heartbeat``, ``proposal`` or ``rule``. Defaults to ``'user'``.

        Returns:
            Plan: The saved plan; a module's proposal starts as ``proposed``.

        Raises:
            PlanError: If the plan is empty, too long, names an unknown intent or has a bad reference.
        """
        if origin not in ORIGINS:
            raise PlanError(f"origin must be one of {ORIGINS}")
        built = [s if isinstance(s, PlanStep) else PlanStep(**s) for s in steps]
        if not built:
            raise PlanError("A plan needs at least one step.")
        if len(built) > self.max_steps:
            raise PlanError(f"A plan may have at most {self.max_steps} steps; this one has {len(built)}.")
        from modules.hecate.intent_registry import ALL_INTENTS, module_for_intent
        for i, step in enumerate(built):
            if step.intent not in ALL_INTENTS:
                raise PlanError(f"Step {i + 1}: unknown intent {step.intent!r}.")
            if step.on_fail not in ON_FAIL:
                raise PlanError(f"Step {i + 1}: on_fail must be one of {ON_FAIL}.")
            step.module = step.module or module_for_intent(step.intent)
            for ref in _REF_RE.findall(json.dumps(step.args)):
                if int(ref[0]) >= i:
                    raise PlanError(f"Step {i + 1} refers to step {int(ref[0]) + 1}, which has not run yet.")
        plan = Plan(id=trace.new_id()[:12], title=title.strip() or "Plan", steps=built, origin=origin,
                    status="proposed" if origin == "proposal" else "ready",
                    correlation_id=trace.current_correlation())
        self.store.save(plan)
        return plan

    def preview(self, plan_id: str) -> str:
        """Describe what a plan will do, in order.

        Args:
            plan_id (str): The plan's name.

        Returns:
            str: A numbered list of steps, marking those that will wait for a yes.

        Raises:
            PlanError: If ``plan is None``.
        """
        plan = self.store.get(plan_id)
        if plan is None:
            raise PlanError(f"No plan {plan_id!r}.")
        lines = [f"Plan: {plan.title}" + (" (proposed, needs your go-ahead)" if plan.status == "proposed" else "")]
        for i, step in enumerate(plan.steps):
            lvl = self.policy.level_for(step.intent)
            ask = step.needs_confirm or self.policy.needs_confirmation(step.intent)
            mark = "done" if i < plan.cursor else ("asks first" if ask and i not in plan.approved else lvl.label)
            lines.append(f"{i + 1}. {step.describe()} [{step.module}] ({mark})")
        return "\n".join(lines)

    # -- running ---------------------------------------------------------------
    def approve(self, plan_id: str, step: Optional[int] = None) -> Plan:
        """Approve a proposed plan, or one step that is waiting for a yes.

        Args:
            plan_id (str): The plan's name.
            step (Optional[int]): Zero-based step to approve; the waiting step when omitted. Optional.

        Returns:
            Plan: The updated plan (not yet run).

        Raises:
            PlanError: If ``plan is None``.
        """
        plan = self.store.get(plan_id)
        if plan is None:
            raise PlanError(f"No plan {plan_id!r}.")
        if plan.status == "proposed":
            plan.status = "ready"
        idx = plan.cursor if step is None else int(step)
        if idx not in plan.approved:
            plan.approved.append(idx)
        if plan.status == "awaiting_confirmation":
            plan.status = "ready"
        self.store.save(plan)
        return plan

    def pause(self, plan_id: str) -> None:
        """Ask a running plan to stop before its next step.

        Args:
            plan_id (str): The plan's name.
        """
        with self._lock:
            self._paused.add(plan_id)

    def cancel(self, plan_id: str) -> Optional[Plan]:
        """Cancel a plan that has not finished. Steps already done stay done.

        Args:
            plan_id (str): The plan's name.

        Returns:
            Optional[Plan]: The cancelled plan, or None when it does not exist.
        """
        plan = self.store.get(plan_id)
        if plan is None:
            return None
        if plan.status not in ("done", "failed", "undone"):
            plan.status = "cancelled"
            self.store.save(plan)
        return plan

    def run(self, plan_id: str, stop_after: Optional[int] = None) -> Plan:
        """Run a plan from its next step until it ends, pauses or needs a yes.

        Args:
            plan_id (str): The plan's name.
            stop_after (Optional[int]): Pause after this many steps have run in this call. Optional.

        Returns:
            Plan: The plan in its new state.

        Raises:
            PlanError: If ``plan is None``.
        """
        plan = self.store.get(plan_id)
        if plan is None:
            raise PlanError(f"No plan {plan_id!r}.")
        with self._lock:
            if plan.status == "running" and plan_id not in self._active:
                # Hestia stopped in the middle of a step.
                from core.autonomy import risk_of
                writes = plan.cursor < len(plan.steps) and risk_of(plan.steps[plan.cursor].intent) != "READ"
                plan.status = "needs_check" if writes else "paused"
                plan.error = _check_text(plan) if writes else ""
                self.store.save(plan)
            if plan.status not in ("ready", "paused") or plan_id in self._active:
                return plan
            self._active.add(plan_id)
        try:
            return self._run(plan, stop_after)
        finally:
            with self._lock:
                self._active.discard(plan_id)

    def settle(self, plan_id: str, happened: bool) -> Optional[Plan]:
        """You looked: say whether the unclear step happened. Nothing runs until you approve the plan again.

        Args:
            plan_id (str): The plan's name.
            happened (bool): Whether the step took effect.

        Returns:
            Optional[Plan]: The plan, or None when none is waiting to be checked.
        """
        plan = self.store.get(plan_id)
        if plan is None or plan.status != "needs_check":
            return None
        if happened:
            plan.cursor += 1
        plan.status, plan.error = ("done" if plan.cursor >= len(plan.steps) else "paused"), ""
        self.store.save(plan)
        return plan

    def _run(self, plan: Plan, stop_after: Optional[int]) -> Plan:
        """Runs a claimed plan.

        Args:
            plan (Plan): The plan.
            stop_after (Optional[int]): Pause after this many steps.

        Returns:
            Plan: The plan in its new state.
        """
        plan_id = plan.id
        with self._lock:
            self._paused.discard(plan_id)
        started = self._clock()
        ran = 0
        with trace.request(plan.correlation_id):
            plan.status = "running"
            self.store.save(plan)
            while plan.cursor < len(plan.steps):
                with self._lock:
                    if plan_id in self._paused:
                        self._paused.discard(plan_id)
                        plan.status = "paused"
                        break
                if stop_after is not None and ran >= stop_after:
                    plan.status = "paused"
                    break
                if self._clock() - started > self.max_seconds:
                    plan.status, plan.error = "paused", "Stopped at the time limit; resume to continue."
                    break
                step = plan.steps[plan.cursor]
                if (step.needs_confirm or self.policy.needs_confirmation(step.intent)) \
                        and plan.cursor not in plan.approved:
                    plan.status = "awaiting_confirmation"
                    break
                result = self._run_step(plan, step)
                ran += 1
                if result == "ok" or result == "skipped":
                    plan.cursor += 1
                    self.store.save(plan)                              # a crash in the next step must not forget this one
                    continue
                if result == "needs_confirmation":
                    plan.status = "awaiting_confirmation"
                    break
                if result == "unknown":
                    # Never skip, undo or repeat something that may have happened.
                    plan.status, plan.error = "needs_check", _check_text(plan)
                    break
                # failed
                if step.on_fail == "skip":
                    plan.cursor += 1
                    self.store.save(plan)
                    continue
                plan.status = "failed"
                plan.error = f"Step {plan.cursor + 1} ({step.describe()}) failed."
                if step.on_fail == "compensate":
                    res = self.undo.undo_group(plan.id)
                    plan.error += " " + res.get("text", "")
                    plan.status = "undone"
                break
            else:
                plan.status = "done"
            self.store.save(plan)
        return plan

    def resume(self, plan_id: str) -> Plan:
        """Carry on with a paused plan.

        Args:
            plan_id (str): The plan's name.

        Returns:
            Plan: The plan in its new state.
        """
        return self.run(plan_id)

    def undo_plan(self, plan_id: str) -> dict:
        """Undo everything a plan wrote, as one action.

        Args:
            plan_id (str): The plan's name.

        Returns:
            dict: The undo result (``ok``, ``text``, ``restored``, ``skipped``, ``steps``).
        """
        res = self.undo.undo_group(plan_id)
        plan = self.store.get(plan_id)
        final = [r["step"] + 1 for r in (plan.results if plan else []) if r.get("recovery") == "final" and r.get("state") in ("done", "unknown", "pending")]
        if final:
            res = {**res, "final_steps": final, "text": (str(res.get("text") or "") + " Not undone, because it can't be called back: step "
                                                         + ", ".join(map(str, final)) + ".").strip()}
        if plan is not None and res.get("steps"):
            plan.status = "undone"
            self.store.save(plan)
        return res

    # -- internals -------------------------------------------------------------
    def _run_step(self, plan: Plan, step: PlanStep) -> str:
        """Run one step and record its result.

        Args:
            plan (Plan): The plan being run.
            step (PlanStep): The step to run.

        Returns:
            str: ``ok``, ``failed`` or ``needs_confirmation``.
        """
        from core.autonomy import risk_of
        from modules.hecate.intent_registry import strip_module_prefix
        try:
            args = _resolve(step.args, plan.results)
        except PlanError as exc:
            plan.results.append({"step": plan.cursor, "ok": False, "response": str(exc), "data": {}})
            return "failed"
        local_intent = strip_module_prefix(step.intent)
        pending = None
        if risk_of(step.intent) in _WRITE_RISKS:
            mod = self._get_module(step.module)
            if mod is not None:
                pending = self.undo.begin(step.module, mod, step.intent, step.describe(),
                                          group=plan.id, track_added=True)
        raised = False
        try:
            raw = self._execute(step.module, local_intent, dict(args), {"plan_id": plan.id})
        except Exception as exc:
            logger.exception("Plan %s step %d raised.", plan.id, plan.cursor + 1)
            raised = True
            raw = {"response": f"{type(exc).__name__}: {exc}", "error": True}
        if pending is not None:
            self.undo.commit(pending)
        strict = consequential(step.intent)
        state = outcome(raw, writes=risk_of(step.intent) != "READ", proof=step.intent in PROVEN)
        if strict and raised:
            state = "unknown"                   # it raised part-way: it may have gone out
        ok = state == "done"
        entry = {"step": plan.cursor, "state": state, "recovery": "reversible" if pending is not None else "final" if strict else "none", "ok": ok, "response": raw.get("response", "") if isinstance(raw, dict) else "",
                 "data": (raw or {}).get("data") or {} if isinstance(raw, dict) else {},
                 "confidence": float((raw or {}).get("confidence") or 0.0) if isinstance(raw, dict) else 0.0}
        if isinstance(raw, dict) and raw.get("needs_confirmation"):
            entry["ok"] = False
            plan.results.append(entry)
            return "needs_confirmation"
        plan.results.append(entry)
        if ok:
            return "ok"
        return "unknown" if state in ("unknown", "pending") else "failed"


def _check_text(plan: Plan) -> str:
    """What to tell you about an unclear step.

    Args:
        plan (Plan): The plan.

    Returns:
        str: The words.
    """
    return (f"I can't tell whether step {plan.cursor + 1} happened. Check it, then say \"plan {plan.id[:6]} step happened\" "
            f"or \"plan {plan.id[:6]} step did not happen\".")


def _succeeded(raw: Any) -> bool:
    """Return whether a module's response counts as success.

    Args:
        raw (Any): The module's response.

    Returns:
        bool: True only when the response shows the work is done.
    """
    return outcome(raw) == "done"


def _resolve(value: Any, results: list[dict]) -> Any:
    """Replace ``{{steps.N.path}}`` references with earlier steps' results.

    A string that is exactly one reference becomes the referenced value itself
    (keeping its type); references inside longer text are substituted as text.

    Args:
        value (Any): An argument value, possibly nested.
        results (list[dict]): Results of the steps run so far.

    Returns:
        Any: The value with references filled in.

    Raises:
        PlanError: If a reference points at a step or field that does not exist.
    """
    if isinstance(value, dict):
        return {k: _resolve(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, results) for v in value]
    if not isinstance(value, str) or "{{" not in value:
        return value

    def lookup(idx: str, path: str) -> Any:
        """Return the value at *path* in step *idx*'s result.

        Args:
            idx (str): Step number as text.
            path (str): Dotted path inside the result.

        Returns:
            Any: The referenced value.

        Raises:
            PlanError: If the step or field is missing.
        """
        by_step = {r["step"]: r for r in results}
        cur: Any = by_step.get(int(idx))
        if cur is None:
            raise PlanError(f"Step {int(idx) + 1} has no result to refer to.")
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise PlanError(f"Step {int(idx) + 1}'s result has no {path!r}.")
        return cur

    whole = _REF_RE.fullmatch(value.strip())
    if whole:
        return lookup(whole.group(1), whole.group(2))
    return _REF_RE.sub(lambda m: str(lookup(m.group(1), m.group(2))), value)
