# core/plans.py

[Source](../../../core/plans.py) · [Index](../README.md)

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

## PlanError

```python
class PlanError(ValueError)
```

Raised for a plan that is malformed or asked to do something it may not.

## PlanStep

```python
class PlanStep
```

One step of a plan.

### PlanStep.describe

```python
describe() -> str
```

Return a one-line description of the step.

**Returns**

- `str`: The label, or the intent written as words.

## Plan

```python
class Plan
```

A plan and its progress.

### Plan.to_json

```python
to_json() -> str
```

Serialise the plan.

**Returns**

- `str`: JSON text.

### Plan.from_json

```python
from_json(text: str) -> 'Plan'
```

Rebuild a plan from :meth:`to_json` output.

**Arguments**

- `text` (`str`): JSON text.

**Returns**

- `Plan`: The plan.

## PlanStore

```python
class PlanStore
```

Plans kept in SQLite (``:memory:`` when no path is given).

### PlanStore.__init__

```python
__init__(path: Optional[Path]=None) -> None
```

Open or create the store.

**Arguments**

- `path` (`Optional[Path]`): Database file. Optional; in memory when omitted.

### PlanStore.save

```python
save(plan: Plan) -> None
```

Insert or update *plan*.

**Arguments**

- `plan` (`Plan`): The plan to save.

### PlanStore.get

```python
get(plan_id: str) -> Optional[Plan]
```

Load one plan.

**Arguments**

- `plan_id` (`str`): The plan's name.

**Returns**

- `Optional[Plan]`: The plan, or None when it does not exist.

### PlanStore.list

```python
list(status: Optional[str]=None, limit: int=20) -> list[Plan]
```

List plans, newest first.

**Arguments**

- `status` (`Optional[str]`): Only plans in this status. Optional.
- `limit` (`int`): Maximum number of plans to return. Defaults to ``20``.

**Returns**

- `list[Plan]`: The plans.

### PlanStore.close

```python
close() -> None
```

Close the database.

## PlanRunner

```python
class PlanRunner
```

Creates, previews, runs, pauses, resumes and undoes plans.

### PlanRunner.__init__

```python
__init__(execute: Callable[[str, str, dict, dict], Optional[dict]], get_module: Callable[[str], Any]=lambda name: None, policy: Any=None, store: Optional[PlanStore]=None, undo: Any=None, max_steps: int=MAX_STEPS, max_seconds: float=MAX_SECONDS, clock=time.monotonic) -> None
```

Create a runner.

**Arguments**

- `execute` (`Callable[[str, str, dict, dict], Optional[dict]]`): ``execute(module, intent, entities,
  context)`` runs one intent and returns the module's response dict (the orchestrator's
  ``call_module``).
- `get_module` (`Callable[[str], Any]`): Returns a module object by name, for undo snapshots.
  Defaults to a function returning None.
- `policy` (`Any`): An ``AutonomyPolicy``; a fresh default policy when omitted. Optional.
- `store` (`Optional[PlanStore]`): Where plans are kept; in memory when omitted. Optional.
- `undo` (`Any`): An ``UndoJournal``; the shared journal when omitted. Optional.
- `max_steps` (`int`): Most steps a plan may have. Defaults to ``MAX_STEPS``.
- `max_seconds` (`float`): Longest a single run may take. Defaults to ``MAX_SECONDS``.
- `clock`: Monotonic clock function. Defaults to ``time.monotonic``.

### PlanRunner.create

```python
create(title: str, steps: list, origin: str='user') -> Plan
```

Check and save a new plan. Nothing runs yet.

**Arguments**

- `title` (`str`): What the plan is for.
- `steps` (`list`): ``PlanStep`` objects or dicts with the same fields.
- `origin` (`str`): ``user``, ``heartbeat``, ``proposal`` or ``rule``. Defaults to ``'user'``.

**Returns**

- `Plan`: The saved plan; a module's proposal starts as ``proposed``.

**Raises**

- `PlanError`: If the plan is empty, too long, names an unknown intent or has a bad reference.

### PlanRunner.preview

```python
preview(plan_id: str) -> str
```

Describe what a plan will do, in order.

**Arguments**

- `plan_id` (`str`): The plan's name.

**Returns**

- `str`: A numbered list of steps, marking those that will wait for a yes.

**Raises**

- `PlanError`: If ``plan is None``.

### PlanRunner.approve

```python
approve(plan_id: str, step: Optional[int]=None) -> Plan
```

Approve a proposed plan, or one step that is waiting for a yes.

**Arguments**

- `plan_id` (`str`): The plan's name.
- `step` (`Optional[int]`): Zero-based step to approve; the waiting step when omitted. Optional.

**Returns**

- `Plan`: The updated plan (not yet run).

**Raises**

- `PlanError`: If ``plan is None``.

### PlanRunner.pause

```python
pause(plan_id: str) -> None
```

Ask a running plan to stop before its next step.

**Arguments**

- `plan_id` (`str`): The plan's name.

### PlanRunner.cancel

```python
cancel(plan_id: str) -> Optional[Plan]
```

Cancel a plan that has not finished. Steps already done stay done.

**Arguments**

- `plan_id` (`str`): The plan's name.

**Returns**

- `Optional[Plan]`: The cancelled plan, or None when it does not exist.

### PlanRunner.run

```python
run(plan_id: str, stop_after: Optional[int]=None) -> Plan
```

Run a plan from its next step until it ends, pauses or needs a yes.

**Arguments**

- `plan_id` (`str`): The plan's name.
- `stop_after` (`Optional[int]`): Pause after this many steps have run in this call. Optional.

**Returns**

- `Plan`: The plan in its new state.

**Raises**

- `PlanError`: If ``plan is None``.

### PlanRunner.settle

```python
settle(plan_id: str, happened: bool) -> Optional[Plan]
```

You looked: say whether the unclear step happened. Nothing runs until you approve the plan again.

**Arguments**

- `plan_id` (`str`): The plan's name.
- `happened` (`bool`): Whether the step took effect.

**Returns**

- `Optional[Plan]`: The plan, or None when none is waiting to be checked.

### PlanRunner._run

```python
_run(plan: Plan, stop_after: Optional[int]) -> Plan
```

Runs a claimed plan.

**Arguments**

- `plan` (`Plan`): The plan.
- `stop_after` (`Optional[int]`): Pause after this many steps.

**Returns**

- `Plan`: The plan in its new state.

### PlanRunner.resume

```python
resume(plan_id: str) -> Plan
```

Carry on with a paused plan.

**Arguments**

- `plan_id` (`str`): The plan's name.

**Returns**

- `Plan`: The plan in its new state.

### PlanRunner.undo_plan

```python
undo_plan(plan_id: str) -> dict
```

Undo everything a plan wrote, as one action.

**Arguments**

- `plan_id` (`str`): The plan's name.

**Returns**

- `dict`: The undo result (``ok``, ``text``, ``restored``, ``skipped``, ``steps``).

### PlanRunner._run_step

```python
_run_step(plan: Plan, step: PlanStep) -> str
```

Run one step and record its result.

**Arguments**

- `plan` (`Plan`): The plan being run.
- `step` (`PlanStep`): The step to run.

**Returns**

- `str`: ``ok``, ``failed`` or ``needs_confirmation``.

## _check_text

```python
_check_text(plan: Plan) -> str
```

What to tell you about an unclear step.

**Arguments**

- `plan` (`Plan`): The plan.

**Returns**

- `str`: The words.

## _succeeded

```python
_succeeded(raw: Any) -> bool
```

Return whether a module's response counts as success.

**Arguments**

- `raw` (`Any`): The module's response.

**Returns**

- `bool`: True only when the response shows the work is done.

## _resolve

```python
_resolve(value: Any, results: list[dict]) -> Any
```

Replace ``{{steps.N.path}}`` references with earlier steps' results.

A string that is exactly one reference becomes the referenced value itself
(keeping its type); references inside longer text are substituted as text.

**Arguments**

- `value` (`Any`): An argument value, possibly nested.
- `results` (`list[dict]`): Results of the steps run so far.

**Returns**

- `Any`: The value with references filled in.

**Raises**

- `PlanError`: If a reference points at a step or field that does not exist.
