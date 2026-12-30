# modules/tethys/engine.py

[Source](../../../../modules/tethys/engine.py) · [Index](../../README.md)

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

## _Plan

```python
class _Plan
```

A change that is waiting for your yes.

## _ok

```python
_ok(text: str, **data: Any) -> dict
```

A reply.

**Arguments**

- `text` (`str`): What to say.
- `**data` (`Any`): Structured details.

**Returns**

- `dict`: The response envelope.

## _when

```python
_when(t: float) -> str
```

A time to show.

**Arguments**

- `t` (`float`): Seconds since 1970.

**Returns**

- `str`: Such as ``26 Dec 2026, 14:05``.

## _value

```python
_value(key: str, v: Any) -> str
```

One value to show; a big number under a size-like name becomes MB, GB or TB.

**Arguments**

- `key` (`str`): Its name.
- `v` (`Any`): The value.

**Returns**

- `str`: The text.

## show

```python
show(output: Any, limit: int=_MAX_ROWS) -> str
```

What an operation returned, as readable text.

**Arguments**

- `output` (`Any`): Rows, lines or one value.
- `limit` (`int`): How many rows. Defaults to ``40``.

**Returns**

- `str`: The text.

## TethysEngine

```python
class TethysEngine(BaseModule)
```

The laptop administration module.

### TethysEngine.__init__

```python
__init__(store: Optional[TethysStore]=None, runner: Any=None, config: Optional[dict]=None, windows: Optional[Callable[[], bool]]=None, llm: Any=None) -> None
```

Create the module.

**Arguments**

- `store` (`Optional[TethysStore]`): Where changes are recorded; in memory when omitted. Optional.
- `runner` (`Any`): Runs the PowerShell; Windows PowerShell when omitted. Optional.
- `config` (`Optional[dict]`): The ``tethys`` settings (``allow_remote_changes``, ``data_dir``). Optional.
- `windows` (`Optional[Callable[[], bool]]`): Tells whether this is Windows; for tests. Optional.
- `llm` (`Any`): The language model on this computer, which works out steps on the screen. Optional.

### TethysEngine.run_background_jobs

```python
run_background_jobs(now: Optional[float]=None) -> dict
```

Note how full the drives are, for the forecast of when they will be full.

**Arguments**

- `now` (`Optional[float]`): Unused; part of the background calling convention. Optional.

**Returns**

- `dict`: How many drives were read.

### TethysEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Whether this module has the intent.

**Arguments**

- `intent` (`str`): Intent name, with or without the ``tethys_`` prefix.

**Returns**

- `bool`: True if so.

### TethysEngine.query_desktop_capabilities

```python
query_desktop_capabilities(params: dict) -> dict
```

Which office tools are here and what can be edited.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### TethysEngine.query_office_artifact_check

```python
query_office_artifact_check(params: dict) -> dict
```

Reopens a file Hestia made and counts its sheets or pages and formula errors.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### TethysEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer a request.

What you said decides what happens, not the intent the router chose, so a wrong guess there can't start
anything.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): ``raw_query``; for a confirmed plan also its token.
- `context` (`dict`): Conversation context, unused.

**Returns**

- `dict`: The response envelope.

### TethysEngine._refusal

```python
_refusal() -> Optional[dict]
```

Why a change can't be made from here, if it can't.

**Returns**

- `Optional[dict]`: The reply, or None when it's fine.

### TethysEngine._unknown

```python
_unknown(text: str) -> dict
```

Say that no operation matched, with the closest ones.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `dict`: The reply.

### TethysEngine._do_inspect

```python
_do_inspect(req: Request, text: str) -> dict
```

Run operations that only look.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: What was found.

### TethysEngine._do_change

```python
_do_change(req: Request, text: str) -> dict
```

Show a change and ask.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The question.

### TethysEngine._routine_steps

```python
_routine_steps(body: str) -> list[Step]
```

The operations of a saved routine.

**Arguments**

- `body` (`str`): One request per line.

**Returns**

- `list[Step]`: The operations in order.

**Raises**

- `BadValue`: If a line is no longer something Tethys can do.

### TethysEngine._command

```python
_command(step: Step) -> str
```

The PowerShell to show for approval.

**Arguments**

- `step` (`Step`): The step.

**Returns**

- `str`: The command; your own script in full.

### TethysEngine._ask

```python
_ask(plan: _Plan) -> dict
```

Keep a plan and ask for your yes, or for the exact phrase when it can destroy something.

**Arguments**

- `plan` (`_Plan`): What would be done.

**Returns**

- `dict`: The question, in the form the orchestrator needs to hold it.

### TethysEngine._approve

```python
_approve(token: str, entities: dict) -> dict
```

Carry out a plan you approved. Each plan can be used once.

**Arguments**

- `token` (`str`): The plan's token.
- `entities` (`dict`): ``_confirmed`` from the orchestrator, or the phrase you typed.

**Returns**

- `dict`: A dictionary with the details.

### TethysEngine._carry_out

```python
_carry_out(plan: _Plan) -> dict
```

Run the steps in order and stop at the first that fails.

**Arguments**

- `plan` (`_Plan`): The approved plan.

**Returns**

- `dict`: What happened.

### TethysEngine._step

```python
_step(s: Step, group: str, request: str) -> tuple[bool, str, int]
```

Run one operation and record it.

**Arguments**

- `s` (`Step`): The operation.
- `group` (`str`): The plan it belongs to.
- `request` (`str`): What you said.

**Returns**

- `tuple[bool, str, int]`: Whether it worked, what to say, and the change's number (0 for a look).

### TethysEngine._missing

```python
_missing(kind: str, name: str) -> dict
```

Say that a saved thing doesn't exist.

**Arguments**

- `kind` (`str`): What it is.
- `name` (`str`): Its name.

**Returns**

- `dict`: The reply.

### TethysEngine._do_run_script

```python
_do_run_script(req: Request, text: str) -> dict
```

Run, schedule or unschedule PowerShell you wrote, after showing it in full.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The question.

### TethysEngine._do_scripts

```python
_do_scripts(req: Request, text: str) -> dict
```

Keep your scripts and routines. Saving one runs nothing.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The reply.

### TethysEngine._do_history

```python
_do_history(req: Request, text: str) -> dict
```

Show past changes.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The changes.

### TethysEngine._state

```python
_state(c: dict) -> str
```

A change's state in words.

**Arguments**

- `c` (`dict`): The change.

**Returns**

- `str`: Such as ``done, undone since``.

### TethysEngine._undo_op

```python
_undo_op(c: dict) -> Optional[Op]
```

The operation behind a change, if it can be undone.

**Arguments**

- `c` (`dict`): The change.

**Returns**

- `Optional[Op]`: The operation, or None.

### TethysEngine._do_undo

```python
_do_undo(req: Request, text: str) -> dict
```

Offer to undo a change.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The question.

### TethysEngine._offer_undo

```python
_offer_undo(rows: list[dict], text: str) -> dict
```

Show what undoing would do and ask.

**Arguments**

- `rows` (`list[dict]`): The changes, newest first.
- `text` (`str`): What you said.

**Returns**

- `dict`: The question.

### TethysEngine._carry_out_undo

```python
_carry_out_undo(rows: list[dict], request: str) -> dict
```

Put back what each change replaced, newest first.

**Arguments**

- `rows` (`list[dict]`): The changes.
- `request` (`str`): What you said.

**Returns**

- `dict`: What happened.

### TethysEngine._look

```python
_look() -> dict
```

Read the laptop's current setup.

**Returns**

- `dict`: Section -> item -> value.

**Raises**

- `RunnerError`: If it couldn't be read.

### TethysEngine._do_snapshot

```python
_do_snapshot(req: Request, text: str) -> dict
```

Take or delete a snapshot.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The reply.

### TethysEngine._counts

```python
_counts(data: dict) -> str
```

How much a snapshot holds.

**Arguments**

- `data` (`dict`): Its sections.

**Returns**

- `str`: Such as ``Services 280, Drivers 140``.

### TethysEngine._do_compare

```python
_do_compare(req: Request, text: str) -> dict
```

List snapshots, or show what changed.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The differences.

### TethysEngine._do_restore

```python
_do_restore(req: Request, text: str) -> dict
```

Offer to undo everything Tethys changed since a snapshot.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The question.

### TethysEngine._do_report

```python
_do_report(req: Request, text: str) -> dict
```

Show an inventory, or write a report.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The inventory, or where the report is.

### TethysEngine._do_capabilities

```python
_do_capabilities(req: Request, text: str) -> dict
```

List what you can ask for.

**Arguments**

- `req` (`Request`): The request.
- `text` (`str`): What you said.

**Returns**

- `dict`: The areas, or the phrases of one area.
