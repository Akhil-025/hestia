# modules/hestia/platform_skills.py

[Source](../../../../modules/hestia/platform_skills.py) · [Index](../../README.md)

Words for what runs underneath: long goals and jobs, things to keep an eye on, workflows, the emergency stop and the log of
consequences, model choice and cost, tools from other programs, backups, briefings and repairs. The work itself is in
``core/platform.py`` and the files it holds together.

## _p

```python
_p(core: Any) -> Any
```

The platform.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: The platform.

**Raises**

- `ValueError`: When it isn't running.

## _when

```python
_when(t: Any) -> str
```

A time in words.

**Arguments**

- `t` (`Any`): Seconds since 1970.

**Returns**

- `str`: Such as "26 Dec 09:30".

## job_start

```python
job_start(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Work on a goal as a job that survives a restart.

Say, for example: "research hydrogen storage options in the background".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``goal``.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## job_list

```python
job_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Jobs and how they are doing.

Say, for example: "what are you working on in the background".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` for one job.

**Returns**

- `tuple[str, dict]`: Jobs and how they are doing.

## job_cancel

```python
job_cancel(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Cancel one job or all.

Say, for example: "cancel job 3".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `tuple[str, dict]`: How many.

## job_retry

```python
job_retry(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Try a job again from where it stopped.

Say, for example: "try job 3 again".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `tuple[str, dict]`: Whether it runs.

## job_estimate

```python
job_estimate(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Time, tokens and money for a goal before starting.

Say, for example: "estimate the cost of researching hydrogen storage options".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``goal``.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## answer_check

```python
answer_check(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Check the last answer against what it was made from.

Say, for example: "check your last answer against the sources".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Each claim with its backing.

## _span

```python
_span(words: str) -> float
```

How often, in seconds.

**Arguments**

- `words` (`str`): Such as "every 3 days".

**Returns**

- `float`: The seconds; a day when nothing is said.

## objective_add

```python
objective_add(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Look at something again and again, and speak when it changes.

Say, for example: "keep an eye on my sleep every day".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``goal``, ``every`` and ``until``.

**Returns**

- `tuple[str, dict]`: What is watched.

## opportunity_watch

```python
opportunity_watch(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Search for opportunities every day and report what is new.

Say, for example: "watch for internships in fuel cells".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, ``every`` and ``until``.

**Returns**

- `tuple[str, dict]`: What is watched.

## watching_list

```python
watching_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What is watched and what came of it.

Say, for example: "what are you watching for me".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What is watched and what came of it.

## _watched

```python
_watched(name: str) -> Any
```

What is watched under a name.

**Arguments**

- `name` (`str`): What you called it.

**Returns**

- `Any`: The record, or None.

## watching_stop

```python
watching_stop(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Stop watching something.

Say, for example: "stop watching internships in fuel cells".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: What was stopped.

## briefing

```python
briefing(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The morning briefing or the evening review, now.

Say, for example: "give me my evening review" or "prepare my day".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``part``.

**Returns**

- `tuple[str, dict]`: The morning briefing or the evening review, now.

## safety_stop

```python
safety_stop(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Halt all agents and jobs and refuse every change.

Say, for example: "emergency stop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What was halted.

## safety_resume

```python
safety_resume(core: Any, text: str, m: dict) -> tuple[str, dict]
```

End the emergency stop.

Say, for example: "end the emergency stop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Whether it was on.

## safety_log

```python
safety_log(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What Hestia did that had consequences, and whether the log is untouched.

Say, for example: "show me the audit log".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``find``.

**Returns**

- `tuple[str, dict]`: The lines.

## safety_rules

```python
safety_rules(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The rules about who may do what.

Say, for example: "what are your safety rules".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The rules about who may do what.

## workflow_list

```python
workflow_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

List your workflows with when they start.

Say, for example: "list my workflows".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Your workflows with when they start.

## workflow_run

```python
workflow_run(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Start a workflow.

Say, for example: "run the workflow rain check".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: The job.

## workflow_approve

```python
workflow_approve(core: Any, text: str, m: dict) -> Any
```

Let a workflow change things, after showing what it would change.

Say, for example: "approve the workflow rain check".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `Any`: A question first, then the approval.

**Raises**

- `ValueError`: When it changed between the question and the yes.

## workflow_switch

```python
workflow_switch(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Let a workflow start by itself, or not.

Say, for example: "turn off the workflow rain check".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` and ``on``.

**Returns**

- `tuple[str, dict]`: Its state.

## workflow_delete

```python
workflow_delete(core: Any, text: str, m: dict) -> Any
```

Delete a workflow after your yes.

Say, for example: "delete the workflow rain check".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `Any`: A question first.

## workflow_record

```python
workflow_record(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Start remembering your requests for a workflow.

Say, for example: "start recording a workflow".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What to do next.

## said_since

```python
said_since(core: Any, since: float) -> list[str]
```

Your requests since a moment, without those about workflows.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `since` (`float`): The moment.

**Returns**

- `list[str]`: Oldest first.

## workflow_save

```python
workflow_save(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Make a workflow from what you asked for while recording.

Say, for example: "save the recording as morning routine".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: A workflow from what you asked for while recording.

## repeated

```python
repeated(rows: list[tuple[float, str]], least: int=3) -> list[tuple[tuple[str, ...], int]]
```

Requests you often make right after each other.

**Arguments**

- `rows` (`list[tuple[float, str]]`): Time and request, oldest first.
- `least` (`int`): On how many days at least. Defaults to ``3``.

**Returns**

- `list[tuple[tuple[str, ...], int]]`: The sequences and on how many days, most useful first.

## workflow_suggest

```python
workflow_suggest(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Suggest workflows from what you keep asking for.

Say, for example: "suggest some workflows for me".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The suggestions; nothing is made without you.

## model_choice

```python
model_choice(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Which model would answer, why, and what was spent.

Say, for example: "which model are you using".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, a question to judge.

**Returns**

- `tuple[str, dict]`: Which model would answer, why, and what was spent.

## model_ask

```python
model_ask(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Put one question to a particular model. Only these words are sent, nothing from your memory.

Say, for example: "ask the internet model to compare three hydrogen storage methods".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``w``, which model, and ``q``.

**Returns**

- `tuple[str, dict]`: Its answer.

**Raises**

- `ValueError`: When it isn't set up, the question sounds personal, the budget is used up or nothing answers.

## tool_list

```python
tool_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Tools from other programs.

Say, for example: "which mcp tools do you have".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Tools from other programs.

## tool_use

```python
tool_use(core: Any, text: str, m: dict) -> Any
```

Use a tool from another program.

Say, for example: "use the mcp tool read_file".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``tool``, ``server`` and ``args`` such as ``path=D:/a.txt``.

**Returns**

- `Any`: Its answer; a question first unless you marked it as read-only.

## vault_list

```python
vault_list(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The names in the vault; never the values.

Say, for example: "what is in the vault".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The names.

## backup_encrypted

```python
backup_encrypted(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Make an encrypted copy of everything.

Say, for example: "make an encrypted backup".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The job.

## resource_status

```python
resource_status(core: Any, text: str, m: dict) -> tuple[str, dict]
```

How busy the computer is and whether background work may run.

Say, for example: "how busy is the computer".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The state.

## prompt_versions

```python
prompt_versions(core: Any, text: str, m: dict) -> tuple[str, dict]
```

The versions of Hestia's prompts, or what changed.

Say, for example: "show the prompt versions".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `tuple[str, dict]`: The versions of Hestia's prompts, or what changed.

## prompt_back

```python
prompt_back(core: Any, text: str, m: dict) -> Any
```

Put an old version of the prompts back.

Say, for example: "roll the prompts back to version 2".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `Any`: A question first.

## repair_propose

```python
repair_propose(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Show faults from the log and try to repair the most common one in a copy.

Say, for example: "find bugs in your code".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The faults and the job.

## repair_apply

```python
repair_apply(core: Any, text: str, m: dict) -> Any
```

Put a tested repair in place.

Say, for example: "apply the repair 3".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `Any`: The change with a question first.
