# core/platform.py

[Source](../../../core/platform.py) · [Index](../README.md)

Holds together what runs underneath Hestia's modules: the job queue, the log of consequences, the rules and the emergency
stop, the vault, the choice of language model, workflows, tools from other programs, and the prompt history. ``main.py``
builds one ``Platform``; the words for it are in ``modules/hestia/platform_skills.py``.

It also does the work that takes longer than an answer: goals split into parts that depend on each other, objectives watched
for weeks, searches repeated every day, the evening review and the encrypted backup.

## Platform

```python
class Platform
```

Everything underneath the modules.

### Platform.__init__

```python
__init__(config: dict, *, understand: Callable[[str], dict], call: Callable[[str, dict, str], Optional[dict]], risk: Callable[[str], str], tell: Callable[[str], None], root: str='.', local: Optional[Callable]=None) -> None
```

Build the parts.

**Arguments**

- `config` (`dict`): The whole config.
- `understand` (`Callable[[str], dict]`): Turns words into ``intent`` and ``entities``.
- `call` (`Callable[[str, dict, str], Optional[dict]]`): Carries out an intent for a role (``agent`` or ``job``).
- `risk` (`Callable[[str], str]`): The risk of an intent.
- `tell` (`Callable[[str], None]`): Speaks to you.
- `root` (`str`): Hestia's folder. Defaults to ``'.'``.
- `local` (`Optional[Callable]`): Asks a local model. Optional.

### Platform._ready

```python
_ready() -> str
```

Why jobs should wait.

**Returns**

- `str`: The reason, or empty.

### Platform.start

```python
start() -> None
```

Work on jobs and look at the clock from now on.

### Platform.stop

```python
stop() -> None
```

End the background work; unfinished jobs go on next time.

### Platform._clock

```python
_clock() -> None
```

Queue what is due, once a minute.

### Platform.tick

```python
tick(now: datetime) -> list[int]
```

Queue what is due.

**Arguments**

- `now` (`datetime`): The time.

**Returns**

- `list[int]`: The new jobs.

### Platform.event

```python
event(name: str) -> None
```

Start the workflows that wait for an event.

**Arguments**

- `name` (`str`): The event.

### Platform.run_workflow

```python
run_workflow(name: str, **inputs: Any) -> int
```

Queue a workflow.

**Arguments**

- `name` (`str`): Its name.
- `**inputs` (`Any`): Values for its inputs.

**Returns**

- `int`: The job.

### Platform.split

```python
split(goal: str) -> list[dict]
```

Divide a goal into parts that depend on each other.

**Arguments**

- `goal` (`str`): What you want to have done.

**Returns**

- `list[dict]`: ``id``, ``goal`` and ``after``; the goal itself when no model answers or the parts make no sense.

### Platform._goal

```python
_goal(step: Step) -> dict
```

Work towards a goal as a job. Finished parts are kept, so a restart goes on where it stopped.

**Arguments**

- `step` (`Step`): The job; ``goal`` in its details.

**Returns**

- `dict`: ``answer``, ``confidence``, ``weak`` and ``say``.

**Raises**

- `GiveUp`: Without the agent.

### Platform._join

```python
_join(goal: str, parts: list[dict], have: dict, limits: str) -> str
```

Make one answer from the parts.

**Arguments**

- `goal` (`str`): What you want to have done.
- `parts` (`list[dict]`): The parts.
- `have` (`dict`): Their results.
- `limits` (`str`): What has to be respected.

**Returns**

- `str`: The answer; the parts one after the other when no model answers or it adds figures of its own.

### Platform._objective

```python
_objective(step: Step) -> dict
```

Look at a long-term objective again, and speak only when something changed.

**Arguments**

- `step` (`Step`): The job; ``record`` in its details.

**Returns**

- `dict`: ``answer`` and, after a change, ``say``.

**Raises**

- `GiveUp`: When it was deleted.

### Platform._watch

```python
_watch(step: Step) -> dict
```

Search again for scholarships, jobs or conferences and report only what is new.

**Arguments**

- `step` (`Step`): The job; ``record`` in its details.

**Returns**

- `dict`: ``new`` results and ``say``.

**Raises**

- `GiveUp`: When it was deleted.
- `RuntimeError`: When the search fails.

### Platform.search

```python
search(query: str) -> list[dict]
```

Search the web.

**Arguments**

- `query` (`str`): What to look for.

**Returns**

- `list[dict]`: ``title``, ``url``, ``text`` and a ``deadline`` found in it.

**Raises**

- `RuntimeError`: When the search can't be reached.

### Platform.brief

```python
brief(part: str='evening', together: Optional[Callable[[dict], dict]]=None) -> str
```

A morning briefing or an evening review from what every module knows.

**Arguments**

- `part` (`str`): ``morning`` or ``evening``. Defaults to ``'evening'``.
- `together` (`Optional[Callable[[dict], dict]]`): Runs the questions side by side. Optional.

**Returns**

- `str`: The briefing; a question nobody can answer is left out.

### Platform._brief

```python
_brief(step: Step) -> dict
```

Give a briefing as a job.

**Arguments**

- `step` (`Step`): The job; ``part`` in its details.

**Returns**

- `dict`: ``say``.

### Platform.phrase

```python
phrase() -> str
```

The recovery phrase for encrypted backups, made on first use.

**Returns**

- `str`: The recovery phrase for encrypted backups, made on first use.

### Platform._backup

```python
_backup(step: Step) -> dict
```

Make an encrypted backup as a job.

**Arguments**

- `step` (`Step`): The job.

**Returns**

- `dict`: The file.

## order

```python
order(parts: list[dict]) -> list[list[dict]]
```

Parts in the order their dependencies allow.

**Arguments**

- `parts` (`list[dict]`): ``id`` and ``after``.

**Returns**

- `list[list[dict]]`: Groups; those in a group don't depend on each other. Empty when they wait for each other in a circle.

## constraints

```python
constraints(goal: str) -> dict
```

The limits named in a goal.

**Arguments**

- `goal` (`str`): What you want to have done.

**Returns**

- `dict`: ``budget``, ``deadline``, ``hours`` and ``text`` that reminds a model of them.

## deadline

```python
deadline(text: str) -> str
```

A date that a text calls a deadline.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: The date as written, or empty.
