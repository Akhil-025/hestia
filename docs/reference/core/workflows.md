# core/workflows.py

[Source](../../../core/workflows.py) · [Index](../README.md)

Workflows you write down instead of programming: YAML files in ``workflows/``, or made on the Work page.

    name: rain check
    when: {at: "07:30", days: [mon, tue, wed, thu, fri]}     # or {every: 2h}, {event: apollo.workout_logged}, or leave it out
    steps:
      - {id: weather, do: "will it rain today"}
      - {if: "{{weather}} contains rain", do: "remind me to take an umbrella at 8 am"}
      - together:
          - {id: day, do: "what is on my agenda today"}
          - {id: money, do: "how much can I spend today"}
      - {tell: "{{day}} {{money}}"}

A step that only looks something up always runs. A step that changes something runs only after you approved this exact text of
the workflow; editing the file takes the approval away. Steps that delete or send something also need ``allow: [DESTRUCTIVE]``
or ``allow: [EXTERNAL]`` in the file, so you see it when you approve.

## problems

```python
problems(doc: Any) -> list[str]
```

What is wrong with a workflow.

**Arguments**

- `doc` (`Any`): The parsed file.

**Returns**

- `list[str]`: One sentence for each mistake.

## _when

```python
_when(when: Any) -> list[str]
```

What is wrong with a trigger.

**Arguments**

- `when` (`Any`): The trigger.

**Returns**

- `list[str]`: The mistakes.

## _span

```python
_span(text: Any) -> float
```

A length of time.

**Arguments**

- `text` (`Any`): Such as "2h".

**Returns**

- `float`: Seconds; 0 when it isn't one or is shorter than five minutes.

## fill

```python
fill(text: Any, have: dict) -> str
```

Put earlier results into a text.

**Arguments**

- `text` (`Any`): The text with ``{{id}}``.
- `have` (`dict`): The results.

**Returns**

- `str`: The text.

## true

```python
true(cond: str, have: dict) -> bool
```

Whether a condition holds. Only comparisons are possible; nothing in it is run.

**Arguments**

- `cond` (`str`): Such as ``{{weather}} contains rain and {{day}} is not empty``.
- `have` (`dict`): Earlier results.

**Returns**

- `bool`: True if so.

**Raises**

- `ValueError`: When it can't be read.

## _one

```python
_one(cond: str, have: dict) -> bool
```

Whether one comparison holds.

**Arguments**

- `cond` (`str`): The comparison.
- `have` (`dict`): Earlier results.

**Returns**

- `bool`: True if so.

**Raises**

- `ValueError`: When it can't be read.

## Workflows

```python
class Workflows
```

The files, their approval, their triggers and their runs.

### Workflows.__init__

```python
__init__(folder: str='workflows', state_file: str='data/hecate/workflows.json', *, look: Callable[[str], dict], run: Callable[[str, dict], dict], risk: Callable[[str], str], tell: Callable[[str], None]=print, clock: Callable[[], datetime]=datetime.now) -> None
```

Open the folder.

**Arguments**

- `folder` (`str`): Where the files are. Defaults to ``'workflows'``.
- `state_file` (`str`): Approvals and last runs. Defaults to ``'data/hecate/workflows.json'``.
- `look` (`Callable[[str], dict]`): Understands a request: ``intent`` and ``entities``.
- `run` (`Callable[[str, dict], dict]`): Carries out an intent.
- `risk` (`Callable[[str], str]`): The risk of an intent.
- `tell` (`Callable[[str], None]`): Says something to you. Defaults to printing.
- `clock` (`Callable[[], datetime]`): The time. Defaults to the system's.

### Workflows._save

```python
_save() -> None
```

Write approvals and last runs.

### Workflows.all

```python
all() -> dict[str, dict]
```

Every workflow.

**Returns**

- `dict[str, dict]`: Name to ``doc``, ``file``, ``mark``, ``problems``, ``approved``, ``changes`` and ``last``.

### Workflows.find

```python
find(name: str) -> tuple[str, dict]
```

A workflow by its name.

**Arguments**

- `name` (`str`): The name or a part of it.

**Returns**

- `tuple[str, dict]`: Its name and itself.

**Raises**

- `ValueError`: When there is none.

### Workflows.write

```python
write(doc: dict) -> str
```

Save a workflow; an existing one with this name is replaced and needs a new approval.

**Arguments**

- `doc` (`dict`): The workflow.

**Returns**

- `str`: Its name.

**Raises**

- `ValueError`: When something is wrong with it.

### Workflows.drop

```python
drop(name: str) -> str
```

Delete a workflow.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `str`: The full name.

### Workflows.effects

```python
effects(doc: dict) -> list[dict]
```

The steps that change something.

**Arguments**

- `doc` (`dict`): The workflow.

**Returns**

- `list[dict]`: ``ask``, ``intent`` and ``risk`` of each.

### Workflows.approve

```python
approve(name: str) -> str
```

Approve a workflow as it is written now.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `str`: The full name.

**Raises**

- `ValueError`: When something is wrong with it.

### Workflows.switch

```python
switch(name: str, on: bool) -> str
```

Let a workflow start by itself or not.

**Arguments**

- `name` (`str`): Its name.
- `on` (`bool`): Whether it may.

**Returns**

- `str`: The full name.

### Workflows.due

```python
due(now: Optional[datetime]=None) -> list[str]
```

Workflows whose time has come.

**Arguments**

- `now` (`Optional[datetime]`): The time; the clock's when omitted. Optional.

**Returns**

- `list[str]`: Their names; each is given once for each time.

### Workflows.on_event

```python
on_event(event: str) -> list[str]
```

Workflows that start with an event.

**Arguments**

- `event` (`str`): Its name.

**Returns**

- `list[str]`: Their names.

### Workflows.work

```python
work(step: Step) -> dict
```

Run a workflow as a job: finished steps are kept when it is interrupted.

**Arguments**

- `step` (`Step`): The job; ``name`` and ``inputs`` in its details.

**Returns**

- `dict`: ``results`` by step.

**Raises**

- `GiveUp`: When it can't work as written.

### Workflows._act

```python
_act(name: str, s: dict, have: dict, approved: bool, allow: set, begin: Callable[[], None]=lambda: None) -> str
```

Carry out a request.

**Arguments**

- `name` (`str`): The workflow.
- `s` (`dict`): The step.
- `have` (`dict`): Earlier results.
- `approved` (`bool`): Whether you approved this text.
- `allow` (`set`): Risks the file allows.
- `begin` (`Callable[[], None]`): Called just before something that must not be repeated.

**Returns**

- `str`: The answer.

**Raises**

- `GiveUp`: When it isn't allowed or not understood.
