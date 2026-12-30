# core/jobs.py

[Source](../../../core/jobs.py) · [Index](../README.md)

Work that has to survive: a queue on disk for things done in the background.

A job is a named kind of work with its details. It is tried again with growing pauses when it fails, set aside after the
last try, and picked up again after a crash or restart. Work of several steps goes through ``Step.once``: a step that was
finished before the crash isn't done twice. Steps that don't depend on each other can run side by side (``Step.together``).

## Halted

```python
class Halted(Exception)
```

The job was cancelled or everything was stopped.

## GiveUp

```python
class GiveUp(Exception)
```

Trying again would not help.

## Step

```python
class Step
```

What a running job uses to save its progress.

### Step.__init__

```python
__init__(jobs: 'Jobs', number: int, data: dict, turn: Optional[int]=None) -> None
```

Belong to a job.

**Arguments**

- `jobs` (`Jobs`): The queue.
- `number` (`int`): The job.
- `data` (`dict`): Its details.
- `turn` (`Optional[int]`): Which attempt this is. When another worker has taken the job over, this one's results are refused. Optional.

### Step.alive

```python
alive() -> None
```

Say that the job is still being worked on.

**Raises**

- `Halted`: When it was cancelled or taken over in the meantime.

### Step.begin

```python
begin(name: str) -> None
```

Note that something which must not happen twice is about to start.

**Arguments**

- `name` (`str`): The step's name.

**Raises**

- `GiveUp`: When it was started before and no result was saved, so it may already have happened.

### Step.once

```python
once(name: str, fn: Callable[[], Any]) -> Any
```

Do a step, or give its saved result if it was finished before.

**Arguments**

- `name` (`str`): The step's name, unique in the job.
- `fn` (`Callable[[], Any]`): Does it; the result must fit in JSON.

**Returns**

- `Any`: The result of the step.

### Step.together

```python
together(parts: dict[str, Callable[[], Any]], most: int=4) -> dict[str, Any]
```

Do several independent steps side by side.

**Arguments**

- `parts` (`dict[str, Callable[[], Any]]`): Name and work of each.
- `most` (`int`): How many at a time. Defaults to ``4``.

**Returns**

- `dict[str, Any]`: Their results; a failed one gives an ``Exception`` after the others were saved.

## Jobs

```python
class Jobs
```

The queue and the threads that work on it.

### Jobs.__init__

```python
__init__(path: str='data/hecate/jobs.db', workers: int=2, clock: Callable[[], float]=time.time, ready: Optional[Callable[[], str]]=None) -> None
```

Open the queue.

**Arguments**

- `path` (`str`): The file. Defaults to ``'data/hecate/jobs.db'``.
- `workers` (`int`): Jobs at a time. Defaults to ``2``.
- `clock` (`Callable[[], float]`): The time. Defaults to the system's.
- `ready` (`Optional[Callable[[], str]]`): Gives a reason to wait, such as a busy computer; empty to go on. Optional.

### Jobs.kind

```python
kind(name: str, fn: Callable[[Step], Any]) -> None
```

Say how one kind of job is done.

**Arguments**

- `name` (`str`): The kind.
- `fn` (`Callable[[Step], Any]`): Does it; what it returns is kept, and spoken if it has ``say``.

### Jobs.add

```python
add(kind: str, title: str='', *, after: float=0.0, tries: int=4, once: Optional[str]=None, **data: Any) -> int
```

Queue a job.

**Arguments**

- `kind` (`str`): What kind of work it is.
- `title` (`str`): What to call it. Defaults to ``''``.
- `after` (`float`): Seconds to wait first. Defaults to ``0.0``.
- `tries` (`int`): Most tries. Defaults to ``4``.
- `once` (`Optional[str]`): A key that keeps the same job from being queued twice. Optional.
- `**data` (`Any`): Its details.

**Returns**

- `int`: Its number; the waiting job's when ``once`` is already queued.

### Jobs.get

```python
get(number: int) -> Optional[dict]
```

One job.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `Optional[dict]`: The job.

### Jobs._rows

```python
_rows(where: str='', args: tuple=()) -> list[dict]
```

Jobs from the database.

**Arguments**

- `where` (`str`): The rest of the query. Defaults to ``''``.
- `args` (`tuple`): Its values. Defaults to none.

**Returns**

- `list[dict]`: The jobs.

### Jobs.list

```python
list(state: str='', most: int=30) -> list[dict]
```

Jobs, newest first.

**Arguments**

- `state` (`str`): ``waiting``, ``running``, ``done``, ``failed`` or ``cancelled``. Defaults to all.
- `most` (`int`): How many. Defaults to ``30``.

**Returns**

- `list[dict]`: The jobs.

### Jobs.cancel

```python
cancel(number: Optional[int]=None) -> int
```

Cancel a job, or all.

**Arguments**

- `number` (`Optional[int]`): Which; every waiting and running one when omitted. Optional.

**Returns**

- `int`: How many.

### Jobs.again

```python
again(number: int) -> bool
```

Try a failed or cancelled job again; its finished steps are kept.

**Arguments**

- `number` (`int`): Which.

**Returns**

- `bool`: Whether there was one.

### Jobs._beat

```python
_beat(number: int, turn: Optional[int]=None) -> bool
```

Renew a job's lease.

**Arguments**

- `number` (`int`): The job.
- `turn` (`Optional[int]`): The attempt that asks; any when omitted. Optional.

**Returns**

- `bool`: Whether it is still wanted.

### Jobs._saved

```python
_saved(number: int, name: str) -> Optional[tuple]
```

The saved result of a step.

**Arguments**

- `number` (`int`): The job.
- `name` (`str`): The step.

**Returns**

- `Optional[tuple]`: The result in a tuple, or None.

### Jobs._save

```python
_save(number: int, name: str, result: Any, turn: Optional[int]=None) -> None
```

Save a step.

**Arguments**

- `number` (`int`): The job.
- `name` (`str`): The step.
- `result` (`Any`): Its result.
- `turn` (`Optional[int]`): The attempt that saves; any when omitted. Optional.

**Raises**

- `Halted`: When another worker has taken the job over, so this result is too late.

### Jobs.recover

```python
recover() -> int
```

Take back jobs whose worker died.

**Returns**

- `int`: How many.

### Jobs._take

```python
_take() -> Optional[dict]
```

Claim the next job that is due.

**Returns**

- `Optional[dict]`: The job.

### Jobs.run_one

```python
run_one() -> Optional[int]
```

Do the next job in this thread.

**Returns**

- `Optional[int]`: Its number, or None when nothing is due.

### Jobs._end

```python
_end(number: int, state: str, result: Any=None, error: str='', turn: Optional[int]=None) -> bool
```

Finish a job.

**Arguments**

- `number` (`int`): The job.
- `state` (`str`): How.
- `result` (`Any`): What came of it.
- `error` (`str`): What went wrong. Defaults to ``''``.
- `turn` (`Optional[int]`): The attempt that ends it; any when omitted. Optional.

**Returns**

- `bool`: Whether it was still this attempt's to end.

### Jobs.start

```python
start() -> None
```

Work in the background from now on.

### Jobs.stop

```python
stop(wait: float=3.0) -> None
```

Stop working; unfinished jobs go on after the next start.

**Arguments**

- `wait` (`float`): Seconds to let them finish. Defaults to ``3.0``.
