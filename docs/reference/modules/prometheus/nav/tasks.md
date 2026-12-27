# modules/prometheus/nav/tasks.py

[Source](../../../../../modules/prometheus/nav/tasks.py) · [Index](../../../README.md)

Background tasks: research, deep research, web-agent jobs and recurring briefs run while you do other things.

* ``submit`` queues a task (optionally recurring: "every day at 8", "every monday at 9:30", "every 6 hours",
  "weekdays at 7") and returns at once; ``wait`` lets the caller give a quick answer when the task finishes fast.
* A task that needs your approval waits (in its own thread, keeping its browser session) until you say yes or no.
* Finished, failed and waiting tasks appear in the Hestia inbox; tasks survive restarts in ``data/web_tasks.db``
  (ones interrupted by a restart are marked so, and recurring ones carry on at their next time).

## parse_schedule

```python
parse_schedule(text: str) -> Optional[str]
```

Normalise a recurrence phrase: 'daily 08:00', 'weekly mon 09:30', 'weekdays 07:00', 'hours 6'. None if none.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: The parsed schedule.

## next_run

```python
next_run(schedule: str, after: datetime) -> datetime
```

Work out when something is due next.

**Arguments**

- `schedule` (`str`): When it is repeated.
- `after` (`datetime`): The time after which the next run is wanted.

**Returns**

- `datetime`: When something is due next.

**Raises**

- `ValueError`: When nothing above fits.

## describe_schedule

```python
describe_schedule(s: Optional[str]) -> str
```

Say in words how often something is done.

**Arguments**

- `s` (`Optional[str]`): The rule for repeating.

**Returns**

- `str`: The text.

## Task

```python
class Task
```

Task record.

## TaskManager

```python
class TaskManager
```

Task manager.

### TaskManager.__init__

```python
__init__(db_path='data/web_tasks.db', runners: Optional[dict]=None, max_workers: int=2, clock: Callable[[], datetime]=datetime.now, start_scheduler: bool=True)
```

Initialise the ``TaskManager``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file. Defaults to ``'data/web_tasks.db'``.
- `runners` (`Optional[dict]`): What does each kind of task. Optional.
- `max_workers` (`int`): Maximum workers. Defaults to ``2``.
- `clock` (`Callable[[], datetime]`): Clock function returning the current time. Defaults to
  ``datetime.now``.
- `start_scheduler` (`bool`): Whether to look for planned tasks by itself; tests switch that
  off. Defaults to ``True``.

### TaskManager._db

```python
_db()
```

Open the store of tasks.

**Returns**

- The store of tasks.

### TaskManager._row

```python
_row(r) -> Task
```

Turn a table row into a task.

**Arguments**

- `r`: The row of the table.

**Returns**

- `Task`: The ``Task``.

### TaskManager.get

```python
get(tid: int) -> Optional[Task]
```

Read one task.

**Arguments**

- `tid` (`int`): The number of the task.

**Returns**

- `Optional[Task]`: One task.

### TaskManager.list

```python
list(limit: int=20, include_old: bool=False) -> list[Task]
```

The tasks, the latest first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.
- `include_old` (`bool`): Whether to add tasks that ended long ago. Defaults to ``False``.

**Returns**

- `list[Task]`: The tasks, the latest first.

### TaskManager._update

```python
_update(tid: int, **kw) -> None
```

Save how far a task is.

**Arguments**

- `tid` (`int`): The number of the task.
- `**kw`: The fields to change.

### TaskManager.submit

```python
submit(kind: str, title: str, payload: dict, schedule: Optional[str]=None) -> Task
```

Take on a task, now or at certain times.

**Arguments**

- `kind` (`str`): Kind of item.
- `title` (`str`): Title text.
- `payload` (`dict`): Request or event payload.
- `schedule` (`Optional[str]`): When it is repeated. Optional.

**Returns**

- `Task`: The ``Task``.

**Raises**

- `ValueError`: If ``kind not in self.runners``.

### TaskManager._start

```python
_start(tid: int) -> None
```

Give a task to a free worker.

**Arguments**

- `tid` (`int`): The number of the task.

### TaskManager._run

```python
_run(tid: int) -> None
```

Do a task, and save its result or its error.

**Arguments**

- `tid` (`int`): The number of the task.

### TaskManager.wait

```python
wait(tid: int, timeout: float) -> Optional[Task]
```

Wait a moment for a task.

**Arguments**

- `tid` (`int`): The number of the task.
- `timeout` (`float`): Timeout in seconds.

**Returns**

- `Optional[Task]`: The ``Task``.

### TaskManager._ask

```python
_ask(tid: int, question: str, timeout: float=1800) -> bool
```

Put the agent's question to you, and wait for your yes or no.

**Arguments**

- `tid` (`int`): The number of the task.
- `question` (`str`): The user's question.
- `timeout` (`float`): Timeout in seconds. Defaults to ``1800``.

**Returns**

- `bool`: True if that was done, otherwise False.

### TaskManager.decide

```python
decide(tid: Optional[int], approve: bool) -> Optional[Task]
```

Give a waiting task your yes or no.

**Arguments**

- `tid` (`Optional[int]`): The number of the task.
- `approve` (`bool`): Your answer: True for yes.

**Returns**

- `Optional[Task]`: A waiting task your yes or no. None if ``not waiting`` or ``ev is
  None``.

### TaskManager.cancel

```python
cancel(tid: int) -> Optional[Task]
```

End a task.

**Arguments**

- `tid` (`int`): The number of the task.

**Returns**

- `Optional[Task]`: The ``Task``. None if ``t is None``.

### TaskManager.mark_seen

```python
mark_seen(tids) -> None
```

Note that you saw the results.

**Arguments**

- `tids`: The numbers of the tasks.

### TaskManager.tick

```python
tick() -> int
```

Start recurring tasks that are due. Returns how many started.

**Returns**

- `int`: How many started.

### TaskManager._scheduler

```python
_scheduler() -> None
```

Look twice a minute for tasks that are due.

### TaskManager.close

```python
close() -> None
```

End all work.

## TaskContext

```python
class TaskContext
```

What a running task can do: report progress, ask for approval, see whether it was cancelled.

### TaskContext.__init__

```python
__init__(mgr: TaskManager, tid: int)
```

Initialise the ``TaskContext``.

**Arguments**

- `mgr` (`TaskManager`): The task list.
- `tid` (`int`): The number of the task.

### TaskContext.progress

```python
progress(msg: str) -> None
```

Say how far the task is.

**Arguments**

- `msg` (`str`): Message text.

### TaskContext.approve

```python
approve(question: str, action: Any=None) -> bool
```

Ask you before something final is done, and wait.

**Arguments**

- `question` (`str`): The user's question.
- `action` (`Any`): The action to describe in the question, if any. Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### TaskContext.cancelled

```python
cancelled() -> bool
```

Whether you cancelled the task.

**Returns**

- `bool`: True if you cancelled the task, otherwise False.
