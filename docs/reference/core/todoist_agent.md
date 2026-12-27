# core/todoist_agent.py

[Source](../../../core/todoist_agent.py) · [Index](../README.md)

Thin Todoist client (task prioritisation and sorting).

Targets Todoist's unified **API v1** (``https://api.todoist.com/api/v1``).
The older ``/rest/v2`` endpoints have been shut down, so nothing here uses
them. Open tasks are fetched with ``GET /tasks`` and filtered/sorted on our
side from each task's own ``due`` field, so we don't depend on Todoist's
filter-query syntax.

The HTTP layer is a single injectable callable (``transport``) so the whole
agent can be tested with a fake. The default transport uses ``urllib`` from
the standard library, so there is no new dependency.

Nothing is read or written until a token is configured; ``is_ready()`` is
``False`` without one and callers should say so rather than guess.

Status: written against Todoist's published v1 shapes, tested only against a
fake transport. It has not been run against a real account.

## TodoistError

```python
class TodoistError(Exception)
```

Raised for any failure talking to Todoist (network, auth, bad reply).

## TodoistTask

```python
class TodoistTask
```

Todoist task record.

### TodoistTask.ui_priority

```python
ui_priority() -> int
```

The number a person sees in the Todoist app: p1 (urgent) .. p4.

**Returns**

- `int`: The number a person sees in the Todoist app: p1 (urgent) .. p4.

### TodoistTask.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

### TodoistTask.from_api

```python
from_api(raw: dict[str, Any]) -> 'TodoistTask'
```

Build an instance from api.

**Arguments**

- `raw` (`dict[str, Any]`): The entry as the service sends it.

**Returns**

- `'TodoistTask'`: An instance from api.

## _parse_due_date

```python
_parse_due_date(value: Any) -> Optional[date]
```

Todoist sends ``YYYY-MM-DD`` or a full ISO datetime; keep just the date.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[date]`: The parsed due date.

## _urllib_transport

```python
_urllib_transport(method: str, url: str, headers: dict, params: Optional[dict], body: Optional[dict], timeout: float) -> tuple
```

Send a request to Todoist and read its answer.

**Arguments**

- `method` (`str`): The way to ask, such as ``GET``.
- `url` (`str`): URL to fetch or open.
- `headers` (`dict`): What to send along with the request.
- `params` (`Optional[dict]`): The details to send along.
- `body` (`Optional[dict]`): Body text.
- `timeout` (`float`): Timeout in seconds.

**Returns**

- `tuple`: The values, in a fixed order.

**Raises**

- `TodoistError`: When the wrapped operation fails.

## TodoistAgent

```python
class TodoistAgent
```

Read, add and complete Todoist tasks.

### TodoistAgent.__init__

```python
__init__(token: Optional[str]=None, *, base_url: str=DEFAULT_BASE_URL, timeout: float=_DEFAULT_TIMEOUT, transport: Optional[Transport]=None) -> None
```

Initialise the ``TodoistAgent``.

**Arguments**

- `token` (`Optional[str]`): Your key for Todoist. Optional.
- `base_url` (`str`): The address of the service. Defaults to ``DEFAULT_BASE_URL``.
- `timeout` (`float`): Timeout in seconds. Defaults to ``_DEFAULT_TIMEOUT``.
- `transport` (`Optional[Transport]`): Sends the requests; for tests. Optional.

### TodoistAgent.is_ready

```python
is_ready() -> bool
```

Return whether ready.

**Returns**

- `bool`: True if ready, otherwise False.

### TodoistAgent._call

```python
_call(method: str, path: str, *, params: Optional[dict]=None, body: Optional[dict]=None) -> Any
```

Send a request to Todoist, and turn an error into a sentence.

**Arguments**

- `method` (`str`): The way to ask, such as ``GET``.
- `path` (`str`): Filesystem path to work on.
- `params` (`Optional[dict]`): The details to send along. Optional.
- `body` (`Optional[dict]`): Body text. Optional.

**Returns**

- `Any`: What the service or program answered.

**Raises**

- `TodoistError`: If ``not 200 <= int(status) < 300``.

### TodoistAgent.list_tasks

```python
list_tasks(project_id: Optional[str]=None) -> list[TodoistTask]
```

All open tasks (optionally one project), following pagination.

**Arguments**

- `project_id` (`Optional[str]`): Identifier of the project. Optional.

**Returns**

- `list[TodoistTask]`: All open tasks (optionally one project), following pagination.

**Raises**

- `TodoistError`: Unless ``isinstance(payload, list)``.

### TodoistAgent.add_task

```python
add_task(content: str, *, due_string: str='', priority: Optional[int]=None, project_id: str='') -> TodoistTask
```

Create a task. ``priority`` is the API value (4 = urgent).

**Arguments**

- `content` (`str`): Content to work on.
- `due_string` (`str`): When it is due, in words that Todoist understands. Defaults to ``''``.
- `priority` (`Optional[int]`): ``priority`` is the API value (4 = urgent). Optional.
- `project_id` (`str`): Identifier of the project. Defaults to ``''``.

**Returns**

- `TodoistTask`: A task.

**Raises**

- `TodoistError`: If ``not isinstance(payload, dict)``.
- `ValueError`: If ``not content``.

### TodoistAgent.complete_task

```python
complete_task(task_id: str) -> None
```

Mark a task done (``POST /tasks/{id}/close``).

**Arguments**

- `task_id` (`str`): Identifier of the task.

**Raises**

- `ValueError`: If ``not task_id``.

## rank_tasks

```python
rank_tasks(tasks: list[TodoistTask], today: date) -> list[TodoistTask]
```

Most-important-first ordering.

Overdue tasks first (oldest first), then due today, then future-dated by
date, then undated; inside each group higher Todoist priority wins, then
the task text for a stable order.

**Arguments**

- `tasks` (`list[TodoistTask]`): The tasks.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `list[TodoistTask]`: The entries, each a ``TodoistTask``.

## select_due

```python
select_due(tasks: list[TodoistTask], today: date, scope: str) -> list[TodoistTask]
```

Filter by ``today`` (today + overdue), ``overdue``, ``week`` or ``all``.

**Arguments**

- `tasks` (`list[TodoistTask]`): The tasks.
- `today` (`date`): The day that counts as today.
- `scope` (`str`): Which tasks: due today, late or this week.

**Returns**

- `list[TodoistTask]`: The entries, each a ``TodoistTask``.

## find_matches

```python
find_matches(tasks: list[TodoistTask], query: str) -> list[TodoistTask]
```

Tasks whose text matches *query*: exact match wins, else every word present.

**Arguments**

- `tasks` (`list[TodoistTask]`): The tasks.
- `query` (`str`): The words to look for.

**Returns**

- `list[TodoistTask]`: Tasks whose text matches *query*: exact match wins, else every word
  present.
