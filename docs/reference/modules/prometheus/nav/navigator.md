# modules/prometheus/nav/navigator.py

[Source](../../../../../modules/prometheus/nav/navigator.py) · [Index](../../../README.md)

Navigator: Hestia's answer to an AI browser. One method per intent, each returning
``{"response", "data", "confidence"}`` (plus ``needs_confirmation`` / ``needs_clarification`` when needed).

Everything runs on this computer: searches go out, but pages are read, ranked, summarised and remembered locally by
your own model, and nothing you browse is sent to an AI company.

## _ok

```python
_ok(text: str, data: Optional[dict]=None, confidence: float=0.9, **extra) -> dict
```

Build a normal answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.
- `**extra`: Extra keyword arguments, passed through.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _ask

```python
_ask(text: str, data: Optional[dict]=None) -> dict
```

Build a question back to you.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## Navigator

```python
class Navigator
```

Everything about the web that needs several steps: answers with sources, research, tabs,
videos and tasks.

### Navigator.__init__

```python
__init__(config: Optional[dict]=None, llm=None, browser_agent=None, data_dir: str='data', searcher: Optional[Searcher]=None, fetcher: Optional[Fetcher]=None, link: Any=None, tasks: Optional[TaskManager]=None, driver_factory: Optional[Callable]=None, history_files: Optional[Callable]=None, http_get: Optional[Callable]=None, sync_wait: float=25.0)
```

Initialise the ``Navigator``.

**Arguments**

- `config` (`Optional[dict]`): Configuration mapping. Optional.
- `llm`: Language-model client. Optional.
- `browser_agent`: Controls a browser without a window. Optional.
- `data_dir` (`str`): Path of the data folder. Defaults to ``'data'``.
- `searcher` (`Optional[Searcher]`): Searches the web. Optional.
- `fetcher` (`Optional[Fetcher]`): Reads web pages. Optional.
- `link` (`Any`): The connection to your browser. Optional.
- `tasks` (`Optional[TaskManager]`): The tasks. Optional.
- `driver_factory` (`Optional[Callable]`): Makes the browser control; for tests. Optional.
- `history_files` (`Optional[Callable]`): Finds your browser's history; for tests. Optional.
- `http_get` (`Optional[Callable]`): Fetches an address; for tests. Optional.
- `sync_wait` (`float`): How many seconds to wait before a task goes to the background.
  Defaults to ``25.0``.

### Navigator._text

```python
_text(entities: dict, raw: str) -> str
```

Take your own words, as they are more complete than what was read out of them.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `str`: Your own words.

### Navigator._format

```python
_format(a: Answer, show_sources: int=6) -> str
```

Write an answer with its sources and what to be careful about.

**Arguments**

- `a` (`Answer`): The answer.
- `show_sources` (`int`): Whether to show sources. Defaults to ``6``.

**Returns**

- `str`: The formatted text.

### Navigator._connected

```python
_connected() -> bool
```

Whether your browser is connected.

**Returns**

- `bool`: True if your browser is connected, otherwise False.

### Navigator._schedule_and_background

```python
_schedule_and_background(text: str) -> tuple[Optional[str], bool]
```

Read whether something should be repeated or done in the background.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[Optional[str], bool]`: The values, in a fixed order: ``Optional[str]``, ``bool``.

### Navigator._submit

```python
_submit(kind: str, title: str, payload: dict, schedule: Optional[str]) -> dict
```

Begin a task in the background, or plan it.

**Arguments**

- `kind` (`str`): Kind of item.
- `title` (`str`): Title text.
- `payload` (`dict`): Request or event payload.
- `schedule` (`Optional[str]`): When it is repeated.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.ask

```python
ask(entities: dict, raw: str) -> dict
```

Answer a question from the web.

Say, for example: "what's the real-world range of the Tata Nexon EV, with sources" or "who
is the current prime minister of India".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.deep_research

```python
deep_research(entities: dict, raw: str) -> dict
```

Research a subject in depth, in the background.

Say, for example: "do deep research on solid-state batteries for EVs".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: A dictionary with the details.

### Navigator.fact_check

```python
fact_check(entities: dict, raw: str) -> dict
```

Check whether a statement is true.

Say, for example: "fact check: the Great Wall of China is visible from space".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator._pages_from_request

```python
_pages_from_request(text: str) -> list[Page]
```

The pages that a request means: addresses or open tabs.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Page]`: The pages that a request means: addresses or open tabs.

### Navigator._tab_pages

```python
_tab_pages(text: str) -> list[tuple[Page, str]]
```

The text of the tab you are looking at.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[tuple[Page, str]]`: The text of the tab you are looking at.

### Navigator._selection

```python
_selection() -> str
```

What you marked in the browser, or copied.

**Returns**

- `str`: What you marked in the browser, or copied.

### Navigator.page

```python
page(entities: dict, raw: str) -> dict
```

Say what is on a page, or answer a question about it.

Say, for example: "summarise this page".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.tabs

```python
tabs(entities: dict, raw: str) -> dict
```

List, find, open or close tabs in your browser.

Say, for example: "close my duplicate tabs".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.history

```python
history(entities: dict, raw: str) -> dict
```

Find pages that you visited.

Say, for example: "find that article about heat pumps I read last week".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.compare

```python
compare(entities: dict, raw: str) -> dict
```

Compare products or pages.

Say, for example: "compare my open tabs".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.video

```python
video(entities: dict, raw: str) -> dict
```

Sum up a video, or answer a question about it.

Say, for example: "summarise this video https://youtu.be/dQw4w9WgXcQ".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.text_tool

```python
text_tool(entities: dict, raw: str) -> dict
```

Do something with a text you marked, copied or typed.

Say, for example: "translate what I copied into Hindi".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.agent

```python
agent(entities: dict, raw: str) -> dict
```

Do something on websites for you.

Say, for example: "go online and find the cheapest flight from Delhi to Goa next Friday
across a few sites".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator._report

```python
_report(t) -> dict
```

Write how far a task is, what it asks or what came out.

**Arguments**

- `t`: The task.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.agent_continue

```python
agent_continue(entities: dict, raw: str) -> dict
```

Answer the question of a waiting task with yes or no.

Say, for example: "approve task 3".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.task_list

```python
task_list(entities: dict, raw: str) -> dict
```

List the tasks and their results.

Say, for example: "how are my background tasks".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.task_cancel

```python
task_cancel(entities: dict, raw: str) -> dict
```

End a task.

Say, for example: "cancel background task 4".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator.connect

```python
connect(entities: dict, raw: str) -> dict
```

Connect Hestia with your browser, or say how.

Say, for example: "connect to my browser".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Navigator._run_ask

```python
_run_ask(task, ctx)
```

Answer a question as a background task.

**Arguments**

- `task`: The task.
- `ctx`: Conversation context (recent turns, user details and similar).

**Returns**

- The value of ``(self._format(a), a.to_data())``.

### Navigator._run_brief

```python
_run_brief(task, ctx)
```

Collect news on a subject as a background task.

**Arguments**

- `task`: The task.
- `ctx`: Conversation context (recent turns, user details and similar).

**Returns**

- The value of ``(self._format(a), a.to_data())``.

### Navigator._run_research

```python
_run_research(task, ctx)
```

Research a subject as a background task.

**Arguments**

- `task`: The task.
- `ctx`: Conversation context (recent turns, user details and similar).

**Returns**

- What came out of it.

### Navigator._run_agent

```python
_run_agent(task, ctx)
```

Act on websites as a background task; anything final waits for your yes.

**Arguments**

- `task`: The task.
- `ctx`: Conversation context (recent turns, user details and similar).

**Returns**

- What came out of it.

### Navigator.inbox_items

```python
inbox_items() -> list[dict]
```

Tasks that wait for you or are done, for the inbox.

**Returns**

- `list[dict]`: Tasks that wait for you or are done, for the inbox.

### Navigator.agent_log

```python
agent_log(limit: int=10) -> list[dict]
```

What the agent did on websites.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: What the agent did on websites.
