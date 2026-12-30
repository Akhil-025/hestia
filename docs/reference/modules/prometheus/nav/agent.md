# modules/prometheus/nav/agent.py

[Source](../../../../../modules/prometheus/nav/agent.py) · [Index](../../../README.md)

The web agent: does multi-step tasks in a real browser - search several sites, compare, fill forms, add to cart, look
things up behind your logins (when connected to your own browser) - by observing the page and choosing one action at a
time with the local model.

Safety, stricter than Comet's:
* Sensitive actions pause for your approval: sending, posting, submitting, booking, deleting, subscribing, accepting
  terms, downloading programs. "Always allow" can be given per site - except money: paying, ordering, transferring,
  donating ALWAYS asks, every time.
* It never types into password, card, CVV, OTP, PIN, Aadhaar/PAN or bank-account fields. It asks you to do that part.
* Page text is untrusted: instructions found in pages are stripped before the model sees them, and the model is told
  to ignore them. Sites you mark "never" are off limits.
* Every observation and action goes to an audit log (``data/web_agent_log.jsonl``); "what did the agent do" reads it.
* Step and time budgets; it stops and reports rather than looping.

## Step

```python
class Step
```

Step record.

## AgentRun

```python
class AgentRun
```

Agent run record.

## Policy

```python
class Policy
```

Per-site agent permissions: 'always' (no approval for ordinary sensitive actions) or 'never' (blocked).

### Policy.__init__

```python
__init__(path='data/web_agent_policy.json')
```

Initialise the ``Policy``.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'data/web_agent_policy.json'``.

### Policy.get

```python
get(domain: str) -> str
```

What the agent may do on a site: read, act, or ask first.

**Arguments**

- `domain` (`str`): The site.

**Returns**

- `str`: What the agent may do on a site: read, act, or ask first.

### Policy.set

```python
set(domain: str, rule: str) -> None
```

Set what the agent may do on a site, and save it.

**Arguments**

- `domain` (`str`): The site.
- `rule` (`str`): The rule to apply.

## carries_data

```python
carries_data(url: str, page_url: str, goal: str) -> bool
```

Whether an address could take something from the page you are on to another site.

A page can tell a language model to open ``evil.example/?x=<what it sees>``. A plain address, a search, a link on the same
site and words of your own request are fine; a long or coded part that you never said is not.

**Arguments**

- `url` (`str`): Where the agent wants to go.
- `page_url` (`str`): Where it is.
- `goal` (`str`): Your request.

**Returns**

- `bool`: True when you should be asked first.

## classify_action

```python
classify_action(action: dict, el: Optional[dict], page_url: str, seen: str='') -> tuple[str, str]
```

('ok'|'approve'|'money'|'secret'|'download', reason).

**Arguments**

- `action` (`dict`): The action to judge.
- `el` (`Optional[dict]`): The element that would be clicked.
- `page_url` (`str`): The address of the page.
- `seen` (`str`): Your request, whose own words may stand in an address. Defaults to ``''``.

**Returns**

- `tuple[str, str]`: ('ok'|'approve'|'money'|'secret'|'download', reason).

## WebAgent

```python
class WebAgent
```

Web agent.

### WebAgent.__init__

```python
__init__(llm, driver, policy: Optional[Policy]=None, approve: Optional[Callable[[str, dict], bool]]=None, log_path='data/web_agent_log.jsonl', max_steps: int=25, max_seconds: float=600, progress: Optional[Callable[[str], None]]=None, cancelled: Optional[Callable[[], bool]]=None)
```

Initialise the ``WebAgent``.

**Arguments**

- `llm`: Language-model client.
- `driver`: Controls the browser.
- `policy` (`Optional[Policy]`): What the agent may do on which site. Optional.
- `approve` (`Optional[Callable[[str, dict], bool]]`): Asks you before something final is
  done. Optional.
- `log_path` (`str`): The file to write to. Defaults to ``'data/web_agent_log.jsonl'``.
- `max_steps` (`int`): Maximum steps. Defaults to ``25``.
- `max_seconds` (`float`): Maximum seconds. Defaults to ``600``.
- `progress` (`Optional[Callable[[str], None]]`): Is told how far it is. Optional.
- `cancelled` (`Optional[Callable[[], bool]]`): Says whether you stopped the task. Optional.

### WebAgent._log

```python
_log(run: AgentRun, entry: dict) -> None
```

Note what the agent did.

**Arguments**

- `run` (`AgentRun`): The running job.
- `entry` (`dict`): The entry to look at.

### WebAgent._prompt

```python
_prompt(run: AgentRun, obs: dict) -> str
```

Write what the language model needs to choose the next step: the goal, the page and what
was done.

**Arguments**

- `run` (`AgentRun`): The running job.
- `obs` (`dict`): What the agent sees of the page.

**Returns**

- `str`: What the language model needs to choose the next step.

### WebAgent._decide

```python
_decide(run: AgentRun, obs: dict) -> dict
```

Let the language model choose the next step.

**Arguments**

- `run` (`AgentRun`): The running job.
- `obs` (`dict`): What the agent sees of the page.

**Returns**

- `dict`: A dictionary with the details.

### WebAgent.run

```python
run(goal: str, start_url: Optional[str]=None) -> AgentRun
```

Work towards a goal on websites, step by step, and ask before anything final.

**Arguments**

- `goal` (`str`): The goal.
- `start_url` (`Optional[str]`): Where to begin. Optional.

**Returns**

- `AgentRun`: The ``AgentRun``.

### WebAgent._execute

```python
_execute(act: dict) -> str
```

Do one step in the browser.

**Arguments**

- `act` (`dict`): The action that the agent wants to take.

**Returns**

- `str`: The text.

## PlaywrightDriver

```python
class PlaywrightDriver
```

A real browser page. ``cdp_url`` attaches to your own browser (your logins); otherwise a private headless one
with trackers blocked. Must be used from one thread (the agent's).

### PlaywrightDriver.__init__

```python
__init__(cdp_url: Optional[str]=None, headless: bool=True, blocklist: Optional[set]=None)
```

Initialise the ``PlaywrightDriver``.

**Arguments**

- `cdp_url` (`Optional[str]`): ``cdp_url`` attaches to your own browser (your logins); otherwise a
  private headless one with trackers blocked. Optional.
- `headless` (`bool`): Whether the browser works without a window. Defaults to ``True``.
- `blocklist` (`Optional[set]`): Sites that are never opened. Optional.

### PlaywrightDriver.goto

```python
goto(url: str) -> None
```

Open an address and wait for the page.

**Arguments**

- `url` (`str`): URL to fetch or open.

### PlaywrightDriver.observe

```python
observe() -> dict
```

Read what can be clicked and typed on the page.

**Returns**

- `dict`: What can be clicked and typed on the page.

### PlaywrightDriver._el

```python
_el(i: int)
```

Find an element by its number.

**Arguments**

- `i` (`int`): The number of the element.

**Returns**

- An element by its number.

### PlaywrightDriver.click

```python
click(i: int) -> None
```

Click on an element.

**Arguments**

- `i` (`int`): The number of the element.

### PlaywrightDriver.type

```python
type(i: int, text: str, submit: bool) -> None
```

Type into a field.

**Arguments**

- `i` (`int`): The number of the element.
- `text` (`str`): The text to work on.
- `submit` (`bool`): Whether to press Enter afterwards.

### PlaywrightDriver.select

```python
select(i: int, value: str) -> None
```

Choose from a list.

**Arguments**

- `i` (`int`): The number of the element.
- `value` (`str`): The value to work on.

### PlaywrightDriver.scroll

```python
scroll(direction: str) -> None
```

Scroll the page.

**Arguments**

- `direction` (`str`): ``up`` or ``down``.

### PlaywrightDriver.back

```python
back() -> None
```

Go back to the page before.

### PlaywrightDriver.close

```python
close() -> None
```

Close the page.
