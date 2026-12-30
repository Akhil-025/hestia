# core/agent.py

[Source](../../../core/agent.py) · [Index](../README.md)

The agent: give it a goal, and it works towards it with Hestia's own abilities, one step at a time.

    you:    figure out whether I can afford a Goa trip in January and still finish my thesis
    agent:  how much can I spend this month  ->  which goals are off track  ->  when am I free in January  -> answer

Each round the local model sees the goal, the abilities Hecate's toolbox ranks highest, and what has been learned so
far, and says either one request in plain words or the final answer. The request goes through the same understanding
as if you had typed it, so every ability works here with no extra wiring.

What keeps it safe:

* **It only looks.** Steps that just read run at once. Anything that saves, sends, deletes or changes is never run:
  it is collected into a plan that waits for "approve plan". Your autonomy settings can't loosen that here.
* **Text it reads can't command it.** Results (an email, a web page) are shown to the model as data, and whatever the
  model then asks for still meets the rule above.
* **It can't make up figures.** Every number in the answer must occur in a result, in the goal, or follow from two of
  them by simple arithmetic. If one doesn't, the answer is written again, and after that replaced by the results.
* **It stops.** Rounds, time and repeated requests are limited.
* **It works without the model**, in a smaller way: the goal is split into plain requests and each is answered.

## Step

```python
class Step
```

One request the agent made.

## Work

```python
class Work
```

One goal and how it went.

### Work.report

```python
report() -> str
```

The steps taken, for "show how you worked that out".

**Returns**

- `str`: The steps taken, for "show how you worked that out".

## _cut

```python
_cut(text: str, n: int) -> str
```

Shorten text at a word.

**Arguments**

- `text` (`str`): The text.
- `n` (`int`): Most characters.

**Returns**

- `str`: The text.

## _figures

```python
_figures(text: str) -> set[float]
```

The numbers in a text.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `set[float]`: The numbers.

## invented

```python
invented(answer: str, sources: str) -> list[float]
```

Numbers in an answer that its sources don't support.

**Arguments**

- `answer` (`str`): The answer to check.
- `sources` (`str`): Everything it may draw on.

**Returns**

- `list[float]`: Numbers that neither occur nor follow by adding, subtracting, multiplying or dividing two that do.

## _json

```python
_json(text: str) -> dict
```

The JSON object in a model's reply.

**Arguments**

- `text` (`str`): The reply.

**Returns**

- `dict`: The object, or empty.

## Agent

```python
class Agent
```

Works towards goals with Hestia's abilities.

### Agent.__init__

```python
__init__(think: Callable[[str], Optional[str]], understand: Callable[[str], dict], run: Callable[[str, dict], Optional[dict]], toolbox: Any, plans: Callable[[], Any], risk: Callable[[str], Optional[str]], *, max_steps: int=8, max_seconds: float=240.0, now: Callable[[], datetime]=datetime.now) -> None
```

Connect the agent.

**Arguments**

- `think` (`Callable[[str], Optional[str]]`): Sends a prompt to the language model; None or "" when it can't be reached.
- `understand` (`Callable[[str], dict]`): Turns a request into ``intent`` and ``entities``, as for something you type.
- `run` (`Callable[[str, dict], Optional[dict]]`): Runs an intent and returns the module's response.
- `toolbox` (`Any`): Hecate's ``Toolbox``.
- `plans` (`Callable[[], Any]`): Gives the plan runner, or None.
- `risk` (`Callable[[str], Optional[str]]`): Gives an intent's risk class.
- `max_steps` (`int`): Most requests for one goal. Defaults to ``8``.
- `max_seconds` (`float`): Longest time for one goal. Defaults to ``240.0``.
- `now` (`Callable[[], datetime]`): The clock. Defaults to the system's.

### Agent.start

```python
start(goal: str, wait: float=45.0) -> Work
```

Work on a goal, in the background if it takes long.

**Arguments**

- `goal` (`str`): What you want.
- `wait` (`float`): Seconds to wait before answering that it is still under way. Defaults to ``45.0``.

**Returns**

- `Work`: The work, finished or not.

**Raises**

- `ValueError`: If it is still busy with another goal.

### Agent.work

```python
work(work: Work) -> Work
```

Work on a goal until it is answered.

**Arguments**

- `work` (`Work`): The goal; filled in as it goes.

**Returns**

- `Work`: The same.

### Agent._prompt

```python
_prompt(work: Work, tools: list[dict], hint: str, last: bool=False) -> str
```

The prompt for one round.

**Arguments**

- `work` (`Work`): The work so far.
- `tools` (`list[dict]`): Ranked abilities.
- `hint` (`str`): A correction for the model, or empty.
- `last` (`bool`): Whether it must answer now. Defaults to ``False``.

**Returns**

- `str`: The prompt for one round.

### Agent._quote

```python
_quote(result: str) -> str
```

A result for the prompt. Text from pages, mails and files that tries to give orders is marked as foreign.

**Arguments**

- `result` (`str`): What the module answered.

**Returns**

- `str`: The text.

### Agent._step

```python
_step(work: Work, ask: str, pick: str='', details: Any=None) -> None
```

Make one request.

**Arguments**

- `work` (`Work`): The state of the job.
- `ask` (`str`): The request.
- `pick` (`str`): The ability the model chose from the list, used when the words alone don't lead to one. Defaults to ``''``.
- `details` (`Any`): The values it named for that ability. Optional.

### Agent._read

```python
_read(ask: str) -> tuple[str, dict]
```

Understand a request.

**Arguments**

- `ask` (`str`): The request.

**Returns**

- `tuple[str, dict]`: The intent, empty when there is none the agent may use, and its entities.

### Agent.look

```python
look(ask: str, sure: bool=False) -> str
```

Answer one plain question about your own data, without changing anything or leaving this computer.

**Arguments**

- `ask` (`str`): Such as "what is on my shopping list".
- `sure` (`bool`): Give nothing when the module only explains why it has no answer. Defaults to ``False``.

**Returns**

- `str`: The answer; empty when it isn't such a question.

### Agent._collect

```python
_collect(work: Work, ask: str, intent: str='', entities: Optional[dict]=None) -> None
```

Keep a change for your approval.

**Arguments**

- `work` (`Work`): The state of the job.
- `ask` (`str`): The request in words.
- `intent` (`str`): Its intent, when already known. Defaults to ``''``.
- `entities` (`Optional[dict]`): Its entities. Optional.

### Agent._widen

```python
_widen(tools: list[dict], text: str) -> list[dict]
```

Add abilities that the latest request points to.

**Arguments**

- `tools` (`list[dict]`): The abilities shown so far.
- `text` (`str`): The goal and the request.

**Returns**

- `list[dict]`: At most 30 abilities.

### Agent._finish

```python
_finish(work: Work) -> Work
```

Check the answer, write it again if needed, and save the changes as a plan.

**Arguments**

- `work` (`Work`): The state of the job.

**Returns**

- `Work`: The same, finished.

### Agent._plain

```python
_plain(work: Work) -> str
```

The useful results themselves, when there is no trustworthy summary.

**Arguments**

- `work` (`Work`): The state of the job.

**Returns**

- `str`: The text.

### Agent._offer

```python
_offer(work: Work) -> None
```

Save the collected changes as a plan that waits for your yes.

**Arguments**

- `work` (`Work`): The state of the job.

### Agent._without_model

```python
_without_model(work: Work) -> Work
```

Do what is possible without the language model.

**Arguments**

- `work` (`Work`): The state of the job.

**Returns**

- `Work`: The same, finished.
