# modules/hecate/conductor.py

[Source](../../../../modules/hecate/conductor.py) · [Index](../../README.md)

Hecate as the head of the team. A request that needs more than one module is understood as an outcome (``aims.py``), turned into tasks for
the modules that are good at them (``strengths.py``), carried out side by side where nothing depends on anything and in order where it
does, judged (``judge.py``), repaired, put together into one answer, and learned from (``experience.py``).

* **Tasks share a board.** What one module finds is handed to those that build on it: the drawing is made from the facts, the file from
  everything.
* **A weak result isn't accepted.** The next module that can deliver the same steps in. Figures that contradict each other are looked up a
  third time. What stays uncovered is said openly.
* **It only looks and makes.** Lookups run at once, and so do new files when the goal calls for one. Whatever changes, sends or deletes
  something is collected into a plan that waits for "approve plan".
* **Your matters stay here.** A subject that sounds like yours isn't sent to a search engine, and an answer that holds something about you
  is written by the model on this computer.
* **It works without a model**, too: the plan comes from the kind of goal and the answer lists the findings.

## Task

```python
class Task
```

One piece of the work.

### Task.shown

```python
shown() -> dict
```

The task for a page or a record.

**Returns**

- `dict`: Its fields, the text shortened.

## Run

```python
class Run
```

One goal and the team's work on it.

### Run.get

```python
get(name: str) -> Optional[Task]
```

A task by its id.

**Arguments**

- `name` (`str`): The id.

**Returns**

- `Optional[Task]`: The task.

### Run.good

```python
good() -> list[Task]
```

Tasks with a usable result.

**Returns**

- `list[Task]`: They.

### Run.private

```python
private() -> bool
```

Whether something about you is on the board.

**Returns**

- `bool`: True if so.

### Run.score

```python
score() -> float
```

How well it went.

**Returns**

- `float`: 0 to 1; what the goal can't do without counts double.

### Run.shown

```python
shown() -> dict
```

The run for a page or a record.

**Returns**

- `dict`: Its fields.

## Conductor

```python
class Conductor
```

Leads the modules as one team.

### Conductor.__init__

```python
__init__(toolbox: Any, call: Callable[[str, dict], Optional[dict]], understand: Callable[[str], dict], think: Callable[[str, bool, bool], str], plans: Callable[[], Any], book: Any, *, config: Optional[dict]=None, there: Callable[[str], bool]=lambda module: True) -> None
```

Connect her.

**Arguments**

- `toolbox` (`Any`): ``modules.hecate.toolbox.Toolbox``.
- `call` (`Callable[[str, dict], Optional[dict]]`): Runs an ability and returns the module's response.
- `understand` (`Callable[[str], dict]`): Turns a request into ``intent`` and ``entities``.
- `think` (`Callable[[str, bool, bool], str]`): Asks a language model: the prompt, whether it holds something about you, and whether JSON
  is wanted. Empty when none answers.
- `plans` (`Callable[[], Any]`): Gives the plan runner, or None.
- `book` (`Any`): A ``core.book.Book`` for the records.
- `config` (`Optional[dict]`): The ``team:`` section. Optional.
- `there` (`Callable[[str], bool]`): Whether a module is running. Defaults to all.

### Conductor.start

```python
start(text: str, wait: float=45.0, then: Optional[Callable[[Run], None]]=None, run: Optional[Run]=None) -> Run
```

Work on a goal, in the background when it takes long.

**Arguments**

- `text` (`str`): What you want.
- `wait` (`float`): Seconds to wait before answering that it is under way. Defaults to ``45.0``.
- `then` (`Optional[Callable[[Run], None]]`): Writes the answer instead of Hecate herself. Optional.
- `run` (`Optional[Run]`): A run with tasks of its own. Optional.

**Returns**

- `Run`: The work, finished or not.

**Raises**

- `ValueError`: While she works on another goal.

### Conductor.work

```python
work(run: Run, then: Optional[Callable[[Run], None]]=None) -> Run
```

Plan, carry out, check, repair, answer and learn.

**Arguments**

- `run` (`Run`): The goal; filled in as it goes.
- `then` (`Optional[Callable[[Run], None]]`): Writes the answer instead of Hecate. Optional.

**Returns**

- `Run`: The same.

### Conductor.stop

```python
stop() -> bool
```

Leave the current goal.

**Returns**

- `bool`: Whether there was one.

### Conductor.plan

```python
plan(run: Run) -> None
```

Turn the outcome into tasks.

**Arguments**

- `run` (`Run`): Gets its tasks.

### Conductor.add

```python
add(run: Run, strength: str, topic: str='', *, must: bool=False, after: Optional[list[str]]=None, name: str='', feed: Optional[Callable[[Run], dict]]=None) -> Optional[Task]
```

Add a task for a strength, unless it can't be had.

**Arguments**

- `run` (`Run`): The running job.
- `strength` (`str`): Of ``STRENGTHS``.
- `topic` (`str`): Its subject; the goal's when empty. Defaults to ``''``.
- `must` (`bool`): Whether the answer can't do without it. Defaults to ``False``.
- `after` (`Optional[list[str]]`): Tasks whose results it needs. Optional.
- `name` (`str`): Its id. Defaults to the strength.
- `feed` (`Optional[Callable[[Run], dict]]`): Entities made from the results so far. Optional.

**Returns**

- `Optional[Task]`: The task, or None when it was left out; the reason is among the run's notes.

### Conductor._ways

```python
_ways(strength: str, topic: str, aim: Optional[Aim]=None) -> list[Way]
```

The ways to a strength that may be used now.

**Arguments**

- `strength` (`str`): How strong the word or wish is.
- `topic` (`str`): The subject.
- `aim` (`Optional[Aim]`): What it is for. Optional.

**Returns**

- `list[Way]`: Most promising first.

### Conductor._plan_several

```python
_plan_several(run: Run) -> None
```

Tasks for several requests in one sentence.

**Arguments**

- `run` (`Run`): Gets its tasks.

### Conductor._ask_plan

```python
_ask_plan(a: Aim) -> list[dict]
```

Have a language model divide the goal.

**Arguments**

- `a` (`Aim`): The goal.

**Returns**

- `list[dict]`: The tasks as it gave them; empty when it didn't answer or they make no sense.

### Conductor._from_steps

```python
_from_steps(run: Run, steps: list[dict]) -> bool
```

Tasks from a language model's plan. It can only name what exists; what changes something is offered, never done.

**Arguments**

- `run` (`Run`): Gets its tasks.
- `steps` (`list[dict]`): As ``_ask_plan`` gives them.

**Returns**

- `bool`: Whether anything can be done.

### Conductor._add_file

```python
_add_file(run: Run, wish: str='', name: str='file', required=None) -> None
```

A last task that makes what was asked for from everything that was found.

**Arguments**

- `run` (`Run`): The running job.
- `wish` (`str`): What to make; the goal's when empty. Defaults to ``''``.
- `name` (`str`): The task's id. Defaults to ``'file'``.
- `required` (`Optional[list[str]]`): Tasks it can't do without; every task that must succeed when omitted. Optional.

### Conductor._file_order

```python
_file_order(run: Run, wish: str) -> dict
```

The order for a file, with the facts that go into it.

**Arguments**

- `run` (`Run`): The running job.
- `wish` (`str`): What to make.

**Returns**

- `dict`: Entities.

### Conductor._feed_for

```python
_feed_for(strength: str, after: list[str]) -> Optional[Callable[[Run], dict]]
```

How earlier results reach a task of a language model's plan.

**Arguments**

- `strength` (`str`): What the task delivers.
- `after` (`list[str]`): The tasks it builds on.

**Returns**

- `Optional[Callable[[Run], dict]]`: Makes the entities; None when the ability takes a subject only.

### Conductor.carry_out

```python
carry_out(run: Run, end: float) -> None
```

Do every task that is waiting: at the same time where possible, in order where one needs another.

**Arguments**

- `run` (`Run`): The running job.
- `end` (`float`): When to stop, by the monotonic clock.

### Conductor._do

```python
_do(run: Run, t: Task) -> None
```

Do one task, with every module that could deliver it, until a result is good enough.

**Arguments**

- `run` (`Run`): The running job.
- `t` (`Task`): The task.

### Conductor._tainted

```python
_tainted(run: Run, t: Task) -> bool
```

Whether a task builds on anything private.

**Arguments**

- `run` (`Run`): The running job.
- `t` (`Task`): The task.

**Returns**

- `bool`: True if so.

### Conductor._do_words

```python
_do_words(run: Run, t: Task) -> None
```

Do a task that is a request in words.

**Arguments**

- `run` (`Run`): The running job.
- `t` (`Task`): The task.

### Conductor._take

```python
_take(t: Task, r: dict) -> None
```

Put a result on the board.

**Arguments**

- `t` (`Task`): The task.
- `r` (`dict`): The module's response.

### Conductor._ask_module

```python
_ask_module(intent: str, entities: dict, model: bool=False) -> tuple[Optional[dict], float]
```

Have a module do something: one thing at a time each, and one language model at a time in all.

**Arguments**

- `intent` (`str`): The ability.
- `entities` (`dict`): Its details.
- `model` (`bool`): Whether it needs a language model. Defaults to ``False``.

**Returns**

- `tuple[Optional[dict], float]`: Its response and the seconds it took.

### Conductor.help

```python
help(caller: str, strength: str, topic: str) -> dict
```

What the others can deliver for a module that lacks something. Reached through ``self.team`` in every module.

**Arguments**

- `caller` (`str`): The module that asks.
- `strength` (`str`): Of ``STRENGTHS``.
- `topic` (`str`): The subject.

**Returns**

- `dict`: ``text``, ``data``, ``module`` and ``private``; empty when nobody can help. A module is never asked for something that it
- waits for itself, and the chain ends after three.

### Conductor.rescue

```python
rescue(intent: str, text: str) -> Optional[dict]
```

Another module's answer when the one you asked couldn't give any.

**Arguments**

- `intent` (`str`): The ability that failed.
- `text` (`str`): Your request.

**Returns**

- `Optional[dict]`: The response with ``module``, or None.

### Conductor._second_look

```python
_second_look(run: Run) -> bool
```

Look for contradictions and for what is still missing, and add tasks for them.

**Arguments**

- `run` (`Run`): The running job.

**Returns**

- `bool`: Whether there is more to do.

### Conductor._facts

```python
_facts(run: Run, each: int=900) -> str
```

The board, for a language model.

**Arguments**

- `run` (`Run`): The running job.
- `each` (`int`): Most characters of each result. Defaults to ``900``.

**Returns**

- `str`: The findings; text that tries to give orders is marked as foreign.

### Conductor._answer

```python
_answer(run: Run) -> None
```

One answer from everything.

**Arguments**

- `run` (`Run`): Gets its answer.

### Conductor._written

```python
_written(run: Run, lost: list[Task]) -> str
```

The answer in a language model's words, if it keeps to the findings.

**Arguments**

- `run` (`Run`): The running job.
- `lost` (`list[Task]`): What is missing.

**Returns**

- `str`: The answer; empty when no model answers or it adds figures of its own twice.

### Conductor._offer

```python
_offer(run: Run) -> None
```

Save the changes as a plan that waits for your yes.

**Arguments**

- `run` (`Run`): The running job.

### Conductor._told

```python
_told(run: Run, runner: Any) -> None
```

Do the changes that you asked for yourself, in your order. Sending, deleting and whatever your settings hold back still wait.

**Arguments**

- `run` (`Run`): The running job.
- `runner` (`Any`): The plan runner.

### Conductor._learn

```python
_learn(run: Run) -> None
```

Keep a model's plan that worked, and forget one that didn't.

**Arguments**

- `run` (`Run`): The finished run.

### Conductor.rate

```python
rate(good: bool) -> Run
```

Take your opinion of the last result into account.

**Arguments**

- `good` (`bool`): Whether it helped.

**Returns**

- `Run`: The run.

**Raises**

- `ValueError`: When there is none.

### Conductor._ask

```python
_ask(prompt: str, private: bool, want_json: bool) -> str
```

Ask a language model.

**Arguments**

- `prompt` (`str`): What the language model is asked.
- `private` (`bool`): Whether it holds something about you.
- `want_json` (`bool`): Whether JSON is wanted.

**Returns**

- `str`: The reply; empty when none answers.

### Conductor._keep

```python
_keep(run: Run) -> None
```

Write the run down; the last forty stay.

**Arguments**

- `run` (`Run`): The running job.

### Conductor.report

```python
report(run: Optional[Run]=None) -> str
```

Who did what, for "show how the team worked".

**Arguments**

- `run` (`Optional[Run]`): The run; the last one when omitted. Optional.

**Returns**

- `str`: Who did what, for "show how the team worked".

**Raises**

- `ValueError`: When there is none.

## _title

```python
_title(intent: str) -> str
```

An ability as a heading.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `str`: Its name in words, without the module.

## _reason

```python
_reason(t: Task) -> str
```

Why a task came to nothing.

**Arguments**

- `t` (`Task`): The task.

**Returns**

- `str`: "Ares had nothing on it", or "Ares: I had trouble with that".

## _topic_of

```python
_topic_of(text: str) -> str
```

The subject of a request: what its phrase leaves open.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The subject, or empty.
