# modules/tethys/hands/drive.py

[Source](../../../../../modules/tethys/hands/drive.py) · [Index](../../../README.md)

One job on the screen. Steps you named yourself are done as they are. For the rest it looks at the window, asks the language model for the
next steps, does them, and looks again, until the job is done, it needs your yes, or you stop it.

You stop it by pressing Esc twice, by moving the mouse, or by saying "hands off" (from any device).

## Stopped

```python
class Stopped(Exception)
```

You stopped the run.

## Report

```python
class Report
```

How a run ended.

## Run

```python
class Run
```

One request, from its words to its result. It can wait for a yes and go on.

### Run.__init__

```python
__init__(hands: Any, request: str, think: Optional[Callable[[str], Iterable[str]]]=None, *, steps: Optional[list[Step]]=None, ask: Optional[Callable[[str], str]]=None, share: bool=False, tell: Callable[[str], None]=lambda s: None, seconds: float=150.0, sleep: Callable[[float], None]=time.sleep) -> None
```

Prepare a run.

**Arguments**

- `hands` (`Any`): The computer: ``windows.Hands`` or ``linux.Hands``.
- `request` (`str`): What you asked for.
- `think` (`Optional[Callable[[str], Iterable[str]]]`): Sends a prompt to a language model and gives its answer in pieces. Optional.
- `steps` (`Optional[list[Step]]`): Steps to do instead of reading them from the request, for a saved routine. Optional.
- `ask` (`Optional[Callable[[str], str]]`): Puts a question to the other modules; "" when none knows. Optional.
- `share` (`bool`): Whether the model may read their answers; only for one on this computer. Defaults to ``False``.
- `tell` (`Callable[[str], None]`): Shows what happens now. Optional.
- `seconds` (`float`): The longest it may take. Defaults to ``150.0``.
- `sleep` (`Callable[[float], None]`): Waits; for tests. Optional.

### Run.halt

```python
halt(why: str='Stopped.') -> None
```

End the run at the next moment.

**Arguments**

- `why` (`str`): What to say about it. Defaults to ``'Stopped.'``.

### Run._watch

```python
_watch(over: threading.Event) -> None
```

Wait for Esc twice while the run goes on.

**Arguments**

- `over` (`threading.Event`): Set when the run has ended.

### Run._check

```python
_check() -> None
```

End here if you stopped it, moved the mouse, or time is up.

**Raises**

- `Stopped`: When it must end.

### Run.look

```python
look(wait: float=0.0) -> View
```

Read the window it works in, or the one in front.

**Arguments**

- `wait` (`float`): Give a changing window this many seconds to settle. Defaults to ``0.0``.

**Returns**

- `View`: What is there.

**Raises**

- `ValueError`: When it is a window she doesn't touch, or there is none.

### Run._show

```python
_show(view: View) -> str
```

A window as the model reads it.

**Arguments**

- `view` (`View`): The window.

**Returns**

- `str`: Its title and what is in it, without secrets.

### Run._act

```python
_act(step: Step, view: View, sure: bool=False) -> str
```

Do one step.

**Arguments**

- `step` (`Step`): The step.
- `view` (`View`): The window as it was read.
- `sure` (`bool`): Whether you said yes to exactly this. Defaults to ``False``.

**Returns**

- `str`: "" when it worked, else why not.

**Raises**

- `PermissionError`: When it needs your yes first; the text is the question.
- `ValueError`: When it is something she never does.

### Run._find_out

```python
_find_out(step: Step, sure: bool, view: View) -> str
```

Ask the other modules something, and keep the answer for ``type answer``.

**Arguments**

- `step` (`Step`): The question.
- `sure` (`bool`): Whether you said yes to it.
- `view` (`View`): The window.

**Returns**

- `str`: "" when there is an answer, else why not.

**Raises**

- `PermissionError`: When you didn't mention anything like it.

### Run._told

```python
_told(step: Step) -> str
```

What the model learns about a step that worked.

**Arguments**

- `step` (`Step`): The step.

**Returns**

- `str`: One line.

### Run._has_window

```python
_has_window() -> bool
```

Whether any window is open.

**Returns**

- `bool`: True if so.

### Run._click

```python
_click(item: Item, how: str) -> None
```

Move the mouse to something, so that you see where, and click.

**Arguments**

- `item` (`Item`): What.
- `how` (`str`): "", ``double`` or ``right``.

### Run._arrive

```python
_arrive(name: str, before: Any) -> None
```

Wait until a window that was just opened is there, and stay in it.

**Arguments**

- `name` (`str`): What was opened.
- `before` (`Any`): The window that was in front.

### Run._settle

```python
_settle(seconds: float=5.0) -> None
```

Wait until a new window is drawn and takes typing; text typed before that is lost.

**Arguments**

- `seconds` (`float`): The longest to wait. Defaults to ``5.0``.

### Run._arrived

```python
_arrived(text: str, before: View) -> str
```

Whether a typed text is in the window now, as far as the program tells.

**Arguments**

- `text` (`str`): What was typed.
- `before` (`View`): The window before.

**Returns**

- `str`: "" when it is there or can't be known, else what went wrong.

### Run.go

```python
go(yes: bool=False) -> Report
```

Start, or go on after your yes.

**Arguments**

- `yes` (`bool`): Whether you agreed to the step it asked about. Defaults to ``False``.

**Returns**

- `Report`: How it ended.

### Run._step

```python
_step(step: Step, view: View, sure: bool=False) -> str
```

Do a step and remember it if it has to wait for a yes.

**Arguments**

- `step` (`Step`): The step.
- `view` (`View`): The window.
- `sure` (`bool`): Whether you said yes to it. Defaults to ``False``.

**Returns**

- `str`: "" or why it didn't work.

**Raises**

- `PermissionError`: When it needs a yes.

### Run._go

```python
_go(yes: bool) -> Report
```

The steps themselves.

**Arguments**

- `yes` (`bool`): Whether you agreed to the step it asked about.

**Returns**

- `Report`: How it ended.

### Run._step_todo

```python
_step_todo(step: Step, view: View) -> str
```

Do the first step of the list and take it off, also when it waits for a yes.

**Arguments**

- `step` (`Step`): The step.
- `view` (`View`): The window.

**Returns**

- `str`: "" or why it didn't work.

### Run._reason

```python
_reason() -> Report
```

Look, think, act, until the job is done.

**Returns**

- `Report`: How it ended.

**Raises**

- `PermissionError`: When a step needs a yes.

### Run._finished

```python
_finished() -> str
```

Ask the model on this computer whether the job is done. Small models know that when asked, but seldom say so by themselves.

**Returns**

- `str`: What came out, or "" when there is more to do.

### Run._plan

```python
_plan(prompt: str) -> Iterable[Step]
```

The model's steps, each as soon as it is written. When it wrote none that make sense, it is told so and asked once more.

**Arguments**

- `prompt` (`str`): The job and the screen.

**Yields**

- `Step`: One step.

### Run._until_stopped

```python
_until_stopped(pieces: Iterable[str]) -> Iterable[str]
```

A model's answer, given up as soon as you stop the run; a slow model must not hold up Esc.

**Arguments**

- `pieces` (`Iterable[str]`): The answer in parts.

**Yields**

- `str`: The parts.

**Raises**

- `Stopped`: When you stopped it.
- `ValueError`: When the model fails.
