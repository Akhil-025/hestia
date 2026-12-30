# modules/tethys/hands_skills.py

[Source](../../../../modules/tethys/hands_skills.py) · [Index](../../README.md)

What Hestia does on the screen, in your words: "open notepad and type hello", "put my agenda for tomorrow in Word". There is no name to say
first: a request counts as work on the screen when it names steps there, or a program and something to do in it. The work itself is in
``modules/tethys/hands``; what she has to know for it she asks the other modules.

## hands

```python
hands() -> Any
```

This computer's desktop, connected once.

**Returns**

- `Any`: Reads windows, moves the mouse and types.

**Raises**

- `ValueError`: When that isn't possible here.

## place

```python
place(text: str) -> tuple[str, str]
```

Which device a request is about, and the request without it.

**Arguments**

- `text` (`str`): Such as "open notepad and type hello on my desktop".

**Returns**

- `tuple[str, str]`: Such as ("open notepad and type hello", "desktop"); the second is "" when no device is named.

## reach

```python
reach(te: Any, words_: str='', id: str='') -> Any
```

The screen a request is meant for: this computer's, another device's, or the phone's that asks.

**Arguments**

- `te` (`Any`): Tethys.
- `words_` (`str`): The device as you named it. Defaults to ``''``.
- `id` (`str`): Its number, for a routine that was learned there. Defaults to ``''``.

**Returns**

- `Any`: This computer's hands or ``far.Hands``.

**Raises**

- `ValueError`: When the device isn't connected, doesn't allow it, or may not be used from where you ask.

## _cloud

```python
_cloud(te: Any) -> bool
```

Whether the steps may be worked out by the free models on the internet.

**Arguments**

- `te` (`Any`): Tethys.

**Returns**

- `bool`: True if you allowed it.

## brain

```python
brain(te: Any) -> Optional[Callable[[str], Iterator[str]]]
```

What works out the steps: the model on this computer, or first a free one on the internet if you allowed that.

**Arguments**

- `te` (`Any`): Tethys.

**Returns**

- `Optional[Callable[[str], Iterator[str]]]`: Takes a prompt and gives the answer in pieces; None without any model.

## _others

```python
_others(llm: Any) -> list[tuple[str, dict]]
```

What to try when the usual model fails: smaller ones that are installed, then the usual one without the graphics card.

**Arguments**

- `llm` (`Any`): The usual model.

**Returns**

- `list[tuple[str, dict]]`: Name and extra options of each.

## others

```python
others(te: Any) -> Callable[[str], str]
```

How Hestia finds out something during a job: she asks whichever module knows, and has a text written when you want one.

**Arguments**

- `te` (`Any`): Tethys.

**Returns**

- `Callable[[str], str]`: Takes a question and gives the answer, or "".

## _job

```python
_job(te: Any, request: str, screen: Any=None, **more: Any) -> Run
```

A job with everything it can call on.

**Arguments**

- `te` (`Any`): Tethys.
- `request` (`str`): What you asked for.
- `screen` (`Any`): Where; this computer when omitted. Optional.
- `**more` (`Any`): Passed on to ``Run``.

**Returns**

- `Run`: Ready to start.

## _reply

```python
_reply(te: Any, run: Run, r: Report) -> Any
```

Say how a run went, and note it.

**Arguments**

- `te` (`Any`): Tethys.
- `run` (`Run`): The run.
- `r` (`Report`): Its end.

**Returns**

- `Any`: The reply, or the question it waits with.

## _drive

```python
_drive(te: Any, run: Run, yes: bool=False) -> Any
```

Start a job, or go on with one, with the notice on the screen.

**Arguments**

- `te` (`Any`): Tethys.
- `run` (`Run`): The run.
- `yes` (`bool`): Whether you agreed to what it asked. Defaults to ``False``.

**Returns**

- `Any`: The reply.

**Raises**

- `ValueError`: When another run is still going.

## _saved

```python
_saved(name: str) -> Optional[dict]
```

A routine by its exact name.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `Optional[dict]`: The record.

## _play

```python
_play(te: Any, r: dict, named: str='') -> Any
```

Do a saved routine again, without a language model.

**Arguments**

- `te` (`Any`): Tethys.
- `r` (`dict`): The record.
- `named` (`str`): Another device to do it on. Defaults to ``''``.

**Returns**

- `Any`: The reply.

## stop

```python
stop(te: Any, text: str, m: dict) -> str
```

Stop the work on the screen at once; that works from any device.

Say, for example: "hands off".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `str`: What was stopped.

## mode

```python
mode(te: Any, text: str, m: dict) -> tuple[str, dict]
```

From now on every request is something to do on the screen, until "hands off" or five quiet minutes.

Say, for example: "take over my screen".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``on``, ``cloud`` or ``local``.

**Returns**

- `tuple[str, dict]`: The new state.

## _steps_follow

```python
_steps_follow(m: dict) -> bool
```

Whether what comes after "learn ...:" really are steps on the screen.

**Arguments**

- `m` (`dict`): ``steps``, when the phrase has them; ``gone`` when something is to be forgotten.

**Returns**

- `bool`: True if so.

## save

```python
save(te: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep what she just did on the screen, or steps you name, to do them again in a moment without a language model.

Say, for example: "remember those steps as morning setup", then "morning setup".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` and maybe ``steps``, or ``gone``.

**Returns**

- `tuple[str, dict]`: The routine.

**Raises**

- `ValueError`: When there is nothing to keep, or a step isn't plain.

## _elsewhere

```python
_elsewhere(name: str) -> str
```

Which other ability a routine's name would take over.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `str`: The ability, or "".

## log

```python
log(te: Any, text: str, m: dict) -> tuple[str, dict]
```

What she did on the screen lately, or the routines she has learned.

Say, for example: "what did you do on my screen".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``r`` for the routines.

**Returns**

- `tuple[str, dict]`: The list.

## _on_screen

```python
_on_screen(text: str) -> bool
```

Whether a request is work on the screen. Everything that could as well belong to another module is left to it.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `bool`: True for named steps, for a program with something to do in it, and for routines she has learned.

## _routine

```python
_routine(text: str) -> Optional[dict]
```

The learned routine a request names.

**Arguments**

- `text` (`str`): Such as "do my morning setup".

**Returns**

- `Optional[dict]`: The record.

## learn_programs

```python
learn_programs() -> None
```

Read which programs this computer has, so that "open SolidWorks and ..." is understood whatever you have installed.

## work

```python
work(te: Any, text: str, m: dict) -> Any
```

Do something on this computer with its mouse and keyboard, in any program, and fetch what is needed for it from the other modules.

Steps you name ("open notepad, type hello and press ctrl s") are done at once. "Put my agenda for tomorrow in Word" asks Chronos first
and types the answer. For anything else a language model looks at the names of what is in the window and works out the steps.
Sending, buying, deleting and the like wait for your yes.

Say, for example: "open notepad and type hello".

**Arguments**

- `te` (`Any`): Tethys.
- `text` (`str`): The request.
- `m` (`dict`): ``job``, or ``sure`` after your yes.

**Returns**

- `Any`: What was done, or a question.

**Raises**

- `ValueError`: When it can't.

## _taken

```python
_taken(text: str) -> Optional[str]
```

While she has the screen, take every request that isn't a question. "Can you click Save" is a request. "Stop" ends a job that runs.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: The intent, or None.
