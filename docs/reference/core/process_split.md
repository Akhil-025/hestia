# core/process_split.py

[Source](../../../core/process_split.py) · [Index](../README.md)

Split Hestia into three cooperating processes: a middle ground
between the single-process monolith and a container-per-service design.

    voice  - microphone, wake word, speech-to-text, text-to-speech, barge-in.
             Holds NO models for the assistant itself, so a Whisper/PortAudio
             crash or a slow model load cannot stall answering, and restarting
             it doesn't reload the LLM stack.
    core   - the assistant: NLU, Hecate, every module, web UI, Telegram, sync
             API. Answers ``query`` requests from the voice process.
    jobs   - background work: heartbeat (morning brief, reminders, nightly
             reviews, retraining) and the Chronos scheduler. A slow job can
             never delay a reply.

They talk through ``core/event_queue.py`` (a durable SQLite log):

    voice --rpc.query--------------------------> core     (text in, text out)
    core  --voice.say--------------------------> voice    (everything to speak)
    jobs  --speak (notification)---------------> core      (core applies
                                                            do-not-disturb, then
                                                            forwards to voice.say
                                                            and to Telegram)

``python main.py --role supervisor`` starts and babysits all three;
``--role core|jobs|voice`` runs one on its own; ``--role all`` (the default) is
the original single process and is unchanged.

Known limits, stated plainly
----------------------------
* ``core`` and ``jobs`` both load the module stack and open the same SQLite
  databases (WAL mode copes with that) and the same ChromaDB directory.
  ChromaDB does not officially support two processes writing one persistent
  store; if you see lock/corruption errors, use ``--role all``. This has not
  been soak-tested here.
* Voice-turn streaming (speaking the LLM's reply sentence by sentence) is a
  single-process feature; in split mode the reply is spoken once it is ready.
* Conversation state (pending confirmations, session context) lives in
  ``core`` only, which is the right place for it.
* The supervisor restarts a crashed child with back-off and gives up on one
  that crashes repeatedly; it is not a replacement for systemd.

## RoleProfile

```python
class RoleProfile
```

Which subsystems a ``Hestia`` instance builds in a given role.

## profile_for

```python
profile_for(role: str) -> RoleProfile
```

The build profile for *role* (``voice``/``supervisor`` have none: they
don't construct a ``Hestia``).

**Arguments**

- `role` (`str`): Which part of Hestia the program is.

**Returns**

- `RoleProfile`: The build profile for *role* (``voice``/``supervisor`` have none: they don't
  construct a ``Hestia``).

**Raises**

- `ValueError`: If ``role not in _PROFILES``.

## queue_path

```python
queue_path(config: dict) -> Path
```

The file through which the processes exchange events.

**Arguments**

- `config` (`dict`): Configuration mapping.

**Returns**

- `Path`: The file through which the processes exchange events.

## CoreQueryServer

```python
class CoreQueryServer
```

Answers ``rpc.query`` from the voice process with ``hestia.process_text``.

### CoreQueryServer.__init__

```python
__init__(queue: EventQueue, process_text: Callable[[str], str]) -> None
```

Initialise the ``CoreQueryServer``.

**Arguments**

- `queue` (`EventQueue`): The queue between the programs.
- `process_text` (`Callable[[str], str]`): Answers a request.

### CoreQueryServer.start

```python
start() -> None
```

Begin to answer requests that come from the voice program.

### CoreQueryServer.stop

```python
stop() -> None
```

Stop answering requests from the voice program.

## VoiceFrontend

```python
class VoiceFrontend
```

The voice process: listen, send text to core, speak what comes back.

Built from the same components ``HestiaBuilder.build_io`` makes for the
single-process mode, so wake word, STT, TTS and barge-in behave the same.

### VoiceFrontend.__init__

```python
__init__(stt, tts, wake_detector, barge_in, queue: EventQueue, stt_max_duration: float=10, wake_timeout: float=30, min_input_len: int=2, query_timeout: float=120.0, poll_interval: float=0.1) -> None
```

Initialise the ``VoiceFrontend``.

**Arguments**

- `stt`: Turns speech into text.
- `tts`: Turns text into speech.
- `wake_detector`: Listens for the wake word.
- `barge_in`: Notices when you speak while Hestia is speaking.
- `queue` (`EventQueue`): The queue between the programs.
- `stt_max_duration` (`float`): How many seconds you can speak at most. Defaults to ``10``.
- `wake_timeout` (`float`): How many seconds to wait for the wake word. Defaults to ``30``.
- `min_input_len` (`int`): Minimum input len. Defaults to ``2``.
- `query_timeout` (`float`): How many seconds an answer may take. Defaults to ``120.0``.
- `poll_interval` (`float`): How many seconds between two looks at the queue. Defaults to
  ``0.1``.

### VoiceFrontend.pump

```python
pump() -> int
```

Speak every utterance core has queued. Safe to call from any thread.

**Returns**

- `int`: The number.

### VoiceFrontend._say

```python
_say(text: str, voice: Optional[str]) -> None
```

Speak a text and wait until it is finished.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks.

### VoiceFrontend._background_pump

```python
_background_pump() -> None
```

Fetch events from the other process until it is told to stop.

### VoiceFrontend.handle_text

```python
handle_text(text: str) -> str
```

Send one utterance to core and speak the answer. Returns the reply text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The reply text.

### VoiceFrontend.run

```python
run(max_failures: int=3) -> None
```

Wait for the wake word, listen, ask the main program and speak its answer, again and
again.

**Arguments**

- `max_failures` (`int`): Maximum failures. Defaults to ``3``.

**Raises**

- `RuntimeError`: If ``failures >= max_failures``.

### VoiceFrontend.stop

```python
stop() -> None
```

End the voice program.

## _Child

```python
class _Child
```

Child record.

## Supervisor

```python
class Supervisor
```

Starts one child process per role and restarts a crashed one.

* A child that exits with code 0 is left alone (a deliberate stop).
* A non-zero exit is restarted after a back-off (1, 2, 5, 10, 30 s).
* More than ``max_restarts`` starts inside ``window`` seconds marks the
  child ``failed`` and stops restarting it; the others keep running.
``popen`` and ``sleep`` are injectable so this is testable without
launching processes.

### Supervisor.__init__

```python
__init__(roles: Sequence[str]=('core', 'jobs', 'voice'), base_command: Optional[Sequence[str]]=None, popen: Callable=subprocess.Popen, max_restarts: int=5, window: float=300.0, poll_interval: float=1.0, clock: Callable[[], float]=time.monotonic, sleep: Callable[[float], None]=time.sleep) -> None
```

Initialise the ``Supervisor``.

**Arguments**

- `roles` (`Sequence[str]`): The parts to start. Defaults to ``('core', 'jobs', 'voice')``.
- `base_command` (`Optional[Sequence[str]]`): The start of the command that runs a part as its
  own program. Optional.
- `popen` (`Callable`): ``popen`` and ``sleep`` are injectable so this is testable without launching
  processes. Defaults to ``subprocess.Popen``.
- `max_restarts` (`int`): * More than ``max_restarts`` starts inside ``window`` seconds marks the child
  ``failed`` and stops restarting it; the others keep running. Defaults to ``5``.
- `window` (`float`): * More than ``max_restarts`` starts inside ``window`` seconds marks the child
  ``failed`` and stops restarting it; the others keep running. Defaults to ``300.0``.
- `poll_interval` (`float`): How many seconds between two looks at the queue. Defaults to
  ``1.0``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.
- `sleep` (`Callable[[float], None]`): ``popen`` and ``sleep`` are injectable so this is testable
  without launching processes. Defaults to ``time.sleep``.

### Supervisor.command_for

```python
command_for(role: str) -> list[str]
```

The command that starts a role as a process of its own.

**Arguments**

- `role` (`str`): Which part of Hestia the program is.

**Returns**

- `list[str]`: The command that starts a role as a process of its own.

### Supervisor._spawn

```python
_spawn(child: _Child) -> None
```

Start a process, and give up on one that crashes again and again.

**Arguments**

- `child` (`_Child`): The part that is started.

### Supervisor.start

```python
start() -> None
```

Start every part as its own program and watch over them.

### Supervisor.check_once

```python
check_once() -> None
```

One pass over the children: reap exits, restart or give up.

### Supervisor.monitor

```python
monitor() -> None
```

Look after the parts again and again until told to stop.

### Supervisor.stop

```python
stop(grace: float=10.0) -> None
```

End every part, the last one started included.

**Arguments**

- `grace` (`float`): How many seconds a part has for finishing. Defaults to ``10.0``.

### Supervisor.status

```python
status() -> dict[str, dict]
```

Report each process with its state and restarts.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

### Supervisor.run_forever

```python
run_forever() -> int
```

Start everything and block until SIGINT/SIGTERM, then stop cleanly.

**Returns**

- `int`: The number.
