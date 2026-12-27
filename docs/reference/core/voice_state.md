# core/voice_state.py

[Source](../../../core/voice_state.py) · [Index](../README.md)

Shared, thread-safe snapshot of what the voice pipeline is doing right now,
plus the do-not-disturb switch.

Two things live here because both are "state the voice loop owns but other
threads need to read":

* **Listening state.** The voice loop calls ``set_state``
  each time the microphone's role changes (waiting for the wake word,
  recording an utterance, thinking, speaking). The web UI polls
  ``snapshot()`` via ``/api/voice/state`` and draws an indicator, so a
  headless voice session (no terminal in sight) still shows whether the mic
  is actually open. ``mic_open`` is derived from the state, not guessed by the
  UI: it is True while the wake-word stream or the STT stream is open, and
  while barge-in is armed during speech.

* **Do-not-disturb.** While DND is active, proactive
  notifications (the ``speak`` event-bus event used by reminders, hydration
  nudges, the morning brief...) are *held* instead of spoken, then read out
  together when DND ends. Replies to things you asked for are never held.
  DND can be open-ended or time-boxed ("for 30 minutes"); a timed DND is
  checked lazily (see ``dnd_active``), so no timer thread is needed.

## VoiceState

```python
class VoiceState
```

Thread-safe voice-pipeline state + DND switch.

### VoiceState.__init__

```python
__init__(clock: Callable[[], float]=time.time) -> None
```

Initialise the ``VoiceState``.

**Arguments**

- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### VoiceState.set_state

```python
set_state(state: str, detail: Optional[str]=None) -> None
```

Move to another state, such as listening or speaking.

**Arguments**

- `state` (`str`): Current state.
- `detail` (`Optional[str]`): More about the state. Optional.

**Raises**

- `ValueError`: If ``state not in ALL_STATES``.

### VoiceState.set_barge_in_armed

```python
set_barge_in_armed(armed: bool) -> None
```

Mark whether the barge-in listener currently owns an open mic
stream while Hestia is speaking.

**Arguments**

- `armed` (`bool`): Whether it is ready to go off.

### VoiceState.state

```python
state() -> str
```

What the voice part is doing.

**Returns**

- `str`: What the voice part is doing.

### VoiceState._mic_open_locked

```python
_mic_open_locked() -> bool
```

Whether the microphone counts right now.

**Returns**

- `bool`: True if the microphone counts right now, otherwise False.

### VoiceState.set_dnd

```python
set_dnd(on: bool, minutes: Optional[float]=None) -> None
```

Turn DND on (optionally for *minutes*) or off. Turning it off does
NOT discard held notifications — call ``release_held()`` to collect
them.

**Arguments**

- `on` (`bool`): Whether to switch it on.
- `minutes` (`Optional[float]`): For how many minutes. Optional.

### VoiceState.dnd_active

```python
dnd_active() -> bool
```

True while DND is on. A timed DND that has run out reads as off
(its held notifications stay queued for ``release_held()``).

**Returns**

- `bool`: True for yes, False for no.

### VoiceState._dnd_active_locked

```python
_dnd_active_locked() -> bool
```

Whether "do not disturb" is on; an expired one switches itself off.

**Returns**

- `bool`: True if "do not disturb" is on, otherwise False.

### VoiceState.dnd_remaining_minutes

```python
dnd_remaining_minutes() -> Optional[float]
```

The minutes until "do not disturb" ends.

**Returns**

- `Optional[float]`: The minutes until "do not disturb" ends. None if ``not
  self._dnd_active_locked() or self._dnd_until is None``.

### VoiceState.hold

```python
hold(text: str) -> None
```

Queue a proactive notification instead of speaking it.

**Arguments**

- `text` (`str`): The text to work on.

### VoiceState.held_count

```python
held_count() -> int
```

How many messages wait until you can be disturbed again.

**Returns**

- `int`: How many messages wait until you can be disturbed again.

### VoiceState.release_held

```python
release_held() -> list[str]
```

Return and clear every held notification (oldest first).

**Returns**

- `list[str]`: And clear every held notification (oldest first).

### VoiceState.snapshot

```python
snapshot() -> dict
```

The state of the voice: listening, speaking or asked to be quiet.

**Returns**

- `dict`: A dictionary with ``active``, ``state``, ``detail``, ``mic_open``, ``since``,
  ``dnd``, ``dnd_remaining_minutes`` and ``held_notifications``.
