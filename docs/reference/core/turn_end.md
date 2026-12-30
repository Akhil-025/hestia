# core/turn_end.py

[Source](../../../core/turn_end.py) · [Index](../README.md)

Whether you have finished talking, judged by how it sounds: a falling voice at the end of a sentence, or one that hangs on "and...".
A pause alone can't tell, so Hestia used to wait a second after everything. The judge is Smart Turn v3.2 by Daily, a model of 8 MB for
23 languages, Hindi and English among them (BSD 2-Clause, ``core/assets/smart-turn.LICENSE.txt``). It runs on the processor.

## _filters

```python
_filters() -> np.ndarray
```

The 80 pitch bands that Whisper listens with.

**Returns**

- `np.ndarray`: 80 by 201 weights.

## features

```python
features(audio: np.ndarray) -> np.ndarray
```

What the model listens to: the last 8 seconds as a picture of pitch over time, the way Whisper makes it.

**Arguments**

- `audio` (`np.ndarray`): Sound at 16 kHz, between -1 and 1.

**Returns**

- `np.ndarray`: 80 by 800 values.

## ready

```python
ready() -> bool
```

Whether the model can be used; it is loaded on the first call.

**Returns**

- `bool`: False when a package or the file is missing.

## finished

```python
finished(audio: np.ndarray) -> Optional[float]
```

How sure it is that you have finished.

**Arguments**

- `audio` (`np.ndarray`): What you said so far with the silence after it, at 16 kHz, between -1 and 1.

**Returns**

- `Optional[float]`: From 0 to 1; None when it can't be judged.

## Listener

```python
class Listener
```

Decides, frame by frame, when a recording is over.

### Listener.__init__

```python
__init__(frame_ms: int=30, wait_ms: int=990, judge: Any=finished) -> None
```

Start a recording.

**Arguments**

- `frame_ms` (`int`): How long one frame is. Defaults to ``30``.
- `wait_ms` (`int`): The pause that ends a recording when its sound can't be judged. Defaults to ``990``.
- `judge` (`Any`): Gives how sure it is that you have finished. Defaults to ``finished``.

### Listener.over

```python
over(silent_frames: int, audio: Any) -> bool
```

Whether to stop now.

**Arguments**

- `silent_frames` (`int`): How many silent frames there were in a row; 0 while you speak.
- `audio` (`Any`): Gives the recording so far, as a function, because it is seldom needed.

**Returns**

- `bool`: True when you have finished.

## hanging

```python
hanging(text: str) -> bool
```

Whether the words stop in the middle: "remind me to", "add milk and".

**Arguments**

- `text` (`str`): What was understood.

**Returns**

- `bool`: True when something must still follow. "Turn the light on" and "who is it from" are whole.
