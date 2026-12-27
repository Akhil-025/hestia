# core/echo_cancel.py

[Source](../../../core/echo_cancel.py) · [Index](../README.md)

Basic acoustic echo cancellation for barge-in.

Barge-in listens on the microphone *while Hestia is speaking*, so on a laptop
her own voice leaks from the speakers into the mic and can register as the
user talking over her. ``barge_in.min_rms`` only mitigates that. This module
adds a real (if simple) adaptive-filter stage in front of barge-in's VAD:

* ``EchoReference`` — a thread-safe buffer of the audio that was actually sent
  to the speakers, resampled to the mic rate (16 kHz).
* ``NLMSEchoCanceller`` — a block normalised-LMS FIR filter that learns the
  speaker→mic path from that reference and subtracts the predicted echo from
  each 30 ms mic frame. Adaptation freezes when the mic is much louder than
  the reference (the user is talking — "double talk"), so the filter doesn't
  learn to cancel *you*.

Limits worth knowing (it is deliberately basic)
-----------------------------------------------
* **Piper only.** The reference is the PCM Hestia writes to the output
  stream, which only the Piper path exposes. pyttsx3 plays through the OS
  speech engine, so there is nothing to feed the filter; main.py logs that and
  leaves AEC off.
* **Delay is configurable, not measured.** The filter covers ``filter_len``
  samples (1024 taps = 64 ms at 16 kHz) starting ``delay_ms`` behind the
  newest reference sample. Output-device latency varies by machine; if the
  echo isn't being reduced, raise ``barge_in.echo_cancel.delay_ms``.
* **Not validated on real hardware** in this repo's test suite — the tests use
  synthetic echo. Treat it as an experiment you can turn on, and compare
  against ``min_rms`` tuning or, best of all, a headset.

## EchoReference

```python
class EchoReference
```

Rolling record of the audio sent to the speakers (mono, MIC_RATE).

### EchoReference.__init__

```python
__init__(samplerate: int=MIC_RATE, max_seconds: float=2.0) -> None
```

Initialise the ``EchoReference``.

**Arguments**

- `samplerate` (`int`): How many samples a second. Defaults to ``MIC_RATE``.
- `max_seconds` (`float`): Maximum seconds. Defaults to ``2.0``.

### EchoReference.push

```python
push(pcm: Union[bytes, np.ndarray], source_rate: int=22050) -> None
```

Append int16 PCM (raw bytes or an array) played at *source_rate*.

**Arguments**

- `pcm` (`Union[bytes, np.ndarray]`): The sound that is played.
- `source_rate` (`int`): How many samples a second the sound has. Defaults to ``22050``.

### EchoReference.tail

```python
tail(n: int) -> np.ndarray
```

The newest *n* samples, zero-padded on the left if fewer exist.

**Arguments**

- `n` (`int`): How many samples to give.

**Returns**

- `np.ndarray`: The newest *n* samples, zero-padded on the left if fewer exist.

### EchoReference.is_active

```python
is_active(stale_after: float=1.0) -> bool
```

True if audio was pushed within the last *stale_after* seconds —
i.e. Hestia is (probably) still talking. Outside that window the
canceller passes the mic through untouched.

**Arguments**

- `stale_after` (`float`): After how many seconds the sound no longer counts. Defaults to
  ``1.0``.

**Returns**

- `bool`: True if audio was pushed within the last *stale_after* seconds — i.e, otherwise
  False.

### EchoReference.clear

```python
clear() -> None
```

Forget what the speaker played.

## NLMSEchoCanceller

```python
class NLMSEchoCanceller
```

Block-NLMS echo canceller. ``process()`` takes one int16 mic frame
and returns the echo-reduced int16 frame of the same length.

### NLMSEchoCanceller.__init__

```python
__init__(reference: EchoReference, filter_len: int=1024, mu: float=0.4, delay_ms: float=0.0, double_talk_ratio: float=1.0, stale_after: float=1.0, eps: float=1.0) -> None
```

Initialise the ``NLMSEchoCanceller``.

**Arguments**

- `reference` (`EchoReference`): What the speaker plays.
- `filter_len` (`int`): How much of the past the filter looks at, in samples. Defaults to
  ``1024``.
- `mu` (`float`): How fast the filter adapts. Defaults to ``0.4``.
- `delay_ms` (`float`): How late the echo arrives, in milliseconds. Defaults to ``0.0``.
- `double_talk_ratio` (`float`): How loud you must be against the echo to count as speaking.
  Defaults to ``1.0``.
- `stale_after` (`float`): After how many seconds the sound no longer counts. Defaults to
  ``1.0``.
- `eps` (`float`): A tiny amount that keeps a division from failing. Defaults to ``1.0``.

### NLMSEchoCanceller.reset

```python
reset() -> None
```

Forget what the filter learned.

### NLMSEchoCanceller.process

```python
process(frame: np.ndarray) -> np.ndarray
```

Take the echo of Hestia's own voice out of a piece of sound.

**Arguments**

- `frame` (`np.ndarray`): One frame of image or audio data.

**Returns**

- `np.ndarray`: The echo of Hestia's own voice out of a piece of sound.

## echo_return_loss_db

```python
echo_return_loss_db(mic: np.ndarray, cleaned: np.ndarray) -> float
```

ERLE-style figure: how many dB quieter *cleaned* is than *mic*.
Positive = echo reduced. Handy for tests and for tuning delay_ms.

**Arguments**

- `mic` (`np.ndarray`): The sound from the microphone.
- `cleaned` (`np.ndarray`): The sound after the echo was removed.

**Returns**

- `float`: The number.
