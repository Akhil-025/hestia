# core/barge_in.py

[Source](../../../core/barge_in.py) · [Index](../README.md)

Notice when you speak while Hestia is speaking, so that she stops and listens.

The microphone is only open here during an answer. When it hears speech, the answer ends, and what you
said is kept for the next request.

## _require_voice_libraries

```python
_require_voice_libraries(component: str) -> None
```

Stop with an instruction when the packages for sound aren't installed.

**Arguments**

- `component` (`str`): The part that needs the package, for the message.

**Raises**

- `RuntimeError`: If ``_VOICE_IMPORT_ERRORS``.

## BargeInListener

```python
class BargeInListener
```

Listens on the microphone *while Hestia is talking* and fires a
callback the moment it hears the user start speaking over her — the
mechanism that makes barge-in ("interrupt mid-sentence, like ChatGPT's
voice mode") possible at all, instead of Hestia only ever being
interruptible in the gap between turns.

Deliberately a separate, much simpler listener from WakeWordDetector /
HestiaSTT rather than a reuse of either: those only ever run *between*
turns (waiting for the wake word, then recording one utterance), so
there's never a device conflict with this one owning the input stream
— it's only ever active for the duration of a single TTS turn (see
Hestia._speak_streaming / _speak_with_barge_in in main.py), which is
exactly when the other two are idle.

Two-phase behaviour
--------------------
Phase 1 (detection): raw VAD + an amplitude gate on a rolling window
of frames, answering "is the user talking right now?". A small
pre-roll ring buffer is kept at all times so the ~1-2 frames of audio
right before the trigger fires (the very start of the user's
sentence) aren't lost.

Phase 2 (continuation): once triggered, the listener does NOT tear
down the input stream — it keeps recording on the *same* stream,
starting from the pre-roll buffer, until it sees trailing silence or
hits a hard cap. That recording is exposed via ``captured_audio`` /
``consume_captured_audio()`` so the voice loop can feed it straight
to transcription instead of closing this stream and opening a brand
new one via HestiaSTT.listen_once() — which would otherwise miss
whatever the user said in the gap between "barge-in noticed speech"
and "a second microphone stream finished spinning up" (see
KNOWN_GAPS.md).

Self-echo caveat
-----------------
This is plain energy+VAD detection with no acoustic echo
cancellation (AEC). On a laptop with the mic and speakers a few
inches apart, Hestia's own voice played back through the speakers
can bleed into the mic and register as "the user is talking",
triggering a false self-interruption. ``min_rms`` below is a partial
mitigation (requiring the incoming signal to clear an amplitude
floor cuts down on quieter echo bleed vs. a person actually talking
close to the mic) but it is a heuristic, not real AEC — it will not
fully solve the problem on shared mic/speaker hardware. The reliable
fix is a headset (mic physically isolated from the speaker output)
or routing playback + capture through a real AEC stage (e.g.
WebRTC's or Speex's echo canceller) if/when that's wired in. See
config/laptop_config.yaml's `barge_in` section for tuning guidance.

Optional echo cancellation
------------------------------------------
Pass ``echo_canceller`` (a core.echo_cancel.NLMSEchoCanceller) and every
mic frame is run through it *before* the VAD / RMS checks, so Hestia's own
voice is subtracted first. Only the detection path sees the cleaned
audio; the pre-roll and follow-up recording keep the raw frames, so what
gets transcribed is exactly what the mic heard. It needs a playback
reference, which only the Piper TTS path provides (see core/echo_cancel.py
for the limits). A failing canceller is ignored frame-by-frame — it must
never stop barge-in from working.

### BargeInListener.__init__

```python
__init__(samplerate: int=16000, vad_aggressiveness: int=2, speech_frames_to_trigger: int=3, min_rms: float=300.0, pre_roll_frames: int=10, post_trigger_silence_frames: int=25, max_capture_seconds: float=12.0, echo_canceller=None)
```

vad_aggressiveness: webrtcvad's 0-3 scale (higher = stricter,
fewer false positives from background noise, but slower to
notice quiet speech). 2 matches core/stt.py's own VAD setting.

speech_frames_to_trigger: consecutive 30ms VAD-positive frames
required before this counts as "the user is actually talking"
rather than a single stray noise spike. 3 frames ≈ 90ms.

min_rms: an int16 RMS amplitude floor (0-32768 scale) a frame
must also clear, on top of being VAD-positive, to count toward
the trigger. This is the heuristic self-echo mitigation
described in the class docstring — raise it (try 600-1200) if
Hestia is cutting herself off on laptop speakers; lower it (or
rely on VAD alone by setting to 0) if real interruptions aren't
being noticed. It is not a substitute for a headset.

pre_roll_frames: how many 30ms frames of audio to always keep
buffered before a trigger, so the recording that follows a
barge-in includes the lead-in instead of starting mid-word.
10 frames ≈ 300ms.

post_trigger_silence_frames: like HestiaSTT's own
`silence_frames` — how many consecutive non-speech frames after
a trigger mark the end of the user's follow-up utterance. 25
frames ≈ 750ms (shorter than STT's default 33/~990ms since the
user is already mid-sentence, not starting cold).

max_capture_seconds: hard cap on how long phase 2 will keep
recording, in case silence is never detected (e.g. a VAD that
never settles) — keeps a stuck barge-in from listening forever.

echo_canceller: optional object with ``process(frame) -> frame`` that
removes Hestia's own playback from each mic frame before detection
(see the class docstring). None = no echo cancellation.

**Arguments**

- `samplerate` (`int`): How many samples a second. Defaults to ``16000``.
- `vad_aggressiveness` (`int`): Webrtcvad's 0-3 scale (higher = stricter,. Defaults to ``2``.
- `speech_frames_to_trigger` (`int`): Consecutive 30ms VAD-positive frames. Defaults to ``3``.
- `min_rms` (`float`): An int16 RMS amplitude floor (0-32768 scale) a frame. Defaults to ``300.0``.
- `pre_roll_frames` (`int`): How many 30ms frames of audio to always keep. Defaults to ``10``.
- `post_trigger_silence_frames` (`int`): Like HestiaSTT's own. Defaults to ``25``.
- `max_capture_seconds` (`float`): Hard cap on how long phase 2 will keep. Defaults to ``12.0``.
- `echo_canceller`: Optional object with ``process(frame) -> frame`` that.

### BargeInListener.reset

```python
reset() -> None
```

Clear the triggered flag and any leftover captured audio ahead
of a new TTS turn.

### BargeInListener.consume_triggered

```python
consume_triggered() -> bool
```

Return whether barge-in fired since the last reset(), clearing
the flag as a side effect (test-and-clear), so callers can ask
"did the user interrupt me?" exactly once per turn.

**Returns**

- `bool`: True if barge-in fired since the last reset(), clearing the flag as a side effect
  (test-and-clear), so callers can ask "did the user interrupt me?" exactly once per
  turn, otherwise False.

### BargeInListener.triggered

```python
triggered() -> bool
```

Whether you have started to speak over Hestia.

**Returns**

- `bool`: True if you have started to speak over Hestia, otherwise False.

### BargeInListener.captured_audio

```python
captured_audio() -> Optional[np.ndarray]
```

The audio recorded during phase 2 (continuation) after the
most recent trigger, as a float32 array normalized to [-1, 1] —
or None if there was no trigger, or phase 2 hasn't finished /
captured anything yet. Left in place until reset()/
consume_captured_audio() clears it.

**Returns**

- `Optional[np.ndarray]`: The audio recorded during phase 2 (continuation) after the most
  recent trigger, as a float32 array normalized to [-1, 1] — or None if there was no
  trigger, or phase 2 hasn't finished / captured anything yet.

### BargeInListener.consume_captured_audio

```python
consume_captured_audio() -> Optional[np.ndarray]
```

Return and clear the captured audio (test-and-clear, same
pattern as consume_triggered()).

**Returns**

- `Optional[np.ndarray]`: And clear the captured audio (test-and-clear, same pattern as
  consume_triggered()).

### BargeInListener.start

```python
start(on_barge_in: Callable[[], None]) -> None
```

Begin listening in the background. Call stop() once the TTS turn
this is guarding has finished (whether it finished normally or was
itself the thing that got interrupted).

No-op if already running — callers don't need to guard against
calling start() twice.

**Arguments**

- `on_barge_in` (`Callable[[], None]`): Is called when you begin to speak.

### BargeInListener.stop

```python
stop(force: bool=False) -> None
```

Stop listening. Safe to call even if start() was never called, or
was already stopped.

If this turn was never interrupted (not triggered), tears down
immediately — there's nothing to wait for. If it WAS triggered,
the background thread has already moved into phase 2
(recording the user's follow-up utterance) and is left to finish
on its own — forcing it to stop here would cut the user off
exactly the audio this class exists to capture. Pass force=True
(e.g. from application shutdown) to tear down immediately
regardless of phase.

**Arguments**

- `force` (`bool`): Do it even when it would normally be skipped. Defaults to ``False``.

### BargeInListener._frame_rms

```python
_frame_rms(data: np.ndarray) -> float
```

Measure how loud a piece of sound is.

**Arguments**

- `data` (`np.ndarray`): Input data.

**Returns**

- `float`: What was measured.

### BargeInListener._clean

```python
_clean(data: np.ndarray) -> np.ndarray
```

Run *data* through the echo canceller if there is one.

**Arguments**

- `data` (`np.ndarray`): The sound samples.

**Returns**

- `np.ndarray`: The cleaned value.

### BargeInListener._run

```python
_run() -> None
```

30ms frames at 16kHz = 480 samples (webrtcvad requires 10/20/30ms frames) — same framing
core/stt.py's VAD uses.

### BargeInListener._detect

```python
_detect(stream, chunk_size: int) -> bool
```

Phase 1: watch for sustained, loud-enough speech. Returns True
(and fires the callback) the moment it triggers.

**Arguments**

- `stream`: Stream to read from or write to.
- `chunk_size` (`int`): How many samples are heard at once.

**Returns**

- `bool`: True for yes, False for no.

### BargeInListener._capture_followup

```python
_capture_followup(stream, chunk_size: int) -> None
```

Phase 2: keep recording — starting from the pre-roll captured
during phase 1 — until trailing silence or the hard cap.

**Arguments**

- `stream`: Stream to read from or write to.
- `chunk_size` (`int`): How many samples are heard at once.
