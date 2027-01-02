# core/stt.py

[Source](../../../core/stt.py) · [Index](../README.md)

Turn speech into text on this computer, with faster-whisper.

Recording stops by itself when you stop speaking. Nothing is sent to the internet.

## _require_voice_libraries

```python
_require_voice_libraries(component: str) -> None
```

Stop with an instruction when the packages for sound aren't installed.

**Arguments**

- `component` (`str`): The part that needs the package, for the message.

**Raises**

- `RuntimeError`: If ``_VOICE_IMPORT_ERRORS``.

## _cuda_available

```python
_cuda_available() -> bool
```

Best-effort GPU detection.

Checked via ctranslate2 first since that's the actual inference backend
faster-whisper uses (a CUDA-capable torch install doesn't guarantee
ctranslate2 was built with CUDA support, and vice versa isn't needed at
all — ctranslate2 doesn't require torch). Falls back to torch, then to
"no GPU" if neither is importable or usable.

**Returns**

- `bool`: True for yes, False for no.

## _resolve_device

```python
_resolve_device(device: str, compute_type: str) -> tuple[str, str]
```

Resolve a requested (device, compute_type) pair against real hardware.

- device="auto" picks cuda if available, else cpu.
- device="cuda" with no usable GPU falls back to cpu instead of letting
  WhisperModel(...) raise and crash startup.
- float16/bfloat16 compute types aren't supported on CPU, so they're
  downgraded to int8 whenever the resolved device is cpu.

**Arguments**

- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``.
- `compute_type` (`str`): How exactly the speech model calculates.

**Returns**

- `tuple[str, str]`: In this order: ``device`` and ``compute_type``.

## tidy

```python
tidy(text: str) -> str
```

Take out the commas and stops that Whisper hears in short pauses: "Open, WhatsApp, on phone." is one request.

**Arguments**

- `text` (`str`): What was understood.

**Returns**

- `str`: The same words, joined where they belong together.

## HestiaSTT

```python
class HestiaSTT
```

Speech-to-text using faster-whisper with VAD and optional noise filtering.

### HestiaSTT.__init__

```python
__init__(model_size: str='base.en', device: str='cuda', compute_type: str='int8', samplerate: int=16000, noise_filter: bool=True, silence_frames: int=33, vad_aggressiveness: int=2, language: str='en', lazy: bool=False, languages: Optional[list]=None, smart_end: bool=False)
```

Initialize Whisper model, VAD, and noise filter.

silence_frames: number of consecutive non-speech 30ms VAD frames that
must elapse before recording stops (33 frames ≈ 990ms of silence).

vad_aggressiveness: webrtcvad's 0-3 scale (higher = stricter, fewer
false positives from background noise). `python main.py
--calibrate-mic` can recommend a value for your room.

device: "cuda", "cpu", or "auto". "cuda" degrades gracefully to
"cpu" when no usable GPU is detected, rather than raising — see
_resolve_device().

**Arguments**

- `model_size` (`str`): How large a speech model to use. Defaults to ``'base.en'``.
- `device` (`str`): "cuda", "cpu", or "auto". "cuda" degrades gracefully to. Defaults to ``'cuda'``.
- `compute_type` (`str`): How exactly the speech model calculates. Defaults to ``'int8'``.
- `samplerate` (`int`): How many samples a second. Defaults to ``16000``.
- `noise_filter` (`bool`): Whether to take steady noise out first. Defaults to ``True``.
- `silence_frames` (`int`): Number of consecutive non-speech 30ms VAD frames that. Defaults to ``33``.
- `vad_aggressiveness` (`int`): Webrtcvad's 0-3 scale (higher = stricter, fewer. Defaults to ``2``.
- `language` (`str`): What you speak: a code such as ``en``, ``hi`` or ``mr``, or ``auto``. A model whose name ends in
  ``.en`` only knows English. Defaults to ``'en'``.
- `lazy` (`bool`): If True, load the speech model the first time it is needed, so that a typed session leaves the
  graphics memory to the language model. Defaults to ``False``.
- `languages` (`Optional[list]`): With ``language="auto"``, the languages you speak, such as ``["en", "hi"]``. Others are
  never guessed. Optional.
- `smart_end` (`bool`): Whether to judge by the sound when you have finished (``core/turn_end.py``). Defaults to ``False``.

### HestiaSTT.load

```python
load() -> Any
```

Load the speech model, unless it is loaded already.

**Returns**

- `Any`: The model.

### HestiaSTT.model

```python
model() -> Any
```

The speech model, loaded the first time something is said.

**Returns**

- `Any`: The speech model, loaded the first time something is said.

### HestiaSTT.model

```python
model(value: Any) -> None
```

Use another model.

**Arguments**

- `value` (`Any`): The model.

### HestiaSTT.listen_once

```python
listen_once(max_duration: int=10, on_partial: Optional[Callable[[str], None]]=None, start_timeout: Optional[float]=None) -> str
```

Record an utterance with VAD, apply noise filter, and transcribe.

on_partial: optional callback invoked with a best-effort partial
transcript every ~1.2s while still recording (see
_partial_transcribe_loop for the caveats — it's a periodic
re-transcription of the buffer-so-far, not true incremental
decoding). Purely additive: the final return value is always the
one full-utterance transcription of the complete recording, done
after silence is detected, same as before. Pass None (the
default) to skip spinning up the extra background thread
entirely — existing callers are unaffected.

**Arguments**

- `max_duration` (`int`): Maximum duration. Defaults to ``10``.
- `on_partial` (`Optional[Callable[[str], None]]`): Optional callback invoked with a best-effort
  partial.
- `start_timeout` (`Optional[float]`): How long to wait until you speak. Optional.

**Returns**

- `str`: The text.

### HestiaSTT.take_last_audio

```python
take_last_audio()
```

Return and clear the last utterance's audio (None if there is none).

**Returns**

- And clear the last utterance's audio (None if there is none).

### HestiaSTT.transcribe_in

```python
transcribe_in(audio: np.ndarray, language: str) -> str
```

Speech to text in one language, for captions; nothing is printed or kept.

**Arguments**

- `audio` (`np.ndarray`): The sound.
- `language` (`str`): The code, such as ``mr``.

**Returns**

- `str`: The words.

**Raises**

- `ValueError`: When the loaded model only knows English.

### HestiaSTT.transcribe_audio

```python
transcribe_audio(audio: np.ndarray) -> str
```

Transcribe a pre-recorded audio array (float32, normalized to
[-1, 1]). The noise filter is used only when the first reading was unsure.

Split out from listen_once() so callers that already have a full
recorded utterance in hand — notably the voice loop's barge-in
continuation path (core/barge_in.py's BargeInListener records the
user's follow-up itself once triggered) — can transcribe it
directly instead of going through listen_once(), which would open
a *second*, fresh microphone stream and miss whatever audio
arrived in the gap before that stream started.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.

**Returns**

- `str`: The text.

### HestiaSTT._record_until_silence

```python
_record_until_silence(max_duration: int, on_partial: Optional[Callable[[str], None]]=None, start_timeout: Optional[float]=None) -> np.ndarray
```

Record audio until silence or timeout, return float32 array normalized to [-1, 1].

start_timeout (conversation mode): give up with nothing if no speech has started within this many
seconds; once speech starts, max_duration applies as usual.

**Arguments**

- `max_duration` (`int`): Maximum duration.
- `on_partial` (`Optional[Callable[[str], None]]`): Gets the words that were understood so
  far. Optional.
- `start_timeout` (`Optional[float]`): Give up with nothing if no speech has started within this many.
  Optional.

**Returns**

- `np.ndarray`: The values, as an array.

### HestiaSTT._partial_transcribe_loop

```python
_partial_transcribe_loop(frames: list, stop_event: threading.Event, on_partial: Callable[[str], None], interval: float=1.2) -> None
```

Background loop for listen_once(on_partial=...): periodically
re-transcribes whatever's been recorded so far and reports it,
so a caller (e.g. a live-caption display) can show recognition
progress well before the user stops talking.

Best-effort and approximate by design: faster-whisper has no
true incremental/streaming decode mode here, so this just re-runs
a full transcription over the growing buffer each pass — it costs
real CPU/GPU time on top of the eventual final transcription, and
wording can change between passes as more context arrives (the
same way live captions elsewhere sometimes correct themselves).
Runs on a separate thread so it never blocks the tight audio-read
loop in _record_until_silence(); never raises — a transcription
error here is skipped and does not affect the real recording.

**Arguments**

- `frames` (`list`): The pieces of sound.
- `stop_event` (`threading.Event`): Set to end the work.
- `on_partial` (`Callable[[str], None]`): Gets the words that were understood so far.
- `interval` (`float`): How many seconds between two looks. Defaults to ``1.2``.

### HestiaSTT._likely

```python
_likely(audio: np.ndarray) -> list
```

Your languages, the likeliest first. Whisper alone takes Hindi for Urdu, or a short "yes" for Welsh.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.

**Returns**

- `list`: Two codes when it could be either, otherwise one; empty lets the model decide.

### HestiaSTT._spoken

```python
_spoken(audio: np.ndarray) -> Optional[str]
```

Which of your languages it is.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.

**Returns**

- `Optional[str]`: The code; None lets the model decide.

### HestiaSTT._read

```python
_read(audio: np.ndarray, language: Optional[str], beam: int=3) -> tuple
```

One reading by the model.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.
- `language` (`Optional[str]`): The code; None lets the model decide.
- `beam` (`int`): How many possibilities it follows at a time. Defaults to ``3``.

**Returns**

- `tuple`: The words, and how sure it was (None when it didn't say).

### HestiaSTT._transcribe

```python
_transcribe(audio: np.ndarray, careful: bool=True) -> str
```

Transcribe audio array using Whisper. An unsure reading is tried again in another way, and the surer one counts.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.
- `careful` (`bool`): Whether to try again when unsure; captions while you speak don't. Defaults to ``True``.

**Returns**

- `str`: The text.
