# core/tts.py

[Source](../../../core/tts.py) · [Index](../README.md)

Turn text into speech on this computer.

Piper is used when it is set up, otherwise the voices of the operating system (pyttsx3). Several voices
can be defined, and speech can be stopped at any time.

## _require_voice_libraries

```python
_require_voice_libraries(component: str) -> None
```

Stop with an instruction when the packages for sound aren't installed.

**Arguments**

- `component` (`str`): The part that needs the package, for the message.

**Raises**

- `RuntimeError`: If ``_VOICE_IMPORT_ERRORS``.

## _is_abbreviation

```python
_is_abbreviation(segment: str) -> bool
```

True if *segment* (text before a lone period) ends in an abbreviation
or a single-letter initial, so that period isn't a sentence end.

**Arguments**

- `segment` (`str`): The text up to the full stop.

**Returns**

- `bool`: True if *segment* (text before a lone period) ends in an abbreviation or a
  single-letter initial, so that period isn't a sentence end, otherwise False.

## split_speakable

```python
split_speakable(buffer: str) -> tuple[list[str], str]
```

Split streamed *buffer* into (complete sentences, unfinished remainder).

Boundaries are sentence-ending punctuation followed by whitespace
(skipping abbreviations and initials) and line breaks. The remainder is
the trailing text that isn't safe to speak yet, except that an over-long
remainder is cut at its last clause break so speech can begin.

**Arguments**

- `buffer` (`str`): The text that has come so far.

**Returns**

- `tuple[list[str], str]`: In this order: ``sentences`` and ``rest``.

## HestiaTTS

```python
class HestiaTTS
```

Text-to-speech module with a queue-based non-blocking interface.

Public methods:
    speak(text):
        Queue a complete utterance.

    speak_stream(chunks):
        Consume streamed LLM text and begin speaking completed
        sentences as soon as they are available.

    stop():
        Immediately cancel queued/current speech where possible.
        Intended for barge-in/interruption handling.

Both speak() and speak_stream() accept an optional ``voice=`` naming one
of the configured voice profiles, so health replies, money
replies and casual chat can sound different. An unknown or missing name
just uses the base voice.

### HestiaTTS.__init__

```python
__init__(engine: str='pyttsx3', rate: int=175, volume: float=1.0, piper_model_path: str=None, voices: Optional[dict]=None, echo_reference=None, kokoro_voice: str='af_heart', kokoro_hindi: str='hf_alpha', kokoro=None, acknowledge: float=0.9)
```

Initialize TTS engine.

**Arguments**

- `engine`: "pyttsx3", "piper" or "kokoro"
- `rate`: Speech rate in words per minute (pyttsx3)
- `volume`: Volume level from 0.0 to 1.0
- `piper_model_path`: Path to Piper TTS model
- `voices`: Optional named voice profiles, e.g.
  {"health": {"voice_name": "Hazel", "rate": 165,
  "piper_model_path": "models/piper/x.onnx"}}.
  Every field is optional; a profile only overrides what it sets.
- `echo_reference`: Optional core.echo_cancel.EchoReference. When given
  (Piper only), every chunk played is also pushed to it so
  barge-in can cancel Hestia's own voice out of the mic.
- `kokoro_voice` (`str`): The voice of the engine "kokoro". Defaults to ``af_heart``.
- `kokoro_hindi` (`str`): Its voice for Hindi. Defaults to ``hf_alpha``.
- `kokoro`: A ready ``KokoroVoice``. Optional.
- `acknowledge` (`float`): After how many seconds of silence "On it" is said; 0 for never. Defaults to ``0.9``.

### HestiaTTS.engine

```python
engine() -> str
```

The active engine: "piper" or "pyttsx3".

**Returns**

- `str`: The active engine: "piper" or "pyttsx3".

### HestiaTTS.voice_profiles

```python
voice_profiles() -> list
```

Names of the configured voice profiles.

**Returns**

- `list`: Names of the configured voice profiles.

### HestiaTTS.has_voice

```python
has_voice(name: Optional[str]) -> bool
```

Return whether there is voice.

**Arguments**

- `name` (`Optional[str]`): Name to use.

**Returns**

- `bool`: True if there is voice, otherwise False.

### HestiaTTS._build_profiles

```python
_build_profiles(voices: Optional[dict]) -> dict
```

Resolve the ``voices`` config into ready-to-use profile dicts.

A profile that names a pyttsx3 voice we can't find, or a Piper model
file that doesn't exist, keeps the rest of its settings and falls back
to the base voice for the missing part (with a warning) rather than
failing startup over a cosmetic feature.

**Arguments**

- `voices` (`Optional[dict]`): The voices by name.

**Returns**

- `dict`: The ``voices`` config into ready-to-use profile dicts.

### HestiaTTS._profile

```python
_profile(voice: Optional[str]) -> dict
```

Settings for *voice*, or {} (= base voice) if unknown/None.

**Arguments**

- `voice` (`Optional[str]`): Which voice speaks.

**Returns**

- `dict`: Settings for *voice*, or {} (= base voice) if unknown/None.

### HestiaTTS.speak

```python
speak(text: str, voice: Optional[str]=None) -> None
```

Queue text for speech, optionally in a named voice profile.

This starts a new speech generation, cancelling anything from
the previous generation.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### HestiaTTS.speak_stream

```python
speak_stream(chunks, voice: Optional[str]=None) -> None
```

Speak streamed text as sentences become available.

Example:

    tts.speak_stream(llm_stream())

where llm_stream() yields pieces of text such as:

    "Hello "
    "Akhil. "
    "How "
    "can I help?"

Hestia begins speaking completed sentences without waiting for
the entire LLM response.

This method runs in the calling thread. If the source iterator
blocks on network I/O, call this from a background thread.

**Arguments**

- `chunks`: Text chunks.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### HestiaTTS._ahead

```python
_ahead(sentence: str, voice: Optional[str]) -> None
```

Let Kokoro begin with a sentence while the one before is being spoken.

**Arguments**

- `sentence` (`str`): The sentence.
- `voice` (`Optional[str]`): The profile.

### HestiaTTS.interject

```python
interject(text: str) -> None
```

Say something short in between without stopping what is being said.

**Arguments**

- `text` (`str`): Such as "On it."

### HestiaTTS.stop

```python
stop() -> None
```

Immediately stop queued/current speech.

Intended for barge-in.

Example:

    User starts speaking
        ↓
    STT detects speech
        ↓
    tts.stop()
        ↓
    Hestia stops talking

### HestiaTTS.wait_until_done

```python
wait_until_done() -> None
```

Block until all queued speech has completed or been cancelled.

### HestiaTTS.set_rate

```python
set_rate(rate: int) -> None
```

Set pyttsx3 speech rate.

**Arguments**

- `rate` (`int`): Rate (as a fraction unless noted).

### HestiaTTS.set_volume

```python
set_volume(volume: float) -> None
```

Set speech volume from 0.0 to 1.0.

**Arguments**

- `volume` (`float`): How loud, from 0 to 1.

### HestiaTTS.synthesize_wav_bytes

```python
synthesize_wav_bytes(text: str, voice: Optional[str]=None) -> bytes
```

Render `text` to a standalone WAV byte string and return it,
instead of speaking it through local speakers.

For callers that want audio *data* back — notably the web UI's
/api/tts route, for playback in a browser's <audio> element.
Bypasses the speak()/queue path entirely: nothing here touches
self._queue or self._generation, so it can't be cancelled by
stop()/barge-in and won't interrupt (or be interrupted by) the
normal local voice loop. Safe to call from a different thread
than the one running the worker loop.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Returns**

- `bytes`: The data, as bytes.

### HestiaTTS._synthesize_pyttsx3_wav

```python
_synthesize_pyttsx3_wav(text: str, voice: Optional[str]=None) -> bytes
```

Render via a throwaway pyttsx3 engine using save_to_file(),
which writes audio to disk instead of playing it — unlike
say()/runAndWait(), used everywhere else in this class.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Returns**

- `bytes`: The data, as bytes.

### HestiaTTS._synthesize_piper_wav

```python
_synthesize_piper_wav(text: str, voice: Optional[str]=None) -> bytes
```

Run Piper once, synchronously, and wrap its headerless raw PCM
output in a WAV container (Piper's --output-raw is 16-bit mono
PCM at 22050Hz, same as _speak_piper's playback stream).

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Returns**

- `bytes`: The data, as bytes.

**Raises**

- `RuntimeError`: If ``proc.returncode != 0``.

### HestiaTTS._measure_kokoro

```python
_measure_kokoro() -> None
```

Go back to the other voice when this computer can't speak as fast as it plays.

### HestiaTTS._kokoro_how

```python
_kokoro_how(voice: Optional[str]) -> dict
```

The voice and the speed for a profile.

**Arguments**

- `voice` (`Optional[str]`): The profile.

**Returns**

- `dict`: ``voice`` and ``speed``.

### HestiaTTS._speak_kokoro

```python
_speak_kokoro(text: str, gen: int, voice: Optional[str]=None) -> None
```

Speak with Kokoro. The sentence was begun when it entered the queue.

**Arguments**

- `text` (`str`): The text to work on.
- `gen` (`int`): The number of this speech; it stops when a newer one began.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### HestiaTTS._bump_generation

```python
_bump_generation() -> int
```

Make everything that is still waiting to be spoken outdated.

**Returns**

- `int`: The number.

### HestiaTTS._current_generation

```python
_current_generation() -> int
```

The number that marks speech as current.

**Returns**

- `int`: The number that marks speech as current.

### HestiaTTS._drain_queue

```python
_drain_queue() -> None
```

Remove all waiting speech items from the queue.

### HestiaTTS._worker_loop

```python
_worker_loop() -> None
```

Background worker that processes speech sequentially.

### HestiaTTS._speak_blocking

```python
_speak_blocking(text: str, gen: int, voice: Optional[str]=None) -> None
```

Execute speech using the selected engine.

**Arguments**

- `text` (`str`): The text to work on.
- `gen` (`int`): The number of this speech; it stops when a newer one began.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### HestiaTTS._speak_pyttsx3

```python
_speak_pyttsx3(text: str, gen: int, voice: Optional[str]=None) -> None
```

Speak using pyttsx3.

A fresh engine is created for each utterance.

**Arguments**

- `text` (`str`): The text to work on.
- `gen` (`int`): The number of this speech; it stops when a newer one began.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### HestiaTTS._speak_piper

```python
_speak_piper(text: str, gen: int, voice: Optional[str]=None) -> None
```

Speak using Piper TTS.

Audio is streamed in small chunks so stop() can interrupt
playback instead of waiting for the entire utterance.

**Arguments**

- `text` (`str`): The text to work on.
- `gen` (`int`): The number of this speech; it stops when a newer one began.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Raises**

- `RuntimeError`: If ``not cancelled and proc.returncode != 0``.

## NullTTS

```python
class NullTTS
```

Silent stand-in used when no speech engine could be started,
so the rest of Hestia can keep calling ``self.tts``
without None-checks and a broken audio stack never takes the assistant
down with it. Replies are still logged by the pipeline, so typed use
sees everything; nothing is spoken.

``available`` is False so callers that care (e.g. the web UI's /api/tts)
can tell this apart from a working engine.

### NullTTS.interject

```python
interject(text: str) -> None
```

Say nothing; used when speech is off.

**Arguments**

- `text` (`str`): The words.

### NullTTS.speak

```python
speak(text: str, voice: Optional[str]=None) -> None
```

Say nothing; used when speech is off.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### NullTTS.speak_stream

```python
speak_stream(chunks, voice: Optional[str]=None) -> None
```

Must still drain the iterator: callers (main._speak_streaming) tap it to collect the full
response text as a side effect.

**Arguments**

- `chunks`: Text chunks.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

### NullTTS.stop

```python
stop() -> None
```

Do nothing; used when speech is off.

### NullTTS.wait_until_done

```python
wait_until_done() -> None
```

Return at once; nothing is spoken.

### NullTTS.set_rate

```python
set_rate(rate: int) -> None
```

Accept a speed that has no effect.

**Arguments**

- `rate` (`int`): Rate (as a fraction unless noted).

### NullTTS.set_volume

```python
set_volume(volume: float) -> None
```

Accept a volume that has no effect.

**Arguments**

- `volume` (`float`): How loud, from 0 to 1.

### NullTTS.has_voice

```python
has_voice(name: Optional[str]) -> bool
```

Return whether there is voice.

**Arguments**

- `name` (`Optional[str]`): Name to use.

**Returns**

- `bool`: True if there is voice, otherwise False.

### NullTTS.synthesize_wav_bytes

```python
synthesize_wav_bytes(text: str, voice: Optional[str]=None) -> bytes
```

Give no sound.

**Arguments**

- `text` (`str`): The text to work on.
- `voice` (`Optional[str]`): Which voice speaks. Optional.

**Returns**

- `bytes`: The data, as bytes.
