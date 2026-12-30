# core/live_voice.py

[Source](../../../core/live_voice.py) · [Index](../README.md)

Live voice conversation for the web UI and Telegram.

One turn of a spoken conversation, as a stream of events the browser plays as they arrive:

    {"t": "heard", "text": "..."}                          what Hestia understood you said
    {"t": "text", "delta": "..."}                          the reply as it is written (for captions)
    {"t": "audio", "seq": n, "text": "...", "wav": b64}    one spoken sentence, ready to play
    {"t": "done", "text": "...", "ms": {...}}              the whole reply, and where the time went
    {"t": "error", "message": "..."}

Latency is the point, so everything overlaps: the reply streams from the model in one thread while sentences are
spoken as soon as each is complete (long ones are cut at a comma), and the browser starts playing sentence one while
sentence two is still being synthesised. If you start talking, the browser stops playback and abandons the request;
``cancel`` stops the model and the turn is logged with what was said so far.

Audio in: 16 kHz mono 16-bit WAV straight from the browser needs nothing extra; anything else (webm/opus, ogg)
goes through ffmpeg as /api/stt does.

## decode_audio

```python
decode_audio(raw: bytes) -> 'object'
```

Browser audio -> float32 mono samples at 16 kHz (numpy array).

**Arguments**

- `raw` (`bytes`): The recorded sound.

**Returns**

- `'object'`: The parsed audio.

**Raises**

- `ValueError`: If ``proc.returncode != 0``.

## speech_text

```python
speech_text(text: str) -> str
```

What a reply sounds like read aloud: no markdown, citation numbers, warning notes, URLs or file paths.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: What a reply sounds like read aloud: no markdown, citation numbers, warning notes, URLs
  or file paths.

## wav_b64

```python
wav_b64(wav: bytes) -> str
```

Write sound as text, so that it can travel inside JSON.

**Arguments**

- `wav` (`bytes`): The sound as a WAV file.

**Returns**

- `str`: The finished text.

## LiveTurn

```python
class LiveTurn
```

Runs one conversational turn: text in, events out. *stream_fn* is ``Hestia.process_text_stream``;
*synthesize* turns a sentence into WAV bytes (``HestiaTTS.synthesize_wav_bytes``) or is None for captions
only (text chat, or no TTS installed).

### LiveTurn.__init__

```python
__init__(stream_fn: Callable[[str], Iterable[str]], synthesize: Optional[Callable[[str], bytes]]=None, transcribe: Optional[Callable[[object], str]]=None, acknowledge: float=0.0) -> None
```

Initialise the ``LiveTurn``.

**Arguments**

- `stream_fn` (`Callable[[str], Iterable[str]]`): Gives an answer piece by piece while it is
  written.
- `synthesize` (`Optional[Callable[[str], bytes]]`): Turns text into sound. Optional.
- `transcribe` (`Optional[Callable[[object], str]]`): Turns sound into text. Optional.
- `acknowledge` (`float`): After how many seconds without an answer "On it" is said; 0 for never. Defaults to ``0.0``.

### LiveTurn.hear

```python
hear(raw_audio: bytes) -> str
```

Turn recorded speech into text.

**Arguments**

- `raw_audio` (`bytes`): The recorded sound.

**Returns**

- `str`: The finished text.

**Raises**

- `RuntimeError`: If ``self.transcribe is None``.

### LiveTurn.events

```python
events(text: str, cancel: Optional[threading.Event]=None, speak: bool=True) -> Iterator[dict]
```

Answer in a live conversation: text as it is written, and speech for each finished
sentence.

**Arguments**

- `text` (`str`): The text to work on.
- `cancel` (`Optional[threading.Event]`): Set to stop speaking. Optional.
- `speak` (`bool`): Whether to add the sound. Defaults to ``True``.

**Yields**

- `dict`: Each item in turn.

### LiveTurn._audio

```python
_audio(sentence: str, seq: int) -> Optional[dict]
```

Speak one sentence and wrap it as an event.

**Arguments**

- `sentence` (`str`): The sentence to speak.
- `seq` (`int`): The number of the sentence.

**Returns**

- `Optional[dict]`: A dictionary with ``t``, ``seq``, ``text`` and ``wav``. None when there
  is nothing to give.

## ogg_voice_note

```python
ogg_voice_note(wav: bytes, ffmpeg_bin: str='ffmpeg') -> bytes
```

WAV -> OGG/Opus, the format Telegram plays as a voice note (needs ffmpeg).

**Arguments**

- `wav` (`bytes`): The sound as a WAV file.
- `ffmpeg_bin` (`str`): The program that converts sound. Defaults to ``'ffmpeg'``.

**Returns**

- `bytes`: WAV -> OGG/Opus, the format Telegram plays as a voice note (needs ffmpeg).

## concat_wavs

```python
concat_wavs(wavs: list[bytes]) -> bytes
```

Join WAVs of the same format into one (Telegram voice notes are a single file).

**Arguments**

- `wavs` (`list[bytes]`): The sounds.

**Returns**

- `bytes`: The data, as bytes.
