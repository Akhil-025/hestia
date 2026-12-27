# core/wake_word.py

[Source](../../../core/wake_word.py) · [Index](../README.md)

Listen for the words that wake Hestia, such as "Hey Hestia".

The small model Vosk listens all the time on this computer; nothing is recorded until it hears the
words.

## _require_voice_libraries

```python
_require_voice_libraries(component: str) -> None
```

Stop with an instruction when the packages for sound aren't installed.

**Arguments**

- `component` (`str`): The part that needs the package, for the message.

**Raises**

- `RuntimeError`: If ``_VOICE_IMPORT_ERRORS``.

## normalise_sensitivity

```python
normalise_sensitivity(name) -> str
```

Map a user-supplied level to a preset name; unknown -> "normal".

**Arguments**

- `name`: Name to use.

**Returns**

- `str`: The cleaned sensitivity.

## WakeWordDetector

```python
class WakeWordDetector
```

Vosk-based wake word detection for phrases like 'hey hestia'.

### WakeWordDetector.__init__

```python
__init__(model_path: str='models/vosk-model-small-en-us-0.15', wake_words: list=None, sensitivity: str=DEFAULT_SENSITIVITY)
```

Initialize Vosk model, recognizer, audio queue, and event bus.

sensitivity: "quiet", "normal" or "noisy" (see SENSITIVITY_PRESETS).

**Arguments**

- `model_path` (`str`): Where the model is. Defaults to
  ``'models/vosk-model-small-en-us-0.15'``.
- `wake_words` (`list`): The words that wake Hestia. Optional.
- `sensitivity` (`str`): "quiet", "normal" or "noisy" (see SENSITIVITY_PRESETS). Defaults to
  ``DEFAULT_SENSITIVITY``.

### WakeWordDetector.set_sensitivity

```python
set_sensitivity(level: str) -> str
```

Switch sensitivity preset at runtime ("I'm in a noisy room").
Returns the preset name actually applied.

**Arguments**

- `level` (`str`): Level to use.

**Returns**

- `str`: The preset name actually applied.

### WakeWordDetector._match_window

```python
_match_window(text_tokens: list, res: dict)
```

Return the start index of the first wake-word window in
*text_tokens* that passes this preset's rules, or None.

**Arguments**

- `text_tokens` (`list`): The words that were heard.
- `res` (`dict`): The result.

**Returns**

- The start index of the first wake-word window in *text_tokens* that passes this preset's
  rules.

### WakeWordDetector._confidence_ok

```python
_confidence_ok(res: dict, start: int, n: int, total: int) -> bool
```

Apply the min_word_conf rule. If Vosk gave no per-word results
(or they don't line up with the text), there is nothing to gate on,
so the match stands.

**Arguments**

- `res` (`dict`): The result.
- `start` (`int`): Start of the range.
- `n` (`int`): How many words the wake word has.
- `total` (`int`): How many words were compared.

**Returns**

- `bool`: True for yes, False for no.

### WakeWordDetector._audio_callback

```python
_audio_callback(indata, frames, time_, status)
```

Callback for sounddevice to push audio bytes into the queue.

**Arguments**

- `indata`: The sound samples.
- `frames`: The pieces of sound.
- `time_`: The time of the recording; not used.
- `status`: Whether the recording had problems.

### WakeWordDetector.flush_audio_queue

```python
flush_audio_queue() -> None
```

Drain all pending audio from the queue.

### WakeWordDetector.listen_for_wake_word

```python
listen_for_wake_word(timeout: float=None) -> bool
```

Listen for wake word until timeout, emit event on detection, return bool.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Optional.

**Returns**

- `bool`: True for yes, False for no.
