# core/kokoro_voice.py

[Source](../../../core/kokoro_voice.py) · [Index](../README.md)

Hestia's natural voice: Kokoro, a model of 82 million parameters that speaks English and Hindi on the processor, without the internet
(Apache 2.0). The graphics card stays free for the language model.

    python -m core.kokoro_voice            download the model (206 MB, once), measure it and play nothing
    python -m core.kokoro_voice say hello  write what it sounds like to data/voice_test.wav

It needs ``pip install kokoro-onnx``. A computer that can't speak faster than it plays gets the voice it had before, and is told so.

## installed

```python
installed(folder: Optional[Path]=None) -> bool
```

Whether the model is on this computer.

**Arguments**

- `folder` (`Optional[Path]`): Where it lies. Defaults to ``models/kokoro``.

**Returns**

- `bool`: True if both files are there.

## download

```python
download(folder: Optional[Path]=None, say: Any=print) -> None
```

Get the model. What arrives must be exactly the known files.

**Arguments**

- `folder` (`Optional[Path]`): Where to put it. Defaults to ``models/kokoro``.
- `say` (`Any`): Gets the progress. Defaults to ``print``.

**Raises**

- `RuntimeError`: When a file didn't arrive as it should.

## pieces

```python
pieces(text: str, first: int=60) -> list[str]
```

A sentence cut so that its beginning can be heard early: at the first comma or joint after some words.

**Arguments**

- `text` (`str`): The sentence.
- `first` (`int`): A sentence shorter than this stays whole. Defaults to ``60``.

**Returns**

- `list[str]`: One or two parts.

## KokoroVoice

```python
class KokoroVoice
```

Turns sentences into sound, a sentence ahead of what is being played.

### KokoroVoice.__init__

```python
__init__(voice: str='af_heart', hindi: str='hf_alpha', folder: Optional[Path]=None, engine: Any=None) -> None
```

Load the model.

**Arguments**

- `voice` (`str`): The English voice. Defaults to ``af_heart``.
- `hindi` (`str`): The voice for Hindi in its own script. Defaults to ``hf_alpha``.
- `folder` (`Optional[Path]`): Where the model lies. Defaults to ``models/kokoro``.
- `engine` (`Any`): Another engine, for tests. Optional.

**Raises**

- `RuntimeError`: When the model or the package is missing.

### KokoroVoice._key

```python
_key(text: str, voice: Optional[str], speed: float) -> tuple
```

What makes a recording the same as another.

**Arguments**

- `text` (`str`): The words.
- `voice` (`Optional[str]`): The voice; the usual one when None.
- `speed` (`float`): How fast.

**Returns**

- `tuple`: Words, voice and speed.

### KokoroVoice._make

```python
_make(key: tuple) -> np.ndarray
```

Calculate a recording.

**Arguments**

- `key` (`tuple`): Words, voice and speed.

**Returns**

- `np.ndarray`: 16-bit samples at 24 kHz.

### KokoroVoice.prepare

```python
prepare(text: str, voice: Optional[str]=None, speed: float=1.0) -> None
```

Begin with a sentence that will be spoken soon.

**Arguments**

- `text` (`str`): The sentence.
- `voice` (`Optional[str]`): Another voice. Optional.
- `speed` (`float`): How fast. Defaults to ``1.0``.

### KokoroVoice.forget

```python
forget() -> None
```

Drop the sentences that won't be spoken any more.

### KokoroVoice.sound

```python
sound(text: str, voice: Optional[str]=None, speed: float=1.0) -> Any
```

A sentence as sound, part by part.

**Arguments**

- `text` (`str`): The sentence.
- `voice` (`Optional[str]`): Another voice. Optional.
- `speed` (`float`): How fast. Defaults to ``1.0``.

**Yields**

- `np.ndarray`: 16-bit samples at 24 kHz.

### KokoroVoice.wav

```python
wav(text: str, voice: Optional[str]=None, speed: float=1.0) -> bytes
```

A sentence as a WAV file, for a browser.

**Arguments**

- `text` (`str`): The sentence.
- `voice` (`Optional[str]`): Another voice. Optional.
- `speed` (`float`): How fast. Defaults to ``1.0``.

**Returns**

- `bytes`: The file.

### KokoroVoice.warm_up

```python
warm_up() -> float
```

Measure the speed and keep the short words ready.

**Returns**

- `float`: Seconds of speech made in one second.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): ``say`` and words. Optional.

**Returns**

- `int`: 0 when the voice can be used.
