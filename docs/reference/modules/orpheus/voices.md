# modules/orpheus/voices.py

[Source](../../../../modules/orpheus/voices.py) · [Index](../../README.md)

A company of actors: characters from a giant to a small girl, in more than twenty languages. The words are spoken by the voices of
Microsoft Edge, by Groq or Gemini when you ask for an actor who plays a mood, and by the voice of this computer when the internet is
away. The characters are made with pitch, pace and a little sound work, not by copying anybody.

## Actor

```python
class Actor
```

How a character speaks.

## actor

```python
actor(words: str, default: str='narrator') -> str
```

The character that some words describe.

**Arguments**

- `words` (`str`): Such as "a creepy old man".
- `default` (`str`): When none fits. Defaults to ``'narrator'``.

**Returns**

- `str`: The character that some words describe.

## language

```python
language(words: str, default: str='') -> str
```

The language that some words name, or that their letters show.

**Arguments**

- `words` (`str`): Any text.
- `default` (`str`): When there is no sign. Defaults to ``''``.

**Returns**

- `str`: Of ``LANGUAGES``, or the default.

## pieces

```python
pieces(text: str, most: int) -> list[str]
```

A long text in parts that end with a sentence.

**Arguments**

- `text` (`str`): The text.
- `most` (`int`): The most letters in a part.

**Returns**

- `list[str]`: The parts.

## _edge

```python
_edge(text: str, a: Actor, lang: str, out: Path) -> str
```

Speak with a voice of Edge.

**Arguments**

- `text` (`str`): The words.
- `a` (`Actor`): Who.
- `lang` (`str`): Of ``LANGUAGES``.
- `out` (`Path`): The mp3 to write.

**Returns**

- `str`: Who spoke.

**Raises**

- `ValueError`: When the package or the service is missing.

## _played

```python
_played(text: str, a: Actor, out: Path) -> str
```

Speak with an actor that plays a mood: Gemini, or Groq's Orpheus for English.

**Arguments**

- `text` (`str`): The words.
- `a` (`Actor`): Who.
- `out` (`Path`): The wav to write.

**Returns**

- `str`: Who spoke.

**Raises**

- `ValueError`: When neither can.

## _join

```python
_join(parts: list[bytes], out: Path) -> None
```

Put wav files one after the other.

**Arguments**

- `parts` (`list[bytes]`): Their content.
- `out` (`Path`): The file to write.

## _own

```python
_own(text: str, a: Actor, out: Path) -> str
```

Speak with the voice of this computer.

**Arguments**

- `text` (`str`): The words.
- `a` (`Actor`): Who.
- `out` (`Path`): The wav to write.

**Returns**

- `str`: Who spoke.

**Raises**

- `ValueError`: When it has none.

## run

```python
run(args: list[str], timeout: float=1800) -> None
```

Run ffmpeg.

**Arguments**

- `args` (`list[str]`): Its arguments.
- `timeout` (`float`): Seconds. Defaults to ``1800``.

**Raises**

- `ValueError`: When it is missing or fails.

## length

```python
length(path: Path) -> float
```

How long a sound or film is.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `float`: Seconds; 0 when it can't be read.

## speak

```python
speak(text: str, out: Path, who: str='narrator', lang: str='english', play: bool=False, near: bool=False) -> str
```

Speak a text into an mp3.

**Arguments**

- `text` (`str`): The words.
- `out` (`Path`): The mp3 to write.
- `who` (`str`): Of ``ACTORS``. Defaults to ``'narrator'``.
- `lang` (`str`): Of ``LANGUAGES``. Defaults to ``'english'``.
- `play` (`bool`): Whether an actor should play the mood, which needs a key. Defaults to ``False``.
- `near` (`bool`): Whether only the voice of this computer may read it, because the text is yours. Defaults to ``False``.

**Returns**

- `str`: Who spoke.

**Raises**

- `ValueError`: When no voice is there.
