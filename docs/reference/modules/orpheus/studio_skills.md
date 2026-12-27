# modules/orpheus/studio_skills.py

[Source](../../../../modules/orpheus/studio_skills.py) · [Index](../../README.md)

What you say to the studio: make a song, a music video, a film, an audiobook, a comic, a picture; speak in any character; play rain.

## _studio

```python
_studio(orp: Any) -> studio.Studio
```

The studio of Orpheus.

**Arguments**

- `orp` (`Any`): Orpheus.

**Returns**

- `studio.Studio`: It.

## _drawn_otherwise

```python
_drawn_otherwise(m: dict) -> bool
```

Whether a request for a picture means something with exact lines or words, which ``forge`` draws.

**Arguments**

- `m` (`dict`): The parts of the request.

**Returns**

- `bool`: True if so.

## _about

```python
_about(text: str) -> str
```

What a request asks for, with the words before the kind of work kept: "a sad hindi lofi song about rain".

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The wish.

## _style

```python
_style(text: str) -> str
```

The kind of music that is named.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: Its name; "" when none is.

## _wish

```python
_wish(text: str, seconds: float, most: float) -> dict
```

The details that a request names.

**Arguments**

- `text` (`str`): The request.
- `seconds` (`float`): The usual length.
- `most` (`float`): The longest.

**Returns**

- `dict`: ``lang``, ``seconds``, ``shape``, ``look`` and ``singer``.

## _said

```python
_said(orp: Any, w: dict) -> tuple[str, dict]
```

Say that a work has begun, and who will do it.

**Arguments**

- `orp` (`Any`): Orpheus.
- `w` (`dict`): Its record.

**Returns**

- `tuple[str, dict]`: The words.

## last

```python
last(orp: Any, words: str, kinds: tuple[str, ...]) -> Optional[dict]
```

The finished work that some words mean.

**Arguments**

- `orp` (`Any`): Orpheus.
- `words` (`str`): Its name, or "my last song".
- `kinds` (`tuple[str, ...]`): Which kinds.

**Returns**

- `Optional[dict]`: Its record.

## make_clip

```python
make_clip(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

A music video: to a song that is there, or with a new one.

Say, for example: "make a music video about a lonely satellite".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` what about, ``t`` which song.

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When the song isn't there.

## make_song

```python
make_song(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

A song with words and a singer, in any of some fifty languages, from soprano to bass, choir and rap.

Say, for example: "make a sad hindi lofi song about the first rain for a deep female voice".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``mine`` to sing lyrics of yours that Orpheus keeps.

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When there are no lyrics.

## make_music

```python
make_music(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Music without words.

Say, for example: "compose calm piano background music".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: That it has begun.

## make_film

```python
make_film(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

A short film: story, voices, pictures, a few moving shots, music and subtitles.

Say, for example: "make a short film about a robot who learns to make chai".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` to film a script of Metis, or your last story.

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When the script or story isn't there.

## make_audiobook

```python
make_audiobook(orp: Any, text: str, m: dict) -> Any
```

An audiobook, a radio play with several voices, or a podcast; or a text of yours, read aloud.

Say, for example: "make a podcast about black holes".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` a text that is there.

**Returns**

- `Any`: That it has begun, or a question before a file of yours is read by voices on the internet.

**Raises**

- `ValueError`: When the text isn't there.

## _text_of

```python
_text_of(p: Path) -> str
```

The text of a file.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `str`: Its text, at most 60,000 letters.

**Raises**

- `ValueError`: When it has none.

## make_comic

```python
make_comic(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

A comic page with three to six panels.

Say, for example: "make a comic about a cat that runs an office".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: That it has begun.

## make_picture

```python
make_picture(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

A picture from words, in one of eighteen looks.

Say, for example: "paint a lighthouse in a storm as a watercolour".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` what it shows, ``n`` how many.

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When nothing is described.

## speak_as

```python
speak_as(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Speak a sentence as one of some thirty characters, in more than twenty languages.

Say, for example: "say welcome home in a wizard's voice".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` the words, ``v`` the voice.

**Returns**

- `tuple[str, dict]`: The file.

## narrate

```python
narrate(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Read a longer text aloud into a sound file.

Say, for example: "narrate: the sun rose slowly over the lake".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``words``; ``title`` for the file's name, and ``near`` when the text must not leave this computer.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: Without a text, or without a voice.

## voices_there

```python
voices_there(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

The characters, singers, languages, kinds of music and looks.

Say, for example: "which voices do you have".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The lists.

## my_works

```python
my_works(orp: Any, text: str, m: dict) -> Any
```

What was made and how far the rest is; stop or delete a work.

Say, for example: "show my works".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``stop``, or ``del`` a name.

**Returns**

- `Any`: The list, or a question.

**Raises**

- `ValueError`: When there is nothing.

## make_again

```python
make_again(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Another version of the last work, with what should be different.

Say, for example: "make that song again but slower".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``how`` it should differ: "slower", "in Hindi", "as anime".

**Returns**

- `tuple[str, dict]`: That it has begun.

**Raises**

- `ValueError`: When nothing was made yet.

## soundscape

```python
soundscape(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Rain, waves, wind, a fire or noise as a file, made here without the internet.

Say, for example: "make 30 minutes of rain sounds".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` what.

**Returns**

- `tuple[str, dict]`: The file.

## studio_check

```python
studio_check(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Which services the studio can use now, and what is missing.

Say, for example: "what can the studio do".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The state of each part.
