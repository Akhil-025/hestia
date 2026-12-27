# modules/orpheus/film.py

[Source](../../../../modules/orpheus/film.py) · [Index](../../README.md)

Puts films together with ffmpeg: a slow camera over each picture, or a moving clip, with the voice, the words below, music that steps
back while somebody speaks, a title and an end. Only this part runs on your computer; an NVIDIA card does the compressing when it can.

## encoder

```python
encoder() -> tuple[str, ...]
```

How to compress film here.

**Returns**

- `tuple[str, ...]`: The arguments for ffmpeg: the graphics card's encoder when a test with it works.

## font

```python
font(size: int, text: str='', bold: bool=False) -> Any
```

A font that has the letters of a text.

**Arguments**

- `size` (`int`): Its size.
- `text` (`str`): What will be written. Defaults to ``''``.
- `bold` (`bool`): Whether it should be heavy. Defaults to ``False``.

**Returns**

- `Any`: A Pillow font; None when no font here can write it.

## wrap

```python
wrap(d: Any, text: str, f: Any, width: float) -> list[str]
```

A text in lines that fit.

**Arguments**

- `d` (`Any`): A Pillow drawing.
- `text` (`str`): The text.
- `f` (`Any`): The font.
- `width` (`float`): The most pixels.

**Returns**

- `list[str]`: The lines.

## words_on

```python
words_on(size: tuple[int, int], text: str, out: Path, *, big: bool=False, small: str='') -> bool
```

Write words on glass: below the picture, or large in the middle.

**Arguments**

- `size` (`tuple[int, int]`): Width and height.
- `text` (`str`): The words.
- `out` (`Path`): The png to write.
- `big` (`bool`): Whether it is a title. Defaults to ``False``.
- `small` (`str`): A line under a title. Defaults to ``''``.

**Returns**

- `bool`: Whether a font here could write them.

## scene

```python
scene(source: Path, seconds: float, out: Path, size: tuple[int, int], *, captions: Sequence[tuple[float, float, str]]=(), move: int=0, title: str='', small: str='', fade: float=0.4) -> bool
```

One scene without sound.

**Arguments**

- `source` (`Path`): A picture, or a clip; a short clip runs again, backwards, so that it doesn't jump.
- `seconds` (`float`): How long.
- `out` (`Path`): The mp4 to write.
- `size` (`tuple[int, int]`): Width and height.
- `captions` (`Sequence[tuple[float, float, str]]`): Words below, each with its begin and end in the scene. Optional.
- `move` (`int`): Which way the camera goes. Defaults to ``0``.
- `title` (`str`): Large words in the middle. Defaults to ``''``.
- `small` (`str`): A line under the title. Defaults to ``''``.
- `fade` (`float`): Seconds from and to black. Defaults to ``0.4``.

**Returns**

- `bool`: Whether the words could be written.

## stamp

```python
stamp(t: float) -> str
```

A time as subtitles write it.

**Arguments**

- `t` (`float`): Seconds.

**Returns**

- `str`: ``00:01:02,500``.

## subtitles

```python
subtitles(rows: Sequence[tuple[float, float, str]], out: Path) -> Path
```

Write a subtitle file.

**Arguments**

- `rows` (`Sequence[tuple[float, float, str]]`): Begin, end and words.
- `out` (`Path`): The srt.

**Returns**

- `Path`: The same.

## join

```python
join(scenes: Sequence[Path], out: Path, *, voices: Sequence[tuple[float, Path]]=(), music: Optional[Path]=None, loud: float=0.35, title: str='') -> Path
```

Put scenes, voices and music together.

**Arguments**

- `scenes` (`Sequence[Path]`): The scenes in their order.
- `out` (`Path`): The mp4 to write.
- `voices` (`Sequence[tuple[float, Path]]`): When each voice begins, and its file. Optional.
- `music` (`Optional[Path]`): Music or a song. Optional.
- `loud` (`float`): How loud the music is; it steps back while somebody speaks. Defaults to ``0.35``.
- `title` (`str`): Kept in the file. Defaults to ``''``.

**Returns**

- `Path`: The film.
