# modules/iris/media_skills.py

[Source](../../../../modules/iris/media_skills.py) · [Index](../../README.md)

Understands longer media on this computer: writes down meetings with who said what, summarises videos, looks at the screen
when you ask, and reads tables, drawings and handwriting from pictures. Nothing is uploaded; a picture of the screen is
deleted as soon as it is read.

## sound

```python
sound(path: Path) -> np.ndarray
```

The sound of a recording or video.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `np.ndarray`: 16 kHz, one channel, -1 to 1.

**Raises**

- `ValueError`: When nothing here can decode it.

## hear

```python
hear(audio: np.ndarray, size: str='small', lang: Optional[str]=None) -> list[dict]
```

Speech to text on this computer.

**Arguments**

- `audio` (`np.ndarray`): The sound.
- `size` (`str`): The Whisper model. Defaults to ``'small'``.
- `lang` (`Optional[str]`): Language code; found out when omitted. Optional.

**Returns**

- `list[dict]`: ``start``, ``end`` and ``text``.

**Raises**

- `ValueError`: Without the voice packages.

## who

```python
who(audio: np.ndarray, segs: list[dict], known: Optional[Callable[[np.ndarray], str]]=None, most: int=8) -> list[str]
```

Which voice says each part, by grouping voices that sound alike.

**Arguments**

- `audio` (`np.ndarray`): The sound, 16 kHz.
- `segs` (`list[dict]`): From ``hear``.
- `known` (`Optional[Callable[[np.ndarray], str]]`): Names a voice you taught Hestia, or returns nothing. Optional.
- `most` (`int`): The most people. Defaults to ``8``.

**Returns**

- `list[str]`: One name for each part, such as "Speaker 1".

## clock

```python
clock(s: float) -> str
```

Seconds as a time.

**Arguments**

- `s` (`float`): Seconds.

**Returns**

- `str`: Such as "1:02:07".

## turns

```python
turns(segs: list[dict], names: list[str]) -> list[dict]
```

Join what one person says in a row.

**Arguments**

- `segs` (`list[dict]`): From ``hear``.
- `names` (`list[str]`): From ``who``.

**Returns**

- `list[dict]`: ``who``, ``start``, ``end`` and ``text``.

## _voice

```python
_voice() -> Optional[Callable[[np.ndarray], str]]
```

Names voices that you taught Hestia.

**Returns**

- `Optional[Callable[[np.ndarray], str]]`: The function, or None when no voice is known.

## _digest

```python
_digest(ir: Any, body: str, what: str) -> str
```

A summary by the local language model.

**Arguments**

- `ir` (`Any`): Iris.
- `body` (`str`): The text.
- `what` (`str`): What it is.

**Returns**

- `str`: The summary, or nothing without a model.

## transcribe

```python
transcribe(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Write down a recording with who said what, and point out tasks.

Say, for example: "transcribe the meeting monday.mp3".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request with the file's name, or "latest".
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The file with the minutes.

**Raises**

- `ValueError`: When nobody speaks in it.

## scenes

```python
scenes(path: Path, folder: Path, most: int=12) -> list[tuple[float, Path]]
```

Pictures from a video where the view changes.

**Arguments**

- `path` (`Path`): The video.
- `folder` (`Path`): Where to put the pictures.
- `most` (`int`): The most pictures. Defaults to ``12``.

**Returns**

- `list[tuple[float, Path]]`: Second and picture.

**Raises**

- `ValueError`: When the video can't be read.

## _see

```python
_see(ir: Any) -> Optional[Callable[[str, str], str]]
```

The local vision model.

**Arguments**

- `ir` (`Any`): Iris.

**Returns**

- `Optional[Callable[[str, str], str]]`: Takes a picture and a question.

## watch_video

```python
watch_video(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

What a video on this computer shows and what is said in it.

Say, for example: "summarise demo.mp4".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: A course of events with times.

**Raises**

- `ValueError`: When neither picture nor sound can be understood.

## screen

```python
screen(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Look at the screen once, answer, and delete the picture.

Say, for example: "what is on my screen".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, a question about it.

**Returns**

- `tuple[str, dict]`: What is there.

**Raises**

- `ValueError`: From another device, or when no picture can be taken.

## look

```python
look(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Take one picture with this computer's camera, answer a question about it, and delete it.

Say, for example: "what am I holding".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, a question about what you show.

**Returns**

- `tuple[str, dict]`: What the camera sees.

**Raises**

- `ValueError`: From another device, or without a camera or a vision model.

## snap

```python
snap(to: Path, camera: int=0) -> None
```

One picture from the camera.

**Arguments**

- `to` (`Path`): Where it goes.
- `camera` (`int`): Which camera. Defaults to ``0``.

**Raises**

- `ValueError`: When there is none, or another program has it.

## grid

```python
grid(path: str) -> list[list[str]]
```

The cells of a table with lines, read one by one.

**Arguments**

- `path` (`str`): The picture.

**Returns**

- `list[list[str]]`: Rows of text; empty when there is no lined table.

## read_table

```python
read_table(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

A table from a photo or scan as a spreadsheet.

Say, for example: "read the table in scan.png".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request with the picture's name.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: When no table is found.

## read_drawing

```python
read_drawing(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Sizes, tolerances, material and notes from an engineering drawing, and what seems to be missing.

Say, for example: "read the drawing shaft.pdf".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request with a picture or PDF.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What it says.

**Raises**

- `ValueError`: When nothing can be read.

## read_handwriting

```python
read_handwriting(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Type out a handwritten page.

Say, for example: "type up my handwritten notes in page1.jpg".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request with the picture's name.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The text.

**Raises**

- `ValueError`: Without the vision model; Tesseract can't read handwriting.

## media_search

```python
media_search(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

Search recordings, videos and photos together.

Say, for example: "find the part where we talk about the coolant".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request.
- `m` (`dict`): ``q``.

**Returns**

- `tuple[str, dict]`: Matches with the time in the recording.

**Raises**

- `ValueError`: When nothing was written down yet, or nothing fits.
