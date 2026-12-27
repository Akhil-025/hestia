# modules/orpheus/studio.py

[Source](../../../../modules/orpheus/studio.py) · [Index](../../README.md)

Where songs, films, music videos, audiobooks, comics and pictures are made. Each work is a job in the background: every finished part
is kept, so that a restart goes on where it was. The heavy part, writing, singing, painting and moving, is done by free services;
what they can't do today is done more simply here, and the work says who made what.

## singer_of

```python
singer_of(words: str) -> str
```

The singer that some words ask for.

**Arguments**

- `words` (`str`): The wish.

**Returns**

- `str`: Of ``SINGERS``, or "".

## seconds_of

```python
seconds_of(words: str, default: float, most: float) -> float
```

The length that some words ask for.

**Arguments**

- `words` (`str`): The wish.
- `default` (`float`): When none is named.
- `most` (`float`): The longest.

**Returns**

- `float`: The length that some words ask for.

## subject

```python
subject(words: str) -> str
```

What a wish is about, without its technical parts.

**Arguments**

- `words` (`str`): The wish.

**Returns**

- `str`: What a wish is about, without its technical parts.

## Studio

```python
class Studio
```

Takes wishes, queues them and makes them.

### Studio.__init__

```python
__init__(home: str='data/orpheus/works') -> None
```

Open the studio.

**Arguments**

- `home` (`str`): Where works are kept. Defaults to ``'data/orpheus/works'``.

### Studio.attach

```python
attach(jobs: Jobs) -> None
```

Use a queue.

**Arguments**

- `jobs` (`Jobs`): Hestia's queue for the background.

### Studio.queue

```python
queue() -> Jobs
```

The queue; one of its own when Hestia's isn't running.

**Returns**

- `Jobs`: It.

### Studio.files

```python
files() -> Jobs
```

The queue for files; it stands still when Hestia's does.

**Returns**

- `Jobs`: It.

### Studio.wait

```python
wait(number: int, seconds: float) -> dict
```

Wait for a work.

**Arguments**

- `number` (`int`): Its number.
- `seconds` (`float`): How long at most.

**Returns**

- `dict`: Its record, finished or not.

### Studio.works

```python
works() -> list[dict]
```

All works, oldest first.

**Returns**

- `list[dict]`: Their records.

### Studio.begin

```python
begin(kind: str, wish: str, **data: Any) -> dict
```

Queue a work.

**Arguments**

- `kind` (`str`): Of ``KINDS``.
- `wish` (`str`): What it should be.
- `**data` (`Any`): Its details.

**Returns**

- `dict`: Its record.

**Raises**

- `ValueError`: When it isn't something I make, or too much is waiting.

### Studio.work

```python
work(number: int) -> dict
```

Read one work.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `dict`: Its record.

**Raises**

- `ValueError`: When there is none.

### Studio.folder

```python
folder(number: int) -> Path
```

Where a work is kept.

**Arguments**

- `number` (`int`): Its number.

**Returns**

- `Path`: The folder; made when it isn't there.

### Studio.stop

```python
stop(number: int) -> None
```

Stop a work.

**Arguments**

- `number` (`int`): Its number.

### Studio.remove

```python
remove(number: int) -> None
```

Delete a work and its files.

**Arguments**

- `number` (`int`): Its number.

### Studio._work

```python
_work(step: Step) -> dict
```

Do a job of the queue.

**Arguments**

- `step` (`Step`): The job.

**Returns**

- `dict`: ``say`` for the announcement.

**Raises**

- `GiveUp`: When trying again wouldn't help.

### Studio._file

```python
_file(step: Step, w: dict) -> dict
```

Any other file (``forge``).

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

### Studio._tell

```python
_tell(step: Step, w: dict, done: int, what: str) -> None
```

Say how far a work is, and stop here when it was cancelled.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.
- `done` (`int`): Per cent.
- `what` (`str`): What is being done.

### Studio._words

```python
_words(w: dict) -> dict
```

The words of a song.

**Arguments**

- `w` (`dict`): The work.

**Returns**

- `dict`: ``title``, ``lyrics`` and ``by``.

### Studio._sing

```python
_sing(tags: str, lyrics: str, seconds: float, out: Path) -> str
```

Let ACE-Step sing or play.

**Arguments**

- `tags` (`str`): The kind of music, the singer and the mood.
- `lyrics` (`str`): The words; ``[instrumental]`` for none.
- `seconds` (`float`): How long.
- `out` (`Path`): The file to write.

**Returns**

- `str`: Who made it.

**Raises**

- `ValueError`: When it can't today.

### Studio._record

```python
_record(step: Step, w: dict, sung: dict) -> dict
```

Sing a song, or speak its words over the own band when no singer is free.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.
- `sung` (`dict`): Its title and words.

**Returns**

- `dict`: ``file``, ``by``, ``note`` and ``times`` of the lines, when they are known.

### Studio._finish_sound

```python
_finish_sound(raw: Path, out: Path, title: str, cover: Optional[Path]=None) -> None
```

Make an mp3 with a title and a cover.

**Arguments**

- `raw` (`Path`): The sound.
- `out` (`Path`): The mp3.
- `title` (`str`): Its title.
- `cover` (`Optional[Path]`): A picture. Optional.

### Studio._song

```python
_song(step: Step, w: dict) -> dict
```

A song with a singer.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: ``title``, ``files``, ``by``, ``note``, ``lyrics`` and ``seconds``.

### Studio._music

```python
_music(step: Step, w: dict) -> dict
```

Music without words.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

### Studio._picture

```python
_picture(step: Step, w: dict) -> dict
```

Paint the wanted pictures.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

### Studio._move

```python
_move(still: Path, what: str, seconds: float, size: tuple[int, int], out: Path) -> str
```

Let a picture move, on Hugging Face.

**Arguments**

- `still` (`Path`): The picture; one that was made here.
- `what` (`str`): What happens.
- `seconds` (`float`): How long, at most five.
- `size` (`tuple[int, int]`): Width and height of the film.
- `out` (`Path`): The mp4 to write.

**Returns**

- `str`: Who made it.

**Raises**

- `ValueError`: When it can't today.

### Studio._shots

```python
_shots(step: Step, w: dict, shows: list[str], look: str, size: tuple[int, int], shape: str, moves: Optional[list[float]]=None) -> tuple[list[Path], list[str]]
```

Pictures for the scenes, and clips for as many as the free computing time allows.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.
- `shows` (`list[str]`): What each scene shows.
- `look` (`str`): Of ``pictures.LOOKS``.
- `size` (`tuple[int, int]`): Width and height.
- `shape` (`str`): Of ``pictures.SHAPES``.
- `moves` (`Optional[list[float]]`): How long each scene is. Optional.

**Returns**

- `tuple[list[Path], list[str]]`: A picture or clip for each, and who made them.

### Studio._plan

```python
_plan(w: dict) -> dict
```

The plan of a film: from one of Metis's scripts, or newly written.

**Arguments**

- `w` (`dict`): The work.

**Returns**

- `dict`: ``title``, ``music``, ``cast`` (name to look and voice), ``scenes`` with ``show`` and ``say``, and ``by``.

### Studio._film

```python
_film(step: Step, w: dict) -> dict
```

A short film with voices, music and subtitles.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

### Studio._heard

```python
_heard(song: Path) -> list[tuple[float, float, str]]
```

When which words are sung, from Whisper at Groq.

**Arguments**

- `song` (`Path`): A song that was made here.

**Returns**

- `list[tuple[float, float, str]]`: Begin, end and words; empty without a key.

### Studio._clip

```python
_clip(step: Step, w: dict) -> dict
```

A music video: to a song that is there, or to a new one.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

**Raises**

- `ValueError`: When the song is gone.

### Studio._book

```python
_book(step: Step, w: dict) -> dict
```

An audiobook, a radio play or a conversation: a text of yours, or a new one.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

### Studio._comic

```python
_comic(step: Step, w: dict) -> dict
```

A comic page.

**Arguments**

- `step` (`Step`): The job.
- `w` (`dict`): The work.

**Returns**

- `dict`: As for a song.

## says

```python
says(scene: dict) -> list[dict]
```

The spoken lines of a scene.

**Arguments**

- `scene` (`dict`): Of a plan.

**Returns**

- `list[dict]`: Each with ``who`` and ``words``; a plain sentence belongs to the narrator.

## good_plan

```python
good_plan(d: Any) -> bool
```

Whether a plan can be filmed.

**Arguments**

- `d` (`Any`): The model's answer.

**Returns**

- `bool`: True if so.

## looks

```python
looks(show: str, cast: dict) -> str
```

How the figures of a scene look, so that they stay the same from picture to picture.

**Arguments**

- `show` (`str`): The scene.
- `cast` (`dict`): Names in small letters with ``look``.

**Returns**

- `str`: A sentence, or "".

## told

```python
told(w: dict) -> str
```

A work in a line.

**Arguments**

- `w` (`dict`): Its record.

**Returns**

- `str`: What it is and how far.

## after

```python
after(kind: str) -> str
```

How long a kind of work takes, roughly.

**Arguments**

- `kind` (`str`): Of ``KINDS``.

**Returns**

- `str`: Words.

## since

```python
since(t: float) -> str
```

How long ago something was.

**Arguments**

- `t` (`float`): Seconds since 1970.

**Returns**

- `str`: Words.
