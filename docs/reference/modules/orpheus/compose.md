# modules/orpheus/compose.py

[Source](../../../../modules/orpheus/compose.py) · [Index](../../README.md)

A small band without the internet: chords, bass, drums and a melody, worked out from the kind of music and the mood and played by
this program itself. It is there when no service answers, for music under a film, and for rain, waves and other quiet sounds. It
can't sing. One minute takes about a second.

## Style

```python
class Style
```

How a kind of music is played.

## style_of

```python
style_of(words: str, default: str='pop') -> str
```

The kind of music that some words describe.

**Arguments**

- `words` (`str`): Such as "a sad lo-fi beat".
- `default` (`str`): When none fits. Defaults to ``'pop'``.

**Returns**

- `str`: The kind of music that some words describe.

## _env

```python
_env(n: int, attack: float, decay: float) -> np.ndarray
```

How a note swells and fades.

**Arguments**

- `n` (`int`): Samples.
- `attack` (`float`): Seconds to its loudest.
- `decay` (`float`): Seconds to about a third.

**Returns**

- `np.ndarray`: Factors.

## _tone

```python
_tone(freq: float, seconds: float, kind: str) -> np.ndarray
```

One note.

**Arguments**

- `freq` (`float`): Its pitch.
- `seconds` (`float`): Its length.
- `kind` (`str`): The instrument.

**Returns**

- `np.ndarray`: The sound.

## _hit

```python
_hit(what: str, rnd: np.random.Generator) -> np.ndarray
```

A drum.

**Arguments**

- `what` (`str`): ``kick``, ``snare`` or ``hat``.
- `rnd` (`np.random.Generator`): For its noise.

**Returns**

- `np.ndarray`: The sound.

## _put

```python
_put(track: np.ndarray, at: float, sound: np.ndarray, gain: float) -> None
```

Add a sound to a track.

**Arguments**

- `track` (`np.ndarray`): The track, changed in place.
- `at` (`float`): When, in seconds.
- `sound` (`np.ndarray`): The sound to add.
- `gain` (`float`): How loud.

## _room

```python
_room(x: np.ndarray, seconds: float, share: float, rnd: np.random.Generator) -> np.ndarray
```

Put a track into a room.

**Arguments**

- `x` (`np.ndarray`): The track.
- `seconds` (`float`): How long the room rings.
- `share` (`float`): How much of it is heard.
- `rnd` (`np.random.Generator`): For the echo.

**Returns**

- `np.ndarray`: Left and right.

## save

```python
save(x: np.ndarray, out: Path) -> Path
```

Write a track as wav.

**Arguments**

- `x` (`np.ndarray`): One or two channels.
- `out` (`Path`): The file.

**Returns**

- `Path`: The same.

## play

```python
play(words: str, seconds: float, out: Path, seed: int=0) -> dict
```

Compose and play a piece.

**Arguments**

- `words` (`str`): The kind of music and its mood.
- `seconds` (`float`): How long.
- `out` (`Path`): The wav to write.
- `seed` (`int`): Another number gives another piece. Defaults to ``0``.

**Returns**

- `dict`: ``style``, ``bpm``, ``scale`` and ``key``.

## ambience

```python
ambience(kind: str, seconds: float, out: Path) -> Path
```

A quiet sound without an end: rain, waves, wind, a fire, noise.

**Arguments**

- `kind` (`str`): Of the values of ``SOUNDS``.
- `seconds` (`float`): How long.
- `out` (`Path`): The wav to write.

**Returns**

- `Path`: The file.
