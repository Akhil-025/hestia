# modules/orpheus/score.py

[Source](../../../../modules/orpheus/score.py) · [Index](../../README.md)

Music as notes instead of sound: MIDI for any music program, MusicXML for MuseScore, and a printed sheet of the melody. Also short
sound effects.

## pitch

```python
pitch(name: Any) -> int
```

The number of a note.

**Arguments**

- `name` (`Any`): Such as "F#4"; a number stays.

**Returns**

- `int`: 0 to 127; -1 for a rest.

## notes

```python
notes(track: dict) -> list[tuple[tuple[int, ...], int]]
```

The notes of a track.

**Arguments**

- `track` (`dict`): As in ``FORM``.

**Returns**

- `list[tuple[tuple[int, ...], int]]`: Pitches (none for a rest) and the length in ticks, 480 to a beat.

## good

```python
good(d: Any) -> bool
```

Whether a piece can be played.

**Arguments**

- `d` (`Any`): The piece.

**Returns**

- `bool`: True if so.

## composed

```python
composed(wish: str, seed: int=0) -> dict
```

A small piece of my own: melody, chords and bass over a chord progression.

**Arguments**

- `wish` (`str`): What it should be like.
- `seed` (`int`): Chance. Defaults to ``0``.

**Returns**

- `dict`: The piece, as in ``FORM``.

## _var

```python
_var(n: int) -> bytes
```

A number as MIDI writes it.

**Arguments**

- `n` (`int`): The number.

**Returns**

- `bytes`: One to four bytes.

## midi

```python
midi(d: dict) -> bytes
```

A piece as a MIDI file.

**Arguments**

- `d` (`dict`): As in ``FORM``.

**Returns**

- `bytes`: The file.

## _bars

```python
_bars(track: dict, beats: int) -> list[list[tuple[tuple[int, ...], int, str, int, bool, bool]]]
```

A track in bars; a note that is longer than its bar goes on in the next, tied.

**Arguments**

- `track` (`dict`): As in ``FORM``.
- `beats` (`int`): Beats in a bar.

**Returns**

- `list[list[tuple[tuple[int, ...], int, str, int, bool, bool]]]`: For each bar: pitches, ticks, name of the length, dots, and whether it is tied from before and to the next.

## _low

```python
_low(track: dict) -> bool
```

Whether a track belongs in the bass clef.

**Arguments**

- `track` (`dict`): As in ``FORM``.

**Returns**

- `bool`: True if so.

## musicxml

```python
musicxml(d: dict) -> str
```

A piece as MusicXML, which MuseScore, Sibelius and Finale open.

**Arguments**

- `d` (`dict`): As in ``FORM``.

**Returns**

- `str`: The file.

## _smooth

```python
_smooth(p: list[tuple[float, float]]) -> list[tuple[float, float]]
```

A curve through points.

**Arguments**

- `p` (`list[tuple[float, float]]`): They.

**Returns**

- `list[tuple[float, float]]`: Many points on the curve.

## printed

```python
printed(d: dict) -> list[Sheet]
```

The melody as printed notes, four bars in a line.

**Arguments**

- `d` (`dict`): As in ``FORM``.

**Returns**

- `list[Sheet]`: The pages.

## effect

```python
effect(words: str, rate: int=44100) -> tuple[str, np.ndarray]
```

A short sound effect.

**Arguments**

- `words` (`str`): Which one.
- `rate` (`int`): Samples a second. Defaults to ``44100``.

**Returns**

- `tuple[str, np.ndarray]`: Its name and the sound, -1 to 1.

**Raises**

- `ValueError`: When I can't play it.
