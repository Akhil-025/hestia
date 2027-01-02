# modules/orpheus/content_skills.py

[Source](../../../../modules/orpheus/content_skills.py) · [Index](../../README.md)

A week of posts out of one voice note: the strongest passages with their times, turned into pieces that sound like you and hold nothing
you didn't say. The recording is written down by Iris, how you write is known to Metis; nothing is published.

## moments

```python
moments(parts: list[dict]) -> list[dict]
```

The strongest passages of a recording.

**Arguments**

- `parts` (`list[dict]`): ``start`` in seconds and ``text``.

**Returns**

- `list[dict]`: ``start``, ``text``, ``kind`` (story, opinion or number) and ``score``, the strongest first.

## _clock

```python
_clock(s: float) -> str
```

Seconds as minutes and seconds.

**Arguments**

- `s` (`float`): Seconds.

**Returns**

- `str`: Such as "2:07".

## unsaid

```python
unsaid(piece: str, said: str) -> list[str]
```

Sentences of a piece that the recording doesn't back.

**Arguments**

- `piece` (`str`): The text.
- `said` (`str`): Everything that was said.

**Returns**

- `list[str]`: They; questions and very short lines are not claims.

## content_week

```python
content_week(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

One voice note as a long post, two short ones, a newsletter section and a video script, only from what you said and in your voice.

Say, for example: "make a week of posts from idea.m4a".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request with the recording or its transcript.
- `m` (`dict`): ``f``, the file.

**Returns**

- `tuple[str, dict]`: The strongest passages, which pieces came out, and the file.

**Raises**

- `ValueError`: When the recording can't be read or says too little.
