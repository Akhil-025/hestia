# modules/prometheus/nav/media.py

[Source](../../../../../modules/prometheus/nav/media.py) · [Index](../../../README.md)

YouTube: transcript (youtube-transcript-api if installed, else the captions the watch page links to), then a summary
with timestamps you can jump to, or an answer to a question about the video.

## video_id

```python
video_id(text: str) -> Optional[str]
```

The id in a YouTube address.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: The id in a YouTube address.

## fmt_ts

```python
fmt_ts(sec: float) -> str
```

Write a place in a video as a time.

**Arguments**

- `sec` (`float`): The time in seconds.

**Returns**

- `str`: The formatted ts.

## transcript

```python
transcript(vid: str, http_get: Callable, langs=('en', 'en-IN', 'en-US', 'hi')) -> tuple[list[tuple[float, str]], str]
```

([(start_seconds, text)], title).

**Arguments**

- `vid` (`str`): The video's id.
- `http_get` (`Callable`): Fetches an address; for tests.
- `langs`: The language, as a short code. Defaults to ``('en', 'en-IN', 'en-US', 'hi')``.

**Returns**

- `tuple[list[tuple[float, str]], str]`: In this order: ``segs`` and ``title``.

## chapters

```python
chapters(segs: list[tuple[float, str]], n: int=6) -> list[tuple[float, str]]
```

Split the transcript into n chunks of similar length: [(start, text)].

**Arguments**

- `segs` (`list[tuple[float, str]]`): The words with their times.
- `n` (`int`): How many items to return. Defaults to ``6``.

**Returns**

- `list[tuple[float, str]]`: The parts.
