# modules/dionysus/listen_skills.py

[Source](../../../../modules/dionysus/listen_skills.py) · [Index](../../README.md)

"Play ..." a song, an artist or a video: the best match starts on YouTube in your browser.

## listen

```python
listen(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Start a song, an artist's songs or a video on YouTube.

Say, for example: "play Kesariya on YouTube".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is what to play.

**Returns**

- `tuple[str, dict]`: What starts, or its link when you ask from another device.
