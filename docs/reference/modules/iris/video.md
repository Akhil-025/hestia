# modules/iris/video.py

[Source](../../../../modules/iris/video.py) · [Index](../../README.md)

modules/iris/video.py  (video support)

Frame sampling for Iris. A video is turned into a handful of still frames,
and from there everything Iris already does for photos applies: each frame
is captioned by the vision model, and the frames' CLIP embeddings are
averaged into ONE embedding for the video, stored under the video's own
file_id. That is deliberate. It means semantic search, "find similar",
album clustering and re-indexing all work on videos without any of them
needing to know that a video is different.

What this does not do
---------------------
* It does not transcribe audio, track motion or read on-screen text. A video
  is described by a few stills taken evenly through it, so something that
  happens in a gap between samples is not seen.
* It needs OpenCV (``opencv-python``). Without it every function here
  returns "nothing" (``None`` / ``[]``) instead of raising, and Iris carries
  on with photos only.
* Container/codec support is whatever your OpenCV build has. If it can't
  open a file, that file is reported as an analysis error and can be retried.
* ``cv2.VideoCapture`` cannot open paths with non-ASCII characters on some
  Windows builds; such files fail the same way.

## _load_cv2

```python
_load_cv2()
```

OpenCV, or None if it's missing or its native library is broken.

**Returns**

- The package OpenCV.

## VideoInfo

```python
class VideoInfo
```

Video info record.

## format_duration

```python
format_duration(seconds: Optional[float]) -> str
```

0:42, 12:05 or 1:02:03. Empty string when the length isn't known.

**Arguments**

- `seconds` (`Optional[float]`): Duration in seconds.

**Returns**

- `str`: The formatted duration.

## probe_video

```python
probe_video(path: 'str | Path') -> Optional[VideoInfo]
```

Length and size of a video, or None if it can't be opened.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Returns**

- `Optional[VideoInfo]`: Length and size of a video, or None if it can't be opened.

## sample_positions

```python
sample_positions(frame_count: int, n: int) -> list[int]
```

*n* frame indexes spread evenly through the video, each at the middle of
its slice (so the first sample isn't the often-black opening frame and the
last isn't the end card). Fewer than *n* if the video is shorter.

**Arguments**

- `frame_count` (`int`): How many pictures the video has.
- `n` (`int`): Fewer than *n* if the video is shorter.

**Returns**

- `list[int]`: The entries, each a ``int``.

## sample_frames

```python
sample_frames(path: 'str | Path', out_dir: 'str | Path', n: int=DEFAULT_FRAMES) -> list[Path]
```

Write up to *n* evenly spaced frames from *path* as JPEGs in *out_dir*
and return their paths in order. Never raises.

Unreadable frames are skipped, and so are near-black ones, unless every
frame is near-black, in which case the brightest is kept so a dark video
still yields something. Returns [] if OpenCV is missing, the file can't be
opened, or its length is unknown.

**Arguments**

- `path` (`'str | Path'`): Where the file is.
- `out_dir` (`'str | Path'`): The folder for the result.
- `n` (`int`): How many pictures to take. Defaults to ``DEFAULT_FRAMES``.

**Returns**

- `list[Path]`: The entries, each a ``Path``.

## mean_embedding

```python
mean_embedding(vectors: Sequence[Sequence[float]]) -> Optional[list[float]]
```

The normalised average of unit-length versions of *vectors*. Averaging
unit vectors (rather than raw ones) keeps one unusually high-magnitude
frame from dominating. None for no usable input.

**Arguments**

- `vectors` (`Sequence[Sequence[float]]`): The figures that carry the meaning of each picture.

**Returns**

- `Optional[list[float]]`: The normalised average of unit-length versions of *vectors*. None if
  ``not usable`` or ``norm == 0``.

## video_embedding

```python
video_embedding(embedder, frames: Sequence['str | Path']) -> Optional[list[float]]
```

One CLIP embedding for a video: the mean of its frames' embeddings.

**Arguments**

- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `frames` (`Sequence['str | Path']`): The pictures.

**Returns**

- `Optional[list[float]]`: One CLIP embedding for a video: the mean of its frames' embeddings.

## combine_frame_results

```python
combine_frame_results(results: Sequence[tuple[Optional[str], Optional[str], Optional[str]]], max_captions: int=4, max_tags: int=10) -> tuple[str, list[str], str]
```

Merge per-frame ``(caption, tags_csv, mood)`` into one record for the
video: the distinct captions in order, the union of tags (plus ``video``),
and the most common mood.

**Arguments**

- `results`: The results.
- `max_captions` (`int`): Maximum captions. Defaults to ``4``.
- `max_tags` (`int`): Maximum tags. Defaults to ``10``.

**Returns**

- `tuple[str, list[str], str]`: In this order: ``caption``, ``tags`` and ``mood``.
