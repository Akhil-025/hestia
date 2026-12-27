# modules/iris/analyser.py

[Source](../../../../modules/iris/analyser.py) · [Index](../../README.md)

Look at pictures and videos: describe them, read their text and find similar ones.

## _extract_exif

```python
_extract_exif(image: 'Image.Image') -> dict
```

Pull date-taken, GPS coordinates, and camera make/model out of an
already-open PIL Image's EXIF data. Returns an empty
dict — never raises — for an image with no EXIF block at all (very
common: screenshots, downloaded/re-saved images, most PNGs), a
malformed one, or any of the individual tags being absent.

**Arguments**

- `image` (`'Image.Image'`): The image to work on.

**Returns**

- `dict`: The parsed exif.

## _gps_to_decimal

```python
_gps_to_decimal(coord, ref) -> 'float | None'
```

Convert an EXIF GPS coordinate — a ((deg_num, deg_den), (min_num,
min_den), (sec_num, sec_den)) tuple, or Pillow's newer IFDRational
triple — plus a hemisphere reference ('N'/'S'/'E'/'W'), into decimal
degrees. Returns None for anything that doesn't parse cleanly rather
than guessing.

**Arguments**

- `coord`: The coordinate as degrees, minutes and seconds.
- `ref`: The direction, such as ``N`` or ``W``.

**Returns**

- `'float | None'`: The converted value. None if ``not coord or not ref`` or ``(TypeError,
  ValueError, ZeroDivisionError)`` is caught.

## _load_image_base64

```python
_load_image_base64(file_path: Path, extract_exif: bool=False) -> tuple
```

Open, downscale, and JPEG-encode an image file to base64 — the exact
steps `analyse_file` already does per-image, extracted so
`IrisEngine.describe_change` can load two images the
same way without duplicating the resize/encode logic. Returns
(base64_str, exif_dict) — exif_dict is {} unless extract_exif=True.

**Arguments**

- `file_path` (`Path`): Path of the file to work on.
- `extract_exif` (`bool`): Whether to read time, place and camera too. Defaults to ``False``.

**Returns**

- `tuple`: The values, in a fixed order.

## IrisAnalyser

```python
class IrisAnalyser
```

Iris analyser.

### IrisAnalyser.__init__

```python
__init__(db, ollama_host: str, ollama_port: int, ollama_model: str='llava:7b', embedder=None, vector_index=None, video_frames: int=video_mod.DEFAULT_FRAMES, work_dir=None)
```

Initialise the ``IrisAnalyser``.

**Arguments**

- `db`: Database handle.
- `ollama_host` (`str`): The computer that runs Ollama.
- `ollama_port` (`int`): The port of Ollama.
- `ollama_model` (`str`): The model that looks at pictures. Defaults to ``'llava:7b'``.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `vector_index`: The search by meaning. Optional.
- `video_frames` (`int`): How many pictures of a video are looked at. Defaults to
  ``video_mod.DEFAULT_FRAMES``.
- `work_dir`: Path of the work folder. Optional.

### IrisAnalyser.analyse_file

```python
analyse_file(file_id: int) -> bool
```

Describe one photo and save the description.

**Arguments**

- `file_id` (`int`): Identifier of the file.

**Returns**

- `bool`: True for yes, False for no.

**Raises**

- `RuntimeError`: If ``not response``.

### IrisAnalyser._analyse_video

```python
_analyse_video(file_id: int, file_path: Path) -> bool
```

Caption and index a video from a few evenly spaced frames.

Each sampled frame is captioned by the vision model; the captions and
tags are merged into one record for the video, and the frames' CLIP
embeddings are averaged into one embedding under the video's own
file_id (see modules/iris/video.py). Raises on failure so analyse_file's
handler records a retryable error, as it does for a photo: no frames
readable (OpenCV missing, unsupported codec) or no caption from the
model at all. Frames are written to a temporary folder and deleted.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `file_path` (`Path`): Path of the file to work on.

**Returns**

- `bool`: True for yes, False for no.

**Raises**

- `RuntimeError`: If ``not results``.

### IrisAnalyser._embed_and_index

```python
_embed_and_index(file_id: int, file_path: Path) -> None
```

Best-effort: compute a CLIP embedding for this image and upsert it
into the vector index, keyed by Iris's own file_id. Never raises —
a missing/unavailable embedder or vector_index (e.g. torch not
installed) must not block caption analysis, which is the primary
path this method is called from.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `file_path` (`Path`): Path of the file to work on.

### IrisAnalyser.vision_prompt

```python
vision_prompt(path: str, prompt: str) -> str
```

Ask the vision model *prompt* about the image at *path* (used for OCR fallback and photo questions).

**Arguments**

- `path` (`str`): Where the picture is.
- `prompt` (`str`): What the language model is asked.

**Returns**

- `str`: The finished text.

### IrisAnalyser._send_to_ollama

```python
_send_to_ollama(images: 'str | list', prompt: str) -> str
```

*images* is a single base64 string (the normal single-photo
analysis case) or a list of them — llava's ollama API accepts
multiple images in one call, which is exactly what "describe what
changed between these two photos" needs: one call
with both images, not two separate single-image analyses stitched
together after the fact (which would lose any direct comparison
the model could make between them).

**Arguments**

- `images` (`'str | list'`): The picture or pictures, as text.
- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The text.

### IrisAnalyser.run_batch

```python
run_batch(limit: int=10) -> dict
```

Describe the photos that are waiting.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `dict`: A dictionary with ``analysed`` and ``errors``.

### IrisAnalyser._parse_response

```python
_parse_response(response: str)
```

Take caption, tags and mood out of the vision model's answer.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- The parsed response.
