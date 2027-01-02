# modules/iris/iris_engine.py

[Source](../../../../modules/iris/iris_engine.py) · [Index](../../README.md)

IrisEngine: single entry point for Iris image/video/audio ingestion and search.

## parse_circuit_reply

```python
parse_circuit_reply(reply: str) -> dict
```

Read the vision model's reply to ``_CIRCUIT_PROMPT``.

Returns ``{"verdict": one of _CIRCUIT_VERDICTS or "UNREADABLE", "findings": [...]}``.
A reply with no recognisable verdict is UNREADABLE rather than guessed at.
A LOOKS_OK verdict that still lists problems is downgraded to
POSSIBLE_PROBLEMS: when the model contradicts itself, the cautious reading wins.

**Arguments**

- `reply` (`str`): Reply text.

**Returns**

- `dict`: The parsed circuit reply.

## IrisEngine

```python
class IrisEngine(BaseModule)
```

Iris engine.

### IrisEngine.__init__

```python
__init__(hestia_llm=None, embedder=None, vector_index=None, face_service=None, detector=None, camera_factory=None)
```

Initialise the ``IrisEngine``.

**Arguments**

- `hestia_llm`: Hestia's language model. Optional.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.
- `vector_index`: The search by meaning. Optional.
- `face_service`: Recognises faces. Optional.
- `detector`: Finds things in pictures. Optional.
- `camera_factory`: Opens a camera; for tests. Optional.

### IrisEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Accepts both the full prefixed intent name (as emitted by the NLU / used by Hecate's Tier-1.5
direct routing) and the stripped form produced by HestiaOrchestrator._strip_module_prefix()
before dispatch — without this, "iris_search" gets stripped to "search" and can_handle() would
reject it, silently falling back to chat.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True for yes, False for no.

### IrisEngine.query_export_review

```python
query_export_review(params: dict) -> dict
```

Flags blank, tiny or unreadable page images of an export.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### IrisEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Send a request to the method that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine.query_image_text

```python
query_image_text(params: dict) -> Optional[dict]
```

The text in an image, for other modules through the Query Port (Pluto reading a receipt).

**Arguments**

- `params` (`dict`): ``path`` of the image.

**Returns**

- `Optional[dict]`: ``text`` and ``engine`` (``""`` when nothing could read it), or None when the file
  isn't there.

### IrisEngine.query_recording_text

```python
query_recording_text(params: dict) -> dict
```

What is said in a recording, with times, for a module that works on the words.

**Arguments**

- `params` (`dict`): ``path`` of a sound or video file.

**Returns**

- `dict`: ``parts`` (``start`` in seconds and ``text``), or ``problem`` with a sentence.

### IrisEngine.query_media_index

```python
query_media_index(params: dict) -> list[dict]
```

Captioned photos, for other modules through the Query Port (the memory web).

**Arguments**

- `params` (`dict`): What to ask for.

**Returns**

- `list[dict]`: ``id``, ``file_path``, ``caption``, ``tags``, ``location_name``, ``ocr_text`` (first 300
  characters) and ``date_taken`` of each captioned photo, newest first.

### IrisEngine.get_context

```python
get_context() -> dict
```

Tell the other modules how many photos there are and what the latest show.

**Returns**

- `dict`: A dictionary with ``iris_total``, ``iris_processed``, ``iris_pending`` and
  ``iris_recent_captions``.

### IrisEngine.check_storage_quota

```python
check_storage_quota(source_dir: str=None) -> 'dict | None'
```

Returns None if no quota is configured, or if
ingesting *source_dir* wouldn't push total ingested media past it.
Otherwise returns a warning dict describing by how much.

The incoming estimate sums every file under source_dir regardless
of whether it's already ingested (duplicates get skipped at
ingest time and don't consume additional space) — this errs
toward warning a LITTLE early rather than under-estimating and
letting a quota get blown past silently, which is the one failure
mode a "guard" must never have.

**Arguments**

- `source_dir` (`str`): The folder with the pictures. Optional.

**Returns**

- `'dict | None'`: A dictionary with ``exceeds_quota``, ``quota_bytes``, ``current_bytes``,
  ``estimated_incoming_bytes`` and ``projected_bytes``.

### IrisEngine.ingest

```python
ingest(source_dir: str=None, force: bool=False) -> dict
```

Read the pictures and videos of a folder.

**Arguments**

- `source_dir` (`str`): Path of the source folder. Optional.
- `force` (`bool`): Do it even when it would normally be skipped. Defaults to ``False``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine._semantic_matches

```python
_semantic_matches(query: str, limit: int) -> list[dict]
```

CLIP-embedding-based matches, ranked nearest-first. Returns [] (not
an error) whenever the embedder/vector_index aren't available or the
query can't be embedded — this is a ranking *enhancement* over
caption/tag search, never a hard dependency for search() to work.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### IrisEngine.search_records

```python
search_records(query: str, limit: int=10) -> list[dict]
```

Photo/video matches as records (not a spoken sentence) - used by the
web UI's cross-module search.

Same sources as ``search`` (semantic, caption, tags, detected objects),
semantic hits first, de-duplicated by path. Date/camera filter words
are not parsed here: this is "find everything related to X", and the
voice/Telegram search remains the way to filter by date.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### IrisEngine._no_match_message

```python
_no_match_message() -> str
```

Say why nothing came back when the CLIP model could not be loaded.

**Returns**

- `str`: The finished text.

### IrisEngine.search

```python
search(query: str, limit: int=10) -> 'str | None'
```

Find pictures by what your words say about them.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `'str | None'`: The text. None if ``not combined`` or ``Exception`` is caught.

### IrisEngine._text_matches

```python
_text_matches(query: str, limit: int) -> list
```

Find photos by the text in them.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list`: The entries, as a list.

### IrisEngine._place_matches

```python
_place_matches(query: str, limit: int) -> list
```

Find photos by a place named in the request.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list`: The entries, as a list.

### IrisEngine._target_photo

```python
_target_photo(entities: dict, raw: str) -> 'dict | None'
```

Find the photo that a request means, such as "photo 12" or "my latest photo".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `'dict | None'`: The photo that a request means. None when there is nothing to give.

### IrisEngine._describe_latest

```python
_describe_latest(raw: str) -> dict
```

Describe the newest photo, analysing just that one when it hasn't been looked at yet.

**Arguments**

- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine._publish_detections

```python
_publish_detections(ident: Any, path: str) -> list[str]
```

Publish one typed event per kind of thing seen in a photo (receipt, food); parts are handled below.

**Arguments**

- `ident` (`Any`): The Identification.
- `path` (`str`): The photo.

**Returns**

- `list[str]`: The detection types (``receipt``, ``food``, ``part``).

### IrisEngine._identify

```python
_identify(entities: dict, context: dict) -> dict
```

Identify the object in a photo (an upload, a path, "photo 12", "my latest photo"); when it's a part or
other made object, Hephaestus works out everything about it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine._handle_text_and_places

```python
_handle_text_and_places(op: str, entities: dict, context: dict) -> dict
```

Handle text in photos, questions about a photo, OCR scans and place names.

**Arguments**

- `op` (`str`): Which operation: ``read_text``, ``ask_photo``, ``scan_text`` or ``resolve_places``.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine._kind_suffix

```python
_kind_suffix(record: dict) -> str
```

' (video, 0:42)' for videos; empty for everything else.

**Arguments**

- `record` (`dict`): The record to work on.

**Returns**

- `str`: The text.

### IrisEngine._describe

```python
_describe(record: dict) -> str
```

Describe a picture in one line.

**Arguments**

- `record` (`dict`): The record to work on.

**Returns**

- `str`: The text.

### IrisEngine._object_matches

```python
_object_matches(query: str, limit: int) -> list
```

Find photos by an object in them.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return.

**Returns**

- `list`: The entries, as a list.

### IrisEngine._person_search

```python
_person_search(query: str)
```

A reply for 'photos of <known person>', or None if the query doesn't
name anyone Iris knows (so ordinary search carries on).

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- A reply for 'photos of <known person>', or None if the query doesn't name anyone Iris
  knows (so ordinary search carries on).

### IrisEngine._person_files_reply

```python
_person_files_reply(ref, rest: str)
```

Photos containing a person, optionally narrowed to those whose
caption/tags/objects mention a word from *rest* ("beach"). If nothing
matches the extra words, all of the person's photos are shown, and
the reply says so rather than quietly ignoring the words.

**Arguments**

- `ref`: The name or number of the person.
- `rest` (`str`): What is left of the request.

**Returns**

- Response dict with the reply text under ``response``.

### IrisEngine.find_similar

```python
find_similar(file_id: int, limit: int=10) -> dict
```

Photos that look like an existing one, by comparing its CLIP
embedding with the rest, nearest first. Never raises.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `dict`: A dictionary with ``matches`` and ``error``.

### IrisEngine.reindex_embeddings

```python
reindex_embeddings(limit: int=200) -> dict
```

Give every photo and video that has no semantic-search embedding one.

Embeddings are normally made when a file is analysed, so anything
analysed while CLIP wasn't installed or the model couldn't load (or
before semantic search existed) is invisible to it until this runs.
Works in batches of *limit*; run again for more. Files that can't be
read (HEIC, unsupported codecs) are counted as failed and retried
next time. Never raises.

**Arguments**

- `limit` (`int`): Works in batches of *limit*; run again for more. Defaults to ``200``.

**Returns**

- `dict`: A dictionary with ``indexed``, ``failed``, ``remaining`` and ``unavailable``.

### IrisEngine.detect_objects

```python
detect_objects(file_id=None, seconds=None) -> dict
```

What common objects are in a saved photo (``file_id``), or in view of
the camera now (one frame) or over ``seconds`` seconds. A photo's
result is saved to its ``objects`` field so it becomes searchable; camera
frames are never saved. Never raises.

**Arguments**

- `file_id`: The number of the picture. Optional.
- `seconds`: How many seconds. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine.analyse

```python
analyse(limit: int=10) -> str
```

Look at the pictures that nobody has looked at yet.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `str`: The text.

### IrisEngine.find_duplicates

```python
find_duplicates() -> list
```

— a whole-library cleanup scan, not the at-ingest check.

**Returns**

- `list`: The entries, as a list.

### IrisEngine.organize_into_albums

```python
organize_into_albums() -> list
```

Cluster every embedded photo into albums by visual similarity,
replacing any previous auto-generated albums —
this re-clusters from scratch each call rather than incrementally
updating, since adding one new photo can legitimately change
which cluster several existing photos best belong to.

Uses the SAME events/event_files tables Athena's... no, Iris's
own schema already had (unused until now) rather than inventing
a parallel "albums" concept.

**Returns**

- `list`: The entries, as a list.

### IrisEngine._cluster_by_distance

```python
_cluster_by_distance(embeddings: list, threshold: float) -> list
```

Greedy single-linkage-style clustering: for each not-yet-assigned
embedding, gather every other not-yet-assigned embedding within
`threshold` cosine distance. O(n^2) — fine for a personal photo
library, the same trade-off DuplicateDetector's full-library scan
makes. A dedicated clustering library (scikit-learn) was
deliberately not added as a new dependency for this.

**Arguments**

- `embeddings` (`list`): Embedding vectors.
- `threshold` (`float`): Threshold to compare against.

**Returns**

- `list`: Greedy single-linkage-style clustering: for each not-yet-assigned embedding,
  gather every other not-yet-assigned embedding within `threshold` cosine distance.

### IrisEngine.describe_change

```python
describe_change(file_id_a: int, file_id_b: int) -> dict
```

"What changed between these two photos" — one
vision-LLM call given BOTH images together, not two independent
single-photo captions diffed after the fact (which would lose any
direct before/after comparison the model itself could make).

**Arguments**

- `file_id_a` (`int`): The number of the first picture.
- `file_id_b` (`int`): The number of the second picture.

**Returns**

- `dict`: The text.

### IrisEngine.check_circuit

```python
check_circuit(file_id=None) -> dict
```

"Does anything look wrong on this breadboard": one
vision-model call on one indexed photo (the one given, else the most
recently ingested image) with ``_CIRCUIT_PROMPT``.

Only photos Iris has indexed can be checked, so a spoken request can't
point the model at an arbitrary file. Returns ``{"verdict", "findings",
"file_id"}`` or ``{"error": ...}``.

**Arguments**

- `file_id`: Identifier of the file. Optional.

**Returns**

- `dict`: A dictionary with the details.

### IrisEngine._circuit_reply

```python
_circuit_reply(result: dict) -> dict
```

Turn a ``check_circuit`` result into the spoken reply.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### IrisEngine.stats

```python
stats() -> dict
```

Count the photos: all, described and waiting.

**Returns**

- `dict`: A dictionary with ``total_files``, ``processed`` and ``pending``.

### IrisEngine.status

```python
status() -> str
```

Say how many photos are known and described.

**Returns**

- `str`: The finished text.

## _Fixed

```python
class _Fixed
```

A detector that returns a fixed list: lets a photo's detections go
through the same summary code as a camera stream.

### _Fixed.__init__

```python
__init__(detections)
```

Initialise the ``_Fixed``.

**Arguments**

- `detections`: The things that were seen.

### _Fixed.detect

```python
detect(_frame)
```

Give the same things every time; used in tests.

**Arguments**

- `_frame`: The interrupted code; not used.

**Returns**

- The same things every time.

## _as_int

```python
_as_int(value, default)
```

Read a whole number; the default when it isn't one.

**Arguments**

- `value`: The value to work on.
- `default`: Value to fall back to.

**Returns**

- A whole number.

## _as_float

```python
_as_float(value, default)
```

Read a number; the default when it isn't one.

**Arguments**

- `value`: The value to work on.
- `default`: Value to fall back to.

**Returns**

- A number.
