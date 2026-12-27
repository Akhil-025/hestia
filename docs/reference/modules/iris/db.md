# modules/iris/db.py

[Source](../../../../modules/iris/db.py) · [Index](../../README.md)

Plain sqlite3 DB for Iris image/video/audio management.

## IrisDB

```python
class IrisDB
```

Iris DB.

### IrisDB.search_files_by_tags

```python
search_files_by_tags(query: str, limit: int=10) -> list
```

Find photos by a tag.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list`: The entries, as a list.

### IrisDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``IrisDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### IrisDB._init_schema

```python
_init_schema()
```

Create the tables that don't exist yet.

### IrisDB.file_exists

```python
file_exists(file_path: str) -> bool
```

Whether a file is already known.

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `bool`: True if a file is already known, otherwise False.

### IrisDB.file_exists_by_hash

```python
file_exists_by_hash(file_hash: str) -> bool
```

Whether the same picture is already known under any name.

**Arguments**

- `file_hash` (`str`): The fingerprint of the file's content.

**Returns**

- `bool`: True if the same picture is already known under any name, otherwise False.

### IrisDB.get_perceptual_hashes

```python
get_perceptual_hashes() -> List[Tuple[int, str, str]]
```

Return (id, file_path, perceptual_hash) for every ingested file
that has a stored perceptual hash. Used for near-duplicate (not
just exact-hash) detection — sqlite has no native Hamming-distance
operator, so the comparison itself happens in Python (see
DuplicateDetector.find_duplicates in ingestion.py); this just
gives it the candidate set to compare against.

**Returns**

- `List[Tuple[int, str, str]]`: (id, file_path, perceptual_hash) for every ingested file
  that has a stored perceptual hash.

### IrisDB.insert_file

```python
insert_file(file_path, file_hash, perceptual_hash, file_size, file_type, mime_type) -> int
```

Add a file.

**Arguments**

- `file_path`: Path of the file to work on.
- `file_hash`: The fingerprint of the file's content.
- `perceptual_hash`: The picture's fingerprint, by which similar pictures are found.
- `file_size`: The size in bytes.
- `file_type`: The kind of file, such as picture or video.
- `mime_type`: The kind of file, such as ``image/jpeg``.

**Returns**

- `int`: The number of the new entry.

### IrisDB.update_file_analysis

```python
update_file_analysis(file_id, caption, tags, objects, mood, is_sensitive, blur_score) -> None
```

Save what was seen in a photo.

**Arguments**

- `file_id`: Identifier of the file.
- `caption`: What the picture shows.
- `tags`: Tags to attach.
- `objects`: The things in the picture.
- `mood`: The mood of the picture.
- `is_sensitive`: Whether the picture is private.
- `blur_score`: How sharp the picture is; low means blurred.

### IrisDB.mark_file_processed

```python
mark_file_processed(file_id: int) -> None
```

Mark a photo as described.

**Arguments**

- `file_id` (`int`): Identifier of the file.

### IrisDB.mark_file_error

```python
mark_file_error(file_id: int, error_msg: str) -> None
```

Mark a file as errored (not processed) so it can be retried later.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `error_msg` (`str`): What went wrong.

### IrisDB.get_file

```python
get_file(file_id: int) -> Optional[dict]
```

Read one photo's record.

**Arguments**

- `file_id` (`int`): Identifier of the file.

**Returns**

- `Optional[dict]`: One photo's record.

### IrisDB.get_all_files

```python
get_all_files(limit: int=100) -> List[dict]
```

The photos that came last.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.

**Returns**

- `List[dict]`: The photos that came last.

### IrisDB._ensure_place_cache

```python
_ensure_place_cache() -> None
```

Make the table for names of places, if it is missing.

### IrisDB.get_place_cache

```python
get_place_cache(lat: float, lon: float)
```

The name that was found for a place before.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- The name that was found for a place before.

### IrisDB.set_place_cache

```python
set_place_cache(lat: float, lon: float, name: str) -> None
```

Remember the name of a place.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `name` (`str`): Name to use.

### IrisDB.set_ocr_text

```python
set_ocr_text(file_id: int, text: str, engine: str) -> None
```

Save the text that was read in a photo.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `text` (`str`): The text to work on.
- `engine` (`str`): The engine under test or in use.

### IrisDB.set_location_name

```python
set_location_name(file_id: int, name: str) -> None
```

Save where a photo was taken.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `name` (`str`): Name to use.

### IrisDB.files_needing_ocr

```python
files_needing_ocr(limit: int=200, textual_only: bool=True) -> List[dict]
```

Photos whose text hasn't been read.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``200``.
- `textual_only` (`bool`): Whether only pictures that seem to show text count. Defaults to
  ``True``.

**Returns**

- `List[dict]`: Photos whose text hasn't been read.

### IrisDB.files_needing_place

```python
files_needing_place(limit: int=500) -> List[dict]
```

Photos with coordinates but no name of a place.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``500``.

**Returns**

- `List[dict]`: Photos with coordinates but no name of a place.

### IrisDB.search_files_by_text

```python
search_files_by_text(query: str, limit: int=10) -> List[dict]
```

Photos whose OCR text contains every word of *query* (any order).

**Arguments**

- `query` (`str`): The words to look for.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `List[dict]`: Photos whose OCR text contains every word of *query* (any order).

### IrisDB.distinct_places

```python
distinct_places() -> List[str]
```

All places at which photos were taken.

**Returns**

- `List[str]`: All places at which photos were taken.

### IrisDB.search_files_by_place

```python
search_files_by_place(place: str, limit: int=50) -> List[dict]
```

Find photos by place.

**Arguments**

- `place` (`str`): The place it was taken.
- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `List[dict]`: The entries, each a ``dict``.

### IrisDB.latest_file

```python
latest_file(images_only: bool=True, name_like: str='') -> Optional[dict]
```

The latest photo, perhaps with a certain name.

**Arguments**

- `images_only` (`bool`): Whether to leave out videos. Defaults to ``True``.
- `name_like` (`str`): Only files whose path contains this. Defaults to ``''``.

**Returns**

- `Optional[dict]`: The latest photo, perhaps with a certain name.

### IrisDB.search_files_by_caption

```python
search_files_by_caption(query: str, limit: int=10) -> List[dict]
```

Find photos by their description.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `List[dict]`: The entries, each a ``dict``.

### IrisDB.update_file_exif

```python
update_file_exif(file_id: int, date_taken=None, gps_lat=None, gps_lon=None, camera_make=None, camera_model=None) -> None
```

— called once per file during ingestion/analysis.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `date_taken`: When the picture was taken. Optional.
- `gps_lat`: How far north the picture was taken. Optional.
- `gps_lon`: How far east the picture was taken. Optional.
- `camera_make`: Who made the camera. Optional.
- `camera_model`: The camera's model. Optional.

### IrisDB.search_files_by_exif

```python
search_files_by_exif(date_from=None, date_to=None, camera=None, has_location=None, limit: int=50) -> List[dict]
```

Any combination of filters may be given; all
supplied filters are ANDed together. `camera` matches against
either camera_make or camera_model (substring, case-insensitive
via LIKE's default collation).

**Arguments**

- `date_from`: Only from this day on. Optional.
- `date_to`: Only up to this day. Optional.
- `camera`: Only pictures from this camera. Optional.
- `has_location`: Only pictures with a place, or only those without. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `List[dict]`: Any combination of filters may be given; all supplied filters are ANDed
  together.

### IrisDB.correct_caption

```python
correct_caption(file_id: int, caption: Optional[str]=None, tags: Optional[str]=None) -> bool
```

Overwrite an AI-generated caption/tags with a user correction,
marking caption_source='user' so a future re-analysis pass
(should one ever be added) knows not to silently clobber it.
At least one of caption/tags must be given. Returns False if
the file doesn't exist.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `caption` (`Optional[str]`): What the picture shows. Optional.
- `tags` (`Optional[str]`): Tags to attach. Optional.

**Returns**

- `bool`: True for yes, False for no.

### IrisDB.get_all_file_hashes

```python
get_all_file_hashes() -> List[Tuple[int, str, str]]
```

(id, file_path, file_hash) for every ingested file — the
candidate set for an EXACT-hash whole-library duplicate scan,
as distinct from get_perceptual_hashes' near-duplicate one.

**Returns**

- `List[Tuple[int, str, str]]`: The entries, each a ``Tuple``.

### IrisDB.get_total_ingested_bytes

```python
get_total_ingested_bytes() -> int
```

The size of all known files together.

**Returns**

- `int`: The size of all known files together.

### IrisDB.create_event

```python
create_event(name: str) -> int
```

Build a event.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `int`: The number of the new entry.

### IrisDB.add_files_to_event

```python
add_files_to_event(event_id: int, file_ids: List[int]) -> None
```

Put photos into an event.

**Arguments**

- `event_id` (`int`): Identifier of the event.
- `file_ids` (`List[int]`): The numbers of the files.

### IrisDB.get_events

```python
get_events(limit: int=50) -> List[dict]
```

The latest events.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `List[dict]`: The latest events.

### IrisDB.get_files_in_event

```python
get_files_in_event(event_id: int) -> List[dict]
```

The photos of an event.

**Arguments**

- `event_id` (`int`): Identifier of the event.

**Returns**

- `List[dict]`: The photos of an event.

### IrisDB.clear_all_events

```python
clear_all_events() -> None
```

Wipe existing album groupings before a fresh re-cluster (organize_into_albums re-runs from scratch each time, not incrementally).

### IrisDB.update_video_info

```python
update_video_info(file_id: int, duration_seconds: Optional[float]) -> None
```

Save the length of a video.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `duration_seconds` (`Optional[float]`): How long the video is, in seconds.

### IrisDB.get_files_by_type

```python
get_files_by_type(file_types, limit: int=1000) -> List[dict]
```

Files of the given type(s), oldest first (stable order for re-indexing).

**Arguments**

- `file_types`: The kind of file, such as picture or video.
- `limit` (`int`): Maximum number of items to return. Defaults to ``1000``.

**Returns**

- `List[dict]`: Files of the given type(s), oldest first (stable order for re-indexing).

### IrisDB.update_file_objects

```python
update_file_objects(file_id: int, objects_json: str) -> None
```

Save the objects that were found in a photo.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `objects_json` (`str`): The things in the picture, as JSON.

### IrisDB.search_files_by_objects

```python
search_files_by_objects(query: str, limit: int=10) -> List[dict]
```

Files whose detected-objects field mentions *query* (a quoted JSON key,
so 'cup' doesn't match 'cupboard').

**Arguments**

- `query` (`str`): The words to look for.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `List[dict]`: Files whose detected-objects field mentions *query* (a quoted JSON key,
  so 'cup' doesn't match 'cupboard').

### IrisDB.get_unscanned_images

```python
get_unscanned_images(limit: int=100) -> List[dict]
```

Photos that haven't been searched for faces.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.

**Returns**

- `List[dict]`: Photos that haven't been searched for faces.

### IrisDB.count_unscanned_images

```python
count_unscanned_images() -> int
```

Count the photos that haven't been searched for faces.

**Returns**

- `int`: The computed unscanned images.

### IrisDB.record_face_scan

```python
record_face_scan(file_id: int, face_count: int, error: Optional[str]=None) -> None
```

Note that a photo was searched for faces.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `face_count` (`int`): How many faces were found.
- `error` (`Optional[str]`): What went wrong. Optional.

### IrisDB.add_face

```python
add_face(file_id: int, box_json: str, score: float, embedding_json: str) -> int
```

Save a face with its place and vector.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `box_json` (`str`): Where the face is in the picture, as JSON.
- `score` (`float`): How sure the model is that it is a face.
- `embedding_json` (`str`): The figures by which the face is recognised, as JSON.

**Returns**

- `int`: The number of the new entry.

### IrisDB.get_faces

```python
get_faces(unassigned_only: bool=False) -> List[dict]
```

All faces, or only those without a person.

**Arguments**

- `unassigned_only` (`bool`): Whether only faces without a person count. Defaults to
  ``False``.

**Returns**

- `List[dict]`: All faces, or only those without a person.

### IrisDB.set_face_person

```python
set_face_person(face_ids: List[int], person_id: Optional[int]) -> None
```

Give faces to a person.

**Arguments**

- `face_ids` (`List[int]`): The numbers of the faces.
- `person_id` (`Optional[int]`): Identifier of the person.

### IrisDB.create_person

```python
create_person(name: Optional[str]=None) -> int
```

Build a person.

**Arguments**

- `name` (`Optional[str]`): Name to use. Optional.

**Returns**

- `int`: The number of the new entry.

### IrisDB.rename_person

```python
rename_person(person_id: int, name: Optional[str]) -> None
```

Name a person.

**Arguments**

- `person_id` (`int`): Identifier of the person.
- `name` (`Optional[str]`): Name to use.

### IrisDB.get_people

```python
get_people() -> List[dict]
```

Everybody who was found, with the number of photos.

**Returns**

- `List[dict]`: Everybody who was found, with the number of photos.

### IrisDB.merge_people

```python
merge_people(from_id: int, into_id: int) -> None
```

Join two entries of the same person.

**Arguments**

- `from_id` (`int`): Identifier of the from.
- `into_id` (`int`): Identifier of the into.

### IrisDB.get_files_for_person

```python
get_files_for_person(person_id: int) -> List[dict]
```

The photos of a person.

**Arguments**

- `person_id` (`int`): Identifier of the person.

**Returns**

- `List[dict]`: The photos of a person.

### IrisDB.delete_all_face_data

```python
delete_all_face_data() -> dict
```

Remove every face, person and scan record. Returns what was removed.

**Returns**

- `dict`: A dictionary with ``faces``, ``people`` and ``scans``.

### IrisDB.enqueue

```python
enqueue(file_id: int, task_type: str='analyze', priority: int=0) -> None
```

Note work to do on a picture later.

**Arguments**

- `file_id` (`int`): Identifier of the file.
- `task_type` (`str`): What should be done. Defaults to ``'analyze'``.
- `priority` (`int`): What is done first; higher comes first. Defaults to ``0``.

### IrisDB.get_next_queued

```python
get_next_queued() -> Optional[dict]
```

The next photo that waits to be described.

**Returns**

- `Optional[dict]`: The next photo that waits to be described.

### IrisDB.mark_queue_processing

```python
mark_queue_processing(queue_id: int) -> None
```

Note that a photo is being described.

**Arguments**

- `queue_id` (`int`): Identifier of the queue.

### IrisDB.mark_queue_done

```python
mark_queue_done(queue_id: int) -> None
```

Note that a photo is done.

**Arguments**

- `queue_id` (`int`): Identifier of the queue.

### IrisDB.mark_queue_failed

```python
mark_queue_failed(queue_id: int, error: str) -> None
```

Note that a photo couldn't be described, and why.

**Arguments**

- `queue_id` (`int`): Identifier of the queue.
- `error` (`str`): What went wrong.

### IrisDB.pending_count

```python
pending_count() -> int
```

Count the photos that wait.

**Returns**

- `int`: How many photos that wait.

### IrisDB.file_count

```python
file_count() -> int
```

Count the known files.

**Returns**

- `int`: How many known files.

### IrisDB.processed_count

```python
processed_count() -> int
```

Count the described files.

**Returns**

- `int`: How many described files.
