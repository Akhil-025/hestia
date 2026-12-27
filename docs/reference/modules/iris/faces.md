# modules/iris/faces.py

[Source](../../../../modules/iris/faces.py) · [Index](../../README.md)

modules/iris/faces.py  (face clustering, local-only)

"Photos of Mom" without any external API. Faces are found and described by
two small models run on this machine through OpenCV; the numbers that come
out (a 128-value "embedding" per face) are grouped by similarity into
unnamed "people", and you give a group a name. Nothing is sent anywhere.

Privacy, because a face embedding is biometric data
---------------------------------------------------
* **Off by default.** ``iris.faces.enabled`` must be true. Until then Iris
  never reads a face.
* **Stored only in Iris's own SQLite file** (tables ``faces``, ``people``,
  ``face_scans``). No face image is saved; only a box and the embedding.
* **Never named automatically.** Groups appear as "Person 3" until *you* name
  one. Naming a group the same as an existing person merges them, which is
  also how you fix a person split across two groups.
* **One command removes it all** (``iris_forget_faces``).
* Hestia's other modules never see this data.

How it works
------------
OpenCV's YuNet finds faces and SFace turns each into an embedding; two ONNX
model files are needed (``face_detection_yunet_*.onnx`` and
``face_recognition_sface_*.onnx``, from the opencv_zoo project), set in
``iris.faces.detector_model`` / ``recognizer_model``. They are not bundled.
Without them, or without OpenCV 4.5.4+, face grouping reports itself
unavailable and nothing else in Iris is affected. The backend is a small
interface (``extract(path) -> [FaceDetection]``) so another model can be
substituted without touching the grouping code.

Grouping is deliberately conservative. Wrongly merging two people is worse
than leaving one person as two groups (which you can merge in one command),
so the default similarity threshold is stricter than SFace's published
same-person cutoff (0.363). Faces below ``face_min_size`` pixels are ignored
because tiny faces produce unreliable embeddings. Accuracy on children,
profiles, masks and low light is poor, as with any such model.

## normalise

```python
normalise(vec: Sequence[float]) -> list[float]
```

Bring a vector to length one.

**Arguments**

- `vec` (`Sequence[float]`): Embedding vector.

**Returns**

- `list[float]`: The cleaned value.

## cosine

```python
cosine(a: Sequence[float], b: Sequence[float]) -> float
```

Rate how alike two vectors are, from -1 to 1.

**Arguments**

- `a` (`Sequence[float]`): The first list of numbers.
- `b` (`Sequence[float]`): The second list of numbers.

**Returns**

- `float`: The rating.

## _centroid

```python
_centroid(vectors: Sequence[Sequence[float]]) -> list[float]
```

The average of several vectors.

**Arguments**

- `vectors` (`Sequence[Sequence[float]]`): Embedding vectors.

**Returns**

- `list[float]`: The average of several vectors.

## group_faces

```python
group_faces(unassigned: Sequence[dict], existing: dict[int, list[float]], threshold: float, min_size: int=2) -> dict[str, Any]
```

Decide where each not-yet-grouped face belongs.

*unassigned*: ``{"id", "embedding", "score"}`` dicts.
*existing*: ``{person_id: centroid}`` for people already in the database.

A face joins the existing person it is most similar to if that similarity
reaches *threshold* (one match is enough, since the person is already
established). Remaining faces are grouped among themselves, and a new
group is only kept if it has at least *min_size* faces, so a one-off face
in the background of a photo doesn't become a "person".

Faces are visited best-detection-first (ties by id) so the result is the
same every run and group seeds are the clearest faces.

Returns ``{"existing": {face_id: person_id}, "new": [[face_id, ...], ...],
"unclustered": [face_id, ...]}``.

**Arguments**

- `unassigned` (`Sequence[dict]`): ``{"id", "embedding", "score"}`` dicts.
- `existing` (`dict[int, list[float]]`): ``{person_id: centroid}`` for people already in the database.
- `threshold` (`float`): A face joins the existing person it is most similar to if that similarity reaches
  *threshold* (one match is enough, since the person is already established).
- `min_size` (`int`): Minimum size. Defaults to ``2``.

**Returns**

- `dict[str, Any]`: A dictionary with ``existing``, ``new`` and ``unclustered``.

## FaceDetection

```python
class FaceDetection
```

Face detection record.

## _load_cv2

```python
_load_cv2()
```

Load OpenCV; None when it isn't installed.

**Returns**

- The package OpenCV.

## OpenCVFaceBackend

```python
class OpenCVFaceBackend
```

Finds and embeds faces with OpenCV's YuNet and SFace models.

### OpenCVFaceBackend.__init__

```python
__init__(detector_model: str='', recognizer_model: str='', score_threshold: float=0.85, min_face_size: int=40) -> None
```

Initialise the ``OpenCVFaceBackend``.

**Arguments**

- `detector_model` (`str`): The model that finds faces. Defaults to ``''``.
- `recognizer_model` (`str`): The model that tells faces apart. Defaults to ``''``.
- `score_threshold` (`float`): How sure the model must be. Defaults to ``0.85``.
- `min_face_size` (`int`): Minimum face size. Defaults to ``40``.

### OpenCVFaceBackend.unavailable_reason

```python
unavailable_reason() -> Optional[str]
```

Why face grouping can't run, or None if it can. Loads the models.

**Returns**

- `Optional[str]`: Why face grouping can't run, or None if it can.

### OpenCVFaceBackend.available

```python
available() -> bool
```

Whether faces can be recognised.

**Returns**

- `bool`: True if faces can be recognised, otherwise False.

### OpenCVFaceBackend._ensure_loaded

```python
_ensure_loaded() -> None
```

Load the face models on first use; a failure is remembered.

### OpenCVFaceBackend.extract

```python
extract(path: 'str | Path') -> list[FaceDetection]
```

Every usable face in the image. Raises if the image can't be read
or the backend is unavailable (the caller records that per file).

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Returns**

- `list[FaceDetection]`: The parsed value.

**Raises**

- `ValueError`: If ``img is None``.
- `RuntimeError`: If ``reason``.

## clean_name

```python
clean_name(name: Any) -> Optional[str]
```

Tidy a person's name; None when it can't be one.

**Arguments**

- `name` (`Any`): Name to use.

**Returns**

- `Optional[str]`: The cleaned name.

## FaceService

```python
class FaceService
```

Face scanning and people management over an IrisDB.

### FaceService.__init__

```python
__init__(db, backend=None, *, enabled: bool=False, threshold: float=0.45, min_cluster_size: int=2) -> None
```

Initialise the ``FaceService``.

**Arguments**

- `db`: Database handle.
- `backend`: The library that recognises faces. Optional.
- `enabled` (`bool`): Whether this is switched on. Defaults to ``False``.
- `threshold` (`float`): Threshold to compare against. Defaults to ``0.45``.
- `min_cluster_size` (`int`): Minimum cluster size. Defaults to ``2``.

### FaceService.unavailable_reason

```python
unavailable_reason() -> Optional[str]
```

Why faces can't be grouped, or None when they can.

**Returns**

- `Optional[str]`: Why faces can't be grouped, or None when they can.

### FaceService.scan

```python
scan(limit: int=100) -> dict
```

Find faces in photos not yet scanned, then group the new faces.
Never raises; per-photo failures are counted.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.

**Returns**

- `dict`: A dictionary with the details.

### FaceService._centroids

```python
_centroids() -> dict[int, list[float]]
```

The average face of each person.

**Returns**

- `dict[int, list[float]]`: The average face of each person.

### FaceService.group_new_faces

```python
group_new_faces() -> dict
```

Sort new faces to known people, and form groups of the rest.

**Returns**

- `dict`: A dictionary with ``new_people``, ``added_to_existing`` and ``unclustered``.

### FaceService.label

```python
label(person: dict) -> str
```

Name a person, or number those without a name.

**Arguments**

- `person` (`dict`): The person.

**Returns**

- `str`: A person.

### FaceService.list_people

```python
list_people() -> list[dict]
```

Everybody who was found, with a label for those without a name.

**Returns**

- `list[dict]`: Everybody who was found, with a label for those without a name.

### FaceService.resolve

```python
resolve(ref: Any) -> Optional[dict]
```

A person by id, by "Person 3", or by name (case-insensitive).

**Arguments**

- `ref` (`Any`): The name or number of the person.

**Returns**

- `Optional[dict]`: A person by id, by "Person 3", or by name (case-insensitive). None when
  there is nothing to give.

### FaceService.name_person

```python
name_person(ref: Any, name: Any) -> dict
```

Give a person a name; a name that exists already joins both.

**Arguments**

- `ref` (`Any`): The name or number of the person.
- `name` (`Any`): Name to use.

**Returns**

- `dict`: A dictionary with ``ok``, ``merged``, ``person_id``, ``name`` and ``label``.

### FaceService.find_person_files

```python
find_person_files(ref: Any) -> Optional[tuple[dict, list[dict]]]
```

The photos of a person.

**Arguments**

- `ref` (`Any`): The name or number of the person.

**Returns**

- `Optional[tuple[dict, list[dict]]]`: The photos of a person. None if ``person is None``.

### FaceService.person_in_query

```python
person_in_query(query: str) -> Optional[tuple[dict, str]]
```

If *query* names someone Iris knows, ``(person, remainder)`` where
remainder is what's left after the name and filler words ("photos of
Mom at the beach" -> "beach"). Only named people match, never "Person
3", and only whole words, longest name first.

**Arguments**

- `query` (`str`): The user's query.

**Returns**

- `Optional[tuple[dict, str]]`: The values, in a fixed order: ``dict``, ``str``. None when
  there is nothing to give.

### FaceService.forget_all

```python
forget_all() -> dict
```

Delete every face, person and scan record.

**Returns**

- `dict`: A dictionary with the details.

## _load_vec

```python
_load_vec(face_row: dict) -> list[float]
```

Read a face's vector.

**Arguments**

- `face_row` (`dict`): The stored face.

**Returns**

- `list[float]`: A face's vector.
