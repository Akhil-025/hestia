# modules/iris/detection.py

[Source](../../../../modules/iris/detection.py) · [Index](../../README.md)

modules/iris/detection.py  (live object detection, scoped down)

What this is: "what's on my desk?" and "watch the camera for 20 seconds and
tell me what comes and goes", using a small YOLO model over the 80 everyday
object classes it was trained on (person, laptop, cup, phone, keyboard,
scissors, ...). It can also run on a saved photo to fill that photo's
``objects`` field, which makes "photos with a laptop" searchable.

What it is not: the PCB-fault and gesture recognition HEARTH.txt imagines.
YOLO's stock classes don't include components, solder bridges or hand
gestures, so this will not diagnose hardware or read gestures. It says what
common objects are in view, and when they appear or disappear.

Privacy
-------
* **The camera is off unless you enable it** (``iris.camera.enabled``). The
  camera is opened only for the length of one request and always released.
* **Frames are held in memory, analysed and dropped.** Nothing is written to
  disk unless you ask for a photo to be saved.
* Everything runs locally; the only network use is the one-time download of
  the model weights by ``ultralytics`` the first time the model is used.

Needs ``ultralytics`` (YOLO) and OpenCV. Either missing is reported plainly
and the rest of Iris is unaffected.

Standalone, for a live view in a terminal::

    python -m modules.iris.detection --seconds 30

## CameraUnavailable

```python
class CameraUnavailable(RuntimeError)
```

The camera couldn't be opened, or OpenCV isn't installed.

## DetectorUnavailable

```python
class DetectorUnavailable(RuntimeError)
```

The detection model couldn't be loaded.

## Detection

```python
class Detection
```

Detection record.

## YoloDetector

```python
class YoloDetector
```

Lazily loaded YOLO model. Constructing it costs nothing.

### YoloDetector.__init__

```python
__init__(model_name: str='yolov8n.pt', confidence: float=0.4) -> None
```

Initialise the ``YoloDetector``.

**Arguments**

- `model_name` (`str`): The name of the model. Defaults to ``'yolov8n.pt'``.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.4``.

### YoloDetector.unavailable_reason

```python
unavailable_reason() -> Optional[str]
```

Why objects can't be recognised, or None when they can.

**Returns**

- `Optional[str]`: Why objects can't be recognised, or None when they can.

### YoloDetector.available

```python
available() -> bool
```

Whether objects can be recognised.

**Returns**

- `bool`: True if objects can be recognised, otherwise False.

### YoloDetector._ensure_loaded

```python
_ensure_loaded() -> None
```

Load the model on first use; a failure is remembered.

### YoloDetector.detect

```python
detect(image: Any) -> list[Detection]
```

Objects in *image* (a file path or an OpenCV frame).

**Arguments**

- `image` (`Any`): The picture.

**Returns**

- `list[Detection]`: Objects in *image* (a file path or an OpenCV frame).

**Raises**

- `DetectorUnavailable`: If ``reason``.

## Camera

```python
class Camera
```

A webcam, opened for the length of a ``with`` block and always released.

### Camera.__init__

```python
__init__(index: int=0, cv2_module: Any=None) -> None
```

Initialise the ``Camera``.

**Arguments**

- `index` (`int`): Its number in the list. Defaults to ``0``.
- `cv2_module` (`Any`): The package for pictures, passed in for tests. Optional.

### Camera.__enter__

```python
__enter__() -> 'Camera'
```

Enter the context.

**Returns**

- `'Camera'`: The context object.

**Raises**

- `CameraUnavailable`: If ``not cap.isOpened()``.

### Camera.read

```python
read() -> Any
```

Read one picture; None when the camera gives none.

**Returns**

- `Any`: One picture.

### Camera.__exit__

```python
__exit__(*exc: Any) -> None
```

Leave the context, cleaning up.

**Arguments**

- `*exc` (`Any`): The error that ended the block, if any; not used.

## camera_frames

```python
camera_frames(camera: Any, seconds: float, interval: float=DEFAULT_INTERVAL, clock: Callable[[], float]=time.monotonic, sleep: Callable[[float], None]=time.sleep) -> Iterator[tuple[float, Any]]
```

``(seconds_since_start, frame)`` roughly every *interval* seconds for
*seconds* seconds, always including one frame at t=0. Frames the camera
fails to deliver are skipped.

**Arguments**

- `camera` (`Any`): The open camera.
- `seconds` (`float`): How many seconds.
- `interval` (`float`): How many seconds between two looks. Defaults to ``DEFAULT_INTERVAL``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.
- `sleep` (`Callable[[float], None]`): Waits; for tests. Defaults to ``time.sleep``.

**Yields**

- tuple[float: Each item in turn.

## WatchResult

```python
class WatchResult
```

Watch result record.

## analyse_stream

```python
analyse_stream(detector: Any, frames: Iterable[tuple[float, Any]], min_confidence: float=0.4, stable_frames: int=STABLE_FRAMES) -> WatchResult
```

Run *detector* over *frames* and report what was seen and what changed.

A label only counts as having appeared once it is in ``stable_frames``
consecutive frames, and as gone once it is missing from that many in a
row, so one flickering detection doesn't generate events. The time given
for an event is that of the first frame of the streak. Stops at the first
detector failure and reports it in ``error`` with what was gathered so far.

**Arguments**

- `detector` (`Any`): Finds things in pictures.
- `frames` (`Iterable[tuple[float, Any]]`): The pictures.
- `min_confidence` (`float`): How sure it must be, from 0 to 1, to count. Defaults to ``0.4``.
- `stable_frames` (`int`): In how many pictures in a row a thing must be seen. Defaults to
  ``STABLE_FRAMES``.

**Returns**

- `WatchResult`: The ``WatchResult``.

## summarise

```python
summarise(result: WatchResult, watched: bool=True) -> str
```

Plain-language description of a WatchResult.

**Arguments**

- `result` (`WatchResult`): Result to inspect.
- `watched` (`bool`): Whether the camera was watched for a while, not only looked at once.
  Defaults to ``True``.

**Returns**

- `str`: The text.

## objects_json

```python
objects_json(detections: Iterable[Detection]) -> str
```

The value stored in the ``objects`` column: {"laptop": 1, "cup": 2}.

**Arguments**

- `detections` (`Iterable[Detection]`): The things that were seen.

**Returns**

- `str`: The value stored in the ``objects`` column: {"laptop": 1, "cup": 2}.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Watch the camera and list the objects, from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
