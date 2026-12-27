# modules/iris/skills.py

[Source](../../../../modules/iris/skills.py) · [Index](../../README.md)

Iris's deeper abilities: finding the events in your photos from when and where they were taken, and choosing the best
shot of each burst by measuring sharpness, exposure and contrast. Nothing is moved or deleted.

## _taken

```python
_taken(row: dict) -> Optional[datetime]
```

When a photo was taken.

**Arguments**

- `row` (`dict`): Its record.

**Returns**

- `Optional[datetime]`: The time, without a zone.

## _km

```python
_km(a: dict, b: dict) -> float
```

Distance between two photos.

**Arguments**

- `a` (`dict`): A record.
- `b` (`dict`): Another.

**Returns**

- `float`: Kilometres; 0 when either has no position.

## events

```python
events(rows: list[dict], least: int=5) -> list[list[dict]]
```

Split photos into events where the pause between them is long for this collection, or the place jumps.

**Arguments**

- `rows` (`list[dict]`): Photo records.
- `least` (`int`): Fewest photos in an event. Defaults to ``5``.

**Returns**

- `list[list[dict]]`: The events in order; each photo has its time under ``at``.

## photo_events

```python
photo_events(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

The events in your photos, newest first.

Say, for example: "find the events in my photos from March".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request.
- `m` (`dict`): ``when``, a period.

**Returns**

- `tuple[str, dict]`: The events in your photos, newest first.

## quality

```python
quality(pixels: np.ndarray) -> dict[str, float]
```

Measure one photo.

**Arguments**

- `pixels` (`np.ndarray`): Grey values 0 to 255, on a small copy.

**Returns**

- `dict[str, float]`: ``sharp``, ``light`` and ``contrast``, each 0 to 1, and ``score``.

## _grey

```python
_grey(path: str) -> Optional[np.ndarray]
```

A small grey copy of a photo.

**Arguments**

- `path` (`str`): The file.

**Returns**

- `Optional[np.ndarray]`: The pixels, or None if it can't be read.

## best_shots

```python
best_shots(ir: Any, text: str, m: dict) -> tuple[str, dict]
```

The best of each group of photos taken within a minute.

Say, for example: "pick the best shots from last week".

**Arguments**

- `ir` (`Any`): Iris.
- `text` (`str`): The request.
- `m` (`dict`): ``when``, a period.

**Returns**

- `tuple[str, dict]`: Which to keep and which are weaker.
