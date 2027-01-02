# modules/apollo/track_skills.py

[Source](../../../../modules/apollo/track_skills.py) · [Index](../../README.md)

Runs, rides and walks from a watch or a phone: GPX, TCX and FIT files, as Garmin, Strava, Coros, Amazfit and others export them. The file
stays where it is, and the places you went to aren't kept: only time, distance, climb, pulse and your fastest stretches.

## Point

```python
class Point
```

One moment of a workout.

## _kind

```python
_kind(words: str) -> str
```

The sort of workout.

**Arguments**

- `words` (`str`): What the file or its name says.

**Returns**

- `str`: Such as ``running``; ``workout`` when nothing says.

## _apart

```python
_apart(a: tuple[float, float], b: tuple[float, float]) -> float
```

The distance between two places.

**Arguments**

- `a` (`tuple[float, float]`): Latitude and longitude.
- `b` (`tuple[float, float]`): The other.

**Returns**

- `float`: Metres.

## _time

```python
_time(text: str) -> float
```

A moment in a file.

**Arguments**

- `text` (`str`): Such as "2026-12-30T01:12:05Z".

**Returns**

- `float`: Seconds since 1970.

## _xml

```python
_xml(path: Path) -> ElementTree.Element
```

A GPX or TCX file.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `ElementTree.Element`: Its root.

**Raises**

- `ValueError`: When it is broken or not what it says.

## read

```python
read(path: Path) -> tuple[str, list[Point], dict[str, float]]
```

The points of a workout.

**Arguments**

- `path` (`Path`): A .gpx, .tcx or .fit file.

**Returns**

- `tuple[str, list[Point], dict[str, float]]`: Its sort, its points in order, and what the watch itself summed up (``metres``, ``climb``, ``kcal``, ``moving``), where the file has it.

**Raises**

- `ValueError`: When it can't be read or has no times.

## fastest

```python
fastest(points: list[Point], metres: float) -> Optional[float]
```

The shortest time for some distance anywhere in a workout.

**Arguments**

- `points` (`list[Point]`): In order.
- `metres` (`float`): The distance.

**Returns**

- `Optional[float]`: Seconds; None when it was shorter.

## figures

```python
figures(points: list[Point], said: dict[str, float]) -> dict[str, Any]
```

What a workout comes to.

**Arguments**

- `points` (`list[Point]`): In order.
- `said` (`dict[str, float]`): The watch's own sums.

**Returns**

- `dict[str, Any]`: ``km``, ``minutes``, ``moving`` (minutes), ``climb`` (m), ``pulse``, ``top_pulse``, ``kcal``, ``best`` (seconds for 1, 5 and 10 km) and ``drift`` (how much the pulse rose against the speed, in percent).

## clock

```python
clock(s: float) -> str
```

Seconds as people read them.

**Arguments**

- `s` (`float`): Seconds.

**Returns**

- `str`: Such as 5:42 or 1:02:09.

## import_workout

```python
import_workout(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

A run, ride or walk from a GPX, TCX or FIT file, with its fastest stretches, put into your training log.

Say, for example: "import my run from morning.gpx".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): "import my run from morning.gpx".
- `m` (`dict`): ``l`` takes the newest file.

**Returns**

- `tuple[str, dict]`: What it came to.
