# modules/chronos/api_skills.py

[Source](../../../../modules/chronos/api_skills.py) · [Index](../../README.md)

What happens in the sky and on the ground, from free public services: earthquakes, disaster warnings, rocket launches, the space
station, solar storms, what happened on this day, and whether several weather forecasts agree.

## _spot

```python
_spot(ch: Any, place: str) -> tuple[str, float, float]
```

Where a place is; yours when none is named.

**Arguments**

- `ch` (`Any`): Chronos.
- `place` (`str`): The name, or "".

**Returns**

- `tuple[str, float, float]`: Its name, latitude and longitude.

## distance_km

```python
distance_km(a: tuple[float, float], b: tuple[float, float]) -> float
```

How far two points on the earth are apart.

**Arguments**

- `a` (`tuple[float, float]`): Latitude and longitude.
- `b` (`tuple[float, float]`): Latitude and longitude.

**Returns**

- `float`: Kilometres.

## _local

```python
_local(ch: Any, t: datetime, short: bool=False) -> str
```

A moment in your own time.

**Arguments**

- `ch` (`Any`): Chronos, for the time zone.
- `t` (`datetime`): The moment.
- `short` (`bool`): Only the time of day. Defaults to ``False``.

**Returns**

- `str`: Such as "Sun 27 Dec 14:05".

## earthquakes

```python
earthquakes(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Earthquakes of the last week near a place, or the strongest in the world.

Say, for example: "any earthquakes near Delhi".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the place.

**Returns**

- `tuple[str, dict]`: The list.

## disasters

```python
disasters(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Warnings of the UN and EU disaster system, the nearest first when you name a place.

Say, for example: "any disaster alerts".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` or ``p2`` is the place.

**Returns**

- `tuple[str, dict]`: The warnings.

## on_this_day

```python
on_this_day(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Events of this date in earlier years, from Wikipedia.

Say, for example: "what happened on this day".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` is another date.

**Returns**

- `tuple[str, dict]`: Five events.

**Raises**

- `ValueError`: When the date can't be read.

## space

```python
space(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Launches, the space station, solar storms, asteroids and NASA's picture of the day.

Say, for example: "when is the next rocket launch".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): Which of them.

**Returns**

- `tuple[str, dict]`: The answer.

**Raises**

- `ValueError`: When there is nothing to tell.

## _norway

```python
_norway(lat: float, lon: float, day: date, tz: Any) -> Optional[dict]
```

The forecast of MET Norway for a day.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Your time zone.

**Returns**

- `Optional[dict]`: ``high``, ``low``, ``mm``; None when the day is too far away.

## _openweather

```python
_openweather(lat: float, lon: float, day: date, tz: Any) -> Optional[dict]
```

The forecast of OpenWeather for a day.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Your time zone.

**Returns**

- `Optional[dict]`: The day, or None.

## _forecasts

```python
_forecasts(lat: float, lon: float, day: date, tz: Any) -> list[tuple[str, Callable[[], Optional[dict]]]]
```

Every weather service and how to ask it for one day.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Your time zone.

**Returns**

- `list[tuple[str, Callable[[], Optional[dict]]]]`: Service and question.

## forecasts_agree

```python
forecasts_agree(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Asks every weather service there is a key for and says how far they are apart.

Say, for example: "do the forecasts agree for Pune tomorrow".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the place, ``d`` the day.

**Returns**

- `tuple[str, dict]`: The comparison.

**Raises**

- `ValueError`: When fewer than two answer.

## air_station

```python
air_station(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

What the nearest official station measures, not a model.

Say, for example: "what does the air station in Pune say".

**Arguments**

- `ch` (`Any`): Chronos.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the place.

**Returns**

- `tuple[str, dict]`: The reading.

**Raises**

- `ValueError`: When there is no reading.
