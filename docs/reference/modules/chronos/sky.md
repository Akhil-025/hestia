# modules/chronos/sky.py

[Source](../../../../modules/chronos/sky.py) · [Index](../../README.md)

Air quality, sunrise and sunset, daylight and UV, from Open-Meteo (free, no key).

Air: the current PM2.5 and PM10 are put on India's CPCB scale (Good ... Severe) as well as the US AQI. CPCB bands are
defined on 24-hour averages, so a reading from the last hour is labelled as an indication, not the official index.

## india_band

```python
india_band(pm25: Optional[float], pm10: Optional[float]) -> Optional[str]
```

The worse of the PM2.5 and PM10 CPCB categories.

**Arguments**

- `pm25` (`Optional[float]`): Fine dust up to 2.5 micrometres, in micrograms per cubic metre.
- `pm10` (`Optional[float]`): Fine dust up to 10 micrometres, in micrograms per cubic metre.

**Returns**

- `Optional[str]`: The worse of the PM2.5 and PM10 CPCB categories.

## us_band

```python
us_band(aqi: Optional[float]) -> Optional[str]
```

Name an air quality index on the American scale.

**Arguments**

- `aqi` (`Optional[float]`): The air quality index; None when it is unknown.

**Returns**

- `Optional[str]`: An air quality index on the American scale. None if ``aqi is None``.

## fetch_air

```python
fetch_air(lat: float, lon: float, tz: str, http: Callable=None) -> dict
```

Fetch the air quality of a place.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `tz` (`str`): Time zone to use.
- `http` (`Callable`): Fetches an address; for tests. Optional.

**Returns**

- `dict`: The air quality of a place.

## describe_air

```python
describe_air(data: dict, place: str, now: datetime, in_india: bool=True) -> tuple[str, dict]
```

Say how the air is and whom it bothers.

**Arguments**

- `data` (`dict`): Input data.
- `place` (`str`): The name of the place.
- `now` (`datetime`): Current time (injectable for tests).
- `in_india` (`bool`): Whether to use the Indian scale for air quality. Defaults to ``True``.

**Returns**

- `tuple[str, dict]`: The text.

## fetch_sun

```python
fetch_sun(lat: float, lon: float, tz: str, http: Callable=None) -> dict
```

Fetch sunrise, sunset and UV of a place.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `tz` (`str`): Time zone to use.
- `http` (`Callable`): Fetches an address; for tests. Optional.

**Returns**

- `dict`: A dictionary with the details.

## _uv_word

```python
_uv_word(uv: float) -> str
```

Say what a UV index means for you.

**Arguments**

- `uv` (`float`): The UV index.

**Returns**

- `str`: The finished text.

## describe_sun

```python
describe_sun(data: dict, place: str, now: datetime) -> tuple[str, dict]
```

Say when the sun rises and sets, and how strong it gets.

**Arguments**

- `data` (`dict`): Input data.
- `place` (`str`): The name of the place.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `tuple[str, dict]`: The text.

## _hm

```python
_hm(dt: datetime) -> str
```

'6:05 AM' on every platform (Windows strftime has no dash flag).

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: The text.

## _h

```python
_h(dt: datetime) -> str
```

Write a full hour.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: A full hour.

## _mins

```python
_mins(td: timedelta) -> str
```

Write a length of time as hours and minutes.

**Arguments**

- `td` (`timedelta`): The length of time.

**Returns**

- `str`: A length of time as hours and minutes.
