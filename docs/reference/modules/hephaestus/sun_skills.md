# modules/hephaestus/sun_skills.py

[Source](../../../../modules/hephaestus/sun_skills.py) · [Index](../../README.md)

What a photovoltaic system gives in a year at some place, also with panels that take light on both sides. The weather is a typical year
from PVGIS, made from twenty years of satellite pictures; without the internet a cloudless year stands in as an upper limit.

## _pvlib

```python
_pvlib() -> Any
```

The library for photovoltaics.

**Returns**

- `Any`: ``pvlib``.

**Raises**

- `ValueError`: When it is missing.

## typical_year

```python
typical_year(lat: float, lon: float) -> Any
```

A typical year of sun and temperature from PVGIS.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.

**Returns**

- `Any`: A table by the hour (UTC, 1990 as its year) with ``ghi``, ``dni``, ``dhi``, ``temp_air`` and ``wind_speed``.

**Raises**

- `ValueError`: When the service can't say.

## clear_year

```python
clear_year(lat: float, lon: float) -> Any
```

A year without one cloud, worked out here.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.

**Returns**

- `Any`: As ``typical_year``, with 25 °C and a light wind all year.

## yearly

```python
yearly(t: Any, lat: float, lon: float, kwp: float, tilt: float, facing: float, *, bifacial: bool=False, albedo: float=0.2, gcr: float=0.4, height: float=1.0, back: float=0.75, losses: float=0.14, loss_per_k: float=-0.0035) -> dict
```

What a system gives, by the hour and the month.

**Arguments**

- `t` (`Any`): From ``typical_year`` or ``clear_year``.
- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `kwp` (`float`): Size in kWp.
- `tilt` (`float`): Degrees from flat.
- `facing` (`float`): Degrees from north; 180 is south.
- `bifacial` (`bool`): Whether the back takes light as well. Defaults to ``False``.
- `albedo` (`float`): Share of light the ground gives back. Defaults to ``0.2``.
- `gcr` (`float`): Panel length over the distance between rows. Defaults to ``0.4``.
- `height` (`float`): Height of the middle of the panel over the ground, in panel lengths. Defaults to ``1.0``.
- `back` (`float`): How well the back works against the front. Defaults to ``0.75``.
- `losses` (`float`): Dirt, wiring, mismatch and the like. Defaults to ``0.14``.
- `loss_per_k` (`float`): Change of power for each kelvin above 25 °C. Defaults to ``-0.0035``.

**Returns**

- `dict`: ``months`` (kWh), ``year`` (kWh), ``front`` and ``rear`` (kWh/m²), ``gain`` (share that the back adds to the light) and ``share`` (of the hours at full power).

## best_tilt

```python
best_tilt(t: Any, lat: float, lon: float, **more: float) -> tuple[float, float]
```

The fixed slope that gives the most in a year, facing the equator.

**Arguments**

- `t` (`Any`): A year of weather.
- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `**more` (`float`): As for ``yearly``. Optional.

**Returns**

- `tuple[float, float]`: Degrees, and kWh for each kWp.

## solar_year

```python
solar_year(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A year of solar power at a place, month by month, for ordinary or two-sided panels, with the best slope.

Say, for example: "solar panel output in Pune 5 kW tilt 20".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "bifacial pv output in Jaisalmer 10 kW tilt 25 on sand".
- `m` (`dict`): Nothing more.

**Returns**

- `tuple[str, dict]`: The yield.

**Raises**

- `ValueError`: When the place is missing.
