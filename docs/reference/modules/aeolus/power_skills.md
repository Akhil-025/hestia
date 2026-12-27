# modules/aeolus/power_skills.py

[Source](../../../../modules/aeolus/power_skills.py) · [Index](../../README.md)

Plans for the house: how much the solar panels will give, when to charge a battery or run a machine, how to cool a room at
the lowest cost, which machine drew what from the total, machines that behave oddly, a map of the house, and what to do
about the air. These are plans and readings; nothing here switches a device.

## _need

```python
_need(ae: Any) -> list
```

The devices of the connected house.

**Arguments**

- `ae` (`Any`): Aeolus.

**Returns**

- `list`: The devices.

## place

```python
place(ae: Any) -> tuple[float, float]
```

Where the house is.

**Arguments**

- `ae` (`Any`): Aeolus.

**Returns**

- `tuple[float, float]`: Latitude and longitude.

**Raises**

- `ValueError`: When it isn't known.

## ahead

```python
ahead(lat: float, lon: float, what: str) -> dict[str, list]
```

The hourly weather for today and tomorrow, from Open-Meteo.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `what` (`str`): The values, with commas.

**Returns**

- `dict[str, list]`: ``time`` and each value.

**Raises**

- `ValueError`: When it can't be reached.

## sun

```python
sun(lat: float, lon: float, at: datetime) -> tuple[float, float]
```

Height and direction of the sun (within about half a degree).

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `at` (`datetime`): The moment, in universal time.

**Returns**

- `tuple[float, float]`: Degrees above the horizon, and from north through east.

## panels

```python
panels(lat: float, lon: float, utc: list[datetime], direct: list[float], diffuse: list[float], temp: list[float], kwp: float, tilt: float, face: float) -> list[float]
```

What panels give in each hour.

**Arguments**

- `lat` (`float`): Latitude.
- `lon` (`float`): Longitude.
- `utc` (`list[datetime]`): The middle of each hour, universal time.
- `direct` (`list[float]`): Direct normal irradiance, W/m².
- `diffuse` (`list[float]`): Diffuse irradiance, W/m².
- `temp` (`list[float]`): Air temperature.
- `kwp` (`float`): Peak power.
- `tilt` (`float`): Degrees from flat.
- `face` (`float`): Direction, 180 for south.

**Returns**

- `list[float]`: Kilowatt-hours.

## solar_hours

```python
solar_hours(ae: Any) -> tuple[list[datetime], list[float], str]
```

The expected solar output for today and tomorrow, hour by hour.

**Arguments**

- `ae` (`Any`): Aeolus.

**Returns**

- `tuple[list[datetime], list[float], str]`: Hours, kWh, and what the estimate rests on.

**Raises**

- `ValueError`: Without the size of the system.

## solar_forecast

```python
solar_forecast(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

What the solar panels will give today and tomorrow.

Say, for example: "how much will my solar panels make tomorrow".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The forecast with the best hours.

## prices

```python
prices(ae: Any, hours: list[datetime]) -> list[float]
```

The price of a unit in each hour.

**Arguments**

- `ae` (`Any`): Aeolus.
- `hours` (`list[datetime]`): The hours in question.

**Returns**

- `list[float]`: Prices; the same for every hour unless ``aeolus.time_tariff`` gives times.

## usual

```python
usual(ae: Any, hours: list[datetime]) -> Optional[list[float]]
```

What the house usually uses in each hour.

**Arguments**

- `ae` (`Any`): Aeolus.
- `hours` (`list[datetime]`): The hours in question.

**Returns**

- `Optional[list[float]]`: kWh; None without a meter.

## battery

```python
battery(load: list[float], solar: list[float], price: list[float], size: float, power: float, start: float, sell: float=0.0, keep: float=0.1, loss: float=0.1) -> dict
```

The cheapest way to use a battery, by linear programming.

**Arguments**

- `load` (`list[float]`): kWh used in each hour.
- `solar` (`list[float]`): kWh from the panels.
- `price` (`list[float]`): Price of a unit from the grid.
- `size` (`float`): Capacity in kWh.
- `power` (`float`): Largest charging and discharging power in kW.
- `start` (`float`): Charge now, 0 to 1.
- `sell` (`float`): What the grid pays for a unit. Defaults to ``0.0``.
- `keep` (`float`): Share kept as reserve. Defaults to ``0.1``.
- `loss` (`float`): Lost over charge and discharge together. Defaults to ``0.1``.

**Returns**

- `dict`: ``charge``, ``give``, ``level``, ``cost`` and ``without`` (the cost with no battery).

**Raises**

- `ValueError`: When there is no such plan.

## battery_plan

```python
battery_plan(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

When to charge and use the house battery at the lowest cost.

Say, for example: "make a battery plan".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The plan for the next 24 hours.

**Raises**

- `ValueError`: Without a battery or usage.

## best_time

```python
best_time(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

The cheapest hours for a machine, from the prices and the sun.

Say, for example: "when should i run the washing machine".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` and ``by``.

**Returns**

- `tuple[str, dict]`: When to start.

**Raises**

- `ValueError`: When the time is too short.

## cooling

```python
cooling(model: dict, start: float, outside: list[float], want: list[Optional[float]], price: list[float], kw: float, band: float=0.7) -> dict
```

The cheapest hours to run an AC or heater, by linear programming on the learned room.

**Arguments**

- `model` (`dict`): From ``thermal``.
- `start` (`float`): Temperature now.
- `outside` (`list[float]`): Outdoor temperature in each hour.
- `want` (`list[Optional[float]]`): The temperature wanted in each hour, or None when nobody is there.
- `price` (`list[float]`): Price of a unit.
- `kw` (`float`): Power when running.
- `band` (`float`): Allowed difference. Defaults to ``0.7``.

**Returns**

- `dict`: ``on`` (share of each hour), ``temp``, ``cost`` and ``miss`` (largest shortfall).

## climate_plan

```python
climate_plan(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

When to run the AC so that a room is right when you are there, at the lowest cost.

Say, for example: "plan the cooling of the bedroom to 24 from 22:00 to 6:00".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``r``, ``t``, ``a`` and ``b``.

**Returns**

- `tuple[str, dict]`: When to run the AC so that a room is right when you are there, at the
  lowest cost.

## edges

```python
edges(points: list[tuple[float, float]], least: float=80.0) -> list[dict]
```

Machines seen in the total: jumps up paired with the matching jump down.

**Arguments**

- `points` (`list[tuple[float, float]]`): Seconds and watts, closely spaced.
- `least` (`float`): The smallest jump that counts. Defaults to ``80.0``.

**Returns**

- `list[dict]`: ``at``, ``watts`` and ``hours``.

## breakdown

```python
breakdown(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

Which machines ran, read out of the total power.

Say, for example: "break down my electricity use by appliance".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Groups of similar runs with a guess what they are.

**Raises**

- `ValueError`: Without a power meter that reports often.

## cycles

```python
cycles(points: list[tuple[float, float]], on: float) -> list[dict]
```

Single runs of one machine.

**Arguments**

- `points` (`list[tuple[float, float]]`): Seconds and watts.
- `on` (`float`): The power above which it runs.

**Returns**

- `list[dict]`: ``at``, ``hours``, ``kwh`` and ``peak``.

## appliance_health

```python
appliance_health(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

Machines that run longer, more often or stronger than they used to.

Say, for example: "are my appliances working properly".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, one machine.

**Returns**

- `tuple[str, dict]`: The findings.

**Raises**

- `ValueError`: Without measured machines.

## air_advice

```python
air_advice(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether to open a window or run a purifier, from the air inside and outside.

Say, for example: "should i open the window".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

**Raises**

- `ValueError`: When nothing measures the air.

## home_map

```python
home_map(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

The rooms with what is in them, what they measure now, and what is missing.

Say, for example: "show me a map of my house".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` and ``e``, two rooms that touch.

**Returns**

- `tuple[str, dict]`: The model of the house.
