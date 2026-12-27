# modules/aeolus/analytics.py

[Source](../../../../modules/aeolus/analytics.py) · [Index](../../README.md)

Works things out from what the house recorded: electricity and water used, cost, busy hours, habits worth automating,
unusual use, and devices that look like they need attention. Arithmetic only; no language model.

## day_start

```python
day_start(days_ago: int=0, now: Optional[datetime]=None) -> float
```

Midnight of a day.

**Arguments**

- `days_ago` (`int`): 0 for today. Defaults to ``0``.
- `now` (`Optional[datetime]`): The time. Optional.

**Returns**

- `float`: Seconds since 1970.

## grown

```python
grown(points: list[tuple[float, float]]) -> float
```

How much a counter rose. A counter that went back to zero starts again from there.

**Arguments**

- `points` (`list[tuple[float, float]]`): Time and reading, oldest first.

**Returns**

- `float`: The rise.

## integral

```python
integral(points: list[tuple[float, float]], longest: float=1800.0) -> float
```

Energy from power readings. Gaps longer than *longest* count only that long, so an outage isn't filled in.

**Arguments**

- `points` (`list[tuple[float, float]]`): Time and watts, oldest first.
- `longest` (`float`): Seconds. Defaults to ``1800.0``.

**Returns**

- `float`: Kilowatt-hours.

## Meters

```python
class Meters
```

Electricity and water, from the best source each device offers.

### Meters.__init__

```python
__init__(store: HomeStore, home: str, devices: list[Device]) -> None
```

Look at one property.

**Arguments**

- `store` (`HomeStore`): The records.
- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices now.

### Meters.role

```python
role(what: str) -> Optional[Device]
```

The sensor that measures the whole house, solar, a battery, water or a tank.

**Arguments**

- `what` (`str`): ``electricity``, ``solar``, ``battery``, ``water`` or ``tank``.

**Returns**

- `Optional[Device]`: The one you chose, else the one whose name says so.

### Meters._span

```python
_span(d: Device, since: float, until: float) -> list[tuple[float, float]]
```

Readings in a period, with the last one before it so the first hour counts.

**Arguments**

- `d` (`Device`): The device.
- `since` (`float`): From.
- `until` (`float`): Up to this time.

**Returns**

- `list[tuple[float, float]]`: The readings.

### Meters.used

```python
used(d: Device, since: float, until: float=1000000000000.0) -> Optional[float]
```

What one sensor or device used.

**Arguments**

- `d` (`Device`): The sensor, or a device you added with its wattage.
- `since` (`float`): From.
- `until` (`float`): Up to this time. Defaults to ``1000000000000.0``.

**Returns**

- `Optional[float]`: kWh or litres, or None without enough readings.

### Meters.on_hours

```python
on_hours(d: Device, since: float, until: float=1000000000000.0) -> float
```

How long a device was on.

**Arguments**

- `d` (`Device`): The device.
- `since` (`float`): From.
- `until` (`float`): Up to this time. Defaults to ``1000000000000.0``.

**Returns**

- `float`: How long a device was on.

### Meters.consumers

```python
consumers() -> list[tuple[str, str, Device]]
```

The devices whose electricity can be measured, one source each.

**Returns**

- `list[tuple[str, str, Device]]`: Name, room and the sensor to read.

### Meters.hourly

```python
hourly(d: Device, since: float) -> dict[int, float]
```

Average use in each hour of the day.

**Arguments**

- `d` (`Device`): The sensor.
- `since` (`float`): From.

**Returns**

- `dict[int, float]`: Hour -> kWh or litres a day.

## cost

```python
cost(kwh: float, tariff: Any) -> Optional[float]
```

What electricity costs.

**Arguments**

- `kwh` (`float`): Units used in the billing period.
- `tariff` (`Any`): A price per unit, or slabs as ``[[up_to, price], ...]`` with None for the last limit.

**Returns**

- `Optional[float]`: The cost, or None without a tariff.

## habits

```python
habits(store: HomeStore, home: str, devices: list[Device], now: Optional[datetime]=None) -> list[dict]
```

Things you switch at about the same time most days, which an automation could do.

**Arguments**

- `store` (`HomeStore`): The records.
- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices.
- `now` (`Optional[datetime]`): The time. Optional.

**Returns**

- `list[dict]`: ``device``, ``do``, ``at``, ``days`` and ``seen``, most regular first.

## unusual

```python
unusual(meters: Meters, d: Device, what: str, now: Optional[datetime]=None) -> Optional[str]
```

Whether today's use so far is far above the same part of earlier days.

**Arguments**

- `meters` (`Meters`): The property's meters.
- `d` (`Device`): The sensor.
- `what` (`str`): Its name in the message.
- `now` (`Optional[datetime]`): The time. Optional.

**Returns**

- `Optional[str]`: The finding, or None. Needs seven earlier days.

## night_flow

```python
night_flow(meters: Meters, d: Device, now: Optional[datetime]=None) -> Optional[str]
```

Whether water ran through every hour of last night, which usually means a leak.

**Arguments**

- `meters` (`Meters`): The property's meters.
- `d` (`Device`): The water meter.
- `now` (`Optional[datetime]`): The time. Optional.

**Returns**

- `Optional[str]`: The finding, or None.

## failing

```python
failing(store: HomeStore, home: str, devices: list[Device], now: Optional[datetime]=None) -> list[str]
```

Devices that look like they need attention soon.

**Arguments**

- `store` (`HomeStore`): The records.
- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices.
- `now` (`Optional[datetime]`): The time. Optional.

**Returns**

- `list[str]`: One line per device.
