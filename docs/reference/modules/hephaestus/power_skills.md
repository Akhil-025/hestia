# modules/hephaestus/power_skills.py

[Source](../../../../modules/hephaestus/power_skills.py) · [Index](../../README.md)

Heat and power: engine and refrigeration cycles with real fluids, moist air, heat exchangers, battery packs and the flight time
of drones, on batteries or a fuel cell.

## _props

```python
_props() -> Any
```

CoolProp's property function.

**Returns**

- `Any`: ``PropsSI``.

**Raises**

- `ValueError`: When the package is missing.

## _bar

```python
_bar(text: str, *words: str) -> list[float]
```

Pressures in a request.

**Arguments**

- `text` (`str`): The request.
- `*words` (`str`): Words after which one stands. Optional.

**Returns**

- `list[float]`: In pascal.

## _deg

```python
_deg(text: str) -> list[float]
```

Temperatures in a request.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `list[float]`: In kelvin.

## efficiency

```python
efficiency(text: str, part: str, default: float) -> float
```

The efficiency of a machine in a request: one named for that part, else one for all, never a temperature or a pressure ratio.

**Arguments**

- `text` (`str`): The request.
- `part` (`str`): Regular expression for the part, such as ``turbine``.
- `default` (`float`): What to take when none is given.

**Returns**

- `float`: From just above 0 to 1.

**Raises**

- `ValueError`: When it is above 100%.

## cycle

```python
cycle(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Work, heat and efficiency of a power or refrigeration cycle.

Say, for example: "rankine cycle 80 bar 500 C condenser 0.1 bar".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "rankine cycle 80 bar 500 C condenser 0.1 bar".
- `m` (`dict`): ``k`` is the cycle.

**Returns**

- `tuple[str, dict]`: Its states and figures.

**Raises**

- `ValueError`: When a value is missing or impossible.

## moist_air

```python
moist_air(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything a psychrometric chart shows, for one state or from one to another.

Say, for example: "moist air 30 C 60%".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "moist air 30 C 60% to 15 C 90%".
- `m` (`dict`): The state.

**Returns**

- `tuple[str, dict]`: The figures.

**Raises**

- `ValueError`: When temperature or humidity is missing.

## heat_exchanger

```python
heat_exchanger(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The area a heat exchanger needs, in counterflow and in parallel flow.

Say, for example: "heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800".
- `m` (`dict`): The numbers.

**Returns**

- `tuple[str, dict]`: Heat, temperatures and areas.

**Raises**

- `ValueError`: When a value is missing or the temperatures cross.

## battery_pack

```python
battery_pack(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Cells in series and parallel for a voltage, a capacity and a current.

Say, for example: "battery pack for 48 V 20 Ah 40 A".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "battery pack for 48 V 20 Ah 40 A with 3.6 V 3.5 Ah 10 A 48 g cells".
- `m` (`dict`): The numbers.

**Returns**

- `tuple[str, dict]`: The arrangement and its figures.

**Raises**

- `ValueError`: When voltage or capacity is missing.

## drone

```python
drone(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Hover power and flight time of a multirotor, and the battery that flies longest; also with a fuel cell.

Say, for example: "size a drone 5 kg with 4 props 15 inch and a 444 Wh battery".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "drone 5 kg with 4 props 15 inch and a 444 Wh battery".
- `m` (`dict`): The numbers.

**Returns**

- `tuple[str, dict]`: Power, time and the picture.

**Raises**

- `ValueError`: When mass or propellers are missing.
