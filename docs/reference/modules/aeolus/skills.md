# modules/aeolus/skills.py

[Source](../../../../modules/aeolus/skills.py) · [Index](../../README.md)

Aeolus's deeper care of the house: trying an automation on the days that have already happened before you add it, how
long a room really takes to cool or warm, learned from its own sensors, and where the electricity goes that nobody
uses. None of them switches anything.

## _need

```python
_need(ae: Any) -> list
```

The devices.

**Arguments**

- `ae` (`Any`): Aeolus.

**Returns**

- `list`: The devices in the house in use.

**Raises**

- `ValueError`: If no house is connected.

## replay

```python
replay(ae: Any, spec: dict, devices: list, since: float, now: datetime) -> tuple[list[datetime], list[datetime]]
```

Run an automation's trigger over recorded history.

**Arguments**

- `ae` (`Any`): Aeolus.
- `spec` (`dict`): The parsed automation.
- `devices` (`list`): The devices now.
- `since` (`float`): From.
- `now` (`datetime`): Until.

**Returns**

- `tuple[list[datetime], list[datetime]]`: When it would have run, and when it was triggered but a condition stopped it.

## simulate

```python
simulate(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

When an automation would have run over the last two weeks.

Say, for example: "simulate automation: when motion is detected in the hall, turn on the hall
light, only after 7 pm".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``a``, the automation in words.

**Returns**

- `tuple[str, dict]`: How often and when, and what looks wrong.

## thermal

```python
thermal(times: np.ndarray, temp: np.ndarray, on: np.ndarray, outside: Optional[np.ndarray]) -> Optional[dict]
```

Fit a room: it drifts towards the outside (or its own resting) temperature, and the machine pulls it.

**Arguments**

- `times` (`np.ndarray`): Seconds.
- `temp` (`np.ndarray`): Room temperature.
- `on` (`np.ndarray`): Whether the machine ran, 0 or 1.
- `outside` (`Optional[np.ndarray]`): Outdoor temperature at the same times. Optional.

**Returns**

- `Optional[dict]`: ``leak`` (share of the difference lost each hour), ``rest`` (offset or resting temperature), ``pull`` (degrees an hour),
- ``fit`` (0 to 1); None when the data can't show it.

## minutes_to

```python
minutes_to(model: dict, start: float, target: float, outside: float) -> tuple[Optional[float], float]
```

How long the machine needs.

**Arguments**

- `model` (`dict`): From ``thermal``.
- `start` (`float`): Temperature now.
- `target` (`float`): Temperature wanted.
- `outside` (`float`): Outdoor temperature, or 0 when the model has none.

**Returns**

- `tuple[Optional[float], float]`: Minutes, or None if it never gets there, and the temperature it would settle at.

## preheat

```python
preheat(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

How long a room takes to reach a temperature, learned from its own history.

Say, for example: "how long does the bedroom take to cool to 24".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): ``r`` the room, ``t`` the temperature, ``by`` a time.

**Returns**

- `tuple[str, dict]`: The time it needs and when to start.

## energy_saver

```python
energy_saver(ae: Any, text: str, m: dict) -> tuple[str, dict]
```

What runs all the time, what costs most, and what this month will come to.

Say, for example: "where am I wasting electricity".

**Arguments**

- `ae` (`Any`): Aeolus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Savings, largest first.
