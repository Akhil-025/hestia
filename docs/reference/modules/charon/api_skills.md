# modules/charon/api_skills.py

[Source](../../../../modules/charon/api_skills.py) · [Index](../../README.md)

On the way: PIN codes, aircraft in the air, flights on time, the drive with today's traffic, charging points and facts about countries.

## pin_code

```python
pin_code(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

The area of a PIN code, or the PIN code of a place.

Say, for example: "which area is 411058".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` is a code, ``p`` a place.

**Returns**

- `tuple[str, dict]`: Post offices.

**Raises**

- `ValueError`: When there is none.

## _callsign

```python
_callsign(said: str) -> tuple[str, str]
```

A flight number as printed and as used on the radio.

**Arguments**

- `said` (`str`): Such as "6e 2134".

**Returns**

- `tuple[str, str]`: Such as ("6E2134", "IGO2134").

## live_flight

```python
live_flight(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Where a flight is in the air now, and with a key whether it is on time.

Say, for example: "where is flight AI101".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` is the flight.

**Returns**

- `tuple[str, dict]`: Route, position and delay.

**Raises**

- `ValueError`: When nothing is known.

## _km

```python
_km(a: tuple[float, float], b: tuple[float, float]) -> float
```

The distance between two points on the earth.

**Arguments**

- `a` (`tuple[float, float]`): Latitude and longitude.
- `b` (`tuple[float, float]`): Latitude and longitude.

**Returns**

- `float`: Kilometres.

## _hours

```python
_hours(h: float) -> str
```

A length of time in words.

**Arguments**

- `h` (`float`): Hours.

**Returns**

- `str`: Such as "2 h 10 min".

## traffic

```python
traffic(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

The drive with the traffic there is now.

Say, for example: "how is the traffic from Pune to Mumbai".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` is the start, ``b`` the end.

**Returns**

- `tuple[str, dict]`: Distance, time and delay.

**Raises**

- `ValueError`: When the start isn't known.

## charging

```python
charging(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Charging points near a place.

Say, for example: "ev chargers near Lonavala".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the place.

**Returns**

- `tuple[str, dict]`: The points.

**Raises**

- `ValueError`: When the place isn't known or has none.

## country

```python
country(ch: Any, text: str, m: dict) -> tuple[str, dict]
```

Capital, currency, languages, neighbours and size of a country, from a file on this computer.

Say, for example: "facts about Bhutan" or "what is the capital of Mongolia".

**Arguments**

- `ch` (`Any`): Charon.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is the country.

**Returns**

- `tuple[str, dict]`: The facts.

**Raises**

- `ValueError`: When there is no such country.
