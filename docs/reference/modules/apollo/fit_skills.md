# modules/apollo/fit_skills.py

[Source](../../../../modules/apollo/fit_skills.py) · [Index](../../README.md)

Strength and running in figures, whether to train outside and when, and what your body wins back after the last cigarette.

## one_rep

```python
one_rep(kg: float, reps: int) -> float
```

The weight you could lift once (mean of Epley and Brzycki).

**Arguments**

- `kg` (`float`): The weight.
- `reps` (`int`): How often.

**Returns**

- `float`: kg; beyond 12 repetitions it is a guess.

## _lift

```python
_lift(words: str) -> str
```

The lift some words name.

**Arguments**

- `words` (`str`): Such as "bench pressed".

**Returns**

- `str`: Its name, or "".

## strength_log

```python
strength_log(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a lift with weight, sets and repetitions; it names records and what to load next time.

Say, for example: "bench press 60 kg 3x8".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``l`` the lift, ``kg``, ``s`` sets, ``r`` repetitions.

**Returns**

- `tuple[str, dict]`: What was kept.

**Raises**

- `ValueError`: When the figures can't be right.

## strength_progress

```python
strength_progress(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How your lifts grow, with records, and against your body weight.

Say, for example: "show my strength progress".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``l`` one lift. Optional.

**Returns**

- `tuple[str, dict]`: The course.

**Raises**

- `ValueError`: When none is kept.

## _km

```python
_km(t: str) -> float
```

A distance.

**Arguments**

- `t` (`str`): Such as "10k" or "half marathon".

**Returns**

- `float`: Kilometres.

## _secs

```python
_secs(t: str) -> float
```

A time.

**Arguments**

- `t` (`str`): "25:00", "1:45:30" or "25 minutes".

**Returns**

- `float`: Seconds.

## clock

```python
clock(s: float) -> str
```

Seconds as a runner writes them.

**Arguments**

- `s` (`float`): The time.

**Returns**

- `str`: "25:00" or "1:45:30".

## race_time

```python
race_time(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What a race over one distance says about others (Riegel), and the paces to train at.

Say, for example: "predict my 10k from 5 km in 25:00".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` and ``t`` what you ran, ``g`` the distance you want.

**Returns**

- `tuple[str, dict]`: Times and paces.

**Raises**

- `ValueError`: When no one runs that fast, or that slowly.

## _hour

```python
_hour(h: dict) -> tuple[float, list[str]]
```

How good an hour is for sport outside.

**Arguments**

- `h` (`dict`): ``feels``, ``pm25``, ``uv``, ``rain`` (%), ``wind`` (km/h).

**Returns**

- `tuple[float, list[str]]`: 0 to 10, and what speaks against it.

## outside

```python
outside(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

The best hours for sport outside: heat, fine dust, sun, rain and wind hour by hour, and what your health adds.

Say, for example: "when is the best time to run in Pune".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` the place. Optional.

**Returns**

- `tuple[str, dict]`: The hours.

**Raises**

- `ValueError`: When the place isn't known or the forecast is missing.

## quit_smoking

```python
quit_smoking(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Days without tobacco, what the body has won back, money saved, and help with a craving.

Say, for example: "I quit smoking today".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` since when, ``n`` how many a day, ``c`` the price of one; ``x`` after a cigarette; ``h`` or ``k`` for help.

**Returns**

- `tuple[str, dict]`: The state.

**Raises**

- `ValueError`: When no day is noted.
