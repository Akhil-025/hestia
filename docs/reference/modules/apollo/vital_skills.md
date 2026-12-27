# modules/apollo/vital_skills.py

[Source](../../../../modules/apollo/vital_skills.py) · [Index](../../README.md)

Vital signs for you and your family, your body in figures, heart zones, and whether your body is fighting something.

## key_of

```python
key_of(words: str) -> str
```

The vital sign some words name.

**Arguments**

- `words` (`str`): Such as "bp" or "resting pulse".

**Returns**

- `str`: Its key, or "".

## vital_log

```python
vital_log(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a vital sign, yours or a relative's, and say at once when it is far from normal.

Say, for example: "my blood pressure is 128 over 82".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` the sign, ``v`` and ``v2`` the figures, ``u`` a unit, ``t`` when it was measured, ``who`` whose.

**Returns**

- `tuple[str, dict]`: What was kept, and what it means.

**Raises**

- `ValueError`: When the figure can't be right.

## summary

```python
summary(key: str, who: str=ME, days: int=30) -> Optional[dict]
```

The mean of a vital sign now and before.

**Arguments**

- `key` (`str`): Of ``VITALS``.
- `who` (`str`): Whose. Defaults to yours.
- `days` (`int`): The stretch. Defaults to ``30``.

**Returns**

- `Optional[dict]`: ``n``, ``mean``, ``low``, ``before`` and ``rows``; None without values.

## vital_trend

```python
vital_trend(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How a vital sign has been: average, range, share within the limits, morning against evening.

Say, for example: "show my blood pressure".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` the sign or ``all``, ``who`` whose, ``n`` and ``span`` how far back.

**Returns**

- `tuple[str, dict]`: The course.

**Raises**

- `ValueError`: When nothing was measured.

## health_profile

```python
health_profile(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Age, sex, height, blood group and what risks depend on. Calculations and check-ups use it.

Say, for example: "my health profile: 24 years, male, 175 cm, O+, non-smoker".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` a list such as "24 years, male, 175 cm, O+, non-smoker"; or single facts.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

**Raises**

- `ValueError`: When nothing in it is understood.

## weight_of

```python
weight_of(ap: Any) -> Optional[float]
```

Your latest weight.

**Arguments**

- `ap` (`Any`): Apollo.

**Returns**

- `Optional[float]`: kg.

## body_numbers

```python
body_numbers(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

BMI by the Indian limits, waist to height, body fat, resting energy, daily energy, protein and water.

Say, for example: "what is my BMI".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The figures.

**Raises**

- `ValueError`: When the weight or the height is missing.

## heart_zones

```python
heart_zones(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Five training zones from your age and resting pulse, and an estimate of your fitness (VO2max).

Say, for example: "what are my heart rate zones".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` the metres of a 12-minute run. Optional.

**Returns**

- `tuple[str, dict]`: Five training zones from your age and resting pulse, and an estimate of
  your fitness (VO2max).

## signals

```python
signals(ap: Any, today: Optional[date]=None) -> list[dict]
```

Figures of the last two days that lie outside your own usual range.

**Arguments**

- `ap` (`Any`): Apollo.
- `today` (`Optional[date]`): The day it is. Optional.

**Returns**

- `list[dict]`: ``what``, ``now``, ``usual`` and ``bad`` (whether it points to strain).

## body_signals

```python
body_signals(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Compare the last two days with your own six weeks: pulse, variability, oxygen, breathing, sleep, steps, temperature.

Say, for example: "am I getting sick".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What stands out.

## watch

```python
watch(ap: Any, today: date) -> list[str]
```

What is worth saying unasked, once a day: figures that together point to an illness, and once a month what is due.

**Arguments**

- `ap` (`Any`): Apollo.
- `today` (`date`): The day.

**Returns**

- `list[str]`: Sentences.
