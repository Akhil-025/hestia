# modules/apollo/life_skills.py

[Source](../../../../modules/apollo/life_skills.py) · [Index](../../README.md)

Your days: caffeine and bedtime, what comes before a headache, the cycle, what your food lacks, how your whole body is doing, and
a report a doctor can read in two minutes.

## caffeine_left

```python
caffeine_left(now: datetime, days: int=2) -> tuple[float, float]
```

Caffeine still in the blood, and what was drunk today.

**Arguments**

- `now` (`datetime`): The time.
- `days` (`int`): How far back to count. Defaults to ``2``.

**Returns**

- `tuple[float, float]`: mg left, mg today.

## caffeine

```python
caffeine(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep what you drink, and work out how much caffeine is left at bedtime.

Say, for example: "I had 2 coffees at 4 pm".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` a drink, ``n`` how many, ``t`` when; ``q`` a time to ask for; ``ask`` whether you still may; ``i`` what is in one.

**Returns**

- `tuple[str, dict]`: The figures.

## _clock

```python
_clock(t: str, now: datetime) -> datetime
```

A time of day.

**Arguments**

- `t` (`str`): "4 pm" or "16:30".
- `now` (`datetime`): For the day.

**Returns**

- `datetime`: Today at that time.

**Raises**

- `ValueError`: When it isn't a time.

## _bedtime

```python
_bedtime(ap: Any) -> Optional[datetime]
```

When you want to be in bed, if you said so.

**Arguments**

- `ap` (`Any`): Apollo.

**Returns**

- `Optional[datetime]`: Today at that time.

## bedtime

```python
bedtime(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

When to go to bed for the morning you need, how to shift your rhythm, and whether a nap helps.

Say, for example: "when should I go to bed to wake up at 6:30".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` when to wake, ``s`` the bedtime you want, ``nap``.

**Returns**

- `tuple[str, dict]`: The times.

## triggers

```python
triggers(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Compare the days of a pain, and the days before, with your other days: sleep, water, steps, caffeine, weekday.

Say, for example: "what triggers my headaches".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the pain.

**Returns**

- `tuple[str, dict]`: What differs.

**Raises**

- `ValueError`: With too few entries.

## cycle

```python
cycle(ap: Any, text: str, m: dict) -> Any
```

Note the first day of a period and foresee the next; says when a cycle should be looked at. Kept encrypted, only here.

Say, for example: "my period started today".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` the first day, or a question.

**Returns**

- `Any`: The dates.

**Raises**

- `ValueError`: When nothing is noted.

## nutrient_gaps

```python
nutrient_gaps(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Protein, fibre, iron and calcium of your logged days against the Indian recommendations, and foods that close the gap.

Say, for example: "which nutrients am I missing".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` one of them. Optional.

**Returns**

- `tuple[str, dict]`: Each as a share.

**Raises**

- `ValueError`: With fewer than three logged days.

## overview

```python
overview(ap: Any) -> list[dict]
```

Every area of health with a mark.

**Arguments**

- `ap` (`Any`): Apollo.

**Returns**

- `list[dict]`: ``area``, ``mark`` (0 fine, 1 watch, 2 act, None unknown), ``say`` and ``do``.

## health_check

```python
health_check(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Every area at a glance, the most urgent first, with the one step that helps most.

Say, for example: "how is my health".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The overview.

## chart

```python
chart(points: list[tuple[date, float]], unit: str, band: Optional[tuple[float, float]]=None, second: Optional[list[tuple[date, float]]]=None) -> str
```

A small line chart as SVG.

**Arguments**

- `points` (`list[tuple[date, float]]`): Days and values.
- `unit` (`str`): For the labels.
- `band` (`Optional[tuple[float, float]]`): The range to shade. Optional.
- `second` (`Optional[list[tuple[date, float]]]`): A second line in the same unit, such as the lower blood pressure. Optional.

**Returns**

- `str`: The SVG, or "" with fewer than two points.

## health_report

```python
health_report(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

A page for your doctor: who you are, medicines, allergies, vital signs with charts, laboratory values, pain and sleep.

Say, for example: "make a health report for my doctor".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the reason. Optional.

**Returns**

- `tuple[str, dict]`: Where the report is.

**Raises**

- `ValueError`: When there is nothing to report.
