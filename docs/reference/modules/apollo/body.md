# modules/apollo/body.py

[Source](../../../../modules/apollo/body.py) · [Index](../../README.md)

What the newer health abilities share: who a figure belongs to, the health profile, vital signs with their limits, and the
formulas. Everything is kept in the medical file (``care_skills.file_``), encrypted when encryption at rest is on.

Limits are those of adults. Sources stand beside each table; nothing here is a diagnosis.

## owner

```python
owner(m: dict) -> str
```

Whose figure a sentence is about.

**Arguments**

- `m` (`dict`): ``who``. Optional.

**Returns**

- `str`: ``me`` or the name in lower case.

## whose

```python
whose(who: str, thing: str) -> str
```

A thing with its owner.

**Arguments**

- `who` (`str`): From ``owner``.
- `thing` (`str`): Such as "blood pressure".

**Returns**

- `str`: "Your blood pressure" or "Mom's blood pressure".

## Vital

```python
class Vital
```

One vital sign.

## keep

```python
keep(key: str, value: float, who: str=ME, *, low: Optional[float]=None, at: Optional[datetime]=None, when: str='', source: str='') -> int
```

Store a vital sign.

**Arguments**

- `key` (`str`): Of ``VITALS``.
- `value` (`float`): In its unit; the upper value for blood pressure.
- `who` (`str`): Whose. Defaults to yours.
- `low` (`Optional[float]`): The lower value for blood pressure. Optional.
- `at` (`Optional[datetime]`): When; now when omitted. Optional.
- `when` (`str`): ``fasting``, ``after a meal`` or ``bedtime`` for sugar. Defaults to ``''``.
- `source` (`str`): The device it came from. Defaults to ``''``.

**Returns**

- `int`: Its number.

## readings

```python
readings(key: str, who: str=ME, days: int=90, today: Optional[date]=None) -> list[dict]
```

Stored values of a vital sign, oldest first.

**Arguments**

- `key` (`str`): Of ``VITALS``.
- `who` (`str`): Whose. Defaults to yours.
- `days` (`int`): How far back. Defaults to ``90``.
- `today` (`Optional[date]`): The day it is. Optional.

**Returns**

- `list[dict]`: With ``value``, ``low``, ``day``, ``clock`` and ``when``.

## judge

```python
judge(key: str, r: dict) -> tuple[int, str]
```

What a single value means for an adult at rest.

Blood pressure: 2025 AHA/ACC and the Indian guidelines (140/90); sugar: ADA Standards of Care; oxygen: WHO; fever: usual clinical limits.

**Arguments**

- `key` (`str`): Of ``VITALS``.
- `r` (`dict`): ``value``, and ``low`` and ``when`` where they apply.

**Returns**

- `tuple[int, str]`: The level, and a sentence.

## profile

```python
profile(who: str=ME) -> dict
```

What is known about a body.

**Arguments**

- `who` (`str`): Whose. Defaults to yours.

**Returns**

- `dict`: Any of ``born`` (YYYY-MM-DD), ``sex`` (m or f), ``height`` (cm), ``blood``, ``smokes``, ``active``, ``parents`` and ``contacts``.

## age

```python
age(p: dict, today: Optional[date]=None) -> Optional[int]
```

Years of age.

**Arguments**

- `p` (`dict`): The profile.
- `today` (`Optional[date]`): The day it is. Optional.

**Returns**

- `Optional[int]`: The age, or None.

## need

```python
need(p: dict, *what: str) -> None
```

Say what is missing for a calculation.

**Arguments**

- `p` (`dict`): The profile.
- `*what` (`str`): Of ``born``, ``sex`` and ``height``.

**Raises**

- `ValueError`: When one is missing.

## bmi_band

```python
bmi_band(bmi: float) -> str
```

The Indian bands, which lie lower than the WHO's.

**Arguments**

- `bmi` (`float`): Weight by height squared.

**Returns**

- `str`: The Indian bands, which lie lower than the WHO's.

## bmr

```python
bmr(kg: float, cm: float, years: int, sex: str) -> float
```

Energy the body burns at rest (Mifflin-St Jeor).

**Arguments**

- `kg` (`float`): Weight.
- `cm` (`float`): Height.
- `years` (`int`): Age.
- `sex` (`str`): ``m`` or ``f``.

**Returns**

- `float`: kcal a day.

## body_fat

```python
body_fat(waist: float, neck: float, cm: float, sex: str, hip: float=0) -> float
```

Body fat from a measuring tape (US Navy, metric form).

**Arguments**

- `waist` (`float`): cm.
- `neck` (`float`): cm.
- `cm` (`float`): Height.
- `sex` (`str`): ``m`` or ``f``.
- `hip` (`float`): cm, for women. Defaults to ``0``.

**Returns**

- `float`: Percent.

## egfr

```python
egfr(creatinine: float, years: int, sex: str) -> float
```

Kidney filtration (CKD-EPI 2021, without race).

**Arguments**

- `creatinine` (`float`): mg/dL.
- `years` (`int`): Age.
- `sex` (`str`): ``m`` or ``f``.

**Returns**

- `float`: mL/min/1.73 m².

## heart_risk

```python
heart_risk(years: int, sex: str, bmi: float, systolic: float, treated: bool, smokes: bool, diabetes: bool) -> float
```

The chance of a heart attack, stroke or similar in ten years (Framingham 2008, the version without laboratory values).

**Arguments**

- `years` (`int`): Age, 30 to 74.
- `sex` (`str`): ``m`` or ``f``.
- `bmi` (`float`): Weight by height squared.
- `systolic` (`float`): Upper blood pressure.
- `treated` (`bool`): Whether it is under treatment.
- `smokes` (`bool`): Whether you smoke.
- `diabetes` (`bool`): Whether you have diabetes.

**Returns**

- `float`: Percent.

## diabetes_risk

```python
diabetes_risk(years: int, sex: str, waist: float, active: int, parents: int) -> int
```

The Indian Diabetes Risk Score (Madras Diabetes Research Foundation).

**Arguments**

- `years` (`int`): Age.
- `sex` (`str`): ``m`` or ``f``.
- `waist` (`float`): cm.
- `active` (`int`): 2 regular exercise and an active job, 1 one of them, 0 neither.
- `parents` (`int`): How many parents have diabetes.

**Returns**

- `int`: 0 to 100; 60 and more is high.

## number

```python
number(t: Any) -> float
```

A figure as typed.

**Arguments**

- `t` (`Any`): Such as "72.5".

**Returns**

- `float`: A figure as typed.
