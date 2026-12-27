# modules/apollo/care_skills.py

[Source](../../../../modules/apollo/care_skills.py) · [Index](../../README.md)

Nutrition, sleep rhythm, a workout that fits today, movement at the desk, and your medical file: records, lab values,
medicines with their stock, and questions for the next visit. Everything medical is encrypted when encryption at rest is
on. It keeps and orders what you enter; it does not diagnose and never changes a dose.

## file_

```python
file_() -> Book
```

The medical file.

**Returns**

- `Book`: The store.

## eaten

```python
eaten(text: str) -> tuple[list[dict], list[str]]
```

Foods and amounts in a sentence.

**Arguments**

- `text` (`str`): Such as "2 chapatis, a bowl of dal and 100 g paneer".

**Returns**

- `tuple[list[dict], list[str]]`: ``food``, ``grams`` and nutrients; and the parts not recognised.

## nutrition

```python
nutrition(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Protein, carbohydrate, fat, fibre, calcium and iron of a meal, or of what you logged.

Say, for example: "how much protein is in 2 chapatis and a bowl of dal".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` a meal to look up, ``log`` a meal to keep.

**Returns**

- `tuple[str, dict]`: The figures.

**Raises**

- `ValueError`: When no food is recognised.

## sleep_rhythm

```python
sleep_rhythm(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How regular your sleep is, and what is missing.

Say, for example: "how regular is my sleep".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The reading.

**Raises**

- `ValueError`: With fewer than five nights.

## workout_now

```python
workout_now(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

A session that fits today: what you trained lately, what hurts, how you slept, your equipment and time.

Say, for example: "give me a 30 minute home workout".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` minutes, ``k`` kind, ``e`` equipment.

**Returns**

- `tuple[str, dict]`: The session.

## movement

```python
movement(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Reminders to get up, and a check of your desk.

Say, for example: "remind me to move every 45 minutes".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, minutes.

**Returns**

- `tuple[str, dict]`: A confirmation or the check list.

## nudge

```python
nudge(ap: Any, now: Optional[datetime]=None, idle: Optional[float]=None) -> str
```

What to remind you of now: getting up, or a medicine.

**Arguments**

- `ap` (`Any`): Apollo.
- `now` (`Optional[datetime]`): The time. Optional.
- `idle` (`Optional[float]`): Seconds since you last used the computer, if known. Optional.

**Returns**

- `str`: The reminder, or nothing.

## record_add

```python
record_add(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Add to your medical file.

Say, for example: "add allergy: penicillin".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` and ``k``.

**Returns**

- `tuple[str, dict]`: A confirmation.

## records

```python
records(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Your medical file, as you would hand it to a doctor.

Say, for example: "show my medical file".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: When it is empty.

## record_delete

```python
record_delete(ap: Any, text: str, m: dict) -> Any
```

Delete an entry of your medical file, or all of it, for good and after a yes.

Say, for example: "delete penicillin from my medical file".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` an entry, ``all`` everything, ``lab`` one lab value.

**Returns**

- `Any`: A question, or what was deleted.

**Raises**

- `ValueError`: When nothing fits.

## lab_add

```python
lab_add(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a lab value with the range printed on the report.

Say, for example: "add lab result HbA1c 5.6 %".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, ``v``, ``u``, ``lo``, ``hi`` and ``d``.

**Returns**

- `tuple[str, dict]`: A confirmation.

## lab_trend

```python
lab_trend(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

How lab values changed.

Say, for example: "show my lab results".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, one value; every value without it.

**Returns**

- `tuple[str, dict]`: The course.

**Raises**

- `ValueError`: When none is saved.

## days_left

```python
days_left(r: dict) -> Optional[int]
```

For how many days a medicine is enough.

**Arguments**

- `r` (`dict`): The medicine.

**Returns**

- `Optional[int]`: Days; None without a stock or times.

## medicine_add

```python
medicine_add(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a medicine with its times and stock, as prescribed to you.

Say, for example: "i take metformin 500 mg at 8:00 and 20:00".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): The parts of it.

**Returns**

- `tuple[str, dict]`: A confirmation.

**Raises**

- `ValueError`: When a time can't be read or the medicine isn't known.

## medicine_taken

```python
medicine_taken(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Note a dose, or say what was taken and how regularly.

Say, for example: "i took my metformin".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` or ``q``.

**Returns**

- `tuple[str, dict]`: The answer.

**Raises**

- `ValueError`: When there is no such medicine.

## visit_prep

```python
visit_prep(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

One page to take along: what is wrong, what changed, medicines, allergies and questions.

Say, for example: "prepare me for my doctor appointment".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w``, the reason.

**Returns**

- `tuple[str, dict]`: The page.
