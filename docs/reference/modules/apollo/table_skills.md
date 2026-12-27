# modules/apollo/table_skills.py

[Source](../../../../modules/apollo/table_skills.py) · [Index](../../README.md)

What your health says about food. Demeter asks here before she suggests, plans or cooks anything: your allergies, what your
medical file and medicines mean for a dish, its nutrients, and what is left of your calorie goal today.

It warns and explains; it does not treat. Nothing here changes a goal, and it never tells you to eat less than your own goal.

## _file

```python
_file() -> tuple[list[str], list[str]]
```

What the medical file says that matters for food.

**Returns**

- `tuple[list[str], list[str]]`: Conditions, and the medicines you take now.

## _hit

```python
_hit(rule: dict, rows: list[dict], serves: float, per: dict) -> Optional[dict]
```

Whether a dish touches a rule.

**Arguments**

- `rule` (`dict`): What to look at.
- `rows` (`list[dict]`): Ingredients with ``food`` and ``grams``.
- `serves` (`float`): How many it serves.
- `per` (`dict`): Nutrients of one serving.

**Returns**

- `Optional[dict]`: Words for the sentence, or None.

## judge

```python
judge(ap: Any, params: dict) -> dict
```

Look at a dish, or only at what is known about you.

**Arguments**

- `ap` (`Any`): Apollo.
- `params` (`dict`): ``items``: ingredient lines or rows with ``name``, ``food`` and ``grams``; ``serves``; ``title``. All optional.

**Returns**

- `dict`: ``allergies`` you have, ``blocked`` (the ingredient you must not have, or ""), ``cautions``, ``serving`` (nutrients),
- ``unknown`` ingredients, and ``goal``, ``eaten`` and ``left`` in kcal (None without a goal).

## eating_advice

```python
eating_advice(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What your allergies, conditions and medicines mean for what you eat.

Say, for example: "what should I avoid eating".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The points, each with the reason.
