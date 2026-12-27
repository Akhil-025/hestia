# modules/demeter/plan_skills.py

[Source](../../../../modules/demeter/plan_skills.py) · [Index](../../README.md)

A week of meals that suits you, the shopping for it, when to begin so that everything is ready together, and what Apollo thinks
of a dish. Also your way of eating: diet, dislikes and for how many you cook.

## _choose

```python
_choose(de: Any, slots: list[str], days: int, seed: int) -> tuple[list[list[list[dict]]], list[str]]
```

Pick dishes for some days.

**Arguments**

- `de` (`Any`): Demeter.
- `slots` (`list[str]`): The meals of a day.
- `days` (`int`): How many days.
- `seed` (`int`): So that the same week gives the same plan.

**Returns**

- `tuple[list[list[list[dict]]], list[str]]`: For each day and meal its dishes, and the allergies that ruled some out.

**Raises**

- `ValueError`: When too little fits.

## meal_plan

```python
meal_plan(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Plan meals for some days: varied, using up what runs out, within what you eat, and checked by Apollo.

Say, for example: "plan my meals for the week".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``span`` how long, ``b`` with breakfast.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## meal_today

```python
meal_today(de: Any, text: str, m: dict) -> tuple[str, dict]
```

What is planned for a meal, a day or the week.

Say, for example: "what's for dinner tomorrow".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` the meal, ``d`` the day, ``all`` for the whole plan.

**Returns**

- `tuple[str, dict]`: The dishes.

## meal_swap

```python
meal_swap(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Put another dish into the plan, one you name or another that suits you.

Say, for example: "swap Thursday's dinner".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` the day, ``s`` the meal, ``w`` the dish.

**Returns**

- `tuple[str, dict]`: The new meal.

**Raises**

- `ValueError`: When the day can't be read.

## plan_shopping

```python
plan_shopping(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Put what the plan, or some dishes, still need on the shopping list, with amounts added up and the pantry taken off.

Say, for example: "make the shopping list for the meal plan".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` "plan", "week" or dishes.

**Returns**

- `tuple[str, dict]`: The list by shelf.

**Raises**

- `ValueError`: When nothing is planned.

## ready_at

```python
ready_at(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Count back from the time you want to eat: when each dish begins, and what has to soak before.

Say, for example: "dinner at 8 pm with dal tadka and jeera rice, when should I start".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dishes, ``t`` the time.

**Returns**

- `tuple[str, dict]`: The timetable.

**Raises**

- `ValueError`: When the time can't be read.

## food_prefs

```python
food_prefs(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Your diet, what you don't like, and for how many you cook. Allergies belong in Apollo's medical file.

Say, for example: "my food preferences: vegetarian, no mushrooms, 3 people".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` a list such as "vegetarian, no mushrooms, 3 people".

**Returns**

- `tuple[str, dict]`: The preferences.

**Raises**

- `ValueError`: When nothing in it is understood.

## good_for_me

```python
good_for_me(de: Any, text: str, m: dict) -> tuple[str, dict]
```

What Apollo says about a dish or an ingredient, for you.

Say, for example: "is palak paneer good for me".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dish or ingredient.

**Returns**

- `tuple[str, dict]`: His findings.

**Raises**

- `ValueError`: When Apollo can't be asked.
