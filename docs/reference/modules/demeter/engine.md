# modules/demeter/engine.py

[Source](../../../../modules/demeter/engine.py) · [Index](../../README.md)

Demeter runs the kitchen: what is in the pantry, what to cook with it, how to cook it step by step with your hands in the
dough, what to buy, what to eat this week, and whether something is still safe to eat.

* Apollo is asked before a dish is suggested, planned or cooked: allergies rule a dish out, conditions and medicines add a
  caution, and nutrients are compared with your own goal. Demeter keeps no health data herself.
* If Apollo can't be asked, she says so instead of calling a dish safe.
* Recipes from the internet and from the language model go through the same check, and say where they come from.

## DemeterEngine

```python
class DemeterEngine(BaseModule)
```

The kitchen module.

### DemeterEngine.__init__

```python
__init__(config: Optional[dict]=None, store: Optional[Book]=None, llm: Any=None, clock: Callable[[], datetime]=datetime.now, arm: bool=True) -> None
```

Create the module.

**Arguments**

- `config` (`Optional[dict]`): The ``demeter`` settings. Optional.
- `store` (`Optional[Book]`): Its records; ``data/demeter/book.db`` when omitted. Optional.
- `llm` (`Any`): The local language model, for inventing dishes. Optional.
- `clock` (`Callable[[], datetime]`): The time; for tests. Defaults to ``datetime.now``.
- `arm` (`bool`): Whether timers ring by themselves. Defaults to ``True``.

### DemeterEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Whether this module has an intent besides its skills.

**Arguments**

- `intent` (`str`): The name.

**Returns**

- `bool`: Always False; everything is a skill.

### DemeterEngine.query_pantry_availability

```python
query_pantry_availability(params: dict) -> dict
```

Which wanted ingredients are in stock and which are missing.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### DemeterEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer an intent that isn't a skill.

**Arguments**

- `intent` (`str`): The name.
- `entities` (`dict`): Unused.
- `context` (`dict`): Unused.

**Returns**

- `dict`: A clarification.

### DemeterEngine.get_context

```python
get_context() -> dict
```

What the language model may know.

**Returns**

- `dict`: The dish on the stove, and today's plan.

### DemeterEngine.today

```python
today() -> date
```

The day.

**Returns**

- `date`: The day.

### DemeterEngine._ring

```python
_ring(text: str) -> None
```

A timer is over.

**Arguments**

- `text` (`str`): What the timer says.

### DemeterEngine.screen

```python
screen(text: str, title: str='', kind: str='card') -> int
```

Put something on the TV, if one is on.

**Arguments**

- `text` (`str`): The text.
- `title` (`str`): A heading. Defaults to ``''``.
- `kind` (`str`): ``card`` or ``alert``. Defaults to ``'card'``.

**Returns**

- `int`: How many TVs show it.

### DemeterEngine.prefs

```python
prefs() -> dict
```

Your way of eating.

**Returns**

- `dict`: ``diets``, ``dislikes`` and ``people``.

### DemeterEngine.apollo

```python
apollo(r: Optional[dict]=None, serves: Optional[float]=None) -> Optional[dict]
```

Ask Apollo about a dish, or only what is known about you.

**Arguments**

- `r` (`Optional[dict]`): The recipe. Optional.
- `serves` (`Optional[float]`): How many it is cooked for; a serving is the same either way. Optional.

**Returns**

- `Optional[dict]`: His findings, or None when he can't be asked.

### DemeterEngine.allowed

```python
allowed(many: Iterable[dict]) -> tuple[list[tuple[dict, Optional[dict]]], list[str]]
```

Leave out what you can't or don't eat.

**Arguments**

- `many` (`Iterable[dict]`): Recipes.

**Returns**

- `tuple[list[tuple[dict, Optional[dict]]], list[str]]`: Each recipe with Apollo's findings, and the allergies that ruled some out.

### DemeterEngine.health

```python
health(a: Optional[dict], short: bool=False) -> str
```

Apollo's findings in words.

**Arguments**

- `a` (`Optional[dict]`): The findings.
- `short` (`bool`): Only what warns. Defaults to ``False``.

**Returns**

- `str`: Lines beginning with "Apollo:", or "".

### DemeterEngine.mine

```python
mine() -> list[dict]
```

Your own recipes.

**Returns**

- `list[dict]`: With ``id``, ``rating`` and ``note``.

### DemeterEngine.known

```python
known() -> list[dict]
```

Every recipe that is there without the internet, yours first.

**Returns**

- `list[dict]`: The recipes.

### DemeterEngine.find

```python
find(words: str, online: bool=True) -> dict
```

The recipe a name means.

**Arguments**

- `words` (`str`): The name.
- `online` (`bool`): Whether TheMealDB may be asked. Defaults to ``True``.

**Returns**

- `dict`: The recipe.

**Raises**

- `ValueError`: When there is none.

### DemeterEngine.remember

```python
remember(titles: list[str]) -> None
```

Keep the last list, so that "cook number 2" works.

**Arguments**

- `titles` (`list[str]`): The names in order.

### DemeterEngine.pantry

```python
pantry() -> list[dict]
```

What is there.

**Returns**

- `list[dict]`: ``name``, ``food``, ``amount``, ``unit``, ``grams`` and ``until``, what runs out first on top.

### DemeterEngine.stock

```python
stock(line: str, until: Optional[str]=None) -> dict
```

Put something into the pantry, or more of it.

**Arguments**

- `line` (`str`): Such as "2 kg rice".
- `until` (`Optional[str]`): Its date; from what is usual for the food when omitted. Optional.

**Returns**

- `dict`: The record.

### DemeterEngine.have

```python
have(food: str, name: str='') -> list[dict]
```

Pantry records of an ingredient.

**Arguments**

- `food` (`str`): Its known name, or "".
- `name` (`str`): Its name as written. Defaults to ``''``.

**Returns**

- `list[dict]`: Those that haven't run out, first to run out first.

### DemeterEngine.missing

```python
missing(r: dict, serves: Optional[float]=None) -> list[dict]
```

What a dish needs that the pantry hasn't got.

**Arguments**

- `r` (`dict`): The recipe.
- `serves` (`Optional[float]`): For how many. Optional.

**Returns**

- `list[dict]`: Ingredient rows; ``short`` says how many grams are missing when some is there.

### DemeterEngine.take

```python
take(r: dict, serves: float) -> list[str]
```

Take the ingredients of a cooked dish out of the pantry.

**Arguments**

- `r` (`dict`): The recipe.
- `serves` (`float`): For how many.

**Returns**

- `list[str]`: What is used up now.

### DemeterEngine.soon

```python
soon(days: int=3) -> list[dict]
```

What runs out soon.

**Arguments**

- `days` (`int`): How far to look. Defaults to ``3``.

**Returns**

- `list[dict]`: Pantry records with ``left`` in days; negative when past.

### DemeterEngine.planned

```python
planned(day: date) -> list[dict]
```

The meals planned for a day.

**Arguments**

- `day` (`date`): The day it is about.

**Returns**

- `list[dict]`: ``slot``, ``dishes`` and ``id``, in the order of the day.

### DemeterEngine.query_dinner_today

```python
query_dinner_today(params: dict) -> str
```

What is planned for dinner today, for other modules.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `str`: The dishes, or "".

### DemeterEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Tell you once a day what should be eaten soon.

**Returns**

- `int`: How many alerts were raised.

### DemeterEngine.state

```python
state() -> dict
```

Everything the kitchen page shows.

**Returns**

- `dict`: The dish on the stove, timers, shopping, the pantry and today's meals.
