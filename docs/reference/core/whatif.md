# core/whatif.py

[Source](../../../core/whatif.py) · [Index](../README.md)

core/whatif.py  (lightweight what-if simulator)

"What if I cancel Netflix?" / "What if I stop meditating?" / "What if I slept
an hour less?" Each of these has a downstream effect that already sits in
Hestia's own data. This projects it from that data: plain arithmetic over
numbers the modules already hold, with the working shown.

What it deliberately is not
---------------------------
* Not a Monte Carlo engine. Ares already has one (``simulate_outcomes``, for
  decisions under uncertainty); this has no random draws, no distributions
  and no forecasts of your behaviour. It answers "if this one thing changed
  and nothing else did, what do my own numbers say?".
* Not a writer. Nothing here changes any module's data. It only reads.
* Not an advisor. It reports effects, then stops. It does not tell you
  whether to do the thing.

Three kinds of change are understood, because those are the three whose
effect can be worked out from data Hestia really has:

  cut_expense   a subscription or recurring charge (Pluto's detected
                recurring list), or a stated amount.  -> money freed up,
                and the effect on this month's "safe to spend today".
  quit_habit    a habit Artemis tracks.  -> the streak that resets, how
                often you've actually been doing it, and what in Apollo or
                your goals sits near it.
  change_sleep  "an hour less sleep", "only 5 hours".  -> the new 7-night
                average against the line where the burnout check starts
                treating sleep as a rest signal.

Anything else gets an honest "I can't project that from my data" plus the
shapes it does understand, rather than a made-up number.

Like ``core/consensus.py``, it reads sibling modules through objects handed
to it (``pluto``/``artemis``/``apollo``). Nothing is imported from a module,
so the "no module calls another" rule holds: this is orchestrator-level, not
a module.

## _stem

```python
_stem(word: str) -> str
```

Crude suffix stripping so 'meditating', 'meditate' and 'meditation'
all compare equal. Deliberately simple: a wrong match here only means a
habit isn't recognised, in which case the user is asked, never that a
wrong habit is projected, because a habit must still match by name.

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `str`: The text.

## _words

```python
_words(text: str) -> set[str]
```

The words of a text that carry meaning.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `set[str]`: The words of a text that carry meaning.

## _money

```python
_money(value: float, fmt: Optional[Callable[[float], str]]=None) -> str
```

Write an amount of money.

**Arguments**

- `value` (`float`): The value to work on.
- `fmt` (`Optional[Callable[[float], str]]`): The form that is wanted. Optional.

**Returns**

- `str`: An amount of money.

## parse_amount_per_month

```python
parse_amount_per_month(text: str) -> Optional[float]
```

An amount the user stated, normalised to per month, or None.

"cut 500 a month", "save 1,200 per week" (x 52/12), "spend 50 less every
day" (x 365/12), "6000 a year" (/12). A bare number with no period is
taken as monthly, the unit people mean by default for bills.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[float]`: The parsed amount per month.

## parse_sleep_change

```python
parse_sleep_change(text: str) -> Optional[dict[str, Any]]
```

``{"delta": hours}`` for "an hour less" / "2 hours more", or
``{"target": hours}`` for "only 5 hours of sleep"; None if neither.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[dict[str, Any]]`: The parsed sleep change.

## WhatIfEngine

```python
class WhatIfEngine
```

Project the downstream effect of one proposed change from existing data.

### WhatIfEngine.__init__

```python
__init__(pluto: Optional[Any]=None, artemis: Optional[Any]=None, apollo: Optional[Any]=None, today: Optional[Callable[[], date]]=None) -> None
```

Initialise the ``WhatIfEngine``.

**Arguments**

- `pluto` (`Optional[Any]`): The Pluto finance engine. Optional.
- `artemis` (`Optional[Any]`): The Artemis habit engine. Optional.
- `apollo` (`Optional[Any]`): The Apollo health engine. Optional.
- `today` (`Optional[Callable[[], date]]`): Today's date (injectable for tests). Optional.

### WhatIfEngine._local_today

```python
_local_today() -> date
```

Today's date where you are, as Artemis dates your habits.

**Returns**

- `date`: Today's date where you are, as Artemis dates your habits.

### WhatIfEngine.project

```python
project(query: str, entities: Optional[dict]=None) -> dict
```

``{"response", "data", "confidence"}``. Never raises.

**Arguments**

- `query` (`str`): The user's query.
- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### WhatIfEngine._project

```python
_project(query: str, entities: dict) -> dict
```

Work out what a change would lead to.

**Arguments**

- `query` (`str`): The user's query.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: What a change would lead to.

### WhatIfEngine._habits

```python
_habits() -> dict
```

Your habits.

**Returns**

- `dict`: Your habits.

### WhatIfEngine._match_habit

```python
_match_habit(query: str, habits: dict) -> Optional[str]
```

Find the habit that a question is about.

**Arguments**

- `query` (`str`): The user's query.
- `habits` (`dict`): The habits.

**Returns**

- `Optional[str]`: The habit that a question is about.

### WhatIfEngine._quit_habit

```python
_quit_habit(query: str, entities: dict) -> Optional[dict]
```

Work out what stopping a habit would mean for its streak and the goals it serves.

**Arguments**

- `query` (`str`): The user's query.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### WhatIfEngine._workouts_last_week

```python
_workouts_last_week() -> Optional[int]
```

How often you trained in the last seven days.

**Returns**

- `Optional[int]`: How often you trained in the last seven days. None if ``Exception`` is
  caught.

### WhatIfEngine._related_goal

```python
_related_goal(habit_name: str) -> Optional[str]
```

Find a goal that shares words with a habit.

**Arguments**

- `habit_name` (`str`): The name of the habit.

**Returns**

- `Optional[str]`: A goal that shares words with a habit. None when there is nothing to
  give.

### WhatIfEngine._recurring

```python
_recurring() -> list[dict]
```

The payments that come again and again.

**Returns**

- `list[dict]`: The payments that come again and again.

### WhatIfEngine._match_recurring

```python
_match_recurring(query: str, rows: list[dict]) -> Optional[dict]
```

Find the payment that a question is about.

**Arguments**

- `query` (`str`): The user's query.
- `rows` (`list[dict]`): Database rows.

**Returns**

- `Optional[dict]`: The payment that a question is about.

### WhatIfEngine._fmt

```python
_fmt() -> Optional[Callable[[float], str]]
```

Find the function that writes amounts of money.

**Returns**

- `Optional[Callable[[float], str]]`: The formatted text.

### WhatIfEngine._cut_expense

```python
_cut_expense(query: str, entities: dict) -> Optional[dict]
```

Work out what ending a regular payment would free up.

**Arguments**

- `query` (`str`): The user's query.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### WhatIfEngine._safe_to_spend

```python
_safe_to_spend() -> Optional[dict]
```

What is left to spend this month.

**Returns**

- `Optional[dict]`: What is left to spend this month. None if ``self.pluto is None`` or
  ``Exception`` is caught.

### WhatIfEngine._still_due_this_month

```python
_still_due_this_month(item: dict) -> bool
```

Same rule Pluto's safe-to-spend uses: the next charge falls after
today and before the month ends.

**Arguments**

- `item` (`dict`): The item to work on.

**Returns**

- `bool`: True for yes, False for no.

### WhatIfEngine._change_sleep

```python
_change_sleep(query: str, entities: dict) -> Optional[dict]
```

Work out what sleeping more or less would do to your average.

**Arguments**

- `query` (`str`): The user's query.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### WhatIfEngine._unsupported

```python
_unsupported() -> dict
```

Say which "what if" questions can be answered.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
