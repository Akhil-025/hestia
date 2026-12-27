# core/skills.py

[Source](../../../core/skills.py) · [Index](../README.md)

A small frame for a module's deeper abilities ("skills"), so that each one is a plain function and is wired in one way.

A module keeps them in ``modules/<name>/skills.py``::

    SKILLS = Skills("pluto")

    @SKILLS.add("pluto_cash_flow", r"(?:show |forecast )?my cash flow(?: for (?P<n>\d+) days)?")
    def cash_flow(pluto, text, m):
        return "...", {"days": 60}

and names it on its engine: ``SKILLS = "modules.pluto.skills"``. ``BaseModule`` then offers every skill's intent before
the engine's own. A skill gets the engine, your words as typed, and what the phrase matched (empty when the language
model chose the intent from looser wording). It returns text, ``(text, data)`` or a whole response dict, and raises
``ValueError`` with a sentence for anything it can't do.

``classify`` matches a request against every module's phrases without a language model. A phrase must match the whole
request, so a skill never takes a sentence that only mentions its subject.

## Skill

```python
class Skill
```

One ability.

## confirm

```python
confirm(intent: str, entities: dict, say: str, label: str) -> dict
```

Ask before doing something. After a yes the skill runs again with ``sure`` set.

**Arguments**

- `intent` (`str`): The ability.
- `entities` (`dict`): With what.
- `say` (`str`): The question.
- `label` (`str`): What it is, in a few words.

**Returns**

- `dict`: The reply.

## Skills

```python
class Skills
```

The skills of one module.

### Skills.__init__

```python
__init__(module: str) -> None
```

Start an empty set.

**Arguments**

- `module` (`str`): The module's prefix, such as ``pluto``.

### Skills.add

```python
add(intent: str, *patterns: str, check: Optional[Callable[[dict], bool]]=None) -> Callable
```

Register the decorated function under an intent.

**Arguments**

- `intent` (`str`): The registry name.
- `*patterns` (`str`): Regular expressions for whole requests, without politeness or closing punctuation.
- `check` (`Optional[Callable[[dict], bool]]`): Looks at the named parts and says whether the phrase really is one, for words
  whose meaning depends on what you have, such as "my desktop". Optional.

**Returns**

- `Callable`: The decorator.

### Skills.find

```python
find(intent: str) -> Optional[Skill]
```

The skill for an intent.

**Arguments**

- `intent` (`str`): The name, with or without the module's prefix.

**Returns**

- `Optional[Skill]`: The skill, or None.

### Skills.match

```python
match(text: str) -> Optional[tuple[Skill, dict]]
```

The skill whose phrase is the whole request.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[tuple[Skill, dict]]`: The skill and its named parts, or None.

### Skills.handle

```python
handle(engine: Any, intent: str, entities: dict) -> dict
```

Run a skill and shape its answer.

**Arguments**

- `engine` (`Any`): The module.
- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `entities` (`dict`): ``raw_query`` holds the request.

**Returns**

- `dict`: The response envelope.

## _example

```python
_example(intent: str) -> str
```

A phrase the ability is known to understand.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `str`: The phrase, or "".

## load

```python
load(area: str) -> Optional[Skills]
```

A module's skills.

**Arguments**

- `area` (`str`): The module's folder.

**Returns**

- `Optional[Skills]`: The set, or None if it can't be loaded.

## classify

```python
classify(text: str) -> Optional[str]
```

The intent whose phrase is the whole request.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[str]`: The registry intent, or None.

## number

```python
number(text: Any, default: Optional[float]=None) -> Optional[float]
```

The first number in some words, with Indian and metric multipliers.

**Arguments**

- `text` (`Any`): The words.
- `default` (`Optional[float]`): What to give without a number. Optional.

**Returns**

- `Optional[float]`: The first number in some words, with Indian and metric multipliers.

## day

```python
day(text: Any, today: date) -> Optional[date]
```

A coming day in words.

**Arguments**

- `text` (`Any`): "tomorrow", "in 2 weeks", "20 January" or "Friday".
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[date]`: A coming day in words.

## listed

```python
listed(items: list) -> str
```

Join words as in a sentence.

**Arguments**

- `items` (`list`): The entries.

**Returns**

- `str`: "a, b and c".

## plural

```python
plural(n: float, word: str, many: str='') -> str
```

A count with its noun.

**Arguments**

- `n` (`float`): The count.
- `word` (`str`): The noun in the singular.
- `many` (`str`): The plural, when it isn't just an s. Defaults to ``''``.

**Returns**

- `str`: "1 day", "3 days".
