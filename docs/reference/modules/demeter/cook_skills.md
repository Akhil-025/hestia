# modules/demeter/cook_skills.py

[Source](../../../../modules/demeter/cook_skills.py) · [Index](../../README.md)

Cooking with your hands full: "let's cook", "next", "repeat", "how much salt", "start the timer". The short phrases only count
while something is on the stove, so "next" goes on meaning the next song at other times.

## _cooking

```python
_cooking(m: dict) -> bool
```

Whether a short phrase is about the dish on the stove.

**Arguments**

- `m` (`dict`): Unused.

**Returns**

- `bool`: True while cooking.

## cook_start

```python
cook_start(de: Any, text: str, m: dict) -> tuple[str, dict]
```

Begin a dish, step by step. A dish with something you're allergic to is refused.

Say, for example: "let's cook dal tadka for 2".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the dish, ``n`` for how many, ``tv`` to follow along on the TV.

**Returns**

- `tuple[str, dict]`: Apollo's word and the ingredients.

## cook_step

```python
cook_step(de: Any, text: str, m: dict) -> tuple[str, dict]
```

The next step, the one before, or this one again.

Say, for example: "next step".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): Which.

**Returns**

- `tuple[str, dict]`: The next step, the one before, or this one again.

## cook_ask

```python
cook_ask(de: Any, text: str, m: dict) -> tuple[str, dict]
```

How much of an ingredient the dish on the stove takes.

Say, for example: "how much salt do I need".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the ingredient.

**Returns**

- `tuple[str, dict]`: The amount.

## cook_timer

```python
cook_timer(de: Any, text: str, m: dict) -> tuple[str, dict]
```

A timer for the open step, or any kitchen timer. Several can run at once.

Say, for example: "set a kitchen timer for 10 minutes".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` how long, ``l`` its name, ``show`` or ``stop``.

**Returns**

- `tuple[str, dict]`: What runs.

**Raises**

- `ValueError`: When no time is named.

## cook_finish

```python
cook_finish(de: Any, text: str, m: dict) -> Any
```

End the dish: what it took leaves the pantry, and Apollo can log your serving after a yes.

Say, for example: "I'm done cooking".

**Arguments**

- `de` (`Any`): Demeter.
- `text` (`str`): The request.
- `m` (`dict`): ``stop`` to end without eating; ``log`` and ``sure`` after your yes.

**Returns**

- `Any`: What changed, and the question about the log.
