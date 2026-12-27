# modules/dionysus/skills.py

[Source](../../../../modules/dionysus/skills.py) · [Index](../../README.md)

Dionysus's deeper sense of your taste: a profile learned from your ratings, used to put your own lists in order, and
marathons that fit the time you have.

## _facts

```python
_facts(di: Any, title: str) -> Optional[dict]
```

What the film database says about a title, asked once per run.

**Arguments**

- `di` (`Any`): Dionysus.
- `title` (`str`): The title.

**Returns**

- `Optional[dict]`: Its record, or None without a key or a match.

## _features

```python
_features(rec: Optional[dict]) -> list[str]
```

What a film can be liked for.

**Arguments**

- `rec` (`Optional[dict]`): Its record.

**Returns**

- `list[str]`: Genres, director, lead actors and decade.

## learn

```python
learn(rated: list[tuple[float, list[str]]]) -> tuple[float, dict[str, tuple[float, int]]]
```

How much each feature adds to your rating.

**Arguments**

- `rated` (`list[tuple[float, list[str]]]`): Rating and features of each title.

**Returns**

- `tuple[float, dict[str, tuple[float, int]]]`: Your mean rating, and feature -> effect and count. Rare features are pulled towards zero,
- and effects are worked out together, so an actor isn't praised for a genre you like anyway.

## taste

```python
taste(di: Any, text: str, m: dict) -> tuple[str, dict]
```

What your ratings say you like, and which of your own watchlist fits best.

Say, for example: "what on my watchlist would I like most".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The profile.

## choose

```python
choose(items: list[dict], minutes: int, pause: int) -> list[dict]
```

The titles that give the most liking in the time.

**Arguments**

- `items` (`list[dict]`): ``title``, ``minutes`` and ``worth``.
- `minutes` (`int`): Time available.
- `pause` (`int`): Break between two titles.

**Returns**

- `list[dict]`: The chosen ones.

## marathon

```python
marathon(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Films that fit an evening, from what you name or your watchlist, with breaks.

Say, for example: "plan a movie marathon from 6 pm to midnight".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` and ``b`` or ``h`` for the time, ``titles`` for the choice.

**Returns**

- `tuple[str, dict]`: The running order.
