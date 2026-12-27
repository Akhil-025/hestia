# modules/metis/muse_skills.py

[Source](../../../../modules/metis/muse_skills.py) · [Index](../../README.md)

Metis as the mind behind the works: ideas by real techniques instead of a plain list, concepts, characters, series, scripts and
storyboards that Orpheus can film, and names, hooks and slogans. Finished scripts are kept and can be filmed or exported.

## _kept

```python
_kept(kind: str, name: str='') -> Any
```

A saved script, concept or series.

**Arguments**

- `kind` (`str`): Which kind it is.
- `name` (`str`): Its name; the newest when empty. Defaults to ``''``.

**Returns**

- `Any`: Its record, or None.

## script_for_film

```python
script_for_film(params: dict) -> Any
```

A script in the form that Orpheus films, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``name``; the newest when empty.

**Returns**

- `Any`: ``title``, ``music``, ``cast``, ``scenes``, ``lang`` and ``wish``; None when there is none.

## ideas

```python
ideas(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Ideas, each found by another thinking technique, with the first step and the catch.

Say, for example: "give me 5 ideas for a college tech fest".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` what for, ``n`` how many.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## combine

```python
combine(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Join two things that have nothing to do with each other.

Say, for example: "combine a chess board and a coffee table".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``a``, ``b``, and ``c`` what it should become.

**Returns**

- `tuple[str, dict]`: Three crossings.

## unblock

```python
unblock(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Three pushes out of a block; no model and no internet needed.

Say, for example: "i am creatively stuck".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The pushes.

## concept

```python
concept(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Turn a thought into a concept: the line that sells it, the question under it, figures, look, sound and ending.

Say, for example: "develop a concept for a film about a sleepless city".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` the thought.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

## character

```python
character(met: Any, text: str, m: dict) -> tuple[str, dict]
```

A figure with a contradiction, a way of speaking, a look for pictures and a voice for films.

Say, for example: "create a villain who collects apologies".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` and ``t`` describe it.

**Returns**

- `tuple[str, dict]`: The figure.

## screenplay

```python
screenplay(met: Any, text: str, m: dict) -> tuple[str, dict]
```

A script with scenes, spoken lines and what the camera sees; Orpheus can film it as it is.

Say, for example: "write a screenplay about a clockmaker who sells time".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` what about; ``show`` for the saved ones.

**Returns**

- `tuple[str, dict]`: The script and its file.

**Raises**

- `ValueError`: When there is nothing to write about, or to show.

## _good

```python
_good(d: Any) -> bool
```

Whether a script can be used.

**Arguments**

- `d` (`Any`): The model's answer.

**Returns**

- `bool`: True if so.

## _shown

```python
_shown(s: dict) -> str
```

A script as people read it.

**Arguments**

- `s` (`dict`): Its record.

**Returns**

- `str`: The text.

## series

```python
series(met: Any, text: str, m: dict) -> tuple[str, dict]
```

A series: what carries it over the whole length, and each episode with its own question and hook.

Say, for example: "plan a web series about a haunted hostel with 6 episodes".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` what about, ``n`` how many episodes.

**Returns**

- `tuple[str, dict]`: The plan.

## slogans

```python
slogans(met: Any, text: str, m: dict) -> tuple[str, dict]
```

Slogans, names, hooks, titles and captions in several manners, with a favourite.

Say, for example: "give me slogans for a chai stall".

**Arguments**

- `met` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` which, ``t`` what for.

**Returns**

- `tuple[str, dict]`: Eight of them.
