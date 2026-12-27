# modules/artemis/templates.py

[Source](../../../../modules/artemis/templates.py) · [Index](../../README.md)

artemis/templates.py

Goal templates: common goal types pre-filled with sensible milestones
and a default length, so "start a 5k plan" doesn't begin with an empty goal.
Pure data plus lookup; no I/O.

## _norm

```python
_norm(text: str) -> str
```

Write a text without capitals and marks, for comparing.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text without capitals and marks.

## find_template

```python
find_template(query: str) -> Optional[str]
```

Template key whose key, title or alias appears in *query* (longest match wins), else None.

**Arguments**

- `query` (`str`): The words to look for.

**Returns**

- `Optional[str]`: Template key whose key, title or alias appears in *query* (longest match
  wins), else None.

## template_names

```python
template_names() -> list[str]
```

The names of the goal templates.

**Returns**

- `list[str]`: The names of the goal templates.
