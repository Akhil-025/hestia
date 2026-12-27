# modules/athena/teach_skills.py

[Source](../../../../modules/athena/teach_skills.py) · [Index](../../README.md)

Athena as the one who plans a lesson: which ideas a subject is made of, which of them rest on which, and in what order they are taught.
Hecate gives her what the others found (your notes, your documents, an encyclopedia) and what you were unsure about last time.

## usable

```python
usable(d: Any) -> bool
```

Whether a teaching plan can be taught.

**Arguments**

- `d` (`Any`): The plan.

**Returns**

- `bool`: True if so.

## in_order

```python
in_order(rows: list[dict]) -> list[dict]
```

Concepts so that each comes after those it rests on.

**Arguments**

- `rows` (`list[dict]`): ``name`` and ``after``.

**Returns**

- `list[dict]`: The same, sorted; what names itself in a circle keeps its place.

## from_text

```python
from_text(topic: str, found: str) -> dict
```

A plain teaching plan straight from a text, for when no language model answers.

**Arguments**

- `topic` (`str`): The subject.
- `found` (`str`): What is known about it.

**Returns**

- `dict`: The plan; each part is a sentence of the text with a gap to fill as the question. Empty when the text is too thin.

## teaching_plan

```python
teaching_plan(ath: Any, text: str, m: dict) -> tuple[str, dict]
```

The ideas of a subject in the order in which they build on each other, each with an example, a trap and a question.

Say, for example: "make a teaching plan for thermodynamics".

**Arguments**

- `ath` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``topic``; and from Hecate ``found`` (material), ``level``, ``weak`` (what was unclear last time) and ``shared`` when
  the material holds nothing of yours.

**Returns**

- `tuple[str, dict]`: The plan in words and as ``plan``.

**Raises**

- `ValueError`: When neither a model nor enough material is there.
