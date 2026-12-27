# modules/iris/explain_skills.py

[Source](../../../../modules/iris/explain_skills.py) · [Index](../../README.md)

Iris as the one who explains with pictures: how the parts of a subject hang together, drawn as a map, a sequence, a circle or a time line.
The drawing is exact (core/diagrams.py), not a painting, so its words can be read.

## _kind

```python
_kind(words: str) -> str
```

The form that shows a subject best.

**Arguments**

- `words` (`str`): The subject.

**Returns**

- `str`: Of ``diagrams.KINDS``.

## _from_concepts

```python
_from_concepts(title: str, rows: list[dict]) -> tuple[str, dict]
```

The drawing of a lesson: its ideas, with an arrow from each to what builds on it.

**Arguments**

- `title` (`str`): The subject.
- `rows` (`list[dict]`): ``name`` and ``after``.

**Returns**

- `tuple[str, dict]`: The kind and the plan.

## explain_picture

```python
explain_picture(iris: Any, text: str, m: dict) -> tuple[str, dict]
```

Draw how the parts of a subject hang together.

Say, for example: "explain the water cycle with a drawing".

**Arguments**

- `iris` (`Any`): Iris, who knows your pictures.
- `text` (`str`): The request.
- `m` (`dict`): ``topic``; and from Hecate ``concepts`` (JSON with ``name`` and ``after``) or ``found`` (facts to go by).

**Returns**

- `tuple[str, dict]`: The files, a picture and one that can be enlarged without end.

**Raises**

- `ValueError`: When there is nothing to draw, or no model to plan it.
