# core/diagrams.py

[Source](../../../core/diagrams.py) · [Index](../README.md)

Diagrams from a plan of their parts: flowcharts, mind maps, family and organisation trees, timelines, sequence diagrams, circles and
Gantt charts; also as Mermaid and draw.io files that can be edited.

## kind_of

```python
kind_of(words: str) -> str
```

The kind of diagram that some words ask for.

**Arguments**

- `words` (`str`): The wish.

**Returns**

- `str`: The kind of diagram that some words ask for.

## good

```python
good(kind: str, d: Any) -> bool
```

Whether a plan can be drawn.

**Arguments**

- `kind` (`str`): Of ``KINDS``.
- `d` (`Any`): The plan.

**Returns**

- `bool`: True if so.

## written

```python
written(text: str) -> dict
```

A flowchart that is written out: "start -> check -> yes: go; check -> no: stop".

**Arguments**

- `text` (`str`): Arrows between steps; ";" or a new line begins another chain, "word:" before a step labels its arrow.

**Returns**

- `dict`: The plan; empty when there are no arrows.

## _layers

```python
_layers(ids: list[str], links: list[tuple[str, str]]) -> tuple[dict[str, int], set[tuple[str, str]]]
```

Which row each step stands in, and which links lead back up.

**Arguments**

- `ids` (`list[str]`): The steps.
- `links` (`list[tuple[str, str]]`): From and to.

**Returns**

- `tuple[dict[str, int], set[tuple[str, str]]]`: Both.

## _flow

```python
_flow(d: dict) -> Sheet
```

Draw a flowchart from top to bottom.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _nested

```python
_nested(parts: Any, deep: int=0) -> list[dict]
```

The parts of a tree, cleaned.

**Arguments**

- `parts` (`Any`): As written by the model: objects with parts, or plain words.
- `deep` (`int`): The level. Defaults to ``0``.

**Returns**

- `list[dict]`: Them, each with ``text`` and ``parts``.

## _mindmap

```python
_mindmap(d: dict) -> Sheet
```

Draw a mind map: branches to both sides of the topic.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _level

```python
_level(parts: list[dict], k: int) -> list[dict]
```

All parts of one level.

**Arguments**

- `parts` (`list[dict]`): The tree.
- `k` (`int`): The level.

**Returns**

- `list[dict]`: Them.

## _tree

```python
_tree(d: dict) -> Sheet
```

Draw a tree from top to bottom.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _timeline

```python
_timeline(d: dict) -> Sheet
```

Draw a timeline from top to bottom.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _sequence

```python
_sequence(d: dict) -> Sheet
```

Draw who says what to whom, from top to bottom.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _cycle

```python
_cycle(d: dict) -> Sheet
```

Draw steps in a circle.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## _gantt

```python
_gantt(d: dict) -> Sheet
```

Draw tasks as bars over the time.

**Arguments**

- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## draw

```python
draw(kind: str, d: dict) -> Sheet
```

Draw a plan.

**Arguments**

- `kind` (`str`): Of ``KINDS``.
- `d` (`dict`): The plan.

**Returns**

- `Sheet`: The drawing.

## mermaid

```python
mermaid(kind: str, d: dict) -> str
```

The plan for Mermaid, as GitHub, Notion and Obsidian show it.

**Arguments**

- `kind` (`str`): Of ``KINDS``.
- `d` (`dict`): The plan.

**Returns**

- `str`: The source.

## drawio

```python
drawio(s: Sheet) -> str
```

The drawing for draw.io (diagrams.net): boxes, lines and words that can be moved.

**Arguments**

- `s` (`Sheet`): The drawing.

**Returns**

- `str`: The source.
