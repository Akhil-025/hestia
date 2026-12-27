# modules/athena/api_skills.py

[Source](../../../../modules/athena/api_skills.py) · [Index](../../README.md)

More open knowledge: a legal free copy of a paper, measured data that goes with papers, and Wikipedia's short answer.

## _text

```python
_text(t: Any) -> str
```

Text without tags.

**Arguments**

- `t` (`Any`): Perhaps HTML.

**Returns**

- `str`: Plain text.

## free_copy

```python
free_copy(athena: Any, text: str, m: dict) -> tuple[str, dict]
```

A free and legal copy of a paper, by DOI or title.

Say, for example: "find a free copy of 10.3390/membranes16110382".

**Arguments**

- `athena` (`Any`): Athena, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is the paper.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When no paper is named or nothing is free.

## datasets

```python
datasets(athena: Any, text: str, m: dict) -> tuple[str, dict]
```

Open data sets, from Zenodo.

Say, for example: "find datasets about PEM fuel cells".

**Arguments**

- `athena` (`Any`): Athena, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the subject.

**Returns**

- `tuple[str, dict]`: The data sets.

**Raises**

- `ValueError`: When there are none.

## wikipedia

```python
wikipedia(athena: Any, text: str, m: dict) -> tuple[str, dict]
```

The first lines of a Wikipedia article.

Say, for example: "wikipedia Stirling engine".

**Arguments**

- `athena` (`Any`): Athena, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the subject.

**Returns**

- `tuple[str, dict]`: The summary and its address.

**Raises**

- `ValueError`: When there is no article.
