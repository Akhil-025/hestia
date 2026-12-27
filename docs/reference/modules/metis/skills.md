# modules/metis/skills.py

[Source](../../../../modules/metis/skills.py) · [Index](../../README.md)

Metis's deeper editing: a structural review of a whole document, and what really changed between two drafts. Both read
the file themselves and quote it; neither changes it, and neither needs a language model.

## _read

```python
_read(me: Any, name: str) -> tuple[list, Path]
```

The paragraphs of a file.

**Arguments**

- `me` (`Any`): Metis.
- `name` (`str`): Words with its path or name.

**Returns**

- `tuple[list, Path]`: Paragraphs and the path.

**Raises**

- `ValueError`: If there is no such file.

## _sentences

```python
_sentences(text: str) -> list[str]
```

Split text into sentences.

**Arguments**

- `text` (`str`): Your text.

**Returns**

- `list[str]`: The parts.

## _short

```python
_short(s: str, n: int=90) -> str
```

Cut a quote.

**Arguments**

- `s` (`str`): The text.
- `n` (`int`): Most characters. Defaults to ``90``.

**Returns**

- `str`: The quote.

## repeated

```python
repeated(sentences: list[str], least: int=3) -> list[tuple[str, int]]
```

Phrases of four words or more that come back again and again.

**Arguments**

- `sentences` (`list[str]`): The text.
- `least` (`int`): Fewest times. Defaults to ``3``.

**Returns**

- `list[tuple[str, int]]`: Phrase and count, most striking first; parts of a longer phrase are left out.

## references

```python
references(paras: list) -> dict[str, list[str]]
```

Figures and tables that are never mentioned, or mentioned but missing.

**Arguments**

- `paras` (`list`): The paragraphs.

**Returns**

- `dict[str, list[str]]`: ``unmentioned`` and ``missing``.

## deep_review

```python
deep_review(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Structure, repetition, rhythm, unsupported claims, figures and numbers across a whole document.

Say, for example: "do a deep review of thesis.docx".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``f``, the file.

**Returns**

- `tuple[str, dict]`: What to work on, most important first.

## compare_drafts

```python
compare_drafts(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Paragraphs added, removed, moved and rewritten between two drafts, and changed figures.

Say, for example: "compare chapter3_old.docx with chapter3.docx".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``a``, the old file, and ``b``, the new one.

**Returns**

- `tuple[str, dict]`: The changes.
