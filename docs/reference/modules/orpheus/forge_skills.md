# modules/orpheus/forge_skills.py

[Source](../../../../modules/orpheus/forge_skills.py) · [Index](../../README.md)

What you say to have any kind of file made ("make a flowchart of ... as pdf"), or turned into another kind ("convert a.docx to pdf").

## _wanted

```python
_wanted(m: dict) -> bool
```

Whether a request is for a file that I make.

**Arguments**

- `m` (`dict`): ``v`` the verb and ``w`` the wish.

**Returns**

- `bool`: True if so.

## _source

```python
_source(words: str) -> tuple[Path, str]
```

The file that a wish names, and the wish without it.

**Arguments**

- `words` (`str`): Such as "flashcards from chapter3.pdf".

**Returns**

- `tuple[Path, str]`: Both.

**Raises**

- `ValueError`: When the file can't be found.

## make_any

```python
make_any(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Any kind of file: documents, tables, slides, diagrams, charts, cards, quizzes, puzzles, icons, 3D models, notes, apps, code.

Say, for example: "make a flowchart of how a login works as pdf".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request; line breaks are kept.
- `m` (`dict`): ``w`` what it should be; ``shared`` when the text that comes with it holds nothing of yours.

**Returns**

- `tuple[str, dict]`: The files, or that they are on their way.

**Raises**

- `ValueError`: When it can't be made.

## convert_file

```python
convert_file(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Turn a file into another kind, join or split PDFs, make a file smaller, pack and unpack. The original stays.

Say, for example: "convert report.docx to pdf".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Which of these, and the files.

**Returns**

- `tuple[str, dict]`: The new files.

**Raises**

- `ValueError`: When a file can't be found or there is no way.

## can_make

```python
can_make(orp: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything that can be made, and what can't.

Say, for example: "what kinds of files can you make".

**Arguments**

- `orp` (`Any`): Orpheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.
