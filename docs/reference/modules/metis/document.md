# modules/metis/document.py

[Source](../../../../modules/metis/document.py) · [Index](../../README.md)

Proofread a whole document file: Word (.docx), Markdown, plain text, or LaTeX (text paragraphs only).

The original is never touched. Metis writes an edited copy next to it ("<name> (Hestia edits).docx") and a report
("<name> - edit report.md") listing every change word by word, plus the technical-writing check of the whole
document. A correction is only applied when it is a correction: one that changes a number, a unit, a citation or
an equation reference, or that grows or shrinks the paragraph by more than a quarter, is rejected and the paragraph is
left as it was. In Word files, a paragraph whose words carry mixed formatting (some bold, a different font) is left
untouched and its suggestion goes in the report, so no formatting is lost.

It runs in the background (a chapter can take a few minutes on a local model) and announces when it's done.

## Para

```python
class Para
```

Para record.

## _runs_uniform

```python
_runs_uniform(p) -> bool
```

Whether a paragraph has one format throughout, so that it can be changed safely.

**Arguments**

- `p`: The paragraph.

**Returns**

- `bool`: True if a paragraph has one format throughout, so that it can be changed safely,
  otherwise False.

## read_paragraphs

```python
read_paragraphs(path: Path) -> list[Para]
```

Read a document's paragraphs.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `list[Para]`: A document's paragraphs.

## full_text

```python
full_text(paras: list[Para]) -> str
```

Join the paragraphs that are text.

**Arguments**

- `paras` (`list[Para]`): The paragraphs.

**Returns**

- `str`: The paragraphs that are text.

## safe_correction

```python
safe_correction(before: str, after: str) -> tuple[bool, str]
```

Is *after* a correction of *before*, not a rewrite? (numbers, citations and references untouched)

**Arguments**

- `before` (`str`): Is *after* a correction of *before*, not a rewrite?
- `after` (`str`): Is *after* a correction of *before*, not a rewrite?

**Returns**

- `tuple[bool, str]`: The values, in a fixed order: ``bool``, ``str``.

## Job

```python
class Job
```

Job record.

## Proofreader

```python
class Proofreader
```

*correct(text) -> corrected text or None* is Metis' copy editor (one paragraph at a time).

### Proofreader.__init__

```python
__init__(correct: Callable[[str], Optional[str]], notify: Optional[Callable[[str], None]]=None, min_chars: int=40, max_paragraphs: int=400) -> None
```

Initialise the ``Proofreader``.

**Arguments**

- `correct` (`Callable[[str], Optional[str]]`): Corrects one paragraph; None leaves it as it
  is.
- `notify` (`Optional[Callable[[str], None]]`): Gets the messages. Optional.
- `min_chars` (`int`): Minimum chars. Defaults to ``40``.
- `max_paragraphs` (`int`): Maximum paragraphs. Defaults to ``400``.

### Proofreader.running

```python
running() -> bool
```

Whether a document is being proofread.

**Returns**

- `bool`: True if a document is being proofread, otherwise False.

### Proofreader.start

```python
start(path: Path, background: bool=True) -> Job
```

Begin to correct a document, usually in the background.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `background` (`bool`): Whether to work in the background and return at once. Defaults to
  ``True``.

**Returns**

- `Job`: The ``Job``.

### Proofreader._run_safe

```python
_run_safe() -> None
```

Proofread in the background and tell you when it is done.

### Proofreader._run

```python
_run(job: Job) -> None
```

Correct a document, paragraph by paragraph.

**Arguments**

- `job` (`Job`): The work to do.

### Proofreader._write_copy

```python
_write_copy(src: Path, paras: list[Para], edits: dict[int, str]) -> Path
```

Save a copy with the corrections; the original stays.

**Arguments**

- `src` (`Path`): Source path or text.
- `paras` (`list[Para]`): The paragraphs.
- `edits` (`dict[int, str]`): The new text for each paragraph that changed.

**Returns**

- `Path`: The ``Path``.

### Proofreader.summary

```python
summary() -> str
```

Say how far the proofreading is, or what came of it.

**Returns**

- `str`: The finished text.

## _unique

```python
_unique(path: Path) -> Path
```

Find a free name by adding a number.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `Path`: A free name by adding a number.

## find_path

```python
find_path(text: str, roots: tuple=()) -> Optional[Path]
```

A document path in *text* that exists: absolute, ~, relative, or just a name found under *roots*.

**Arguments**

- `text` (`str`): Your text.
- `roots` (`tuple`): The folders to go through. Defaults to ``()``.

**Returns**

- `Optional[Path]`: A document path in *text* that exists: absolute, ~, relative, or just a name
  found under *roots*. None when there is nothing to give.
