# core/pv_project.py

[Source](../../../core/pv_project.py) · [Index](../README.md)

From a file of PV readings to a workbook, a report, slides and an email draft, as one job that survives a crash. Hephaestus calculates,
Tethys builds the workbook in Calc and compares it with Hephaestus's numbers, and the documents take every figure from that one table.

* Nothing is sent. The email is a file you open and send yourself.
* A correction makes a new revision. What it doesn't touch is used again; older revisions stay as they were.
* Each file is recorded with what it was made from, so "what changed" and "is this out of date" have an answer.
* A restart goes on after the last finished file. Files are written aside and then put in place, so there is never half a file.

## digest

```python
digest(path: Path) -> str
```

The SHA-256 of a file.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `str`: In hexadecimal.

## _write

```python
_write(path: Path, doc: dict) -> None
```

Save JSON so that a crash leaves the old or the new text, never a mixture.

**Arguments**

- `path` (`Path`): The file.
- `doc` (`dict`): What to save.

## load

```python
load(name: str='') -> dict
```

A project's record.

**Arguments**

- `name` (`str`): Its name or a part of it; the latest when empty. Defaults to ``''``.

**Returns**

- `dict`: The record.

**Raises**

- `ValueError`: When there is none.

## folder

```python
folder(project: dict) -> Path
```

Where a project lives.

**Arguments**

- `project` (`dict`): The record.

**Returns**

- `Path`: The folder.

## create

```python
create(source: Path, name: str='', to: str='') -> dict
```

Start a project: check the file and keep an untouched copy of it.

**Arguments**

- `source` (`Path`): A CSV file with the readings.
- `name` (`str`): What to call it; the file's name when empty. Defaults to ``''``.
- `to` (`str`): The address for the email draft. Defaults to ``''``.

**Returns**

- `dict`: The record, with revision 1 still to be made.

**Raises**

- `ValueError`: When the file isn't usable.

## correct

```python
correct(project: dict, *, without: Optional[list]=None, slides: int=0, to: str='') -> dict
```

Change what the next revision is made from. The finished ones aren't touched.

**Arguments**

- `project` (`dict`): The record.
- `without` (`Optional[list]`): More exclusions, as for ``pv_analysis.quality``. Optional.
- `slides` (`int`): How many slides; 0 leaves it. Defaults to ``0``.
- `to` (`str`): Another address for the draft. Defaults to ``''``.

**Returns**

- `dict`: The changed record.

**Raises**

- `ValueError`: When the exclusion matches nothing, leaves nothing, or the number of slides can't be made.

## _n

```python
_n(x: Optional[float], digits: int=4) -> str
```

A number for reading.

**Arguments**

- `x` (`Optional[float]`): The number.
- `digits` (`int`): Significant digits. Defaults to ``4``.

**Returns**

- `str`: The number, or a dash.

## _range

```python
_range(row: dict) -> str
```

A comparison in words.

**Arguments**

- `row` (`dict`): From ``pv_analysis.compare``.

**Returns**

- `str`: Such as "+9.2 % (95 % range +8.1 to +10.3)".

## _finding

```python
_finding(got: dict) -> str
```

The main result in one sentence, no stronger than the data allow.

**Arguments**

- `got` (`dict`): From ``pv_analysis.study``.

**Returns**

- `str`: The sentence.

## _tables

```python
_tables(got: dict) -> tuple[list, list]
```

The two tables for reading.

**Arguments**

- `got` (`dict`): From ``pv_analysis.study``.

**Returns**

- `tuple[list, list]`: The averages, and the comparison with the plain module.

## _figure

```python
_figure(got: dict, path: Path) -> bool
```

Draw the averages by tilt.

**Arguments**

- `got` (`dict`): From ``pv_analysis.study``.
- `path` (`Path`): The PNG to write.

**Returns**

- `bool`: False when there are too many setups to tell apart.

## _order

```python
_order(project: dict, got: dict) -> dict
```

What the workbook is built from.

**Arguments**

- `project` (`dict`): The record.
- `got` (`dict`): From ``pv_analysis.study``.

**Returns**

- `dict`: Plain values for ``modules/tethys/office/pv_book.py``.

## _book

```python
_book(project: dict, got: dict, path: Path) -> dict
```

Make the workbook in Calc and have Calc's results compared with Python's; without LibreOffice, a plain one with fixed values.

**Arguments**

- `project` (`dict`): The record.
- `got` (`dict`): From ``pv_analysis.study``.
- `path` (`Path`): Where to put it.

**Returns**

- `dict`: ``checked`` and either the comparison or ``why`` it couldn't be made.

**Raises**

- `ArithmeticError`: When Calc and Python disagree.

## _report

```python
_report(project: dict, got: dict, figure: Optional[Path], book: dict, path: Path) -> None
```

Write the report.

**Arguments**

- `project` (`dict`): The record.
- `got` (`dict`): From ``pv_analysis.study``.
- `figure` (`Optional[Path]`): The drawing, if there is one.
- `book` (`dict`): What came of the workbook.
- `path` (`Path`): Where to put it.

## _slides

```python
_slides(project: dict, got: dict, figure: Optional[Path], count: int) -> list
```

The slides, the most useful ones first when only a few are wanted.

**Arguments**

- `project` (`dict`): The record.
- `got` (`dict`): From ``pv_analysis.study``.
- `figure` (`Optional[Path]`): The drawing, if there is one.
- `count` (`int`): How many are wanted.

**Returns**

- `list`: Slides for ``core.odf_report.deck``, in the order they are shown.

## _mail

```python
_mail(project: dict, got: dict, files: list, path: Path) -> None
```

Write the email as a draft file. It opens in a mail program with a Send button; nothing here can send it.

**Arguments**

- `project` (`dict`): The record.
- `got` (`dict`): From ``pv_analysis.study``.
- `files` (`list`): What to attach.
- `path` (`Path`): Where to put it.

## _pdf

```python
_pdf(source: Path, path: Path) -> dict
```

Make a PDF and look through its pages.

**Arguments**

- `source` (`Path`): The document.
- `path` (`Path`): The PDF to write.

**Returns**

- `dict`: ``pages`` and ``issues``.

**Raises**

- `ValueError`: When LibreOffice isn't there or makes nothing.

## checkpoint

```python
checkpoint(name: str) -> None
```

Marks a boundary between steps. Tests replace it to simulate a crash.

**Arguments**

- `name` (`str`): The boundary.

## work

```python
work(step: Any) -> dict
```

Make the current revision of a project. Runs as a background job; each finished file is kept when it is interrupted.

**Arguments**

- `step` (`Any`): The job's ``core.jobs.Step``; ``id`` and ``revision`` in its details.

**Returns**

- `dict`: ``say``, ``files``, ``checks`` and ``issues``.

**Raises**

- `GiveUp`: When trying again wouldn't help.

## tell

```python
tell(project: dict) -> str
```

How a project stands.

**Arguments**

- `project` (`dict`): The record.

**Returns**

- `str`: For chat.
