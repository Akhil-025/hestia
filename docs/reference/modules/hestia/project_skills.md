# modules/hestia/project_skills.py

[Source](../../../../modules/hestia/project_skills.py) · [Index](../../README.md)

Words for the PV project (``core/pv_project.py``): start it from a CSV file, correct it, and ask how it stands. It makes files and an email
draft. Nothing here can send anything.

## _is_pv

```python
_is_pv(path: Path) -> bool
```

Whether a CSV file has the columns of PV readings.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `bool`: True if so.

## _latest

```python
_latest() -> Path | None
```

Your newest file of PV readings.

**Returns**

- `Path | None`: The file, or None.

## _go

```python
_go(core: Any, project: dict) -> tuple[str, dict]
```

Queue the current revision and wait a moment for it.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `project` (`dict`): The record.

**Returns**

- `tuple[str, dict]`: How it stands.

**Raises**

- `ValueError`: When the background services aren't running or the job failed.

## _loose

```python
_loose(m: dict) -> bool
```

Whether a longer request asks for the whole project.

**Arguments**

- `m` (`dict`): ``all``, the request, if the wide phrase matched.

**Returns**

- `bool`: True when it names PV readings and at least two of the documents, or when a narrow phrase matched.

## pv_run

```python
pv_run(core: Any, text: str, m: dict) -> Any
```

Turn PV readings into a checked workbook, a report, slides and an email draft. Sends nothing.

Say, for example: "run the pv project on C:/lab/readings.csv called Reflector test".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file, ``name`` and ``to``, or ``all``, the whole request.

**Returns**

- `Any`: What was made, or a question about which file you mean.

**Raises**

- `ValueError`: When no readings can be found.

## _records

```python
_records(project: dict, words: str) -> dict
```

What an exclusion means for the readings.

**Arguments**

- `project` (`dict`): The record.
- `words` (`str`): Such as "records 4 to 7", "session S2" or "readings from 10:00 to 10:30".

**Returns**

- `dict`: As for ``pv_analysis.quality``.

**Raises**

- `ValueError`: When it isn't clear which readings are meant.

## _have

```python
_have(m: dict) -> bool
```

Whether there is a PV project to correct, so that these words mean nothing else.

**Arguments**

- `m` (`dict`): The parts of the phrase.

**Returns**

- `bool`: True if so.

## pv_correct

```python
pv_correct(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Correct the PV project. It makes a new revision, remakes what the correction touches and keeps the old files.

Say, for example: "in the pv project exclude session S2".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``x`` what to leave out, ``n`` how many slides, ``to`` the address for the draft.

**Returns**

- `tuple[str, dict]`: How it stands.

## pv_show

```python
pv_show(core: Any, text: str, m: dict) -> tuple[str, dict]
```

How the PV project stands: what counts, the main result, the files and what to look at.

Say, for example: "show the pv project".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name``.

**Returns**

- `tuple[str, dict]`: How it stands.
