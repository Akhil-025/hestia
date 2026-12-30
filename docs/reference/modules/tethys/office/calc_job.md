# modules/tethys/office/calc_job.py

[Source](../../../../../modules/tethys/office/calc_job.py) · [Index](../../../README.md)

Change formulas in a copy of a Calc workbook, verify it, summarise it in Writer, undo.

Needs only the standard library and LibreOffice's UNO bindings. On Windows, run it
with LibreOffice's own python.exe. The source workbook is never written to.

## JobError

```python
class JobError(Exception)
```

A job that was refused or could not be verified.

## checkpoint

```python
checkpoint(name: str) -> None
```

Marks a boundary between steps. Tests replace it to simulate a crash.

## digest

```python
digest(path: Path) -> str
```

The SHA-256 of a file.

## _soffice

```python
_soffice() -> str
```

The path of the LibreOffice program.

## _props

```python
_props(**values)
```

UNO property values from keywords.

## office

```python
office()
```

A private headless LibreOffice with its own profile, separate from the user's windows.

## opened

```python
opened(desktop, url_or_path)
```

Opens a document hidden, and closes it afterwards.

## _snapshot

```python
_snapshot(doc) -> dict
```

Every non-empty cell's formula or constant, by sheet. Also rejects formula errors.

## _apply

```python
_apply(doc, sheet_name: str, edits: dict) -> list
```

Puts the new formulas in and recalculates.

## _publish

```python
_publish(temporary: Path, final: Path) -> None
```

Atomic, and never overwrites.

## _summary_text

```python
_summary_text(source: Path, sheet: str, changes: list) -> str
```

The words of the one-page summary.

## _write_summary

```python
_write_summary(desktop, text: str, path: Path) -> None
```

Saves the summary as a one-page Writer document.

## run

```python
run(source: Path, sheet: str, edits: dict, out: Path) -> dict
```

Makes, verifies and records the changed copy.

## undo

```python
undo(receipt: Path) -> dict
```

Removes the two created files, only if neither has been edited since.

## main

```python
main(argv=None) -> int
```

The command line.
