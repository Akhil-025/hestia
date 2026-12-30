"""Change formulas in a copy of a Calc workbook, verify it, summarise it in Writer, undo.

Needs only the standard library and LibreOffice's UNO bindings. On Windows, run it
with LibreOffice's own python.exe. The source workbook is never written to.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path


class JobError(Exception):
    """A job that was refused or could not be verified."""


def checkpoint(name: str) -> None:
    """Marks a boundary between steps. Tests replace it to simulate a crash."""


def digest(path: Path) -> str:
    """The SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _soffice() -> str:
    """The path of the LibreOffice program."""
    found = shutil.which("soffice") or shutil.which("libreoffice")
    beside = Path(sys.executable).with_name("soffice.exe")
    for candidate in (found, beside, Path("C:/Program Files/LibreOffice/program/soffice.exe")):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise JobError("LibreOffice was not found")


def _props(**values):
    """UNO property values from keywords."""
    from com.sun.star.beans import PropertyValue  # pyright: ignore[reportMissingImports]
    return tuple(PropertyValue(Name=k, Value=v) for k, v in values.items())


@contextlib.contextmanager
def office():
    """A private headless LibreOffice with its own profile, separate from the user's windows."""
    try:
        import uno  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise JobError("UNO is unavailable. Run this with LibreOffice's python") from exc
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        pipe = "hestia" + uuid.uuid4().hex
        process = subprocess.Popen(
            [_soffice(), "--headless", "--norestore", "-env:UserInstallation=" + Path(profile).as_uri(),
             f"--accept=pipe,name={pipe};urp;"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        watchdog = threading.Timer(180, process.kill)
        watchdog.start()
        desktop = None
        try:
            local = uno.getComponentContext()
            resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
            end = time.monotonic() + 60
            while desktop is None:
                try:
                    context = resolver.resolve(f"uno:pipe,name={pipe};urp;StarOffice.ComponentContext")
                    desktop = context.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", context)
                except Exception as exc:
                    if time.monotonic() > end or process.poll() is not None:
                        raise JobError("LibreOffice did not start") from exc
                    time.sleep(0.2)
            yield desktop
        finally:
            if desktop is not None:
                with contextlib.suppress(Exception):
                    desktop.terminate()
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                process.kill()
            watchdog.cancel()


@contextlib.contextmanager
def opened(desktop, url_or_path):
    """Opens a document hidden, and closes it afterwards."""
    url = url_or_path.resolve().as_uri() if isinstance(url_or_path, Path) else url_or_path
    # Never run macros or refresh external links.
    doc = desktop.loadComponentFromURL(url, "_blank", 0, _props(Hidden=True, MacroExecutionMode=0, UpdateDocMode=0))
    if doc is None:
        raise JobError(f"Could not open {url}")
    try:
        yield doc
    finally:
        doc.close(True)


def _snapshot(doc) -> dict:
    """Every non-empty cell's formula or constant, by sheet. Also rejects formula errors."""
    from com.sun.star.table.CellContentType import EMPTY, FORMULA  # pyright: ignore[reportMissingImports]
    result = {}
    for sheet in (doc.Sheets.getByIndex(i) for i in range(doc.Sheets.Count)):
        cursor = sheet.createCursor()
        cursor.gotoEndOfUsedArea(False)
        columns, rows = cursor.RangeAddress.EndColumn + 1, cursor.RangeAddress.EndRow + 1
        if columns * rows > 200_000:
            raise JobError("Workbook is too large for full verification (200,000 cells per sheet)")
        cells = {}
        for row in range(rows):
            for column in range(columns):
                cell = sheet.getCellByPosition(column, row)
                if cell.Type == EMPTY:
                    continue
                if cell.Type == FORMULA and cell.getError():
                    raise JobError(f"Formula error at {sheet.Name}.{cell.AbsoluteName}")
                cells[(column, row)] = cell.getFormula()
        result[sheet.Name] = cells
    return result


def _apply(doc, sheet_name: str, edits: dict) -> list:
    """Puts the new formulas in and recalculates."""
    from com.sun.star.table.CellContentType import FORMULA  # pyright: ignore[reportMissingImports]
    if not doc.Sheets.hasByName(sheet_name):
        raise JobError(f"No sheet named {sheet_name}")
    sheet = doc.Sheets.getByName(sheet_name)
    if sheet.isProtected():
        raise JobError("The sheet is protected")
    changes = []
    for address, formula in sorted(edits.items()):
        try:
            cell = sheet.getCellRangeByName(address).getCellByPosition(0, 0)
        except Exception as exc:
            raise JobError(f"Bad cell address {address}") from exc
        if cell.Type != FORMULA:
            raise JobError(f"{address} does not hold a formula")
        old = cell.getFormula()
        cell.setFormula(formula)
        if cell.getFormula() == old:
            raise JobError(f"{address} would not change")
        changes.append({"cell": address, "old": old, "new": cell.getFormula()})
    doc.calculateAll()
    for change in changes:
        cell = sheet.getCellRangeByName(change["cell"])
        if cell.getError():
            raise JobError(f"New formula in {change['cell']} gives an error")
        change["result"] = cell.getString()
    return changes


def _publish(temporary: Path, final: Path) -> None:
    """Atomic, and never overwrites."""
    try:
        os.link(temporary, final)
    except FileExistsError as exc:
        raise JobError(f"{final.name} already exists") from exc


def _summary_text(source: Path, sheet: str, changes: list) -> str:
    """The words of the one-page summary."""
    def short(value):
        """Cuts long text."""
        return value if len(value) <= 60 else value[:57] + "..."
    lines = ["Workbook change summary", f"Source: {short(source.name)}", f"Sheet: {short(sheet)}"]
    lines += [f"{c['cell']}: {short(c['old'])} → {short(c['new'])} (now {short(c['result'])})" for c in changes]
    lines.append("Checked: saved copy reopened; other cell contents unchanged; no formula errors. "
                 "Formatting, charts and engineering correctness were not checked.")
    return "\n".join(lines)


def _write_summary(desktop, text: str, path: Path) -> None:
    """Saves the summary as a one-page Writer document."""
    doc = desktop.loadComponentFromURL("private:factory/swriter", "_blank", 0, _props(Hidden=True))
    try:
        doc.Text.setString(text.replace("\n", "\r"))
        if doc.CurrentController.PageCount != 1:
            raise JobError("Summary does not fit on one page")
        doc.storeToURL(path.resolve().as_uri(), _props(FilterName="writer8"))
    finally:
        doc.close(True)


def run(source: Path, sheet: str, edits: dict, out: Path) -> dict:
    """Makes, verifies and records the changed copy."""
    source, out = Path(source).resolve(), Path(out).resolve()
    if source.suffix.lower() != ".ods" or not source.is_file():
        raise JobError("Give the full path of an existing .ods workbook")
    if (source.parent / f".~lock.{source.name}#").exists():
        raise JobError("The workbook is open. Save and close it first")
    if not 1 <= len(edits) <= 15:
        raise JobError("Give between 1 and 15 formula changes")
    if any(not str(f).startswith("=") for f in edits.values()):
        raise JobError("Every new formula must start with =")
    before = digest(source)
    key = json.dumps([str(source), before, sheet, edits], sort_keys=True)
    job = hashlib.sha256(key.encode()).hexdigest()[:12]
    out.mkdir(parents=True, exist_ok=True)
    book, note, receipt = (out / f"{source.stem}-{job}{ext}" for ext in (".ods", ".odt", ".json"))
    if receipt.exists():
        saved = json.loads(receipt.read_text("utf-8"))
        for path, key_name in ((book, "workbook_sha256"), (note, "summary_sha256")):
            if not path.is_file() or digest(path) != saved[key_name]:
                raise JobError(f"{path.name} was changed or removed after the job. Nothing was overwritten")
        return {**saved, "status": "already_done"}

    with tempfile.TemporaryDirectory(dir=out, prefix=".job-") as temp, office() as desktop:
        temp = Path(temp)
        with opened(desktop, source) as doc:
            original = _snapshot(doc)
            changes = _apply(doc, sheet, edits)
            expected = _snapshot(doc)
            if not book.exists():
                doc.storeToURL((temp / "book.ods").as_uri(), _props(FilterName="calc8"))
        candidate = book if book.exists() else temp / "book.ods"
        with opened(desktop, candidate) as doc:
            if _snapshot(doc) != expected:
                raise JobError("Saved workbook does not match the planned change")
        if expected.keys() != original.keys():
            raise JobError("Sheets changed unexpectedly")
        if candidate != book:
            _publish(candidate, book)
        checkpoint("after_workbook")

        text = _summary_text(source, sheet, changes)
        if not note.exists():
            _write_summary(desktop, text, temp / "note.odt")
            _publish(temp / "note.odt", note)
        with opened(desktop, note) as doc:
            if doc.Text.getString().replace("\r\n", "\n").replace("\r", "\n") != text:
                raise JobError("Existing summary differs from the expected one")
        checkpoint("after_summary")

        if digest(source) != before:
            raise JobError("The source changed during the job")
        result = {"status": "verified", "source": str(source), "source_sha256": before,
                  "workbook": str(book), "workbook_sha256": digest(book),
                  "summary": str(note), "summary_sha256": digest(note),
                  "changes": changes, "undo": str(receipt)}
        (temp / "receipt.json").write_text(json.dumps(result, indent=2), "utf-8")
        _publish(temp / "receipt.json", receipt)     # written last: it alone means complete
    return result


def undo(receipt: Path) -> dict:
    """Removes the two created files, only if neither has been edited since."""
    receipt = Path(receipt).resolve()
    saved = json.loads(receipt.read_text("utf-8"))
    pairs = [(Path(saved["workbook"]), saved["workbook_sha256"]), (Path(saved["summary"]), saved["summary_sha256"])]
    for path, expected in pairs:
        if path.parent != receipt.parent:
            raise JobError("The receipt points outside its folder")
        if (path.parent / f".~lock.{path.name}#").exists():
            raise JobError(f"Close {path.name} first")
        if path.exists() and digest(path) != expected:
            raise JobError(f"{path.name} has newer edits, so nothing was removed")
    for path, _ in pairs:
        path.unlink(missing_ok=True)
    receipt.unlink()
    return {"status": "undone"}


def main(argv=None) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    change = commands.add_parser("run")
    change.add_argument("source", type=Path)
    change.add_argument("--sheet", required=True)
    change.add_argument("--set", action="append", required=True, metavar="CELL==FORMULA", dest="edits")
    change.add_argument("--out", type=Path, default=Path("data/tethys/made"))
    commands.add_parser("undo").add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "undo":
            result = undo(args.receipt)
        else:
            pairs = [item.partition("=") for item in args.edits]
            edits = {cell.strip().upper(): formula for cell, _, formula in pairs}
            if len(edits) != len(pairs):
                raise JobError("A cell was given twice")
            result = run(args.source, args.sheet, edits, args.out)
    except (JobError, OSError, ValueError, KeyError) as exc:
        print(f"Not done: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
