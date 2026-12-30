"""Change formulas in a copy of a Calc workbook from chat, and undo it.

The work runs in modules/tethys/office/calc_job.py, in a Python that has LibreOffice's UNO bindings.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from core.skills import Skills, confirm, plural
from modules.tethys.file_skills import here
from modules.tethys.office_check import check

SKILLS = Skills("tethys")
_OFFICE = Path(__file__).with_name("office")
_OUT = Path("data") / "tethys" / "made"
_CELL = r"\$?[A-Z]{1,3}\$?\d+"


def _python() -> str:
    """Returns a Python that can import uno: a set one, this one, or the one shipped with LibreOffice."""
    if os.getenv("HESTIA_LO_PYTHON"):
        return os.environ["HESTIA_LO_PYTHON"]
    if find_spec("uno"):
        return sys.executable
    found = shutil.which("soffice")
    homes = [Path(found).resolve().parent] if found else []
    homes += [Path(os.environ[v]) / "LibreOffice" / "program" for v in ("ProgramFiles", "ProgramFiles(x86)") if os.getenv(v)]
    homes.append(Path("/usr/bin"))
    for home in homes:
        for name in ("python.exe", "python3"):
            if (home / name).is_file():
                return str(home / name)
    raise ValueError("I can't find LibreOffice's Python. Install LibreOffice, or set HESTIA_LO_PYTHON to its path")


def run_in_office(script: str, *args: str) -> dict:
    """Run one of the files in ``modules/tethys/office`` with a Python that can control LibreOffice.

    Args:
        script (str): The file's name.
        *args (str): Its arguments.

    Returns:
        dict: What it printed.

    Raises:
        ValueError: With its reason, when it refused or didn't finish.
    """
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        done = subprocess.run([_python(), str(_OFFICE / script), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("The workbook job didn't finish, so don't treat it as done") from exc
    if done.returncode:
        lines = done.stderr.strip().splitlines() or ["The workbook job failed"]
        raise ValueError(lines[-1])
    return json.loads(done.stdout)


def _job(*args: str) -> dict:
    """Runs the workbook job and returns its receipt, or raises ValueError with its reason."""
    return run_in_office("calc_job.py", *args)


def _edits(text: str) -> dict:
    """Splits "C1 to =A1/B1 and C2 to =A2/B2" into {cell: formula}."""
    starts = list(re.finditer(rf"(?:^|\s*,\s*|\s+and\s+)({_CELL})\s+(?:to\s+)?(?==)", text, re.I))
    if not starts or starts[0].start() != 0:
        raise ValueError("Say each change like: C1 to =A1/B1")
    out = {}
    for n, m in enumerate(starts):
        cell = m[1].replace("$", "").upper()
        if cell in out:
            raise ValueError(f"{cell} was given twice")
        out[cell] = text[m.end():starts[n + 1].start() if n + 1 < len(starts) else len(text)].strip()
    return out


@SKILLS.add("tethys_calc_edit",
            rf"(?:in|edit) (?:the (?:workbook|spreadsheet) )?(?P<f>\"[^\"]+\.ods\"|.+?\.ods),? (?:on )?sheet (?P<s>\"[^\"]+\"|[^\s,]+),? (?:set|change) (?P<e>{_CELL}\s+(?:to\s+)?=.+)")
def calc_edit(te: Any, text: str, m: dict) -> Any:
    """Change formulas in a copy of a workbook. Asks first; the original stays as it is.

    Say, for example: "in C:/lab/pv.ods sheet Data set C1 to =A1/B1".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``f`` the file, ``s`` the sheet, ``e`` the changes.

    Returns:
        Any: A question, or what was made.
    """
    here(te)
    path = Path(m["f"].strip('"')).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f"I need the full path of an existing .ods file, and {path} isn't one")
    sheet, edits = m["s"].strip('"'), _edits(m["e"])
    if not m.get("sure"):
        plan = "; ".join(f"{cell} to {formula}" for cell, formula in edits.items())
        return confirm("tethys_calc_edit", {"f": str(path), "s": sheet, "e": m["e"]},
                       f"I'd copy {path.name}, set {plan} on sheet {sheet} in the copy, check it and write a one-page summary.",
                       f"change {plural(len(edits), 'formula')} in a copy of {path.name}")
    args = ["run", str(path), "--sheet", sheet, "--out", str(_OUT.resolve())]
    for cell, formula in edits.items():
        args += ["--set", f"{cell}={formula}"]
    got = _job(*args)
    now = "; ".join(f"{c['cell']} is now {c['result']}" for c in got["changes"])
    return (f"Done and checked: {now}.\nWorkbook: {got['workbook']}\nSummary: {got['summary']}\n"
            "Your original is unchanged. Say \"undo the last workbook change\" to remove these two files."), got


@SKILLS.add("tethys_office_check", r"check (?:the |my )?last (?:workbook|spreadsheet|calc) (?:change|edit|job)")
def office_check(te: Any, text: str, m: dict) -> tuple[str, dict]:
    """Reopen the latest changed workbook and count its sheets and formula errors. Changes nothing.

    Say, for example: "check the last workbook change".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What was found.
    """
    books = sorted(_OUT.glob("*.ods"), key=lambda p: p.stat().st_mtime) if _OUT.is_dir() else []
    if not books:
        return "There is no changed workbook to check.", {"status": "missing"}
    got = check(books[-1])
    return f"{books[-1].name} reopens: {got['sheets']} sheet(s), {got['formula_errors']} formula error(s).", {**got, "file": str(books[-1])}


@SKILLS.add("tethys_calc_undo", r"undo (?:the |my )?(?:last )?(?:workbook|spreadsheet|calc) (?:change|edit|job)")
def calc_undo(te: Any, text: str, m: dict) -> Any:
    """Remove the latest changed copy and its summary, unless you edited them.

    Say, for example: "undo the last workbook change".

    Args:
        te (Any): Tethys.
        text (str): The request.
        m (dict): ``r``, the receipt that was asked about.

    Returns:
        Any: A question, or what was removed.
    """
    here(te)
    receipts = sorted(_OUT.glob("*.json"), key=lambda p: p.stat().st_mtime) if _OUT.is_dir() else []
    if not receipts:
        raise ValueError("There is no workbook change to undo")
    if not m.get("sure"):
        name = receipts[-1].stem
        return confirm("tethys_calc_undo", {"r": receipts[-1].name}, f"I'd remove {name}.ods and its summary. Your original stays.", "undo the workbook change")
    chosen = _OUT / Path(m.get("r") or "").name
    if chosen not in receipts:
        raise ValueError("That change is no longer there")
    _job("undo", str(chosen.resolve()))
    return f"Removed {chosen.stem}.ods and its summary.", {"status": "undone"}
