"""
core/self_patch.py

Lets Hestia propose a repair for a fault in her own code. She never changes the running program: the change is made in a
copy, the tests run there in a separate process, and only a repair that passes is shown to you. It is put in place after your
yes, with the old files kept, and takes effect after a restart.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

#: Never touched by a repair: what protects you, what holds your data, and the tests that judge the repair.
FORBIDDEN = re.compile(r"^(?:tests/|data/|logs/|config/|\.|core/(?:policy|ledger|vault|sandbox|untrusted|self_patch|crypto_store|web_auth|request_origin|device_web|devices)\.py|scripts/)|\.\.")


def faults(log: Path, most: int = 5) -> list[dict]:
    """The errors that occurred most often, from the log.

    Args:
        log (Path): Hestia's log file.
        most (int): How many. Defaults to ``5``.

    Returns:
        list[dict]: ``error``, ``file``, ``line``, ``count`` and ``trace``.
    """
    if not log.exists():
        return []
    text, seen = log.read_text(encoding="utf-8", errors="replace")[-3_000_000:], {}
    for block in text.split("Traceback (most recent call last):")[1:]:
        lines = block.splitlines()
        end = next((i for i, ln in enumerate(lines[1:], 1) if ln and not ln.startswith(" ")), None)
        if end is None:
            continue
        where = [m for m in (re.search(r'File "(?:.*?[\\/])?((?:core|modules)[\\/][\w\\/]+\.py)", line (\d+)', ln) for ln in lines[:end]) if m]
        if not where:
            continue
        k = (where[-1][1].replace("\\", "/"), int(where[-1][2]), lines[end].split(":")[0])
        row = seen.setdefault(k, {"error": lines[end][:200], "file": k[0], "line": k[1], "count": 0, "trace": "\n".join(lines[:end + 1])[-2500:]})
        row["count"] += 1
    return sorted(seen.values(), key=lambda r: -r["count"])[:most]


def propose(root: Path, fault: dict, think: Callable[[str], Optional[str]], *, tests: Optional[list[str]] = None, seconds: int = 900, store: str = "data/hecate/repairs") -> dict:
    """Ask for a repair and test it in a copy.

    Args:
        root (Path): Hestia's folder.
        fault (dict): From ``faults``.
        think (Callable[[str], Optional[str]]): Asks the language model for JSON.
        tests (Optional[list[str]]): What to run; the whole suite when omitted. Optional.
        seconds (int): Longest test run. Defaults to ``900``.
        store (str): Where repairs are kept, below the root. Defaults to ``'data/hecate/repairs'``.

    Returns:
        dict: ``ok``, ``why``, and for a good one ``id``, ``file``, ``old`` and ``new``.
    """
    name = fault["file"]
    file = root / name
    if FORBIDDEN.search(name) or not file.exists():
        return {"ok": False, "why": f"{name} is not a file I may repair"}
    code = file.read_text(encoding="utf-8")
    rows = code.splitlines()
    a, b = max(0, fault["line"] - 60), fault["line"] + 40
    prompt = ("A Python program failed. Give the smallest repair of the cause, not of the symptom. Reply with JSON only: "
              "{\"old\": \"exact lines to replace, copied from the file\", \"new\": \"the lines instead\", \"why\": \"one sentence\"}.\n\n"
              f"Error:\n{fault['trace']}\n\n{name}, lines {a + 1} to {min(b, len(rows))}:\n" + "\n".join(rows[a:b]))
    m = re.search(r"\{.*\}", think(prompt) or "", re.S)
    try:
        fix = json.loads(m[0]) if m else {}
    except ValueError:
        fix = {}
    old, new = str(fix.get("old") or ""), str(fix.get("new") or "")
    if not old.strip() or code.count(old) != 1 or old == new or len(new) > 6000:
        return {"ok": False, "why": "the language model gave no usable repair"}
    after = code.replace(old, new)
    try:
        compile(after, name, "exec")
    except SyntaxError as exc:
        return {"ok": False, "why": f"the repair isn't valid Python: {exc.msg}"}
    with tempfile.TemporaryDirectory(prefix="hestia-repair-") as tmp:
        copy = Path(tmp) / "hestia"
        shutil.copytree(root, copy, ignore=shutil.ignore_patterns("data", "logs", ".git", "__pycache__", ".env", "*.gguf", "models", "google_credentials.json", ".venv"))
        (copy / name).write_text(after, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *(tests or ["tests"])], cwd=copy, capture_output=True, text=True, timeout=seconds, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return {"ok": False, "why": "the tests took too long"}
        if r.returncode != 0:
            return {"ok": False, "why": "the tests fail with it: " + " ".join(r.stdout.splitlines()[-3:])[-300:]}
    n = time.strftime("%Y%m%d-%H%M%S")
    row = {"id": n, "ok": True, "file": name, "old": old, "new": new, "why": str(fix.get("why") or "")[:300], "error": fault["error"], "state": "waiting"}
    (root / store).mkdir(parents=True, exist_ok=True)
    (root / store / f"{n}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    return row


def apply(root: Path, number: str, store: str = "data/hecate/repairs") -> str:
    """Put a tested repair in place.

    Args:
        root (Path): Hestia's folder.
        number (str): Its id.
        store (str): Where repairs are kept. Defaults to ``'data/hecate/repairs'``.

    Returns:
        str: The file.

    Raises:
        ValueError: When it doesn't exist or the file has changed since.
    """
    p = root / store / f"{Path(number).name}.json"
    if not p.exists():
        raise ValueError("There is no such repair")
    row = json.loads(p.read_text(encoding="utf-8"))
    file = root / row["file"]
    code = file.read_text(encoding="utf-8")
    if row["state"] != "waiting" or FORBIDDEN.search(row["file"]) or code.count(row["old"]) != 1:
        raise ValueError("The file has changed since, so this repair no longer fits")
    (root / store / f"{row['id']}.before").write_text(code, encoding="utf-8")
    file.write_text(code.replace(row["old"], row["new"]), encoding="utf-8")
    p.write_text(json.dumps({**row, "state": "applied"}, indent=1), encoding="utf-8")
    return str(row["file"])
