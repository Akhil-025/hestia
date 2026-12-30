"""
modules/hestia/project_skills.py

Words for the PV project (``core/pv_project.py``): start it from a CSV file, correct it, and ask how it stands. It makes files and an email
draft. Nothing here can send anything.
"""
from __future__ import annotations

import csv
import os
import re
import time
from pathlib import Path
from typing import Any

from core import pv_project
from core.local_files import homes, pick
from core.skills import Skills, confirm
from modules.hestia.joint_skills import _mine

SKILLS = Skills("hestia")
_WORDS = {w: n for n, w in enumerate("four five six seven eight nine ten eleven twelve thirteen fourteen".split(), 4)}
_SLIDES = rf"(?P<n>\d+|{'|'.join(_WORDS)}) slides"
_COUNT = 3000                                                     # CSV files looked at when you name none


def _is_pv(path: Path) -> bool:
    """Whether a CSV file has the columns of PV readings.

    Args:
        path (Path): The file.

    Returns:
        bool: True if so.
    """
    from modules.hephaestus.pv_analysis import FIELDS
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return set(FIELDS) <= {h.strip() for h in next(csv.reader(f), [])}
    except (OSError, UnicodeDecodeError, csv.Error):
        return False


def _latest() -> Path | None:
    """Your newest file of PV readings.

    Returns:
        Path | None: The file, or None.
    """
    found = []
    for home in homes():
        for at, dirs, files in os.walk(home):
            dirs[:] = [d for d in dirs if not d.startswith((".", "$")) and d.lower() not in ("node_modules", "appdata", "venv", "site-packages", "data")][: 200]
            if len(Path(at).relative_to(home).parts) > 4:
                dirs[:] = []
            for f in files:
                if f.lower().endswith(".csv") and len(found) < _COUNT:
                    p = Path(at) / f
                    try:
                        found.append((p.stat().st_mtime, p))
                    except OSError:
                        continue
    return next((p for _, p in sorted(found, reverse=True) if _is_pv(p)), None)


def _go(core: Any, project: dict) -> tuple[str, dict]:
    """Queue the current revision and wait a moment for it.

    Args:
        core (Any): Hestia's core module.
        project (dict): The record.

    Returns:
        tuple[str, dict]: How it stands.

    Raises:
        ValueError: When the background services aren't running or the job failed.
    """
    p = getattr(core, "platform", None)
    if p is None:
        raise ValueError("The background services aren't running, so I can't work on a project")
    if project["done"] >= project["revision"]:
        return pv_project.tell(project), {"project": project["id"], "revision": project["done"]}
    n = p.jobs.add("pv", f"PV project {project['name']}, revision {project['revision']}", once=f"pv {project['id']} {project['revision']}", tries=3, id=project["id"], revision=project["revision"])
    end = time.monotonic() + float(getattr(core, "project_wait", 40.0))
    while time.monotonic() < end:
        job = p.jobs.get(n)
        if job["state"] == "done":
            now = pv_project.load(project["name"])
            return pv_project.tell(now), {"project": now["id"], "revision": now["done"], "files": (job["result"] or {}).get("files", []), "job": n}
        if job["state"] in ("failed", "cancelled"):
            raise ValueError(f"I stopped: {job['error'] or 'the job was cancelled'}")
        time.sleep(0.2)
    why = p._ready() if p.jobs.get(n)["state"] == "waiting" else ""
    if why:
        return f"{project['name']} is queued as job {n}. It starts by itself once the computer is free ({why}). Nothing will be sent.", {"project": project["id"], "job": n, "status": "pending"}
    return f"I'm working on {project['name']} (job {n}) and will tell you when it's done, also after a restart. Nothing will be sent.", {"project": project["id"], "job": n, "status": "pending"}


def _loose(m: dict) -> bool:
    """Whether a longer request asks for the whole project.

    Args:
        m (dict): ``all``, the request, if the wide phrase matched.

    Returns:
        bool: True when it names PV readings and at least two of the documents, or when a narrow phrase matched.
    """
    t = m.get("all")
    if not t:
        return True
    made = sum(bool(re.search(p, t, re.I)) for p in (r"\b(?:workbook|spreadsheet)\b", r"\b(?:paper|report)\b", r"\b(?:presentation|slides|deck)\b"))
    return made >= 2 and bool(re.search(r"\b(?:pv|bifacial|solar)\b", t, re.I) and re.search(r"\b(?:readings|measurements|data)\b", t, re.I))


@SKILLS.add("pv_project_run",
            r"(?:run|start|do|make) (?:the |a |my )?pv (?:project|study|analysis) (?:on|from|with|for) (?P<f>\"[^\"]+\"|.+?\.csv)(?:,? (?:and )?(?:called|named) (?P<name>[\w .-]+?))?(?:,? (?:and |with )?(?:a |an )?(?:email )?draft(?: an email)? (?:to|for) (?P<to>[^\s,]+@[^\s,]+))?",
            r"(?P<all>.{30,600})", check=_loose)
def pv_run(core: Any, text: str, m: dict) -> Any:
    """Turn PV readings into a checked workbook, a report, slides and an email draft. Sends nothing.

    Say, for example: "run the pv project on C:/lab/readings.csv called Reflector test".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``f`` the file, ``name`` and ``to``, or ``all``, the whole request.

    Returns:
        Any: What was made, or a question about which file you mean.

    Raises:
        ValueError: When no readings can be found.
    """
    _mine()
    path = Path(m["path"]) if m.get("path") else pick(m.get("f") or text, (".csv",)) if m.get("f") or ".csv" in text.lower() else None
    if path is None and (m.get("f") or ".csv" in text.lower()):
        raise ValueError("I can't find that CSV file. Give its full path in quotes")
    to = re.search(r"[^\s,;<>]+@[^\s,;<>]+\.\w+", text)
    to = m.get("to") or (to[0] if to else "")
    if path is None:
        path = _latest()
        if path is None:
            raise ValueError("I found no CSV file with the columns setup, tilt_deg, Pm_W and G_W_m2. Say \"run the pv project on\" and its path")
        return confirm("pv_project_run", {"path": str(path), "to": to}, f"The newest PV readings I found are {path}, from {time.strftime('%d %b %Y, %H:%M', time.localtime(path.stat().st_mtime))}. "
                       "I'd make a workbook, report, slides and an email draft from them, and send nothing.", f"run the PV project on {path.name}")
    if m.get("path") and not m.get("sure"):
        raise ValueError("Tell me which file you mean")
    return _go(core, pv_project.create(path, (m.get("name") or "").strip(), to))


def _records(project: dict, words: str) -> dict:
    """What an exclusion means for the readings.

    Args:
        project (dict): The record.
        words (str): Such as "records 4 to 7", "session S2" or "readings from 10:00 to 10:30".

    Returns:
        dict: As for ``pv_analysis.quality``.

    Raises:
        ValueError: When it isn't clear which readings are meant.
    """
    from core.odf_tools import csv_rows
    head, *rows = csv_rows((pv_project.folder(project) / "readings.csv").read_text(encoding="utf-8-sig"))
    head = [h.strip() for h in head]
    w = re.sub(r"^(?:the |all )", "", words.strip().strip("\"."), flags=re.I)
    if m := re.fullmatch(r"(?:records?|readings?|rows?) ((?:\d+(?:\s*(?:to|-|–|through)\s*\d+)?(?:\s*,\s*|\s*,?\s*and\s+)?)+)", w, re.I):
        out: set[int] = set()
        for a, b in re.findall(r"(\d+)(?:\s*(?:to|-|–|through)\s*(\d+))?", m[1]):
            lo, hi = int(a), int(b or a)
            if not 1 <= lo <= hi <= len(rows):
                raise ValueError(f"The records go from 1 to {len(rows)}")
            out |= set(range(lo, hi + 1))
        return {"records": sorted(out), "why": f"you excluded {w}"}
    if m := re.fullmatch(r"(?:readings|records|everything)?\s*(?:from|between) (\d{1,2}:\d{2}) (?:to|and|until) (\d{1,2}:\d{2})(?: (?:in|of|on) (?:session )?(\S+))?", w, re.I):
        if "time" not in head:
            raise ValueError("The readings have no time column, so name the records instead")
        lo, hi = (tuple(map(int, x.split(":"))) for x in (m[1], m[2]))
        got = []
        for n, r in enumerate(rows, 1):
            row = dict(zip(head, r))
            t = re.search(r"(\d{1,2}):(\d{2})", row["time"])
            if t and lo <= (int(t[1]), int(t[2])) <= hi and (not m[3] or row.get("session", "").strip().lower() == m[3].lower()):
                got.append(n)
        if not got:
            raise ValueError("No reading falls in that time")
        return {"records": got, "why": f"you excluded {w}"}
    names = {re.sub(r"_(?:deg|w|m2)\b.*", "", h.lower()): h for h in head}
    if m := re.fullmatch(r"(?:the )?(\w+) (.+)", w):
        column = names.get(m[1].lower()) or names.get(m[1].lower().rstrip("s"))
        if column:
            return {"column": column, "values": [v.strip() for v in re.split(r"\s*,\s*|\s+and\s+", m[2]) if v.strip()], "why": f"you excluded {w}"}
    for column in ("setup", "session"):
        if column in head and any(dict(zip(head, r))[column].strip().lower() == re.sub(r" (?:setup|session|reflector)$", "", w.lower()) for r in rows):
            return {"column": column, "values": [re.sub(r" (?:setup|session|reflector)$", "", w, flags=re.I)], "why": f"you excluded {w}"}
    if re.search(r"fault", w, re.I):
        raise ValueError("I can't tell which readings the fault covers. Readings with a filled fault column are already left out; for others say, for example, \"exclude records 12 to 18\" or \"exclude readings from 10:00 to 10:30\"")
    raise ValueError("I can't tell which readings you mean. Say, for example, \"exclude records 4 to 7\", \"exclude session S2\" or \"exclude readings from 10:00 to 10:30\"")


def _have(m: dict) -> bool:
    """Whether there is a PV project to correct, so that these words mean nothing else.

    Args:
        m (dict): The parts of the phrase.

    Returns:
        bool: True if so.
    """
    return any(pv_project.HOME.glob("*/project.json"))


@SKILLS.add("pv_project_correct",
            rf"(?:actually,? |now )?(?:in the pv project,? )?(?:exclude|leave out|drop) (?P<x>(?:the )?(?:records?|readings?|rows?|session|setup|tilt|sensor)\b.+?)(?:,? and make the (?:deck|slides|presentation) (?:have )?{_SLIDES})?",
            r"(?:actually,? |now )?in the pv project,? (?:exclude|leave out|drop) (?P<x2>.+)",
            rf"(?:actually,? |now )?(?:in the pv project,? )?make the (?:deck|slides|presentation) (?:have )?{_SLIDES.replace('<n>', '<n2>')}",
            r"(?:address|send) the pv (?:project )?draft to (?P<to>[^\s,]+@[^\s,]+)", check=_have)
def pv_correct(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Correct the PV project. It makes a new revision, remakes what the correction touches and keeps the old files.

    Say, for example: "in the pv project exclude session S2".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``x`` what to leave out, ``n`` how many slides, ``to`` the address for the draft.

    Returns:
        tuple[str, dict]: How it stands.
    """
    _mine()
    p = pv_project.load()
    x, n, to = m.get("x") or m.get("x2"), m.get("n") or m.get("n2"), m.get("to", "").rstrip(".")
    if not (x or n or to):
        raise ValueError("Tell me what to change, such as \"in the pv project exclude session S2\" or \"make the deck eight slides\"")
    return _go(core, pv_project.correct(p, without=[_records(p, x)] if x else None, slides=(_WORDS.get(n.lower()) or int(n)) if n else 0, to=to))


@SKILLS.add("pv_project_show", r"(?:show|how is|what about|status of)(?: me)? (?:the |my )?pv project(?: (?!on\b|from\b|with\b)(?P<name>.+))?")
def pv_show(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """How the PV project stands: what counts, the main result, the files and what to look at.

    Say, for example: "show the pv project".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``name``.

    Returns:
        tuple[str, dict]: How it stands.
    """
    _mine()
    p = pv_project.load(m.get("name", ""))
    return pv_project.tell(p), {"project": p["id"], "revision": p["done"], "revisions": sorted(map(int, p["history"]))}
