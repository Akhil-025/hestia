"""
core/pv_project.py

From a file of PV readings to a workbook, a report, slides and an email draft, as one job that survives a crash. Hephaestus calculates,
Tethys builds the workbook in Calc and compares it with Hephaestus's numbers, and the documents take every figure from that one table.

* Nothing is sent. The email is a file you open and send yourself.
* A correction makes a new revision. What it doesn't touch is used again; older revisions stay as they were.
* Each file is recorded with what it was made from, so "what changed" and "is this out of date" have an answer.
* A restart goes on after the last finished file. Files are written aside and then put in place, so there is never half a file.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core.jobs import GiveUp

logger = logging.getLogger(__name__)
HOME = Path("data") / "hephaestus" / "pv"
MAX_RECORDS, SLIDES = 5000, (4, 14)
_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_MARKS = "osD^vPX*"
#: Raise it when the documents are made differently, so that old files aren't taken for new ones.
_LAYOUT = 1


def digest(path: Path) -> str:
    """The SHA-256 of a file.

    Args:
        path (Path): The file.

    Returns:
        str: In hexadecimal.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path: Path, doc: dict) -> None:
    """Save JSON so that a crash leaves the old or the new text, never a mixture.

    Args:
        path (Path): The file.
        doc (dict): What to save.
    """
    aside = path.with_name(path.name + ".new")
    aside.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(aside, path)


def load(name: str = "") -> dict:
    """A project's record.

    Args:
        name (str): Its name or a part of it; the latest when empty. Defaults to ``''``.

    Returns:
        dict: The record.

    Raises:
        ValueError: When there is none.
    """
    rows = []
    for f in HOME.glob("*/project.json"):
        try:
            rows.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            logger.warning("%s can't be read", f)
    want = name.lower().strip()
    rows = [r for r in rows if not want or want in r["name"].lower()]
    if not rows:
        hint = f" called {name}" if name else ' yet. Say "run the pv project on" and the CSV file'
        raise ValueError(f"There is no PV project{hint}")
    return max(rows, key=lambda r: r["changed"])


def folder(project: dict) -> Path:
    """Where a project lives.

    Args:
        project (dict): The record.

    Returns:
        Path: The folder.
    """
    return HOME / project["id"]


def create(source: Path, name: str = "", to: str = "") -> dict:
    """Start a project: check the file and keep an untouched copy of it.

    Args:
        source (Path): A CSV file with the readings.
        name (str): What to call it; the file's name when empty. Defaults to ``''``.
        to (str): The address for the email draft. Defaults to ``''``.

    Returns:
        dict: The record, with revision 1 still to be made.

    Raises:
        ValueError: When the file isn't usable.
    """
    from core.odf_tools import csv_rows
    from modules.hephaestus.pv_analysis import study
    if source.stat().st_size > 4_000_000:
        raise ValueError("The file is larger than 4 MB. Split it first")
    raw = source.read_bytes()
    try:
        rows = csv_rows(raw.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ValueError("The file isn't UTF-8 text. Save it as CSV UTF-8") from exc
    if len(rows) - 1 > MAX_RECORDS:
        raise ValueError(f"The file has {len(rows) - 1} records; I take up to {MAX_RECORDS}")
    study(rows)
    title = name.strip() or source.stem
    key = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "pv"
    project = {"id": f"{key}-{hashlib.sha256(raw + title.encode()).hexdigest()[:8]}", "name": title, "source": str(source.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
               "to": to, "without": [], "slides": 7, "revision": 1, "done": 0, "changed": time.time(), "history": {}}
    home = folder(project)
    if (home / "project.json").exists():
        return json.loads((home / "project.json").read_text(encoding="utf-8"))
    home.mkdir(parents=True, exist_ok=True)
    keep = home / "readings.csv"
    if not keep.exists():
        aside = home / "readings.new"
        aside.write_bytes(raw)
        os.replace(aside, keep)
    _write(home / "project.json", project)
    return project


def correct(project: dict, *, without: Optional[list] = None, slides: int = 0, to: str = "") -> dict:
    """Change what the next revision is made from. The finished ones aren't touched.

    Args:
        project (dict): The record.
        without (Optional[list]): More exclusions, as for ``pv_analysis.quality``. Optional.
        slides (int): How many slides; 0 leaves it. Defaults to ``0``.
        to (str): Another address for the draft. Defaults to ``''``.

    Returns:
        dict: The changed record.

    Raises:
        ValueError: When the exclusion matches nothing, leaves nothing, or the number of slides can't be made.
    """
    from core.odf_tools import csv_rows
    from modules.hephaestus.pv_analysis import study
    p = {**project, "without": [*project["without"], *(w for w in without or [] if w not in project["without"])], "slides": slides or project["slides"], "to": to or project["to"]}
    if not SLIDES[0] <= p["slides"] <= SLIDES[1]:
        raise ValueError(f"I can make {SLIDES[0]} to {SLIDES[1]} slides")
    if all(p[k] == project[k] for k in ("without", "slides", "to")):
        raise ValueError("That is how the project already is, so nothing changes")
    got = study(csv_rows((folder(p) / "readings.csv").read_text(encoding="utf-8-sig")), p["without"])
    if slides:
        most = len(_slides(p, got, Path("figure.png"), 99))
        if slides > most:
            raise ValueError(f"These data fill at most {most} slides without padding")
    p.update(revision=project["revision"] + 1 if project["done"] >= project["revision"] else project["revision"], changed=time.time())
    _write(folder(p) / "project.json", p)
    return p


# -- the pieces ---------------------------------------------------------------------------------------
def _n(x: Optional[float], digits: int = 4) -> str:
    """A number for reading.

    Args:
        x (Optional[float]): The number.
        digits (int): Significant digits. Defaults to ``4``.

    Returns:
        str: The number, or a dash.
    """
    return "–" if x is None else f"{x:#.{digits}g}"


def _range(row: dict) -> str:
    """A comparison in words.

    Args:
        row (dict): From ``pv_analysis.compare``.

    Returns:
        str: Such as "+9.2 % (95 % range +8.1 to +10.3)".
    """
    s = f"{row['percent']:+.1f} %"
    return s + (f" (95 % range {row['low']:+.1f} to {row['high']:+.1f})" if row["low"] is not None else "")


def _finding(got: dict) -> str:
    """The main result in one sentence, no stronger than the data allow.

    Args:
        got (dict): From ``pv_analysis.study``.

    Returns:
        str: The sentence.
    """
    c = got["compare"]
    if not c["rows"]:
        return "The setups can't be compared with a plain module from these data."
    best = max(c["rows"], key=lambda r: r["percent"])
    s = f"The largest difference from {c['baseline']} is {best['setup']} at {best['tilt']}°: {_range(best)} in mean Pm/G."
    return s + ("" if c["conclusive"] else " This isn't proof that the reflector causes it; see the limits.")


def _tables(got: dict) -> tuple[list, list]:
    """The two tables for reading.

    Args:
        got (dict): From ``pv_analysis.study``.

    Returns:
        tuple[list, list]: The averages, and the comparison with the plain module.
    """
    means = [["Setup", "Tilt (°)", "n", "Mean Pm/G (m²)", "SD (m²)"]] + [[g["setup"], g["tilt"], g["n"], _n(g["mean"]), _n(g["sd"], 2)] for g in got["groups"]]
    diff = [["Setup", "Tilt (°)", f"Against {got['compare']['baseline']}", "Reading"]] + [[r["setup"], r["tilt"], _range(r), r["verdict"]] for r in got["compare"]["rows"]]
    return means, diff


def _figure(got: dict, path: Path) -> bool:
    """Draw the averages by tilt.

    Args:
        got (dict): From ``pv_analysis.study``.
        path (Path): The PNG to write.

    Returns:
        bool: False when there are too many setups to tell apart.
    """
    names = sorted({g["setup"] for g in got["groups"]})
    if len(names) > len(_COLOURS):
        return False
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8.2, 5), dpi=170, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    tilts = sorted({float(g["tilt"]) for g in got["groups"]})
    gap = min((b - a for a, b in zip(tilts, tilts[1:])), default=10) * 0.04
    for i, name in enumerate(names):
        rows = [g for g in got["groups"] if g["setup"] == name]
        x = [float(g["tilt"]) + (i - (len(names) - 1) / 2) * gap for g in rows]      # side by side, so the bars don't hide each other
        ax.errorbar(x, [g["mean"] for g in rows], yerr=[g["sd"] or 0 for g in rows], color=_COLOURS[i], marker=_MARKS[i], markersize=8, markeredgecolor="white", linewidth=2, elinewidth=1.4, capsize=3, label=name)
    ax.set_xticks(tilts)
    ax.set_xlabel("Tilt (degrees)", color="#666666")
    ax.set_ylabel("Mean Pm/G (m²)", color="#666666")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    if len(names) > 1:
        ax.legend(frameon=False, labelcolor="#333333", loc="upper left", bbox_to_anchor=(0, 1.12), ncols=min(4, len(names)))
    fig.tight_layout()
    fig.savefig(path)
    return True


def _order(project: dict, got: dict) -> dict:
    """What the workbook is built from.

    Args:
        project (dict): The record.
        got (dict): From ``pv_analysis.study``.

    Returns:
        dict: Plain values for ``modules/tethys/office/pv_book.py``.
    """
    from core.odf_tools import csv_rows
    header, *rows = csv_rows((folder(project) / "readings.csv").read_text(encoding="utf-8-sig"))
    raw = [dict(zip([h.strip() for h in header], r)) for r in rows]
    records = []
    for r, was in zip(got["records"], raw):
        ok = "ratio" in r
        records.append({"record": r["record"], "session": r["session"], "setup": was["setup"].strip(), "tilt": float(r["tilt"]) if ok else was["tilt_deg"], "power": float(r["power"]) if ok else was["Pm_W"],
                        "irradiance": float(r["irradiance"]) if ok else was["G_W_m2"], "use": int(r["state"] == "Included"), "ratio": r.get("ratio")})
    return {"records": records, "setups": sorted({g["setup"] for g in got["groups"]}), "tilts": sorted({float(g["tilt"]) for g in got["groups"]}), "groups": [{**g, "tilt": float(g["tilt"])} for g in got["groups"]],
            "exclusions": [[r["record"], r["state"], r["why"]] for r in got["records"] if r["state"] != "Included"] or [["", "", "Every record counts"]],
            "provenance": [["Project", project["name"]], ["Revision", project["revision"]], ["Source file", Path(project["source"]).name], ["Source SHA-256", project["sha256"]],
                           ["Pm/G", "Power divided by irradiance, in m². It is not an efficiency."], ["Your turn", "Set Use to 0 or 1 on the Data sheet; Summary and the chart follow."]]}


def _book(project: dict, got: dict, path: Path) -> dict:
    """Make the workbook in Calc and have Calc's results compared with Python's; without LibreOffice, a plain one with fixed values.

    Args:
        project (dict): The record.
        got (dict): From ``pv_analysis.study``.
        path (Path): Where to put it.

    Returns:
        dict: ``checked`` and either the comparison or ``why`` it couldn't be made.

    Raises:
        ArithmeticError: When Calc and Python disagree.
    """
    from modules.tethys.office_skills import run_in_office
    order = path.with_suffix(".order.json")
    order.write_text(json.dumps(_order(project, got), default=str), encoding="utf-8")
    try:
        return {"checked": True, **run_in_office("pv_book.py", str(order), str(path))}
    except ValueError as exc:
        why = str(exc)
        if re.search(r" in Calc|chart is missing", why):                         # they disagree: that must stop the project, not be worked around
            raise ArithmeticError(why) from exc
        logger.warning("The workbook is made without Calc: %s", why)
    finally:
        order.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    from core.odf_tools import _sheet
    from odf.opendocument import OpenDocumentSpreadsheet
    doc = OpenDocumentSpreadsheet()
    _sheet(doc, "Summary", [["Setup", "Tilt (deg)", "n", "Mean Pm/G (m2)", "Sample SD (m2)"]] + [[g["setup"], str(g["tilt"]), g["n"], repr(g["mean"]), repr(g["sd"]) if g["sd"] is not None else ""] for g in got["groups"]])
    _sheet(doc, "Data", [["Record", "State", "Reason", "Pm/G (m2)"]] + [[r["record"], r["state"], r["why"], repr(r["ratio"]) if r["state"] == "Included" else ""] for r in got["records"]])
    doc.save(str(path))
    return {"checked": False, "why": why}


def _report(project: dict, got: dict, figure: Optional[Path], book: dict, path: Path) -> None:
    """Write the report.

    Args:
        project (dict): The record.
        got (dict): From ``pv_analysis.study``.
        figure (Optional[Path]): The drawing, if there is one.
        book (dict): What came of the workbook.
        path (Path): Where to put it.
    """
    from core.odf_report import document
    n, c, (means, diff) = got["counts"], got["compare"], _tables(got)
    out = [r for r in got["records"] if r["state"] != "Included"]
    blocks: list = [
        ("h", "Summary"), ("p", _finding(got)),
        ("p", f"{sum(n.values())} records were read. {n['Included']} count, {n['Excluded']} are excluded and {n['Check']} wait for your check."),
        ("h", "Method"), ("p", "Each reading's maximum power Pm (W) was divided by its irradiance G (W/m²). Pm/G has the unit m². It is not an efficiency, because the module's area isn't part of it."),
        ("p", "Readings were averaged by setup and tilt with equal weight. SD is the sample standard deviation. The averages were calculated twice in Python, once with exact fractions"
              + (f", and again by Calc from the workbook's own formulas. {book['cells']} results agree." if book["checked"] else ". They were not checked in Calc, because LibreOffice wasn't available.")),
        ("h", "Results")]
    if figure:
        blocks.append(("figure", str(figure), "Mean Pm/G by tilt. Bars show one sample SD; points are shifted slightly sideways so that they can be told apart."))
    blocks.append(("table", means, [5, 2.2, 1.6, 4, 3.4], "Mean Pm/G by setup and tilt."))
    if len(diff) > 1:
        blocks.append(("table", diff, [3.6, 1.9, 6.8, 4.2], f"Difference in mean Pm/G from {c['baseline']} at the same tilt."))
    blocks += [("h", "Limits"), ("list", c["limits"]), ("h", "Records that don't count")]
    if out:
        blocks.append(("table", [["Record", "State", "Reason"]] + [[r["record"], r["state"], r["why"]] for r in out[:60]], [2.2, 2.6, 11.6], "Excluded records and records to check." + (f" The first 60 of {len(out)}; all are in the workbook." if len(out) > 60 else "")))
    else:
        blocks.append(("p", "Every record counts."))
    blocks += [("h", "Source"), ("p", f"{Path(project['source']).name}, SHA-256 {project['sha256']}. Revision {project['revision']}. No literature is cited; add your references before you submit this.")]
    document(project["name"], blocks, path)


def _slides(project: dict, got: dict, figure: Optional[Path], count: int) -> list:
    """The slides, the most useful ones first when only a few are wanted.

    Args:
        project (dict): The record.
        got (dict): From ``pv_analysis.study``.
        figure (Optional[Path]): The drawing, if there is one.
        count (int): How many are wanted.

    Returns:
        list: Slides for ``core.odf_report.deck``, in the order they are shown.
    """
    n, c, (means, diff) = got["counts"], got["compare"], _tables(got)

    def part(rows: list) -> list:
        """The rows of a table that fit on a slide.

        Args:
            rows (list): The table.

        Returns:
            list: Up to 12 rows below the header.
        """
        return rows[:13]
    more = lambda rows: [f"First 12 of {len(rows) - 1}. All are in the report."] if len(rows) > 13 else []     # noqa: E731
    names = sorted({g["setup"] for g in got["groups"]})
    every = [                                                                       # (how much it is missed when left out, slide)
        (0, {"title": project["name"], "lines": [f"{', '.join(names)[:160]}", f"{n['Included']} of {sum(n.values())} readings", f"Revision {project['revision']}"]}),
        (4, {"title": "What was measured", "lines": [f"Setups: {', '.join(names)[:160]}", f"Tilts: {', '.join(str(t) for t in sorted({g['tilt'] for g in got['groups']}))[:120]}°", "Maximum power Pm (W) and irradiance G (W/m²)", "Compared by Pm/G, in m². It is not an efficiency."]}),
        (6, {"title": "Which readings count", "lines": [f"{n['Included']} count", f"{n['Excluded']} are excluded", f"{n['Check']} wait for a check", "Every reason is listed in the report and the workbook."]}),
        (1, {"title": "Mean Pm/G by tilt", **({"figure": str(figure)} if figure else {"table": (part(means), [8, 4, 3, 7, 6])}), **({"lines": ["Bars show one sample SD."]} if figure else {})}),
        (5, {"title": "The averages", "table": (part(means), [6, 3, 2.4, 5, 4]), "lines": more(means)}),
        (3, {"title": f"Against {c['baseline']}" if c["baseline"] else "Comparison", **({"table": (part(diff), [5, 2.8, 9, 3.6] if more(diff) else [7, 3.5, 11, 7]), "lines": more(diff)} if len(diff) > 1 else {"lines": ["There is no plain module at the same tilt to compare with."]})}),
        (2, {"title": "Limits", "lines": c["limits"][:5]}),
        (7, {"title": "Main result", "lines": [_finding(got)]}),
        *((8 + i, {"title": f"{name} in detail", "table": (part([means[0]] + [r for r in means[1:] if r[0] == name]), [8, 4, 3, 7, 6])}) for i, name in enumerate(names))]
    keep = sorted(range(len(every)), key=lambda i: every[i][0])[:count]
    return [every[i][1] for i in sorted(keep)]


def _mail(project: dict, got: dict, files: list, path: Path) -> None:
    """Write the email as a draft file. It opens in a mail program with a Send button; nothing here can send it.

    Args:
        project (dict): The record.
        got (dict): From ``pv_analysis.study``.
        files (list): What to attach.
        path (Path): Where to put it.
    """
    import mimetypes
    from email.message import EmailMessage
    from email.policy import SMTP
    m = EmailMessage(policy=SMTP)
    m["Subject"] = f"{project['name']}: results"
    if project["to"]:
        m["To"] = project["to"]
    m["X-Unsent"] = "1"
    limits = got["compare"]["limits"]
    m.set_content(f"Hello,\n\nThe PV readings are analysed, and I'd value your view before I take them further.\n\n{_finding(got)}\n\n"
                  f"Please keep in mind: {limits[0][:1].lower() + limits[0][1:]}\n\nThe report, slides and workbook are attached. {got['counts']['Included']} of {sum(got['counts'].values())} readings count; "
                  "the report lists the others with the reason.\n\nBest regards\n")
    for f in files:
        kind = {".ods": "application/vnd.oasis.opendocument.spreadsheet", ".odt": "application/vnd.oasis.opendocument.text", ".odp": "application/vnd.oasis.opendocument.presentation"}.get(f.suffix) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        m.add_attachment(f.read_bytes(), maintype=kind.split("/")[0], subtype=kind.split("/")[1], filename=f.name)
    path.write_bytes(m.as_bytes())


def _pdf(source: Path, path: Path) -> dict:
    """Make a PDF and look through its pages.

    Args:
        source (Path): The document.
        path (Path): The PDF to write.

    Returns:
        dict: ``pages`` and ``issues``.

    Raises:
        ValueError: When LibreOffice isn't there or makes nothing.
    """
    import subprocess
    from core.odf_report import pages
    from core.odf_tools import soffice
    exe = soffice()
    if not exe:
        raise ValueError("LibreOffice isn't installed, so there are no PDFs")
    with tempfile.TemporaryDirectory(prefix="hestia-pdf-", ignore_cleanup_errors=True) as tmp:
        subprocess.run([exe, "-env:UserInstallation=" + (Path(tmp) / "profile").as_uri(), "--headless", "--convert-to", "pdf", "--outdir", tmp, str(source.resolve())], check=True, timeout=120, capture_output=True)
        made = Path(tmp) / (source.stem + ".pdf")
        if not made.is_file() or not made.read_bytes().startswith(b"%PDF-"):
            raise ValueError("LibreOffice made no PDF")
        shutil.copyfile(made, path)
    return pages(path)


# -- the job ------------------------------------------------------------------------------------------
def checkpoint(name: str) -> None:
    """Marks a boundary between steps. Tests replace it to simulate a crash.

    Args:
        name (str): The boundary.
    """


def work(step: Any) -> dict:
    """Make the current revision of a project. Runs as a background job; each finished file is kept when it is interrupted.

    Args:
        step (Any): The job's ``core.jobs.Step``; ``id`` and ``revision`` in its details.

    Returns:
        dict: ``say``, ``files``, ``checks`` and ``issues``.

    Raises:
        GiveUp: When trying again wouldn't help.
    """
    from core.odf_tools import csv_rows
    from modules.hephaestus.pv_analysis import study
    record = HOME / str(step.data["id"]) / "project.json"
    try:
        p = json.loads(record.read_text(encoding="utf-8"))
    except OSError as exc:
        raise GiveUp("the project's folder is gone") from exc
    if p["revision"] != step.data["revision"]:
        raise GiveUp("the project was corrected in the meantime, so a newer revision replaces this one")
    home = folder(p)
    if digest(home / "readings.csv") != p["sha256"]:
        raise GiveUp("the kept copy of the readings was changed, so I can't vouch for the results")
    try:
        got = study(csv_rows((home / "readings.csv").read_text(encoding="utf-8-sig")), p["without"])
    except (ValueError, ArithmeticError) as exc:
        raise GiveUp(str(exc)) from exc
    here = home / f"r{p['revision']}"
    here.mkdir(exist_ok=True)
    stem = re.sub(r"[^\w -]+", "", p["name"]).strip()[:50] or "PV"
    before = {k: v for r in sorted(p["history"], key=int) for k, v in p["history"][r]["files"].items()}
    data_key = hashlib.sha256(json.dumps([_LAYOUT, p["sha256"], p["without"], p["name"]], sort_keys=True).encode()).hexdigest()
    files: dict[str, dict] = {}

    def make(name: str, file: str, key: Any, fn: Callable[[Path], Any]) -> dict:
        """Make one file, or take the finished one from this attempt, an earlier attempt or an earlier revision.

        Args:
            name (str): What it is.
            file (str): Its file name.
            key (Any): Everything it depends on.
            fn (Callable[[Path], Any]): Writes it to a path and returns facts about it.

        Returns:
            dict: ``file``, ``sha256``, ``from`` (its key), ``info`` and ``revision``.
        """
        mark = hashlib.sha256(json.dumps([_LAYOUT, key], sort_keys=True, default=str).encode()).hexdigest()
        old = before.get(name)
        if old and old["from"] == mark and Path(old["file"]).is_file() and digest(Path(old["file"])) == old["sha256"]:
            files[name] = old
            return old

        def do() -> dict:
            """Write it aside, then put it in place.

            Returns:
                dict: The receipt.
            """
            with tempfile.TemporaryDirectory(dir=here, prefix=".part-", ignore_cleanup_errors=True) as tmp:
                aside = Path(tmp) / file
                info = fn(aside)
                final = here / file
                os.replace(aside, final)
            return {"file": str(final), "sha256": digest(final), "from": mark, "info": info if isinstance(info, dict) else {}, "revision": p["revision"]}
        out = step.once(name, do)
        if not Path(out["file"]).is_file() or digest(Path(out["file"])) != out["sha256"]:
            raise GiveUp(f"{Path(out['file']).name} was changed or removed while I worked. I overwrote nothing")
        checkpoint(name)
        files[name] = out
        return out

    for left in here.glob(".part-*"):                                          # from an attempt that was killed
        shutil.rmtree(left, ignore_errors=True)
    figure = None
    if len({g["setup"] for g in got["groups"]}) <= len(_COLOURS):
        figure = Path(make("figure", "figure.png", data_key, lambda f: _figure(got, f) and {})["file"])
    try:
        book = make("workbook", f"{stem}.ods", data_key, lambda f: _book(p, got, f))
    except ArithmeticError as exc:
        raise GiveUp(f"Calc and Python disagree, so I made no report: {exc}") from exc
    report = make("report", f"{stem} report.odt", [data_key, book["info"]["checked"]], lambda f: _report(p, got, figure, book["info"], f))
    slides = _slides(p, got, figure, p["slides"])
    from core.odf_report import deck
    show = make("slides", f"{stem} slides.odp", [data_key, len(slides)], lambda f: deck(slides, f))
    issues = [] if book["info"]["checked"] else [f"Calc didn't check the workbook ({book['info']['why']}). It holds fixed values instead of formulas"]
    for name, source in (("report pdf", report), ("slides pdf", show)):
        try:
            pdf = make(name, Path(source["file"]).stem + ".pdf", source["sha256"], lambda f, source=source: _pdf(Path(source["file"]), f))
            issues += [f"{Path(pdf['file']).name}, {x}" for x in pdf["info"]["issues"]]
            if name == "slides pdf" and pdf["info"]["pages"] != len(slides):
                issues.append(f"The slides came out as {pdf['info']['pages']} pages instead of {len(slides)}")
        except (ValueError, OSError, ImportError) as exc:
            issues.append(f"No {name}: {exc}")
        except Exception as exc:
            if type(exc).__module__ != "subprocess":
                raise
            issues.append(f"No {name}: LibreOffice stopped")
    attach = [Path(files[k]["file"]) for k in ("report pdf" if "report pdf" in files else "report", "slides pdf" if "slides pdf" in files else "slides", "workbook")]
    make("draft", f"{stem} email draft.eml", [data_key, p["to"], [digest(a) for a in attach]], lambda f: _mail(p, got, attach, f))

    fresh = json.loads(record.read_text(encoding="utf-8"))
    if fresh["revision"] != p["revision"]:
        raise GiveUp("the project was corrected in the meantime, so a newer revision replaces this one")
    fresh["history"][str(p["revision"])] = {"files": files, "without": p["without"], "slides": len(slides), "counts": got["counts"], "issues": issues, "finding": _finding(got), "at": time.time()}
    fresh.update(done=p["revision"], changed=time.time())
    _write(record, fresh)
    return {"say": tell(fresh), "files": [f["file"] for f in files.values()], "issues": issues, "sent": False}


def tell(project: dict) -> str:
    """How a project stands.

    Args:
        project (dict): The record.

    Returns:
        str: For chat.
    """
    if not project["done"]:
        return f"{project['name']}: revision 1 isn't finished."
    h = project["history"][str(project["done"])]
    n, old = h["counts"], [k for k, f in h["files"].items() if f["revision"] != project["done"]]
    lines = [f"{project['name']}, revision {project['done']}: {n['Included']} readings count, {n['Excluded']} excluded, {n['Check']} to check.", h["finding"],
             "Files are in " + str((folder(project) / f"r{project['done']}").resolve()) + (f"; unchanged from before: {', '.join(old)}." if old else ".")]
    lines += [f"Look at this: {x}." for x in h["issues"]]
    lines.append("The email is only a draft" + ("" if project["to"] else " without an address") + ". Nothing was sent.")
    if project["revision"] != project["done"]:
        lines.append(f"Revision {project['revision']} isn't finished.")
    return "\n".join(lines)
