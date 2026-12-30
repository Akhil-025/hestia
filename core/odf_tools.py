"""Local editable documents. Inputs are data, never macros, paths or formulas."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import zipfile
from pathlib import Path

from core.local_files import new


def office_format(words):
    """The OpenDocument type that some words ask for.

    Args:
        words (str): Such as "make a presentation".

    Returns:
        str: ``ods``, ``odp``, ``odg`` or ``odt``; ``odt`` when none is named.
    """
    for extension, aliases in (("ods", "ods|calc|spreadsheet|workbook"), ("odp", "odp|impress|slides|presentation"),
                               ("odg", "odg|draw|diagram"), ("odt", "odt|writer|document|report")):
        if re.search(r"\b(?:" + aliases + r")\b", words, re.I):
            return extension
    return "odt"


def _value(raw):
    """The number a cell holds, if it plainly is one. "0012" and "=A1" stay text.

    Args:
        raw (str): The cell as written.

    Returns:
        Optional[float]: The number, or None.
    """
    # Only unambiguous decimals become numbers. Preserve identifiers and formula-like strings.
    if re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[Ee][+-]?\d+)?", raw) and len(re.sub(r"\D", "", raw)) <= 15:
        value = float(raw)
        if math.isfinite(value):
            return value
    return None


def csv_rows(body):
    """Read a small CSV whose rows are equally long.

    Args:
        body (str): The text of the file.

    Returns:
        list[list[str]]: The rows with the header first.

    Raises:
        ValueError: When it is too large, uneven or empty.
    """
    if len(body) > 4_000_000:
        raise ValueError("Split the CSV into smaller files")
    try:
        rows = []
        for row in csv.reader(io.StringIO(body), strict=True):
            if not row:
                continue
            if len(row) > 256 or (len(rows)+1)*len(row) > 100000:
                raise ValueError("Limit exceeded (256 columns or 100,000 cells)")
            if rows and len(row) != len(rows[0]):
                raise ValueError(f"Wrong column count in record {len(rows)+1}")
            rows.append(row)
    except csv.Error as exc:
        raise ValueError("Invalid CSV") from exc
    if not rows:
        raise ValueError("Supply comma-separated rows including headers")
    return rows


def _sheet(doc, name, rows):
    """Add one sheet of static values to a workbook.

    Args:
        doc (Any): The open odfpy workbook.
        name (str): The sheet's name.
        rows (list): The cells, with the header first.
    """
    from odf import table, text, teletype, style
    sheet = table.Table(name=name)
    doc.spreadsheet.addElement(sheet)
    widths = [max(2.0, min(10, 0.24*max(len(str(x)) for x in col)+0.7)) for col in zip(*rows)]
    for n, width in enumerate(widths):
        cs = style.Style(name=f"{name}Col{n}", family="table-column")
        cs.addElement(style.TableColumnProperties(columnwidth=f"{width:.2f}cm"))
        doc.automaticstyles.addElement(cs)
        sheet.addElement(table.TableColumn(stylename=cs))
    cell_style = style.Style(name=name+"Wrap", family="table-cell")
    cell_style.addElement(style.TableCellProperties(wrapoption="wrap"))
    doc.automaticstyles.addElement(cell_style)
    for i, values in enumerate(rows):
        line = table.TableRow()
        sheet.addElement(line)
        for value in values:
            s = str(value)
            number = _value(s) if i else None
            cell = table.TableCell(valuetype="string") if number is None else table.TableCell(valuetype="float", value=number)
            cell.setAttribute("stylename", cell_style)
            para = text.P()
            teletype.addTextToElement(para, s)
            cell.addElement(para)
            line.addElement(cell)


def _pages(doc, title, body, kind):
    """Add slides or drawing pages with a heading and text, going on to a new page when one is full.

    Args:
        doc (Any): The open odfpy document.
        title (str): The heading for text before the first ``##``.
        body (str): The text with ``##`` headings.
        kind (str): ``odp`` or ``odg``.
    """
    from odf import draw, style, text
    layout = style.PageLayout(name="Wide")
    layout.addElement(style.PageLayoutProperties(pagewidth="32cm", pageheight="18cm", printorientation="landscape", margin="0cm"))
    doc.automaticstyles.addElement(layout)
    doc.masterstyles.addElement(style.MasterPage(name="Default", pagelayoutname="Wide"))
    for key, size, color in [("Heading", "25pt", "#154968"), ("Body", "16pt", "#193349")]:
        st = style.Style(name=key, family="paragraph")
        st.addElement(style.TextProperties(fontsize=size, color=color))
        doc.styles.addElement(st)
    root = doc.presentation if kind == "odp" else doc.drawing
    sections = []
    for section in re.split(r"(?m)^#{1,3}\s+", body):
        if not section.strip():
            continue
        head, _, rest = section.strip().partition("\n")
        if not sections and not body.lstrip().startswith("#"):
            head, rest = title, section.strip()
        lines = [part for line in rest.splitlines() for part in textwrap.wrap(line, 64)]
        for start in range(0, max(1, len(lines)), 11):
            sections.append((head, lines[start:start+11]))
    for i, (head, lines) in enumerate(sections, 1):
        page = draw.Page(name=f"Page {i}", masterpagename="Default")
        root.addElement(page)
        for y, h, key, values in [(1,3,"Heading",[head]), (4,13,"Body",lines)]:
            frame = draw.Frame(x="1.5cm", y=f"{y}cm", width="29cm", height=f"{h}cm")
            box = draw.TextBox()
            for value in values:
                box.addElement(text.P(stylename=key, text=value))
            frame.addElement(box)
            page.addElement(frame)


def _publish(source, title, kind):
    """Give a finished file its name without ever replacing another. Needs a drive with hard links, such as NTFS.

    Args:
        source (Path): The finished temporary file.
        title (str): What to call it.
        kind (str): The extension.

    Returns:
        dict: The receipt: file, SHA-256, size and format.

    Raises:
        ValueError: When eight names in a row are taken.
    """
    # Atomic no-clobber publication on NTFS and other hard-link capable local volumes.
    for _ in range(8):
        dest = new("metis", f"{title[:56]}.{kind}")
        try:
            os.link(source, dest)
        except FileExistsError:
            continue
        return {"file": str(dest), "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "bytes": dest.stat().st_size, "format": kind, "verified": True}
    raise ValueError("Output name is busy")


def make(kind, title, body, *, sheets=None):
    """Make an OpenDocument file, open it again to check it, and publish it.

    Args:
        kind (str): ``odt``, ``ods``, ``odp`` or ``odg``.
        title (str): The title, also the file's name.
        body (str): The text, or CSV for a workbook.
        sheets (Optional[dict]): Sheet name to rows, instead of ``body``. Optional.

    Returns:
        dict: The receipt.

    Raises:
        ValueError: When something is missing, too large or didn't reopen.
    """
    from odf import opendocument as od, text, teletype
    formats = {"odt": od.OpenDocumentText, "ods": od.OpenDocumentSpreadsheet,
               "odp": od.OpenDocumentPresentation, "odg": od.OpenDocumentDrawing}
    if kind not in formats or not str(title).strip() or (not body.strip() and not sheets):
        raise ValueError("Provide a valid document format, title and content")
    if len(body) > (4_000_000 if kind == "ods" else 200000):
        raise ValueError("Split this document into smaller parts")
    doc = formats[kind]()
    if kind == "ods":
        for name, rows in (sheets or {"Data": csv_rows(body)}).items():
            _sheet(doc, name, rows)
    elif kind == "odt":
        doc.text.addElement(text.H(outlinelevel=1, text=title))
        for line in body.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+)", line)
            node = text.H(outlinelevel=min(6, 1+len(match[1]))) if match else text.P()
            teletype.addTextToElement(node, match[2] if match else line)
            doc.text.addElement(node)
    else:
        _pages(doc, title, body, kind)
    home = new("metis", "document").parent
    with tempfile.TemporaryDirectory(dir=home) as temp:
        path = Path(temp) / ("result." + kind)
        doc.save(str(path))
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() or archive.read("mimetype").decode() != doc.mimetype:
                raise ValueError("Invalid document package")
        check = od.load(str(path))
        if check.mimetype != doc.mimetype or not check.body.childNodes[0].childNodes:
            raise ValueError("Document did not reopen correctly")
        return _publish(path, title, kind)


def soffice():
    """Find the LibreOffice program.

    Returns:
        Optional[str]: Its path, or None when it isn't installed.
    """
    for exe in ("soffice", "libreoffice"):
        found = shutil.which(exe)
        if found:
            return found
    for var in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.getenv(var):
            p = Path(os.environ[var]) / "LibreOffice/program/soffice.com"
            if p.is_file():
                return str(p)
    return None


def export_pdf(receipt):
    """Convert a freshly created local artifact only."""
    exe = soffice()
    if not exe:
        raise ValueError("LibreOffice executable unavailable")
    source = Path(receipt["file"])
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != receipt["sha256"]:
        raise ValueError("File changed since creation")
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        work = Path(tmp)
        src = work / ("input." + receipt["format"])
        src.write_bytes(content)
        subprocess.run([exe, "-env:UserInstallation="+(work/"profile").as_uri(), "--headless",
                        "--convert-to", "pdf", "--outdir", str(work), str(src)],
                       check=True, timeout=90, capture_output=True)
        dest = work/"input.pdf"
        if not dest.is_file() or not dest.read_bytes().startswith(b"%PDF-"):
            raise ValueError("PDF conversion failed")
        return _publish(dest, source.stem[:49] + "-" + receipt["format"], "pdf")
