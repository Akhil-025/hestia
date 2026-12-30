"""Reopens an OpenDocument file and counts what is in it, without LibreOffice."""
from __future__ import annotations

import zipfile
from pathlib import Path
from xml.etree import ElementTree

_T = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_D = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}"
_X = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def check(path: Path) -> dict:
    """Sheets, pages, paragraphs and cells showing an error value.

    Raises:
        ValueError: When it is not a readable OpenDocument file.
    """
    if path.suffix.lower() not in (".ods", ".odt", ".odp", ".odg"):
        raise ValueError("Not an OpenDocument file")
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.getinfo("content.xml").file_size > 30_000_000:
                raise ValueError("The file is too large to check")
            root = ElementTree.fromstring(archive.read("content.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise ValueError("The file can't be reopened") from exc
    errors = 0
    for cell in root.iter(_T + "table-cell"):
        shown = "".join(cell.itertext()).strip()
        if cell.get(_T + "formula") and (shown.startswith("#") or shown.startswith("Err:")):
            errors += 1
    return {"format": path.suffix.lower()[1:], "sheets": len(list(root.iter(_T + "table"))) if path.suffix.lower() == ".ods" else 0,
            "slides_or_drawing_pages": len(list(root.iter(_D + "page"))), "paragraphs": len(list(root.iter(_X + "p"))), "formula_errors": errors}
