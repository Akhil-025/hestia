"""Run local file tasks without the voice UI or a model."""
import argparse
import hashlib
import json
import sys
import subprocess
from pathlib import Path
from importlib.util import find_spec

from core.odf_tools import csv_rows, export_pdf, make, soffice


def doctor():
    """What is installed and registered here. Connects to nothing.

    Returns:
        dict: The findings.
    """
    from modules.hecate.intent_registry import ALL_INTENTS, module_for_intent
    from modules.hecate.strengths import STRENGTHS
    ways = [way for strength in STRENGTHS.values() for way in strength.ways]
    return {"platform":sys.platform, "odfpy":find_spec("odf") is not None, "soffice":soffice(),
            "registered_intents":len(ALL_INTENTS), "team_strengths":len(STRENGTHS),
            "team_routes":len(ways), "registered_owners":sorted({module_for_intent(i) for i in ALL_INTENTS}),
            "unrepresented":sorted({module_for_intent(i) for i in ALL_INTENTS} - {w.module for w in ways}),
            "scope":"Registration and executable detection only. Device connectivity was not tested."}


def build(source, kind, pdf=False):
    """Make documents from a file.

    Args:
        source (Path): UTF-8 text or CSV, at most 4 MB.
        kind (str): ``pv`` or a document type.
        pdf (bool): Whether to make PDFs too. Defaults to ``False``.

    Yields:
        dict: The receipt of each file.

    Raises:
        ValueError: When the file is too large or unusable.
    """
    if source.stat().st_size > 4000000:
        raise ValueError("Source file exceeds 4 MB")
    content = source.read_bytes()
    body = content.decode("utf-8-sig")
    title = source.stem
    files = []
    if kind == "pv":
        from modules.hephaestus.pv_analysis import analyse
        sheets, report = analyse(csv_rows(body))
        digest = hashlib.sha256(content).hexdigest()
        sheets["Source"] = [["Input","SHA-256"], [source.name,digest]]
        files.append(make("ods", title, "", sheets=sheets))
        files.append(make("odt", title, report + "\n## Input SHA-256\n" + digest))
        files.append(make("odp", title, report))
    else:
        files.append(make(kind, title, body))
    for receipt in files:
        yield receipt
    if pdf:
        for receipt in files:
            yield export_pdf(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["doctor","pv","odt","ods","odp","odg"])
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    if args.action == "doctor":
        print(json.dumps(doctor(),indent=2))
    elif args.source is None:
        parser.error("Supply a text or CSV source")
    else:
        try:
            for receipt in build(args.source, args.action, args.pdf):
                print(json.dumps(receipt))
        except (ValueError, OSError, ImportError, ArithmeticError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"{exc}\n")
