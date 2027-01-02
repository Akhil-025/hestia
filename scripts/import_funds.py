#!/usr/bin/env python3
"""
scripts/import_funds.py

Brings the funds of a CAMS/KFintech statement (a PDF with a password) into Pluto. The password is asked for here and isn't kept; the file is
read on this computer, and nothing is saved before you say yes.

    python scripts/import_funds.py "C:\\Users\\me\\Downloads\\statement.pdf"
    python scripts/import_funds.py statement.pdf --show     only show what is in it
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    ap = argparse.ArgumentParser(description="Bring the funds of a CAMS/KFintech statement into Pluto.")
    ap.add_argument("pdf", help="the statement")
    ap.add_argument("--show", action="store_true", help="only show what is in it")
    a = ap.parse_args(argv)
    path = Path(a.pdf).expanduser().resolve()
    if not path.is_file():
        print(f"There is no file {path}.")
        return 1
    try:
        import casparser
    except ImportError:
        print("This needs one more package: pip install casparser")
        return 1
    os.chdir(ROOT)
    from modules.pluto.fund_statement import changes, holdings, save
    try:
        found = casparser.read_cas_pdf(str(path), getpass.getpass("Password of the PDF (nothing shows): "))
    except Exception as exc:                                       # the library's own words may hold a line of the statement
        kind = type(exc).__name__
        print("That password is wrong." if "Password" in kind else f"I couldn't read this file ({kind}). It must be the CAS from CAMS/KFintech, as you got it.")
        return 1
    funds, notes = holdings(found)
    if not funds:
        print("There are no funds with units on it. A statement from NSDL or CDSL has another layout; order the one from CAMS + KFintech.")
        return 1
    for f in funds:
        print(f"  {f.name[:70]:70} {f.units:>12,.3f} units   paid {f.paid:>13,.0f}   worth {f.value:>13,.0f} on {f.day}")
    print(f"  {'Together':70} {'':>12}         paid {sum(f.paid for f in funds):>13,.0f}   worth {sum(f.value for f in funds):>13,.0f}")
    for n in notes[:8]:
        print("Note:", n)
    if a.show:
        return 0
    from modules.pluto.config import PlutoConfig
    from modules.pluto.db import PlutoDB
    where = PlutoConfig().db_path
    try:
        import yaml
        where = ((yaml.safe_load((ROOT / "config" / "laptop_config.yaml").read_text(encoding="utf-8")) or {}).get("pluto") or {}).get("db_path") or where
    except (OSError, ValueError, yaml.YAMLError):
        pass
    db = PlutoDB(Path(where))
    c = changes(db, funds)
    if not c["new"] and not c["changed"]:
        print("Pluto already has all of this.")
        return 0
    print(f"{len(c['new'])} new, {len(c['changed'])} with other units than before, {len(c['same'])} the same.")
    if c["gone"]:
        print("Not on this statement any more, left as they are:", "; ".join(c["gone"][:6]))
    if input("Save them? (yes/no) ").strip().lower() not in ("y", "yes"):
        print("Nothing was saved.")
        return 0
    print(f"Saved {save(db, c['new'] + c['changed'])}. Ask \"what is my net worth\" to see them; values come from MFapi by the fund's number, never with your units.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was changed.")
        raise SystemExit(1) from None
