#!/usr/bin/env python3
"""
scripts/connect_mail.py

Connects a mailbox or a calendar to Hestia. What you type here goes into her encrypted vault on this computer and nowhere else.

    python scripts/connect_mail.py                connect a mailbox (asks for the address and an app password)
    python scripts/connect_mail.py --calendar     connect a calendar by its private link (read only)
    python scripts/connect_mail.py --list         what is connected
    python scripts/connect_mail.py --remove NAME  disconnect one
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def mailbox() -> int:
    """Connect a mailbox.

    Returns:
        int: 0 when it worked.
    """
    from core.vault import Vault
    from modules.hermes.connect import keep
    from modules.hermes.imap import CLOSED, KNOWN, Mailbox
    from modules.hermes.letters import PostError
    address = input("Your mail address: ").strip().lower()
    if "@" not in address:
        print("That isn't a mail address.")
        return 1
    end = address.split("@")[1]
    if end in CLOSED:
        print(f"{end} lets no program in with a password any more, so I can't connect it this way.\nA way round: let that mailbox forward to a Gmail address and connect that one.")
        return 1
    incoming = outgoing = ""
    if end in KNOWN:
        print(f"\nYou need an app password, not your normal one. Get it here:\n  {KNOWN[end][2]}\n")
    else:
        print("\nI don't know this provider. A college or company mailbox is often run by Google: then use imap.gmail.com and smtp.gmail.com.")
        incoming = input(f"Incoming server (IMAP) [imap.{end}]: ").strip()
        outgoing = input(f"Outgoing server (SMTP) [smtp.{end}]: ").strip()
    secret = getpass.getpass("App password (nothing shows while you type or paste): ")
    name = input("What do you call it, such as personal or college? [Enter for the address] ").strip()
    print("Trying ...")
    try:
        Mailbox(address, secret, name, incoming, outgoing).check()
    except PostError as exc:
        print(f"{exc}.")
        if end in ("gmail.com", "googlemail.com"):
            print("With Gmail: switch on 2-Step Verification first, then make the app password, and paste all 16 letters.")
        return 1
    Vault().put(f"mail:{address}", secret, "app password for Hermes")
    keep("mailboxes", {"address": address, "name": name, "incoming": incoming, "outgoing": outgoing}, "address")
    print(f"{name or address} is connected. Restart Hestia, then say \"check my email\".")
    return 0


def calendar() -> int:
    """Connect a calendar by its link.

    Returns:
        int: 0 when it worked.
    """
    from core.vault import Vault
    from modules.hermes.agenda import _get, parse
    from modules.hermes.connect import keep
    print("In Google Calendar on a computer: Settings > your calendar > \"Secret address in iCal format\" > copy.\nOutlook: Settings > Shared calendars > Publish > ICS. Whoever has this link can read the calendar, so keep it to yourself.\n")
    url = getpass.getpass("Paste the link (nothing shows): ").strip()
    try:
        from zoneinfo import ZoneInfo
        n = len(parse(_get(url), ZoneInfo("UTC")))
    except Exception as exc:
        print(f"That didn't work: {exc if type(exc).__name__ == 'PostError' else type(exc).__name__}.")
        return 1
    name = input(f"{n} appointments found. What do you call this calendar? ").strip() or "calendar"
    Vault().put(f"calendar:{name}", url, "calendar link for Hermes")
    keep("calendars", {"name": name}, "name")
    print(f"{name} is connected. Restart Hestia, then ask \"what's on my calendar this week\".")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    ap = argparse.ArgumentParser(description="Connect a mailbox or a calendar to Hestia.")
    ap.add_argument("--calendar", action="store_true", help="connect a calendar by its private link")
    ap.add_argument("--list", action="store_true", help="what is connected")
    ap.add_argument("--remove", metavar="NAME", help="disconnect one")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    from modules.hermes.connect import accounts, forget
    d = accounts()
    if a.list:
        print("\n".join([f"Mailbox {m['address']}" + (f" ({m['name']})" if m.get("name") else "") for m in d["mailboxes"]] + [f"Calendar {c['name']} (read only)" for c in d["calendars"]]) or "Nothing is connected here yet. Google's own sign-in isn't listed.")
        return 0
    if a.remove:
        from core.vault import Vault
        rows = [(k, x) for k in d for x in d[k] if a.remove.lower() in (str(x.get("address", "")).lower(), str(x.get("name", "")).lower())]
        for kind, x in rows:
            forget(kind, x.get("address") or x["name"])
            Vault().drop(f"mail:{x['address']}" if kind == "mailboxes" else f"calendar:{x['name']}")
        print(f"{a.remove} is disconnected. Restart Hestia." if rows else f"Nothing is called {a.remove}.")
        return 0
    return calendar() if a.calendar else mailbox()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was changed.")
        raise SystemExit(1) from None
