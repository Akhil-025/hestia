"""
modules/hermes/connect.py

Which mailboxes and calendars you connected. Passwords and calendar addresses are in the vault; the list beside it holds only names.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional

from modules.hermes.agenda import Agenda
from modules.hermes.hub import Hub
from modules.hermes.imap import Mailbox

logger = logging.getLogger(__name__)
FILE = Path("data/hermes/accounts.json")


def accounts() -> dict[str, list[dict]]:
    """What is connected.

    Returns:
        dict[str, list[dict]]: ``mailboxes`` and ``calendars``.
    """
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    return {k: [x for x in d.get(k) or [] if isinstance(x, dict)] if isinstance(d, dict) else [] for k in ("mailboxes", "calendars")}


def keep(kind: str, row: dict, by: str) -> None:
    """Add an account to the list, or replace it.

    Args:
        kind (str): ``mailboxes`` or ``calendars``.
        row (dict): What to keep; no secret.
        by (str): The field that names it.
    """
    d = accounts()
    d[kind] = [x for x in d[kind] if x.get(by) != row[by]] + [row]
    _write(d)


def forget(kind: str, value: str) -> bool:
    """Take an account off the list.

    Args:
        kind (str): ``mailboxes`` or ``calendars``.
        value (str): Its address or name.

    Returns:
        bool: Whether it was there.
    """
    d = accounts()
    left = [x for x in d[kind] if value.lower() not in (str(x.get("address", "")).lower(), str(x.get("name", "")).lower())]
    gone = len(left) < len(d[kind])
    d[kind] = left
    _write(d)
    return gone


def _write(d: dict) -> None:
    """Keep the list.

    Args:
        d (dict): The list.
    """
    FILE.parent.mkdir(parents=True, exist_ok=True)
    new = FILE.with_suffix(".tmp")
    new.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(new, FILE)


def hub_from(config: dict, google: Any, tz: str, owner: Optional[Callable[[], str]] = None, vault: Any = None) -> Hub:
    """Everything you connected, put together.

    Args:
        config (dict): The ``hermes`` section.
        google (Any): The Google connection. Optional in effect.
        tz (str): Your time zone.
        owner (Optional[Callable[[], str]]): Your name, for the From line. Optional.
        vault (Any): The store of secrets. Optional.

    Returns:
        Hub: The connections.
    """
    d, boxes, links = accounts(), [], {}
    if d["mailboxes"] or d["calendars"]:
        try:
            if vault is None:
                from core.vault import Vault
                vault = Vault()
            name = ""
            try:
                name = owner() if owner is not None else ""
            except Exception:
                logger.debug("no name for the From line", exc_info=True)
            for m in d["mailboxes"]:
                if secret := vault.get(f"mail:{m['address']}"):
                    boxes.append(Mailbox(m["address"], secret, m.get("name") or "", m.get("incoming") or "", m.get("outgoing") or "", name))
            for c in d["calendars"]:
                if secret := vault.get(f"calendar:{c['name']}"):
                    links[c["name"]] = secret
        except Exception:
            logger.exception("The connected mailboxes could not be opened.")
    return Hub(google, boxes, Agenda(str(config.get("agenda_path") or "data/hermes/agenda.db"), tz, links))
