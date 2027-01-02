"""
core/mcp/clients.py

The apps that may connect, each with a key of its own. Only a hash of the key is kept here; the key itself stands in the settings of the app.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Optional

FILE = Path("data/mcp/apps.json")


def _hash(key: str) -> str:
    """The hash of a key. The key is random and long, so a plain hash is enough.

    Args:
        key (str): The key.

    Returns:
        str: SHA-256.
    """
    return hashlib.sha256(key.encode()).hexdigest()


def every() -> dict[str, dict]:
    """The connected apps.

    Returns:
        dict[str, dict]: Name to ``hash`` and ``since``. A file that can't be read means none.
    """
    try:
        d = json.loads(FILE.read_text(encoding="utf-8"))
        return {str(k): v for k, v in d.items() if isinstance(v, dict) and v.get("hash")} if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(apps: dict) -> None:
    """Keep the list.

    Args:
        apps (dict): The list.
    """
    FILE.parent.mkdir(parents=True, exist_ok=True)
    new = FILE.with_suffix(".tmp")
    new.write_text(json.dumps(apps, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(new, FILE)


def add(name: str) -> str:
    """Let an app in. An app of the same name gets a new key, and its old one ends.

    Args:
        name (str): What to call it.

    Returns:
        str: Its key, which is shown only now.

    Raises:
        ValueError: When the name can't be used.
    """
    name = " ".join(name.split())
    if not re.fullmatch(r"[\w .-]{1,40}", name):
        raise ValueError("A name has up to 40 letters, digits, spaces, dots and dashes")
    key = "hst_" + secrets.token_urlsafe(32)
    _write({**every(), name: {"hash": _hash(key), "since": time.strftime("%Y-%m-%d")}})
    return key


def remove(name: str) -> bool:
    """Shut an app out.

    Args:
        name (str): Its name, in any case.

    Returns:
        bool: Whether there was one.
    """
    apps = every()
    hit = next((k for k in apps if k.lower() == name.strip().lower()), None)
    if hit is None:
        return False
    del apps[hit]
    _write(apps)
    return True


def whose(key: str) -> Optional[str]:
    """The app that a key belongs to.

    Args:
        key (str): The key.

    Returns:
        Optional[str]: Its name, or None.
    """
    h, found = _hash(key), None
    for name, a in every().items():
        if hmac.compare_digest(h, str(a["hash"])):
            found = name
    return found
