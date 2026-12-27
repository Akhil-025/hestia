"""
Search your browsing history (read-only, on this computer): Chrome, Edge, Brave, Chromium, Vivaldi, Opera and
Firefox, every profile, plus the full text of every page Hestia itself read for you. The history files are copied
before reading, so the browser can stay open.
"""
from __future__ import annotations

import glob
import logging
import os
import platform
import re
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from .rank import stem, terms

logger = logging.getLogger(__name__)
_CHROME_EPOCH = 11644473600  # seconds between 1601-01-01 and 1970-01-01


@dataclass
class Visit:
    """Visit record."""
    url: str
    title: str
    when: float
    visits: int
    browser: str


def history_files(extra_dirs: Optional[list] = None) -> list[tuple[str, str, str]]:
    """[(browser, kind chromium|firefox, path)] that exist.

    Args:
        extra_dirs (Optional[list]): More folders with browser data. Optional.

    Returns:
        list[tuple[str, str, str]]: The entries, each a ``tuple``.
    """
    home = Path.home()
    sysname = platform.system()
    chromium = {}
    if sysname == "Windows":
        la, ra = os.environ.get("LOCALAPPDATA", str(home / "AppData/Local")), os.environ.get("APPDATA", str(home / "AppData/Roaming"))
        chromium = {"Chrome": f"{la}/Google/Chrome/User Data", "Edge": f"{la}/Microsoft/Edge/User Data",
                    "Brave": f"{la}/BraveSoftware/Brave-Browser/User Data", "Vivaldi": f"{la}/Vivaldi/User Data",
                    "Opera": f"{ra}/Opera Software/Opera Stable", "Chromium": f"{la}/Chromium/User Data",
                    "Hestia profile": f"{la}/Hestia/BrowserProfile"}
        ff = f"{ra}/Mozilla/Firefox/Profiles/*/places.sqlite"
    elif sysname == "Darwin":
        base = home / "Library/Application Support"
        chromium = {"Chrome": f"{base}/Google/Chrome", "Edge": f"{base}/Microsoft Edge", "Brave": f"{base}/BraveSoftware/Brave-Browser",
                    "Vivaldi": f"{base}/Vivaldi", "Arc": f"{base}/Arc/User Data", "Chromium": f"{base}/Chromium",
                    "Hestia profile": str(home / ".hestia-browser")}
        ff = f"{base}/Firefox/Profiles/*/places.sqlite"
    else:
        cfg = home / ".config"
        chromium = {"Chrome": f"{cfg}/google-chrome", "Chromium": f"{cfg}/chromium", "Edge": f"{cfg}/microsoft-edge",
                    "Brave": f"{cfg}/BraveSoftware/Brave-Browser", "Vivaldi": f"{cfg}/vivaldi", "Opera": f"{cfg}/opera",
                    "Hestia profile": str(home / ".hestia-browser")}
        ff = str(home / ".mozilla/firefox/*/places.sqlite")
    out = []
    for name, root in chromium.items():
        for f in glob.glob(os.path.join(root, "*", "History")) + glob.glob(os.path.join(root, "History")):
            out.append((name, "chromium", f))
    for f in glob.glob(ff):
        out.append(("Firefox", "firefox", f))
    for d in extra_dirs or []:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "**", "History"), recursive=True):
            out.append((Path(d).name, "chromium", f))
    return out


def _read(kind: str, path: str, since: float, limit: int = 20000) -> list[tuple]:
    """Read a browser's history from a copy, so that the browser isn't disturbed.

    Args:
        kind (str): Kind of item.
        path (str): Filesystem path to work on.
        since (float): Only from this time on.
        limit (int): Maximum number of items to return. Defaults to ``20000``.

    Returns:
        list[tuple]: A browser's history from a copy.
    """
    tmp = Path(tempfile.mkdtemp()) / "h.sqlite"
    try:
        shutil.copy2(path, tmp)
        con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
        try:
            if kind == "chromium":
                since_c = int((since + _CHROME_EPOCH) * 1e6)
                rows = con.execute("SELECT url, title, last_visit_time, visit_count FROM urls WHERE last_visit_time >= ? "
                                   "ORDER BY last_visit_time DESC LIMIT ?", (since_c, limit)).fetchall()
                return [(u, t or "", lv / 1e6 - _CHROME_EPOCH, c) for u, t, lv, c in rows]
            rows = con.execute("SELECT url, title, last_visit_date, visit_count FROM moz_places WHERE last_visit_date >= ? "
                               "ORDER BY last_visit_date DESC LIMIT ?", (int(since * 1e6), limit)).fetchall()
            return [(u, t or "", (lv or 0) / 1e6, c) for u, t, lv, c in rows]
        finally:
            con.close()
    except (OSError, sqlite3.Error):
        logger.debug("couldn't read history %s", path, exc_info=True)
        return []
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)


def time_window(text: str, now: Optional[datetime] = None) -> tuple[float, str]:
    """Read the period that a request names.

    Args:
        text (str): The text to work on.
        now (Optional[datetime]): Current time (injectable for tests). Optional.

    Returns:
        tuple[float, str]: The period that a request names.
    """
    now = now or datetime.now()
    t = (text or "").lower()
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if "yesterday" in t:
        return (start - timedelta(days=1)).timestamp(), "yesterday"
    if "today" in t or "this morning" in t:
        return start.timestamp(), "today"
    m = re.search(r"(\d+)\s+(day|week|month)s?\s+ago|(?:last|past)\s+(\d+)\s+(day|week|month)s?", t)
    if m:
        n = int(m.group(1) or m.group(3))
        unit = m.group(2) or m.group(4)
        days = n * {"day": 1, "week": 7, "month": 30}[unit] + 1
        return (now - timedelta(days=days)).timestamp(), f"the last {days - 1} days"
    if re.search(r"last week|past week|this week", t):
        return (now - timedelta(days=8)).timestamp(), "the last week"
    if re.search(r"last month|past month|this month", t):
        return (now - timedelta(days=32)).timestamp(), "the last month"
    if re.search(r"this year|last year", t):
        return (now - timedelta(days=366)).timestamp(), "the last year"
    return (now - timedelta(days=90)).timestamp(), "the last 90 days"


def search(query: str, since: float, files: Optional[list] = None, limit: int = 10) -> list[Visit]:
    """Find pages you have visited.

    Args:
        query (str): The user's query.
        since (float): Only from this time on.
        files (Optional[list]): The files. Optional.
        limit (int): Maximum number of items to return. Defaults to ``10``.

    Returns:
        list[Visit]: The entries, each a ``Visit``.
    """
    q = {stem(w) for w in terms(query)} - {"page", "site", "article", "read", "visit", "saw", "look", "browse", "histori",
                                            "website", "link", "earlier", "yesterday", "today", "week", "month", "ago", "last"}
    files = files if files is not None else history_files()
    rows: dict[str, Visit] = {}
    for browser, kind, path in files:
        for url, title, when, count in _read(kind, path, since):
            if not url.startswith("http"):
                continue
            v = rows.get(url)
            if v is None or when > v.when:
                rows[url] = Visit(url, title, when, count + (v.visits if v else 0), browser)
    scored = []
    now = time.time()
    for v in rows.values():
        hay = {stem(w) for w in terms(v.title + " " + re.sub(r"[/._?=&-]", " ", v.url))}
        hit = len(q & hay) if q else 1
        if q and hit == 0:
            continue
        rec = 1 / (1 + (now - v.when) / 86400 / 7)
        scored.append((hit * 2 + rec + min(v.visits, 20) / 40, v))
    scored.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for _, v in scored:
        key = (v.title.strip().lower() or v.url)
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
        if len(out) >= limit:
            break
    return out
