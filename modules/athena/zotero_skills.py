"""
modules/athena/zotero_skills.py

Your Zotero library on this computer, through the door that Zotero 7 and later opens for programs beside it. It reads and never writes, and
nothing leaves the computer.
"""
from __future__ import annotations

import re
from typing import Any

import requests

from core.local_files import new
from core.skills import Skills, plural

SKILLS = Skills("athena")
_HOME = "http://127.0.0.1:23119/api/users/0"


def ask(path: str, params: dict) -> requests.Response:
    """Ask Zotero on this computer.

    Args:
        path (str): Such as ``/items/top``.
        params (dict): Query values.

    Returns:
        requests.Response: The answer.

    Raises:
        ValueError: With the next step, when Zotero is closed or doesn't allow it.
    """
    try:
        with requests.Session() as s:
            s.trust_env = False                                    # never through a proxy
            r = s.get(_HOME + path, params=params, headers={"Zotero-API-Version": "3"}, timeout=12, allow_redirects=False)
    except requests.RequestException as exc:
        raise ValueError("Zotero isn't open on this computer. Start it and ask again") from exc
    if r.status_code == 403:
        raise ValueError("Zotero doesn't let other programs in yet. In Zotero: Edit, Settings, Advanced, and tick \"Allow other applications on this computer to communicate with Zotero\"")
    if r.status_code != 200:
        raise ValueError(f"Zotero answered with an error ({r.status_code}); it needs version 7 or later")
    return r


def line(d: dict) -> str:
    """One entry as a line.

    Args:
        d (dict): Its ``data`` from Zotero.

    Returns:
        str: Authors, year, title, where, DOI.
    """
    who = [c.get("lastName") or c.get("name") or "" for c in d.get("creators") or [] if c.get("creatorType") in ("author", "editor", None)]
    names = who[0] + " et al." if len(who) > 2 else " and ".join(w for w in who if w)
    year = re.search(r"\b(1[5-9]|20)\d\d\b", d.get("date") or "")
    where = d.get("publicationTitle") or d.get("proceedingsTitle") or d.get("university") or d.get("publisher") or ""
    return " ".join(x for x in (names, f"({year[0]})" if year else "", (d.get("title") or "without a title") + ".", where + "." if where else "", f"doi:{d['DOI']}" if d.get("DOI") else "") if x)


_Z = r"(?:my |the )?zotero(?: library| collection)?"


@SKILLS.add("athena_zotero", rf"(?:find|search|look)(?: me)?(?: (?:for|up))? (?P<q>.+?) (?:in|on|from) {_Z}", rf"(?:find|search|look)(?: (?:in|through))? {_Z}(?: for (?P<q2>.+))?", rf"(?:what(?:'s| is| do i have) (?:new )?in|show(?: me)?|list) {_Z}(?: (?:about|on) (?P<q3>.+))?",
            rf"(?P<bib>(?:export|get|give me|make)(?: a| the)? (?:bibtex|bib|references?|bibliography)(?: file)?)(?: (?:of|for|on|about) (?P<q4>.+?))? (?:from|out of|in) {_Z}")
def zotero(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Search your own Zotero library, also inside its PDFs, or write a BibTeX file from it.

    Say, for example: "find membrane humidity in my zotero library".

    Args:
        at (Any): Athena.
        text (str): "find membrane humidity in my zotero library".
        m (dict): ``q`` is what to look for, ``bib`` asks for a BibTeX file.

    Returns:
        tuple[str, dict]: The entries.

    Raises:
        ValueError: When Zotero can't be reached.
    """
    q = re.sub(r"^(?:papers?|articles?|something|anything|entries)(?: (?:about|on))? ", "", (m.get("q") or m.get("q2") or m.get("q3") or m.get("q4") or "").strip(" ?.\"'"), flags=re.I)
    find = {"q": q, "qmode": "everything"} if q else {"sort": "dateAdded", "direction": "desc"}
    if m.get("bib"):
        r = ask("/items/top", {**find, "format": "bibtex", "limit": 100})
        n = len(re.findall(r"^@\w+\{", r.text, re.M))
        if not n:
            return f"Your Zotero library has nothing about {q}.", {"n": 0}
        p = new("athena", f"{q or 'zotero'}.bib")
        p.write_text(r.text, encoding="utf-8")
        return f"{plural(n, 'entry', 'entries')} written to {p}" + ("; there may be more, this takes the first 100." if n == 100 else "."), {"n": n, "file": str(p)}
    rows = [x["data"] for x in ask("/items/top", {**find, "format": "json", "limit": 25}).json() if (x.get("data") or {}).get("itemType") not in ("note", "attachment", "annotation")]
    if not rows:
        return (f"Your Zotero library has nothing about {q}. \"Find academic papers on {q}\" looks on the web." if q else "Your Zotero library is empty."), {"n": 0}
    head = f"{plural(len(rows), 'entry', 'entries')} in your Zotero library about {q}:" if q else "The newest in your Zotero library:"
    return head + "\n" + "\n".join(f"{i}. {line(d)}" for i, d in enumerate(rows[:10], 1)) + (f"\nand {len(rows) - 10} more." if len(rows) > 10 else ""), {"n": len(rows), "items": [{"title": d.get("title"), "doi": d.get("DOI"), "key": d.get("key")} for d in rows]}
