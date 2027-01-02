"""
modules/pluto/fund_statement.py

Mutual funds from the statement that CAMS and KFintech send (the consolidated account statement, a PDF with a password). The file is read on
this computer. Only the funds, their units and what they cost are kept: no name, PAN, folio number, address or phone number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class Fund:
    """One fund on a statement."""

    name: str
    code: str
    units: float
    paid: float
    value: float
    day: str


def holdings(statement: Any) -> tuple[list[Fund], list[str]]:
    """The funds on a parsed statement, the same fund in several folios counted once.

    Args:
        statement (Any): What ``casparser.read_cas_pdf`` returns.

    Returns:
        tuple[list[Fund], list[str]]: The funds that still have units, the largest first, and what to look at yourself.
    """
    by: dict[str, Fund] = {}
    notes = [f"The file may not have been read completely: {len(w)} warning(s), so compare the units." for w in [list(getattr(statement, "parse_warnings", None) or [])] if w]
    for folio in getattr(statement, "folios", None) or []:
        for s in folio.schemes:
            units = float(s.close or 0)
            if units < 0.0005:
                continue
            name = " ".join(re.sub(r"\s*\((?:formerly|erstwhile)[^)]*\)|\s*-\s*ISIN.*$|^\w{1,8}-(?=[A-Z])", "", s.scheme, flags=re.I).split())[:110]
            code = str(s.amfi or "")
            nav, cost = float(s.valuation.nav or 0), s.valuation.cost
            if cost is None:
                notes.append(f"{name}: the statement doesn't say what you paid, so I take today's value; gains will show as zero.")
            paid, value = float(cost) if cost is not None else units * nav, float(s.valuation.value or units * nav)
            f = by.get(code or name)
            if f:
                f.units, f.paid, f.value = f.units + units, f.paid + paid, f.value + value
            else:
                by[code or name] = Fund(name, code, units, paid, value, str(s.valuation.date)[:10])
    return sorted(by.values(), key=lambda f: -f.value), notes


def label(f: Fund) -> str:
    """The name under which a fund is kept; the number lets Pluto ask for its value without guessing.

    Args:
        f (Fund): The fund.

    Returns:
        str: Such as "Parag Parikh Flexi Cap Fund - Direct Growth (122639)".
    """
    return f"{f.name} ({f.code})" if f.code else f.name


def code_of(name: str) -> Optional[str]:
    """The number in such a name.

    Args:
        name (str): The name of an investment.

    Returns:
        Optional[str]: Six digits, or None.
    """
    m = re.search(r"\((\d{6})\)$", name)
    return m[1] if m else None


def changes(db: Any, funds: list[Fund]) -> dict[str, list]:
    """What a statement would change in Pluto.

    Args:
        db (Any): Pluto's database.
        funds (list[Fund]): From ``holdings``.

    Returns:
        dict[str, list]: ``new`` and ``changed`` and ``same`` funds, and ``gone``: funds from an earlier statement that this one doesn't have.
    """
    have: dict[str, float] = {}
    for r in db.get_investments():
        if r.get("type") == "mutual_fund":
            have[code_of(r["name"]) or r["name"]] = have.get(code_of(r["name"]) or r["name"], 0) + float(r.get("quantity") or 0)
    out: dict[str, list] = {"new": [], "changed": [], "same": [], "gone": []}
    for f in funds:
        k = f.code or f.name
        out["new" if k not in have else "same" if abs(have[k] - f.units) < 0.001 else "changed"].append(f)
    keys = {f.code or f.name for f in funds}
    out["gone"] = [r["name"] for r in db.get_investments() if r.get("type") == "mutual_fund" and code_of(r["name"]) and code_of(r["name"]) not in keys]
    return out


def save(db: Any, funds: list[Fund]) -> int:
    """Put the funds of a statement into Pluto; those that it already knows are replaced, all or nothing.

    Args:
        db (Any): Pluto's database.
        funds (list[Fund]): The new and changed ones.

    Returns:
        int: How many were written.
    """
    old = [r for r in db.get_investments() if r.get("type") == "mutual_fund"]
    with db.transaction() as cur:
        for f in funds:
            for r in old:
                if (code_of(r["name"]) or r["name"]) == (f.code or f.name):
                    cur.execute("DELETE FROM investments WHERE id = ?", (r["id"],))
            cur.execute("INSERT INTO investments (name, type, quantity, buy_price) VALUES (?, ?, ?, ?)", (label(f), "mutual_fund", round(f.units, 4), round(f.paid / f.units, 6)))
    return len(funds)


def latest_value(name: str) -> Optional[float]:
    """The last published value of one unit of a fund.

    Args:
        name (str): Its name, best with its number at the end.

    Returns:
        Optional[float]: Rupees, or None when no fund fits.

    Raises:
        ValueError: When the service can't be reached.
    """
    from core import api_hub as hub
    from modules.pluto.api_skills import pick_fund
    code = code_of(name)
    if not code:
        want = re.sub(r"\b(?:direct|regular|growth|plan|option)\b|-", " ", name, flags=re.I)
        row = pick_fund(hub.get("mfapi", "https://api.mfapi.in/mf/search", {"q": " ".join(want.split())}, ttl=86400) or [], name)
        code = str(int(row["schemeCode"])) if row else None
    if not code:
        return None
    rows = (hub.get("mfapi", f"https://api.mfapi.in/mf/{code}/latest", ttl=7200) or {}).get("data") or []
    return float(rows[0]["nav"]) if rows and float(rows[0]["nav"]) > 0 else None
