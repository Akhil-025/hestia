"""
Compare products or pages side by side: price (structured data first, then the visible price), rating, reviews,
availability and the spec rows the pages share, as a table; cheapest and best-rated called out; the model (if running)
adds a verdict for what you said you need.
"""
from __future__ import annotations

import re
from typing import Optional

from .extract import Page

_PRICE = re.compile(r"(₹|Rs\.?|INR|\$|USD|€|EUR|£|GBP)\s?([\d,]+(?:\.\d{1,2})?)", re.I)
_CUR = {"rs": "₹", "rs.": "₹", "inr": "₹", "₹": "₹", "$": "$", "usd": "$", "€": "€", "eur": "€", "£": "£", "gbp": "£"}


def price_of(p: Page) -> tuple[Optional[float], str]:
    """The price on a page.

    Args:
        p (Page): The page.

    Returns:
        tuple[Optional[float], str]: The price on a page.
    """
    pr = p.product.get("price")
    if isinstance(pr, (int, float)) and pr == pr and pr > 0:
        cur = _CUR.get(str(p.product.get("currency", "")).lower(), p.product.get("currency", "") or "")
        return float(pr), cur
    m = _PRICE.search((p.text or "")[:20000])
    if m:
        try:
            return float(m.group(2).replace(",", "")), _CUR.get(m.group(1).lower(), m.group(1))
        except ValueError:
            pass
    return None, ""


def _name(p: Page) -> str:
    """A short name for the product of a page.

    Args:
        p (Page): The page.

    Returns:
        str: A short name for the product of a page.
    """
    n = p.product.get("name") or p.title or p.domain
    n = re.split(r"\s+[|:–—-]\s+(?:Buy|Amazon|Flipkart|Shop|Price|Online)\b", n)[0]
    return n.strip()[:60]


def table(pages: list[Page], max_specs: int = 8) -> tuple[str, dict]:
    """Set products side by side by price, rating and data.

    Args:
        pages (list[Page]): The pages.
        max_specs (int): Maximum specs. Defaults to ``8``.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    rows = []
    for p in pages:
        price, cur = price_of(p)
        rows.append(dict(name=_name(p), url=p.url, site=p.domain, price=price, currency=cur,
                         rating=p.product.get("rating"), reviews=p.product.get("reviews"),
                         availability=p.product.get("availability", ""), specs=p.specs))
    counts: dict[str, int] = {}
    norm = lambda k: re.sub(r"[^a-z0-9]+", " ", k.lower()).strip()
    for r in rows:
        for k in {norm(k) for k in r["specs"]}:
            counts[k] = counts.get(k, 0) + 1
    shared = [k for k, c in sorted(counts.items(), key=lambda x: -x[1]) if c >= 2][:max_specs]
    head = ["", *[r["name"] for r in rows]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    fmtp = lambda r: (f"{r['currency']}{r['price']:,.0f}" if r["price"] is not None else "?")
    lines.append("| Price | " + " | ".join(fmtp(r) for r in rows) + " |")
    if any(r["rating"] for r in rows):
        lines.append("| Rating | " + " | ".join(f"{r['rating']}" + (f" ({r['reviews']})" if r["reviews"] else "") if r["rating"] else "?" for r in rows) + " |")
    if any(r["availability"] for r in rows):
        lines.append("| Stock | " + " | ".join(r["availability"] or "?" for r in rows) + " |")
    for k in shared:
        vals = []
        for r in rows:
            v = next((val for kk, val in r["specs"].items() if norm(kk) == k), "?")
            vals.append(v[:40])
        lines.append(f"| {k.capitalize()} | " + " | ".join(vals) + " |")
    lines.append("| Site | " + " | ".join(r["site"] for r in rows) + " |")
    notes = []
    priced = [r for r in rows if r["price"] is not None]
    if len(priced) >= 2 and len({r["currency"] for r in priced}) == 1:
        lo = min(priced, key=lambda r: r["price"])
        hi = max(priced, key=lambda r: r["price"])
        notes.append(f"Cheapest: {lo['name']} at {fmtp(lo)} ({fmtp(hi)} for the dearest, {(hi['price'] - lo['price']) / hi['price'] * 100:.0f}% more).")
    rated = [r for r in rows if r["rating"] not in (None, "")]
    if len(rated) >= 2:
        try:
            best = max(rated, key=lambda r: float(r["rating"]))
            notes.append(f"Best rated: {best['name']} ({best['rating']}).")
        except (TypeError, ValueError):
            pass
    if not shared:
        notes.append("The pages share no spec table rows, so only price and rating line up.")
    return "\n".join(lines) + ("\n" + " ".join(notes) if notes else ""), {"rows": rows, "shared_specs": shared}
