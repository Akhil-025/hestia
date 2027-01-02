"""
modules/hermes/triage_skills.py

Sorts your inbox by what it wants from you, warns of mail that looks like fraud, and reminds you of people you want to stay in
touch with. It never answers, deletes or opens a link by itself.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from core.book import book
from core.skills import Skills, listed, plural
from core.untrusted import suspicious

SKILLS = Skills("hermes")
_LIST = re.compile(r"no-?reply|newsletter|notification|updates?@|marketing|offers?@|mailer|digest|promo|info@|unsubscribe", re.I)
_SALE = re.compile(r"\b(?:\d+ ?% off|sale|offer|discount|deal|coupon|subscribe|webinar|limited time|free trial|unsubscribe)\b", re.I)
_URGENT = re.compile(r"\b(?:urgent|asap|immediately|today|by (?:eod|tonight|tomorrow)|deadline|overdue|final reminder|last (?:date|day)|due (?:today|tomorrow))\b", re.I)
_BILL = re.compile(r"\b(?:invoice|bill|payment due|statement|receipt|premium|emi|recharge|amount due)\b", re.I)
_FRAUD = re.compile(r"\b(?:verify your (?:account|identity)|account (?:has been |will be |is )?(?:suspended|blocked|locked)|kyc|click (?:here|the link) (?:to|below)|you(?:'ve| have) won|lottery|gift card|refund (?:pending|approved)|password (?:expires|expired)|unusual (?:sign|log)-?in|confirm your (?:password|bank|card))\b", re.I)
_BRANDS = {"sbi": "sbi.co.in", "hdfc": "hdfcbank", "icici": "icicibank", "axis bank": "axisbank", "paytm": "paytm.com", "amazon": "amazon.", "google": "google.com", "microsoft": "microsoft.com", "income tax": "incometax.gov.in", "paypal": "paypal.com", "netflix": "netflix.com", "flipkart": "flipkart.com", "apple": "apple.com"}


def sort_mail(sender: str, subject: str, body: str, sent: date, known: bool) -> dict:
    """What a mail wants.

    Args:
        sender (str): The From line.
        subject (str): The title of the mail.
        body (str): Its text or preview.
        sent (date): When.
        known (bool): Whether you ever wrote to this person.

    Returns:
        dict: ``box`` (``fraud``, ``reply``, ``pay``, ``read`` or ``skip``), ``score`` and ``why``.
    """
    from modules.hermes.skills import promises
    t = f"{subject} {body}"
    address = (re.search(r"<([^>]+)>", sender) or [None, sender])[1].lower()
    fake = next((b for b, d in _BRANDS.items() if re.search(rf"\b{b}\b", sender.split("<")[0], re.I) and d not in address), None)
    shown = fake.upper() if fake in ("sbi", "hdfc", "icici") else str(fake).title()
    bad = [w for w in (_FRAUD.search(t) and f"it says \"{_FRAUD.search(t)[0]}\"", fake and f"it calls itself {shown} but comes from {address.split('@')[-1]}", suspicious(t) and "it tries to give an assistant orders") if w]           # type: ignore[index]
    if bad and not known and (fake or len(bad) > 1 or not re.search(r"\.(?:gov|nic|ac|edu)\.in$|bank", address)):
        return {"box": "fraud", "score": 5, "why": listed(bad)}
    asks = [p for p in promises(t, sent) if p["kind"] == "request"]
    bulk = bool(_LIST.search(sender) or _SALE.search(t))
    if _BILL.search(t) and re.search(r"\bdue\b|pay|overdue", t, re.I):
        return {"box": "pay", "score": 7 + bool(_URGENT.search(t)), "why": "something is to be paid"}
    if asks and not bulk:
        return {"box": "reply", "score": 6 + 2 * bool(_URGENT.search(t)) + known, "why": asks[0]["text"][:110]}
    if "?" in t and known and not bulk:
        return {"box": "reply", "score": 5 + bool(_URGENT.search(t)), "why": "it holds a question"}
    if bulk:
        return {"box": "skip", "score": 1, "why": "newsletter or advertising"}
    return {"box": "read", "score": 3 + known + 2 * bool(_URGENT.search(t)), "why": "urgent" if _URGENT.search(t) else ""}


def waiting(google: Any, today: date) -> list[dict]:
    """Unread mail that wants an answer or a payment.

    Args:
        google (Any): The Google connection.
        today (date): The day that counts as today.

    Returns:
        list[dict]: ``who``, ``subject``, ``why``, ``kind``, ``text``, ``due`` and ``score``, the most pressing first.
    """
    from modules.hermes.skills import _name, _sent, promises
    wrote = {a.lower() for e in list(google.search_emails("in:sent newer_than:180d", max_results=50) or []) for a in re.findall(r"[\w.+-]+@[\w.-]+", str(getattr(e, "to", "") or ""))}
    out = []
    for e in list(google.search_emails("in:inbox is:unread newer_than:14d", max_results=40) or []):
        address = (re.search(r"[\w.+-]+@[\w.-]+", e.sender) or [""])[0].lower()
        sent = _sent(e.date) or today
        r = sort_mail(e.sender, e.subject, e.snippet, sent, address in wrote)
        if r["box"] in ("reply", "pay"):
            due = next((p["due"] for p in promises(f"{e.subject}. {e.snippet}", sent) if p["due"]), "")
            out.append({"who": _name(e.sender), "subject": e.subject, "why": r["why"], "kind": r["box"], "text": " ".join(e.snippet.split())[:400], "due": due, "score": r["score"]})
    return sorted(out, key=lambda r: (-r["score"], r["due"] or "9999"))


@SKILLS.add("hermes_triage", r"(?:triage|sort|prioriti[sz]e|go through|sift) (?:my |the )?(?:inbox|e?-?mails?|unread(?: e?-?mails?)?)", r"which (?:e?-?mails?) (?:need|require|want) (?:an? )?(?:answer|reply|my attention|attention)", r"what(?:'s| is) important in my (?:inbox|e?-?mails?)")
def triage(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your unread mail by what it wants from you.

    Say, for example: "sort my inbox".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The groups.
    """
    from modules.hermes.skills import _name, _need, _sent
    g, today = _need(he), date.today()
    mails = list(g.search_emails("in:inbox is:unread newer_than:14d", max_results=40) or [])
    if not mails:
        return "No unread mail in the last two weeks.", {"boxes": {}}
    mine = {a.lower() for e in list(g.search_emails("in:sent newer_than:180d", max_results=50) or []) for a in re.findall(r"[\w.+-]+@[\w.-]+", str(getattr(e, "to", "") or ""))}
    boxes: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for e in mails:
        address = (re.search(r"[\w.+-]+@[\w.-]+", e.sender) or [""])[0].lower()
        r = sort_mail(e.sender, e.subject, e.snippet, _sent(e.date) or today, address in mine)
        boxes[r["box"]].append((r["score"], f"- {_name(e.sender)}: {e.subject or 'no subject'}" + (f" ({r['why']})" if r["why"] and r["box"] != "skip" else "")))
    out = []
    for k, head in (("reply", "Waiting for your answer"), ("pay", "To pay"), ("fraud", "Looks like fraud; don't click or answer"), ("read", "To read")):
        if boxes.get(k):
            out += [f"{head}:"] + [s for _, s in sorted(boxes[k], key=lambda x: -x[0])[:8]]
    if boxes.get("skip"):
        out.append(f"{plural(len(boxes['skip']), 'newsletter or advertisement', 'newsletters and advertisements')} can wait.")
    return "\n".join(out) + "\nI judge by sender, subject and preview, so glance at \"To read\" yourself.", {"boxes": {k: [s for _, s in v] for k, v in boxes.items()}}


@SKILLS.add("hermes_keep_touch", r"(?:remind me to )?(?:keep|stay) in touch with (?P<p>.+?)(?: every (?P<n>\d+|other)? ?(?P<u>days?|weeks?|months?))?", r"i (?:called|met|spoke (?:to|with)|talked (?:to|with)|texted|saw) (?P<d>[A-Z][\w .]+?)(?: today| yesterday)?", r"who (?:should|do) i (?:need to )?(?:get in touch with|call|contact|catch up with)(?P<w>)",
            check=lambda m: not m.get("d") or book("hermes").one("touch", m["d"]) is not None)
def keep_touch(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """People you want to hear from regularly.

    Say, for example: "stay in touch with priya every 3 weeks".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``p`` with ``n`` and ``u``; or ``d``, someone you were in touch with.

    Returns:
        tuple[str, dict]: A confirmation or who is due.

    Raises:
        ValueError: When nobody is on the list.
    """
    b, today = book("hermes"), date.today()
    if m.get("d"):
        r = b.one("touch", m["d"])
        when = today - timedelta(days=bool(re.search(r"yesterday", text)))
        b.change(r["id"], last=when.isoformat())                             # type: ignore[index]
        return f"Noted. I'll bring up {r['name']} again around {when + timedelta(days=r['every']):%d %B}.", {}         # type: ignore[index]
    if m.get("p"):
        k = {"d": 1, "w": 7, "m": 30}[(m.get("u") or "month")[0].lower()]
        n = 2 if m.get("n") == "other" else int(m.get("n") or 1)
        b.put("touch", m["p"], every=n * k, last=today.isoformat())
        return f"I'll remind you of {m['p']} every {plural(n * k, 'day')}. Tell me when you've been in touch, like \"I called {m['p']}\".", {}
    rows = b.all("touch")
    if not rows:
        raise ValueError("Nobody is on the list. Say \"stay in touch with Priya every 3 weeks\"")
    late = sorted((((today - date.fromisoformat(r["last"])).days / r["every"], r) for r in rows), key=lambda x: -x[0])
    due = [r for s, r in late if s >= 1]
    if not due:
        r = late[0][1]
        return f"Nobody is due. Next is {r['name']}, around {date.fromisoformat(r['last']) + timedelta(days=r['every']):%d %B}.", {"due": []}
    return "Time to get in touch with:\n" + "\n".join(f"- {r['name']}, last {date.fromisoformat(r['last']):%d %B}" for r in due), {"due": [r["name"] for r in due]}
