"""
modules/hermes/finds_skills.py

What is buried in your mail: bills with their dates, parcels on their way, tickets, files that somebody sent, a whole conversation; and a mail
turned into a task, a file sent to somebody, and groups of people.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from core.book import book
from core.skills import Skills, confirm, listed, plural
from modules.hermes.event_words import _DATE, day_of
from modules.hermes.imap import when_of

logger = logging.getLogger(__name__)
SKILLS = Skills("hermes")
_MONEY = re.compile(r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*(?:\.\d{1,2})?)", re.I)
_PAID = re.compile(r"\b(?:payment (?:was |is )?(?:received|successful)|thank you for (?:your )?pay|successfully paid|has been (?:paid|credited|debited)|payment confirmation|autopay (?:was )?successful|receipt for your payment)\b", re.I)
_OWED = re.compile(r"\b(?:amount (?:due|payable)|total (?:due|payable|amount due)|(?:bill|invoice|payment|premium|emi|fees?)\b[^.\n]{0,40}\bdue|due (?:date|on|by)|pay (?:by|before)|last date)\b", re.I)
_TYPES = {"pdf": ("pdf",), "word": ("doc", "docx"), "document": ("pdf", "doc", "docx", "odt", "txt"), "excel": ("xls", "xlsx", "csv"), "spreadsheet": ("xls", "xlsx", "csv", "ods"), "sheet": ("xls", "xlsx", "csv"), "presentation": ("ppt", "pptx"), "ppt": ("ppt", "pptx"),
          "photo": ("jpg", "jpeg", "png", "heic"), "picture": ("jpg", "jpeg", "png"), "image": ("jpg", "jpeg", "png"), "drawing": ("dwg", "dxf", "pdf", "step", "stp"), "zip": ("zip", "rar", "7z"), "file": (), "attachment": ()}
_SENDABLE = ("pdf", "doc", "docx", "xls", "xlsx", "csv", "ppt", "pptx", "txt", "md", "odt", "ods", "jpg", "jpeg", "png", "gif", "webp", "heic", "zip", "dwg", "dxf", "step", "stp", "stl", "mp3", "mp4", "m4a", "ics", "tex", "json", "svg")
_MOST = 20_000_000


def _date_near(text: str, rx: re.Pattern, today: date) -> Optional[date]:
    """The day that stands after certain words.

    Args:
        text (str): The mail.
        rx (re.Pattern): The words.
        today (date): Today.

    Returns:
        Optional[date]: The day.
    """
    for w in rx.finditer(text):
        m = _DATE.search(text, w.start(), min(len(text), w.end() + 60))
        d = day_of(m[0], today) if m else None
        if d:
            return d.replace(year=d.year - 1) if (d - today).days > 300 and not re.search(r"\d{4}|[/-]\d{2}\b", m[0]) and (d.month, d.day) != (2, 29) else d                 # type: ignore[index]
    return None


def bills(he: Any, today: date) -> list[dict]:
    """Bills in the mail of the last weeks that don't look paid.

    Args:
        he (Any): Hermes.
        today (date): Today.

    Returns:
        list[dict]: ``who``, ``what``, ``amount``, ``due`` and ``mail``, the soonest first.
    """
    from modules.hermes.mail_skills import _post
    from modules.hermes.skills import _name, _sent
    from modules.hermes.triage_skills import sort_mail
    g = _post(he)
    seen: set[tuple] = set()
    out = []
    for e in g.search_emails("in:inbox (bill OR invoice OR due OR premium OR payable OR fee OR emi OR payment OR paid) newer_than:45d", max_results=40):
        who, head = _name(e.sender), f"{e.subject}\n{e.snippet}"
        key = (e.sender.lower(), re.sub(r"[\d\W]+", " ", e.subject.lower()).strip()[:40])
        paid = bool(_PAID.search(head))
        if key in seen or (e.sender.lower(), "paid") in seen:                     # the newest of each kind counts
            continue
        if paid:
            seen.add((e.sender.lower(), "paid"))
            continue
        if not re.search(r"\b(?:bill|invoice|due|premium|payable|emi|fees?|statement)\b", head, re.I) or sort_mail(e.sender, e.subject, e.snippet, _sent(e.date) or today, False)["box"] == "fraud":
            continue
        text = f"{e.subject}\n{g.letter(e.message_id).text[:8000]}" if not (_OWED.search(head) and _MONEY.search(head)) else head
        if not _OWED.search(text) or _PAID.search(text):
            continue
        seen.add(key)
        near = [m for w in _OWED.finditer(text) for m in [_MONEY.search(text, max(0, w.start() - 40), min(len(text), w.end() + 80))] if m] or list(_MONEY.finditer(text))[:1]
        due = _date_near(text, _OWED, today)
        if near or due:
            out.append({"who": who, "what": e.subject, "amount": near[0][1] if near else "", "due": due.isoformat() if due else "", "mail": e})
    return sorted(out, key=lambda r: r["due"] or "9999")


@SKILLS.add("hermes_mail_dues", r"(?:what|which|any|show(?: me)?(?: my)?|list(?: my)?|find(?: my)?) bills (?:came |are |did i get )?(?:by|in|from) (?:my )?(?:e-?)?mail", r"(?:check|look through|search) my (?:e-?)?mails? for bills", r"(?:what|which) bills do i (?:have to|need to|still have to) pay(?: (?:by|from|in) (?:my )?(?:e-?)?mail)?")
def mail_dues(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Bills that came by mail: who, how much and until when.

    Say, for example: "which bills came by mail".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The bills, the soonest first.
    """
    today = datetime.now(he._tz).date()
    rows = bills(he, today)
    if not rows:
        return "I find no open bill in the mail of the last 45 days.", {"bills": []}
    _lay(rows)

    def when(iso: str) -> str:
        """A due day in words.

        Args:
            iso (str): The day, or "".

        Returns:
            str: Such as ``due in 3 days, 4 January``.
        """
        if not iso:
            return "no date found"
        d = date.fromisoformat(iso)
        n = (d - today).days
        return f"{'OVERDUE since' if n < 0 else 'due today,' if n == 0 else 'due tomorrow,' if n == 1 else f'due in {n} days,'} {d.day} {d:%B}"
    return "Bills in your mail:\n" + "\n".join(f"{i}. {r['who']}: {'₹' + r['amount'] if r['amount'] else 'amount not found'}, {when(r['due'])} ({r['what'][:60]})" for i, r in enumerate(rows[:12], 1)) + "\nI read this from the mails, so check before you pay. I can't see what you paid elsewhere.", {"bills": [{k: v for k, v in r.items() if k != "mail"} for r in rows]}


def _lay(rows: list[dict]) -> None:
    """Number these mails, so that "open 1" works.

    Args:
        rows (list[dict]): Each with its ``mail``.
    """
    import time

    from modules.hermes.mail_skills import DESK
    DESK.rows, DESK.letter, DESK.place, DESK.at = [r["mail"] for r in rows], None, -1, time.monotonic()


_STEPS = (("delivered", r"\b(?:was |has been |been )?delivered\b(?! (?:by|on|within|soon))|delivery (?:complete|successful)"), ("out for delivery", r"out for delivery|arriving today"), ("shipped", r"\b(?:shipped|dispatched|on (?:its|the) way|in transit|picked up)\b"), ("cancelled", r"\b(?:order|item|shipment)\b[^.\n]{0,30}\bcancell?ed"), ("ordered", r"order (?:confirmed|placed|received|confirmation)|thank you for your order"))


@SKILLS.add("hermes_parcels", r"where(?:'s| is| are) my (?:orders?|parcels?|packages?|deliver(?:y|ies)|shipments?)(?: from (?P<who>.+))?", r"(?:track|show|list|check)(?: me)? my (?:orders|parcels?|packages?|deliver(?:y|ies)|shipments?)", r"(?:any|what|which) (?:parcels?|packages?|deliver(?:y|ies)|orders) (?:are )?(?:coming|arriving|on (?:the|their) way|expected)(?: (?:today|tomorrow|this week))?")
def parcels(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your orders and how far they are, from the shops' mails.

    Say, for example: "where are my parcels".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who``, one shop.

    Returns:
        tuple[str, dict]: The open ones first.
    """
    from modules.hermes.mail_skills import _ago, _post, _quoted
    from modules.hermes.skills import _name
    g, today = _post(he), datetime.now(he._tz).date()
    q = "(shipped OR dispatched OR delivery OR delivered OR order OR arriving) newer_than:21d" + (f" from:{_quoted(m['who'])}" if m.get("who") else "")
    found: dict[str, dict] = {}
    for e in g.search_emails(q, max_results=40):
        head = f"{e.subject}\n{e.snippet}"
        step = next((s for s, rx in _STEPS if re.search(rx, e.subject, re.I)), None) or next((s for s, rx in _STEPS if re.search(rx, e.snippet, re.I)), None)
        if step is None or re.search(r"\b(?:\d+ ?% off|sale|coupon|newsletter)\b", head, re.I) or not re.search(r"\b(?:order|parcel|package|shipment|item|delivery|courier|AWB)\b", head, re.I):
            continue
        number = re.search(r"\b(?:order|AWB|tracking|shipment)\s*(?:#|no\.?|id|number|ID)?\s*[:#]?\s*([A-Z]{0,4}[\d-]{6,}[A-Z0-9]*)", head, re.I)
        key = number[1] if number else f"{e.sender}|{re.sub(r'(?i)(shipped|dispatched|delivered|out for delivery|arriving|order|your|confirmed|placed|has been|is|was|re:|[^a-z ])', '', e.subject.lower()).strip()[:30]}"
        if key not in found:                                                       # the newest mail tells the state
            due = _date_near(head, re.compile(r"\b(?:arriv\w+|expected|deliver(?:y|ed) (?:by|on)|by)\b", re.I), today)
            found[key] = {"who": _name(e.sender), "step": step, "number": number[1] if number else "", "due": due.isoformat() if due and step != "delivered" else "", "what": e.subject, "mail": e}
    rows = sorted(found.values(), key=lambda r: (r["step"] in ("delivered", "cancelled"), r["due"] or "9999"))
    if not rows:
        return "I find no orders in the mail of the last three weeks. Some shops only write by SMS or in their app.", {"parcels": []}
    _lay(rows)
    lines = [f"{i}. {r['who']}: {r['step']}" + (f", expected {d:%A} {d.day} {d:%B}" if r["due"] and (d := date.fromisoformat(r["due"])) else "") + f". {r['what'][:70]} ({_ago(r['mail'].date, he._tz)})" for i, r in enumerate(rows[:12], 1)]
    return "From the shops' latest mails:\n" + "\n".join(lines), {"parcels": [{k: v for k, v in r.items() if k != "mail"} for r in rows]}


@SKILLS.add("hermes_mail_tickets", r"(?:any|what|which|show(?: me)?(?: my)?|find(?: my)?|list(?: my)?) (?:tickets|bookings|reservations)(?: (?:do i have|are))? (?:in|from) my (?:e-?)?mail", r"(?:find|show)(?: me)? my (?:(?:flight|train|bus|movie|hotel) )(?:tickets?|booking|reservation)(?: (?:in|from) my (?:e-?)?mail)?")
def mail_tickets(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Tickets and bookings in your mail, those still to come first.

    Say, for example: "any tickets in my mail".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The bookings with day and number.
    """
    from modules.hermes.mail_skills import _ago, _post
    from modules.hermes.skills import _name
    g, today = _post(he), datetime.now(he._tz).date()
    rows = []
    kind = (re.search(r"\b(flight|train|bus|movie|hotel)\b", text, re.I) or ["", ""])[1]
    for e in g.search_emails("(ticket OR booking OR PNR OR itinerary OR reservation) newer_than:120d", max_results=25):
        if not re.search(r"\b(?:e-?ticket|ticket|booking|pnr|itinerary|reservation)\b", f"{e.subject} {e.snippet}", re.I) or re.search(r"\b(?:\d+ ?% off|sale|offer|support ticket|ticket #?\d+ (?:has been )?(?:closed|opened|updated))\b", e.subject, re.I):
            continue
        t = f"{e.subject}\n{e.snippet}"
        if kind and not re.search(kind, t, re.I):
            continue
        number = re.search(r"\b(?:PNR|booking (?:id|reference|number|no\.?)|confirmation (?:number|code)|reservation (?:id|number))\b\D{0,12}?([A-Z0-9]{5,12})\b", t, re.I)
        d = _date_near(t, re.compile(r"\b(?:on|date|depart\w*|journey|travel|check-?in|show|from)\b", re.I), today) or next((x for w in _DATE.finditer(t) if (x := day_of(w[0], today))), None)
        rows.append({"who": _name(e.sender), "what": e.subject, "number": number[1] if number else "", "day": d.isoformat() if d else "", "mail": e})
    if not rows:
        return "I find no tickets or bookings in the mail of the last four months.", {"tickets": []}
    rows.sort(key=lambda r: (not r["day"] or r["day"] < today.isoformat(), r["day"]))
    _lay(rows)
    return "Tickets and bookings:\n" + "\n".join(f"{i}. {r['who']}: {r['what'][:80]}" + (f", {d.day} {d:%B}" if r["day"] and (d := date.fromisoformat(r["day"])) else "") + (f", number {r['number']}" if r["number"] else "") + f" (mail {_ago(r['mail'].date, he._tz)})" for i, r in enumerate(rows[:10], 1)) + "\nSay \"open 1\", then \"add this to my calendar\" or \"save the attachments\".", {"tickets": [{k: v for k, v in r.items() if k != "mail"} for r in rows]}


@SKILLS.add("hermes_mail_files", rf"(?:find|get|show|where(?:'s| is))(?: me)? (?:the |that |any |all )?(?P<k>{'|'.join(_TYPES)})s? (?:that |which )?(?P<who>.+?) (?:sent|e-?mailed|mailed)(?: (?:me|to me))?(?: (?:about|on) (?P<about>.+))?", rf"(?:find|show)(?: me)? (?:the )?(?P<k2>{'|'.join(_TYPES)})s? (?:in|from) (?:the )?(?:e-?)?mails? (?:from|of) (?P<who2>.+)")
def mail_files(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Files that somebody sent you, numbered by their mail.

    Say, for example: "find the pdf Raj sent me".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``k``, the kind of file, ``who`` and ``about``.

    Returns:
        tuple[str, dict]: The files with their mails.

    Raises:
        ValueError: When there is none.
    """
    from modules.hermes.mail_skills import _ago, _post, _quoted, address_of
    g, who, kind = _post(he), m.get("who") or m.get("who2") or "", (m.get("k") or m.get("k2") or "file").lower()
    ends = _TYPES.get(kind, ())
    q = f"from:{_quoted(address_of(he, who, ask=False) or who)} has:attachment newer_than:365d" + (f" {_quoted(m['about'])}" if m.get("about") else "")
    rows = []
    for e in g.search_emails(q, max_results=12):                                    # each has to be opened to see what hangs on it
        names = [f["name"] for f in g.letter(e.message_id).files if not ends or f["name"].lower().rsplit(".", 1)[-1] in ends]
        if names:
            rows.append({"mail": e, "files": names})
    if not rows:
        raise ValueError(f"I find no {kind} from {who} in the latest 12 mails that fit")
    _lay(rows)
    return "\n".join(f"{i}. {listed(r['files'])} ({r['mail'].subject}, {_ago(r['mail'].date, he._tz)})" for i, r in enumerate(rows, 1)) + "\nSay \"save the attachments from 1\" or \"open 1\".", {"files": [f for r in rows for f in r["files"]]}


@SKILLS.add("hermes_conversation", r"(?:show|read|open|give)(?: me)? (?:the |my )?(?:whole |full |entire )?(?:conversation|thread|history)(?: with (?P<who>.+?))?(?: about (?P<about>.+))?(?P<mail>)", check=lambda m: bool(m.get("who")) or _open_now())
def conversation(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Both sides of a mail conversation in order, oldest first.

    Say, for example: "show my conversation with Raj".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who`` and ``about``; the open mail when nothing is said.

    Returns:
        tuple[str, dict]: The mails.

    Raises:
        ValueError: When there is none.
    """
    from modules.hermes.letters import own_part
    from modules.hermes.mail_skills import _address, _ago, _post, _quoted, address_of, opened
    from modules.hermes.skills import _name
    g, le = _post(he), opened()
    who, about = m.get("who") or "", m.get("about") or ""
    if not who:
        who = _address(le.sender)                                                     # type: ignore[union-attr]
        about = about or re.sub(r"^(?:(?:re|fwd?)\s*:\s*)+", "", le.subject, flags=re.I)              # type: ignore[union-attr]
    a = _address(who) or address_of(he, who, ask=False) or who
    rows = g.search_emails(f"(from:{_quoted(a)} OR to:{_quoted(a)}) newer_than:365d" + (f" subject:{_quoted(about)}" if about else ""), max_results=12)
    if not rows:
        raise ValueError(f"I find no mail with {who}")
    rows = sorted(rows, key=lambda e: when_of(e.date))
    _lay([{"mail": e} for e in rows])
    return f"{plural(len(rows), 'mail')} with {who}{' about ' + about if about else ''}, oldest first:\n" + "\n".join(f"{i}. {'You' if a.lower() not in e.sender.lower() else _name(e.sender)}, {_ago(e.date, he._tz)}: {' '.join(own_part(e.snippet).split())[:220] or e.subject}" for i, e in enumerate(rows, 1)), {"mails": [e.subject for e in rows]}


def _open_now() -> bool:
    """Whether a mail is open.

    Returns:
        bool: True if so.
    """
    from modules.hermes.mail_skills import opened
    return opened() is not None


@SKILLS.add("hermes_mail_task", r"(?:make|turn) (?:this|it|that)(?: (?P<mail>e-?mail|mail))? (?:into )?a (?:task|to-?do)", r"(?:add|put|save) (?:this|that|the) (?P<mail2>e-?mail|mail) (?:to|on|in) (?:my )?(?:to-?do(?: list)?|tasks?(?: list)?)", check=lambda m: bool(m.get("mail") or m.get("mail2")) or _open_now())
def mail_task(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put what the open mail asks of you onto your to-do list.

    Say, for example: "turn this email into a task".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What was noted.

    Raises:
        ValueError: When no mail is open or the list can't be reached.
    """
    from modules.hermes.letters import own_part
    from modules.hermes.mail_skills import opened
    from modules.hermes.skills import _name, _sent, promises
    le = opened()
    if le is None:
        raise ValueError("Open the mail first, for example \"read the latest email\"")
    today = datetime.now(he._tz).date()
    ask = next((p for p in promises(own_part(le.text), _sent(le.date) or today) if p["kind"] == "request"), None)               # type: ignore[union-attr]
    what = re.sub(r"^(?:(?:can|could|would|will) you (?:please )?|please )", "", ask["text"], flags=re.I).rstrip("?.! ") if ask else f"answer \"{le.subject}\""            # type: ignore[union-attr]
    what = f"{what} ({_name(le.sender)})"                                              # type: ignore[union-attr]
    got = he.actions.request("artemis_todo_add", {"raw_query": f"add {what} to my to do list", "w": what}, label=f"note \"{what}\"")
    if got is None:
        raise ValueError("Artemis didn't take it. Say \"add ... to my to do list\"")
    return str(got.get("response") or f"Noted: {what}."), {"task": what}


# -- people and files ---------------------------------------------------------------------------


def people(he: Any, words: str) -> tuple[list[str], list[str]]:
    """The addresses behind "Raj, Priya and my project group".

    Args:
        he (Any): Hermes.
        words (str): Names, addresses or groups.

    Returns:
        tuple[list[str], list[str]]: The addresses, and the names without one.
    """
    found, missing = [], []
    w = re.sub(r"^(?:my|the)\s+", "", words.strip(), flags=re.I)
    group = book("hermes").one("group", w.lower())
    names = list(group["people"]) if group else [x.strip() for x in re.split(r"\s*(?:,|&|;|\band\b)\s*", words) if x.strip()]
    for n in names:
        inner = None if group else book("hermes").one("group", re.sub(r"^(?:my|the)\s+", "", n, flags=re.I).lower())
        for p in inner["people"] if inner else [n]:
            a = he._resolve_recipient(p)
            (found if a else missing).append(a or p)
    return list(dict.fromkeys(found)), missing


@SKILLS.add("hermes_mail_group", r"(?:my |the )?(?P<g>[\w ]{2,30}?(?:group|team|family|friends|class|batch|lab)) is (?P<p>.+(?:,| and | & ).+)", r"who(?:'s| is) in (?:my |the )?(?P<g2>[\w ]{2,30}?(?:group|team|family|friends|class|batch|lab))", r"(?:make|create) (?:a )?(?:mail |e-?mail )?group (?:called )?(?P<g3>[\w ]{2,30}?) with (?P<p3>.+)", r"(?P<off>delete|remove) (?:the |my )?(?:mail |e-?mail )?(?P<g4>[\w ]{2,30}?group)",
            check=lambda m: bool(m.get("p") or m.get("g3")) or book("hermes").one("group", (m.get("g2") or m.get("g4") or "").lower()) is not None)
def mail_group(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Give several people one name, so that one sentence writes to all of them.

    Say, for example: "my project group is Raj, Priya and Anil".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``g`` the name, ``p`` the people.

    Returns:
        tuple[str, dict]: Who is in it.
    """
    b = book("hermes")
    name = (m.get("g") or m.get("g2") or m.get("g3") or m.get("g4") or "").strip()
    who = m.get("p") or m.get("p3")
    if who:
        names = [x.strip() for x in re.split(r"\s*(?:,|&|\band\b)\s*", who) if x.strip()]
        b.put("group", name.lower(), people=names, shown=name)
        _, missing = people(he, name)
        return f"{name[:1].upper() + name[1:]}: {listed(names)}. \"Email my {name} saying ...\" writes to all." + (f" I don't know an address for {listed(missing)} yet; say \"{missing[0]}'s email is ...\"." if missing else ""), {"group": name, "missing": missing}
    r = b.one("group", name.lower())
    if m.get("off"):
        b.drop(r["id"])                                                              # type: ignore[index]
        return f"The group {name} is gone. Nobody's address was deleted.", {}
    found, missing = people(he, name)
    return f"{name[:1].upper() + name[1:]}: {listed(r['people'])}." + (f" Without an address: {listed(missing)}." if missing else ""), {"people": r["people"]}             # type: ignore[index]


_FILE = rf"(?:(?:the |my )?(?:latest|newest|last) (?:pdf|word|excel|photo|picture|file|document|presentation)(?: (?:in|from|on) (?:my |the )?(?:downloads|documents|desktop|pictures))?|[\"“']?.{{1,120}}?\.(?:{'|'.join(_SENDABLE)})[\"”']?)"


@SKILLS.add("hermes_send_file", rf"(?:e-?mail|mail|send) (?:me )?(?:the file |my file )?(?P<f>{_FILE}) (?:to|by (?:e-?)?mail to) (?P<to>(?!(?:my |the )?(?:phone|mobile|tv|tablet|ipad|laptop|computer|desktop|printer|kindle|trash|bin|telegram)\b).+?)(?:,? (?:saying|with the (?:text|message|words)|and say)(?: that)? (?P<b>.+))?",
            rf"(?:send|write) (?:an )?(?:e-?mail|mail) to (?P<to2>.+?) with (?P<f2>{_FILE})(?: attached)?(?:,? (?:saying|and say)(?: that)? (?P<b2>.+))?")
def send_file(he: Any, text: str, m: dict) -> Any:
    """Mail a file from this laptop to somebody. You see which file and who, and say yes first.

    Say, for example: "email report.pdf to Priya".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``f`` the file, ``to`` and perhaps ``b``, a word with it.

    Returns:
        Any: A question, then that it went.

    Raises:
        ValueError: When the file or the address isn't found.
    """
    from core.local_files import _SECRET, pick
    from modules.hermes.mail_skills import _post, _worded, preview
    g = _post(he)
    want, to, words = m.get("f") or m.get("f2") or "", m.get("to") or m.get("to2") or "", m.get("b") or m.get("b2") or ""
    if m.get("path"):
        p: Optional[Path] = Path(m["path"])
    else:
        kind = next((k for k in _TYPES if re.search(rf"\b{k}\b", want, re.I) and "." not in want), "")
        ends = ["." + x for x in (_TYPES.get(kind) or _SENDABLE)]
        p = pick(re.sub(r"^(?:my|the)\s+", "", want, flags=re.I), ends)
    if p is None or not p.is_file():
        raise ValueError(f"I can't find {want} on the desktop, in Documents or in Downloads. Give its full path in quotes")
    if _SECRET.search(p.name):
        raise ValueError(f"{p.name} holds keys or passwords, so I don't mail it")
    if p.stat().st_size > _MOST:
        raise ValueError(f"{p.name} has {p.stat().st_size / 1e6:.0f} MB. Mail takes about 20, so share it with a link")
    found, missing = people(he, to)
    if missing:
        raise ValueError(f"I don't know an address for {listed(missing)}. Tell me once: \"{missing[0]}'s email is ...\"")
    body = m.get("body") or _worded(he, words or f"I'm sending you {p.name}", to if len(found) == 1 and "@" not in to else "all" if len(found) > 1 else "")
    address, subject = ", ".join(found), p.stem.replace("_", " ")
    if m.get("sure"):
        g.send(address, subject, body, files=[str(p)])
        return f"Sent {p.name} to {to}.", {"status": "sent", "to": address}
    preview({"to": to, "address": address, "subject": subject, "body": body, "files": [str(p)]})
    size = p.stat().st_size
    return confirm("hermes_send_file", {"path": str(p), "to": to, "body": body, "raw_query": text}, f"To {to} ({address})\nSubject: {subject}\nAttached: {p} ({size / 1e6:.1f} MB, changed {datetime.fromtimestamp(p.stat().st_mtime):%d %B %Y})\n\n{body}\n", f"mail {p.name} to {to}")


@SKILLS.add("hermes_mail_brief", r"(?:give me |show me )?(?:my |a )?(?:e-?)?mail (?:brief(?:ing)?|summary|overview)(?: (?:for )?today)?", r"(?:brief|update) me on my (?:e-?)?mails?", r"what(?:'s| is) new in my (?:e-?mails?|mail|inbox)")
def mail_brief(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your mail and day at a glance: who waits for an answer, bills soon due, parcels today, the next appointments and what goes out later.

    Say, for example: "give me my mail briefing".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The overview.
    """
    from modules.hermes.day_skills import _when, line
    from modules.hermes.mail_skills import _post
    from modules.hermes.triage_skills import waiting
    g, now = _post(he), datetime.now(he._tz)
    unread = g.read_emails(max_results=50)
    wait = [w for w in waiting(g, now.date()) if w["kind"] == "reply"]
    soon = [b for b in bills(he, now.date()) if b["due"] and b["due"] <= (now.date() + timedelta(days=7)).isoformat()]
    near = [r for r in parcels(he, "", {})[1]["parcels"] if r["step"] == "out for delivery" or r["due"] == now.date().isoformat()]
    events = [e for e in g.list_events_between(now, now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)) if not isinstance(_when(e.start, he._tz), datetime) or _when(e.end, he._tz) > now]
    later = [r for r in book("hermes").all("outbox") if r["state"] in ("waiting", "late")]
    lines = [f"{plural(len(unread), 'unread mail')}{' or more' if len(unread) == 50 else ''}."]
    if wait:
        lines.append("Waiting for your answer: " + "; ".join(f"{w['who']} ({w['subject'][:50]})" for w in wait[:5]) + ".")
    if soon:
        lines.append("To pay: " + "; ".join(f"{b['who']}{' ₹' + b['amount'] if b['amount'] else ''}, {'overdue' if b['due'] < now.date().isoformat() else 'by ' + str(date.fromisoformat(b['due']).day) + format(date.fromisoformat(b['due']), ' %B')}" for b in soon[:5]) + ".")
    if near:
        lines.append("Coming today: " + "; ".join(r["who"] for r in near[:5]) + ".")
    lines.append("Still today: " + "; ".join(line(e, he._tz) for e in events[:5]) + "." if events else "Nothing more on your calendar today.")
    if later:
        lines.append(f"{plural(len(later), 'mail')} {'waits' if len(later) == 1 else 'wait'} to go out.")
    return "\n".join(lines), {"unread": len(unread), "waiting": len(wait), "bills": len(soon)}
