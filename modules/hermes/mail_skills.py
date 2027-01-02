"""
modules/hermes/mail_skills.py

Working with mail, not only listing it: open one, hear it in full or in short, answer it, file it, save its attachments, get a sign-in code,
leave a mailing list, and be told when somebody writes.

The mails of the last list are numbered, and the one you opened is "it" until you open another.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from core.book import book
from core.skills import Skills, confirm, plural
from core.untrusted import clean, fence, suspicious
from modules.hermes.hub import is_hub
from modules.hermes.imap import local
from modules.hermes.letters import Letter, PostError, code_in, own_part, ways_out

logger = logging.getLogger(__name__)
SKILLS = Skills("hermes")
_ORD = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_N = r"(?P<n>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d{1,2}(?:st|nd|rd|th)?)"
_MAIL = r"(?:e-?mail|mail|message)"
#: A mail as somebody names it: "the second one", "the latest mail from Raj about the exam", "it".
_WHICH = (rf"(?:(?P<it>it|this|that|(?:this|that|the) {_MAIL}|this one|that one)|(?:the )?{_N}(?: (?:one|{_MAIL}))?|{_MAIL} (?:number )?(?P<k>\d{{1,2}})"
          rf"|(?:the |my )?(?:(?P<new>latest|last|newest|most recent) )?{_MAIL}(?: from (?P<who>.+?))?(?: about (?P<about>.+?))?)")
_KEEP = 20 * 60.0                                                        # seconds that a list or an open mail stays "it"
_RISKY = re.compile(r"\.(?:exe|msi|bat|cmd|com|scr|pif|js|jse|vbs|vbe|wsf|ps1|jar|lnk|hta|iso|img|reg|dll|apk|docm|xlsm|pptm)$", re.I)


class _Desk:
    """What lies in front of you: the last list and the open mail."""

    def __init__(self) -> None:
        """Start empty."""
        self.rows: list[Any] = []
        self.letter: Optional[Letter] = None
        self.place = -1
        self.at = 0.0
        self.draft: Optional[dict] = None                                # the mail read out to you last, for "send it tomorrow"

    def fresh(self) -> bool:
        """Whether you looked at mail a short while ago, so that "it" can mean one.

        Returns:
            bool: True if so.
        """
        return time.monotonic() - self.at < _KEEP and bool(self.at)


DESK = _Desk()


def preview(draft: dict) -> None:
    """Remember the mail that is being read out, so that you can give it a time instead of a yes.

    Args:
        draft (dict): ``to``, ``address``, ``subject``, ``body`` and perhaps ``answers`` and ``files``.
    """
    DESK.draft = {**draft, "at": time.monotonic()}


def opened() -> Optional[Letter]:
    """The mail you opened last.

    Returns:
        Optional[Letter]: It, or None after twenty minutes.
    """
    return DESK.letter if DESK.fresh() else None


def open_sender() -> str:
    """The address that an answer to the open mail goes to.

    Returns:
        str: The address, or "".
    """
    le = opened()
    return _address(le.reply_to or le.sender) if le else ""


def _address(line: str) -> str:
    """The address in a From line.

    Args:
        line (str): Such as ``Raj <raj@x.in>``.

    Returns:
        str: The address, or "".
    """
    m = re.search(r"[\w.+'-]+@[\w-]+(?:\.[\w-]+)+", line or "")
    return m[0] if m else ""


def _mine(m: dict) -> bool:
    """Whether a phrase like "archive it" means a mail: it says so, or you just looked at one.

    Args:
        m (dict): The named parts.

    Returns:
        bool: True if so.
    """
    return bool(m.get("who") or m.get("about") or m.get("k") or m.get("mail") or m.get("new") or "mail" in (m.get("it") or "").lower() or "message" in (m.get("it") or "").lower()) or DESK.fresh()


def _ago(header: str, tz: Any) -> str:
    """When a mail came, in words.

    Args:
        header (str): Its date line.
        tz (Any): Your time zone.

    Returns:
        str: Such as ``10 minutes ago``, ``yesterday`` or ``3 Dec``.
    """
    t = local(header, tz)
    if t is None:
        return ""
    now = datetime.now(tz)
    mins, days = (now - t).total_seconds() / 60, (now.date() - t.date()).days
    return "just now" if mins < 2 else f"{int(mins)} minutes ago" if mins < 60 else f"today {t.hour % 12 or 12}:{t:%M %p}" if days == 0 else "yesterday" if days == 1 else f"{t:%A}" if days < 7 else f"{t.day} {t:%b}" + (f" {t.year}" if t.year != now.year else "")


def show_list(he: Any, emails: list[Any], unread: bool = False, head: str = "") -> dict:
    """A numbered list of mails.

    Args:
        he (Any): Hermes.
        emails (list[Any]): They.
        unread (bool): Whether these are the unread ones. Defaults to ``False``.
        head (str): The first line; made up when empty. Defaults to ``''``.

    Returns:
        dict: The reply.
    """
    from modules.hermes.skills import _name
    DESK.rows, DESK.letter, DESK.place, DESK.at = list(emails), None, -1, time.monotonic()
    data = {"emails": [e.to_dict() for e in emails]}
    if not emails:
        return {"response": "No unread mail. I looked just now.", "data": data, "confidence": 0.95}
    head = head or f"{plural(len(emails), 'unread mail' if unread else 'mail')}{', the newest first' if len(emails) > 1 else ''}:"
    lines = [f"{i}. {_name(e.sender)}: {e.subject}" + (f" ({when})" if (when := _ago(e.date, he._tz)) else "") for i, e in enumerate(emails[:10], 1)]
    more = [f"and {len(emails) - 10} more"] if len(emails) > 10 else []
    return {"response": "\n".join([head, *lines, *more, "Say \"open 1\" to hear one, or \"which mails need an answer\"."]), "data": data, "confidence": 0.95}


def _post(he: Any) -> Any:
    """The mailboxes.

    Args:
        he (Any): Hermes.

    Returns:
        Any: The connections.

    Raises:
        ValueError: When there is none.
    """
    from modules.hermes.skills import _need
    g = _need(he)
    if not is_hub(g):
        raise ValueError("This connection can only list mail")
    return g


def _pick(he: Any, m: dict) -> tuple[Any, str]:
    """The mail that somebody means.

    Args:
        he (Any): Hermes.
        m (dict): The parts of ``_WHICH``.

    Returns:
        tuple[Any, str]: The connections and the mail's id.

    Raises:
        ValueError: When it can't be told.
    """
    g = _post(he)
    who, about = m.get("who") or "", m.get("about") or ""
    if m.get("id"):
        return g, str(m["id"])
    if who or about:
        q = " ".join([f"from:{_quoted(_address(who) or address_of(he, who, ask=False) or who)}"] * bool(who) + [f"subject:{_quoted(about)}"] * bool(about))
        rows = g.search_emails(f"{q} newer_than:365d", max_results=5) or (g.search_emails(f"from:{_quoted(who)} {about}", max_results=5) if who else g.search_emails(_quoted(about), max_results=5))
        if not rows:
            raise ValueError(f"I find no mail{' from ' + who if who else ''}{' about ' + about if about else ''}")
        DESK.rows, DESK.place, DESK.at = list(rows), 0, time.monotonic()
        return g, rows[0].message_id
    n = str(m.get("k") or m.get("n") or "").lower()
    if n:
        i = len(DESK.rows) if n == "last" else _ORD.get(n) or int(re.sub(r"\D", "", n))
        if not DESK.fresh() or not DESK.rows:
            raise ValueError("I have no list in front of me. Say \"check my email\" first")
        if not 1 <= i <= len(DESK.rows):
            raise ValueError(f"The list has only {plural(len(DESK.rows), 'mail')}")
        DESK.place = i - 1
        return g, DESK.rows[i - 1].message_id
    if m.get("it") and DESK.fresh():
        if DESK.letter is not None:
            return g, DESK.letter.id
        if len(DESK.rows) == 1:
            return g, DESK.rows[0].message_id
        raise ValueError("Which one? Say its number, such as \"open 2\"")
    if m.get("it"):
        raise ValueError("Which mail? Say, for example, \"the latest mail from Raj\"")
    rows = g.search_emails("in:inbox", max_results=5)
    if not rows:
        raise ValueError("Your inbox is empty")
    DESK.rows, DESK.place, DESK.at = list(rows), 0, time.monotonic()
    return g, rows[0].message_id


def _quoted(v: str) -> str:
    """A value for a search.

    Args:
        v (str): The value.

    Returns:
        str: In quotation marks when it has spaces.
    """
    v = re.sub(r"[\"()]", " ", v).strip()
    return f'"{v}"' if " " in v else v


def _open(he: Any, m: dict) -> tuple[Any, Letter]:
    """Open the mail that somebody means.

    Args:
        he (Any): Hermes.
        m (dict): The parts of ``_WHICH``.

    Returns:
        tuple[Any, Letter]: The connections and the mail.
    """
    g, i = _pick(he, m)
    if DESK.letter is None or DESK.letter.id != i:
        DESK.letter = g.letter(i)
    DESK.at = time.monotonic()
    return g, DESK.letter


def _warn(le: Letter) -> str:
    """A warning about a mail that looks like fraud.

    Args:
        le (Letter): The mail.

    Returns:
        str: The warning, or "".
    """
    from datetime import date

    from modules.hermes.triage_skills import sort_mail
    r = sort_mail(le.sender, le.subject, le.text[:3000], date.today(), False)
    return f"Careful, this looks like fraud: {r['why']}. Don't click or answer.\n" if r["box"] == "fraud" else ""


@SKILLS.add("hermes_open_mail", rf"(?:open|read|show)(?: me)? (?:out )?(?:aloud )?{_WHICH}(?: (?:out|aloud|to me|in full))?", rf"what does {_WHICH} say", r"(?P<next>next|previous)(?: (?P<mail>e-?mail|mail|message|one))?", r"(?P<more>read|show)(?: me)? the (?:rest|whole thing|full (?:mail|email|text))", check=_mine)
def open_mail(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Open a mail and give its text, without the quoted history under it. As in any mail program it then counts as read.

    Say, for example: "read the latest email from Raj".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one.

    Returns:
        tuple[str, dict]: The mail.

    Raises:
        ValueError: When there is none, or no further one.
    """
    from modules.hermes.skills import _name
    if m.get("next"):
        i = DESK.place + (1 if m["next"].lower() == "next" else -1)
        if not 0 <= i < len(DESK.rows):
            raise ValueError("That was the last one" if i > 0 else "There is none before it")
        m = {"n": str(i + 1)}
    full = bool(m.pop("more", None))
    g, le = _open(he, m or {"it": "it"}) if not full else _open(he, {"it": "it"})
    _read_now(g, le.id)
    body = clean(own_part(le.text)) or "(no text)"
    most = 12000 if full else 1600
    lines = [f"{_warn(le)}From {_name(le.sender)}{' <' + _address(le.sender) + '>' if _address(le.sender) else ''}, {_ago(le.date, he._tz) or 'no date'}", f"Subject: {le.subject}", "", body[:most] + (" ..." if len(body) > most else "")]
    if le.files:
        lines += ["", "Attached: " + ", ".join(f"{f['name']} ({_size(f['size'])})" for f in le.files[:8]) + ". Say \"save the attachments\"."]
    if len(body) > most:
        lines += ["", "It goes on. Say \"read the rest\" or \"summarise it\"."]
    return "\n".join(lines), {"id": le.id, "subject": le.subject, "sender": le.sender, "files": [f["name"] for f in le.files]}


def _read_now(g: Any, number: str) -> None:
    """Count a mail as read, where that is allowed.

    Args:
        g (Any): The connections.
        number (str): The mail.
    """
    try:
        g.change([number], "read")
    except PostError:
        logger.debug("the mail stays unread", exc_info=True)


def _size(n: int) -> str:
    """A file's size in words.

    Args:
        n (int): Bytes.

    Returns:
        str: Such as ``2.1 MB``.
    """
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1000))} kB"


@SKILLS.add("hermes_find_mail", r"(?:find|search|look for|show|list|get)(?: me)?(?: all| the| my| any)*(?: (?P<u>unread|new))? (?:e-?mails|mails|messages|(?:e-?)?mail)(?: that (?:came|i got))? from (?P<who>.+?)(?: (?:about|on|regarding) (?P<about>.+?))?(?: (?P<t>today|yesterday|(?:this|last) (?:week|month|year)))?", r"(?:search|look (?:through|in)) (?:my |the )?(?:e-?mails?|mails?|inbox|gmail) for (?P<about2>.+?)(?: (?P<t2>today|yesterday|(?:this|last) (?:week|month|year)))?",
            r"(?:find|show|list)(?: me)?(?: all| the| my| any)* (?:e-?mails?|mails?) (?:about|with|containing|regarding) (?P<about3>.+?)", r"(?:did|has|have) (?P<who2>(?!you\b|i\b|we\b|they\b).+?) (?:e-?mail(?:ed)?|mail(?:ed)?|write|written|repl(?:y|ied)|answer(?:ed)?)(?: (?:me|to me|back))?(?: yet| back)?")
def find_mail(he: Any, text: str, m: dict) -> dict:
    """Mails from somebody or about something, numbered so that you can open one.

    Say, for example: "find emails from Raj about the stack".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who``, ``about`` and ``t``, the time.

    Returns:
        dict: The list.
    """
    g, who, about, t = _post(he), m.get("who") or m.get("who2") or "", m.get("about") or m.get("about2") or m.get("about3") or "", (m.get("t") or m.get("t2") or "").lower()
    days = {"today": 1, "yesterday": 2, "this week": 7, "last week": 14, "this month": 31, "last month": 62}.get(t, 365)
    words = [f"from:{_quoted(address_of(he, who, ask=False) or who)}"] * bool(who) + [_quoted(re.sub(r"^(?:the|my|a) ", "", about))] * bool(about) + ["is:unread"] * bool(m.get("u")) + [f"newer_than:{days}d"]
    rows = g.search_emails(" ".join(words), max_results=15)
    what = f"{' from ' + who if who else ''}{' about ' + about if about else ''}{' ' + t if t else ''}"
    if not rows:
        return {"response": f"I find no mail{what}{'' if t else ' in the last year'}.", "data": {"emails": []}, "confidence": 0.9}
    return show_list(he, rows, head=f"{plural(len(rows), 'mail')}{what}, the newest first:")


@SKILLS.add("hermes_mail_summary", rf"(?:summari[sz]e|sum up|give me the gist of|tl;?dr) {_WHICH}", rf"what(?:'s| is) {_WHICH} about", r"what do(?:es)? (?:he|she|they|it) want(?P<it>)", check=_mine)
def mail_summary(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a mail says and what it wants from you, in a few lines. It is read by the language model on this laptop.

    Say, for example: "summarise the latest email".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one.

    Returns:
        tuple[str, dict]: The summary.
    """
    from modules.hermes.skills import _name, _sent, promises
    _, le = _open(he, m if any(m.get(k) for k in ("who", "about", "n", "k")) else {"it": "it"} if DESK.fresh() and (DESK.letter or DESK.rows) else {})
    body = own_part(le.text)
    asks = [p for p in promises(f"{le.subject}. {body}", _sent(le.date) or datetime.now(he._tz).date()) if p["kind"] == "request"]
    said = ""
    if he._llm is not None and len(body) > 300:
        try:
            said = str(he._llm.generate("Summarise this mail for the person who received it: what it says in at most three short sentences, then one line starting with \"They want:\" if it asks for something, with any deadline. "
                                        "Use only what is in it. Plain text.\n\n" + fence(f"{le.subject}\n{body}", "a mail", 9000)) or "").strip()
        except Exception:
            logger.warning("No summary from the language model.", exc_info=True)
    if not said:
        first = [s for s in re.split(r"(?<=[.!?])\s+|\n+", body) if len(s) > 25][:3]
        said = " ".join(first)[:600] or body[:400]
        said += f"\nThey want: {asks[0]['text']}" if asks else ""
    odd = "\nParts of this mail try to give an assistant orders; I ignored them." if suspicious(body) else ""
    return f"{_warn(le)}{_name(le.sender)}, \"{le.subject}\":\n{clean(said)}{odd}", {"id": le.id, "asks": asks}


@SKILLS.add("hermes_reply", rf"(?:reply|answer|respond)(?: to)? {_WHICH}(?:(?:,? (?:saying|and say|with|that says|that)|:) (?P<b>.+))?", r"(?:reply|answer|respond)(?: back)?(?:(?:,? (?:saying|and say|with|that)|:) (?P<b2>.+))?(?P<mail>)",
            r"(?:reply|answer|respond) to (?P<who2>[A-Z][\w.']+(?: [A-Z][\w.']+)?)(?:,? (?:saying|and say|with|that)|:) (?P<b3>.+)", check=lambda m: _mine(m) or bool(m.get("who2")))
def reply(he: Any, text: str, m: dict) -> Any:
    """Answer a mail with your words, in the same conversation. You hear the whole answer and say yes before it goes.

    Say, for example: "reply to the latest email from Raj saying I will be there at 5".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one, and ``b`` what to say.

    Returns:
        Any: A question, then that it went.

    Raises:
        ValueError: When it can't be answered.
    """
    from modules.hermes.guard import check_draft
    from modules.hermes.skills import _name
    if m.get("who2"):
        m = {**m, "who": m["who2"]}
    words = m.get("b") or m.get("b2") or m.get("b3") or m.get("say") or ""
    which = {k: m[k] for k in ("it", "n", "k", "who", "about", "id") if m.get(k)} or {"it": "it"}
    g, le = _open(he, which)
    to = _address(le.reply_to or le.sender)
    if not to:
        raise ValueError("That mail has no address to answer to")
    if re.match(r"(?:no-?reply|do-?not-?reply|notifications?)\b", to, re.I):
        raise ValueError(f"It came from {to}, where nobody reads answers")
    if not words:
        return {"response": f"What should I answer {_name(le.sender)}?", "data": {"needs_clarification": True, "missing_slot": "say", "slot_entities": {"id": le.id, "raw_query": text}}, "confidence": 0.5}
    subject = le.subject if re.match(r"re:", le.subject, re.I) else f"Re: {le.subject}"
    body = m.get("body") or _worded(he, words, _name(le.sender))
    if m.get("sure"):
        DESK.draft = None
        g.send(to, subject, body, answer=le)
        _read_now(g, le.id)
        return f"Sent to {_name(le.sender)}.", {"status": "sent", "to": to}
    warn = [w for w in check_draft(to, subject, body, now=datetime.now(he._tz))] + ([f"answers to this mail go to {to}, not to the sender"] if le.reply_to and _address(le.sender) not in ("", to) else []) + (["the mail looks like fraud"] if _warn(le) else [])
    preview({"to": _name(le.sender), "address": to, "subject": subject, "body": body, "answers": le.id})
    return confirm("hermes_reply", {"id": le.id, "say": words, "body": body, "raw_query": text}, f"To {_name(le.sender)} ({to}):\n\n{body}\n" + (f"\nBefore you say yes: {'; '.join(warn)}." if warn else ""), f"send this answer to {_name(le.sender)}")


def _worded(he: Any, words: str, name: str) -> str:
    """Your words as a mail: a greeting, what you said, your name. Nothing is added to what you said.

    Args:
        he (Any): Hermes.
        words (str): What you said.
        name (str): The other person.

    Returns:
        str: The text.
    """
    w = words.strip().strip("\"'")
    w = w[:1].upper() + w[1:]
    w = re.sub(r"\bi\b(?=['\s])", "I", w)
    me = ""
    try:
        me = str(he.owner() or "").split()[0] if callable(getattr(he, "owner", None)) else ""
    except Exception:
        logger.debug("no name for the end of the mail", exc_info=True)
    first = "" if not name or "@" in name or not re.match(r"[A-Za-z]", name) else name if re.match(r"(?:dr|prof|mrs?|ms|sir|er)\b", name, re.I) else name.split()[0]
    return f"{('Dear ' if ' ' in first else 'Hi ') + first + ',' if first else 'Hello,'}\n\n{w}{'' if w[-1:] in '.!?' else '.'}" + (f"\n\n{me}" if me else "")


@SKILLS.add("hermes_write_mail", r"(?:send|write|shoot) (?:an? )?(?:e-?mail|mail) to (?P<to>.+?)(?:,? about (?P<s>.+?))?(?: (?P<t>(?:tomorrow|tonight|today at|on \w+day|next \w+day|at \d)[\w: ]{0,24}?))?(?:,? (?:saying|telling (?:him|her|them)|that says|and say)(?: that)?|:) (?P<b>.+)", r"(?:e-?mail|mail) (?P<to2>(?!me\b|it\b|from\b|this\b|that\b)[^:\n]{2,80}?)(?:,? about (?P<s2>.+?))?(?: (?P<t2>(?:tomorrow|tonight|today at|on \w+day|next \w+day|at \d)[\w: ]{0,24}?))?(?:,? (?:saying|and say|that)|:) (?P<b2>.+)")
def write_mail(he: Any, text: str, m: dict) -> Any:
    """Write to somebody with your own words. You hear it all and say yes before it goes.

    Say, for example: "send an email to Priya saying the drawings are ready".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``to``, ``b`` what to say and perhaps ``s``, the subject.

    Returns:
        Any: A question, then that it went.
    """
    from modules.hermes.guard import check_draft
    g, to, words = _post(he), m.get("to") or m.get("to2") or "", m.get("b") or m.get("b2") or ""
    from modules.hermes.finds_skills import people
    from modules.hermes.later_skills import _said, moment, put_out
    found, missing = ([x for x in re.split(r"\s*,\s*", m["address"]) if _address(x)], []) if m.get("address") else people(he, to)
    address, many = ", ".join(found), len(found) > 1
    if missing and (len(missing) > 1 or found):
        raise ValueError(f"I don't know an address for {' and '.join(missing)}. Tell me once: \"{missing[0]}'s email is ...\"")
    if not address:
        return {"response": f"What is the address of {to}?", "data": {"needs_clarification": True, "missing_slot": "address", "slot_entities": {"to": to, "b": words, "s": m.get("s") or m.get("s2") or "", "raw_query": text}}, "confidence": 0.5}
    subject = m.get("s") or m.get("s2") or " ".join(re.split(r"[.!?,;\n]", words)[0].split()[:8])
    subject = subject[:1].upper() + subject[1:]
    body = m.get("body") or _worded(he, words, "all" if many else to if "@" not in to else "")
    now = datetime.now(he._tz)
    at = moment(m.get("t") or m.get("t2") or "", now) if m.get("t") or m.get("t2") else None
    if m.get("sure"):
        DESK.draft = None
        if at:
            return put_out(he, {"to": to, "address": address, "subject": subject, "body": body}, at)
        g.send(address, subject, body)
        return f"Sent to {to}{'' if '@' in to else f' ({address})'}.", {"status": "sent", "to": address}
    warn = check_draft(address, subject, body, now=datetime.now(he._tz))
    preview({"to": to, "address": address, "subject": subject, "body": body})
    return confirm("hermes_write_mail", {"t": m.get("t") or m.get("t2") or "", "to": to, "address": address, "b": words, "s": subject, "body": body, "raw_query": text}, f"To {to}{'' if '@' in to else f' ({address})'}\nSubject: {subject}{chr(10) + 'Goes out ' + _said(at, now) if at else ''}\n\n{body}\n" + (f"\nBefore you say yes: {'; '.join(warn)}." if warn else ""), f"send that mail to {to}")


@SKILLS.add("hermes_forward", rf"forward {_WHICH} to (?P<to>.+?)(?:(?:,? (?:saying|with|and say)|:) (?P<b>.+))?", check=_mine)
def forward(he: Any, text: str, m: dict) -> Any:
    """Send a mail on to somebody else, with its attachments. You say yes first.

    Say, for example: "forward the latest email from Raj to priya@example.com".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one, ``to`` and perhaps ``b``, a word with it.

    Returns:
        Any: A question, then that it went.

    Raises:
        ValueError: When the address isn't known.
    """
    import tempfile
    g, le = _open(he, {k: v for k, v in m.items() if k in ("it", "n", "k", "who", "about", "id")} or {"it": "it"})
    from modules.hermes.finds_skills import people
    found, missing = people(he, m["to"])
    to = ", ".join(found)
    if missing or not to:
        raise ValueError(f"I don't know an address for {m['to']}. Tell me once: \"{m['to']}'s email is ...\"")
    if not m.get("sure"):
        files = f" with {plural(len(le.files), 'attachment')}" if le.files else ""
        return confirm("hermes_forward", {"id": le.id, "to": to, "b": m.get("b", ""), "raw_query": text}, f"Forward \"{le.subject}\"{files} to {to}?", f"forward that mail to {to}")
    body = (m.get("b", "") + "\n\n" if m.get("b") else "") + f"---------- Forwarded message ----------\nFrom: {le.sender}\nDate: {le.date}\nSubject: {le.subject}\nTo: {le.to}\n\n{le.text}"
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for i, f in enumerate(le.files):
            p = Path(d) / str(i) / _safe_name(f["name"])
            p.parent.mkdir()
            p.write_bytes(f["data"])
            paths.append(str(p))
        g.send(to, le.subject if re.match(r"fwd?:", le.subject, re.I) else f"Fwd: {le.subject}", body, files=paths)
    return f"Forwarded to {to}.", {"status": "sent", "to": to}


_DO = {"archive": "archive", "file": "archive", "delete": "trash", "trash": "trash", "bin": "trash", "star": "star", "flag": "star"}


@SKILLS.add("hermes_file_mail", rf"(?P<do>archive|delete|trash|bin|star|flag) {_WHICH}", rf"mark {_WHICH} (?:as )?(?P<as>read|unread|important)", r"mark (?P<all>all|everything|them all|all of them|them|(?:all )?(?:my )?(?P<mail>(?:unread )?e?-?mails?)) (?:as )?read", r"(?P<do2>archive|delete) (?P<all2>them|all of them|them all)", check=_mine)
def file_mail(he: Any, text: str, m: dict) -> Any:
    """Archive a mail, put it into the bin, star it or mark it as read. The bin and anything with several mails ask first; nothing is deleted for good.

    Say, for example: "archive the latest email from Flipkart".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one and what to do.

    Returns:
        Any: What was done, or a question.

    Raises:
        ValueError: When nothing is meant.
    """
    what = m.get("what") or _DO.get((m.get("do") or m.get("do2") or "").lower()) or {"important": "star"}.get((m.get("as") or "").lower()) or (m.get("as") or "read").lower()
    done = {"archive": "Archived", "trash": "In the bin", "star": "Starred", "read": "Marked as read", "unread": "Marked as unread"}[what]
    if m.get("sure") and m.get("ids"):
        n = _post(he).change(str(m["ids"]).split("\n"), what)
        DESK.letter = None
        return f"{done}: {plural(n, 'mail')}.", {"count": n}
    if m.get("all") or m.get("all2"):
        g = _post(he)
        rows = DESK.rows if DESK.fresh() and not m.get("mail") and DESK.rows else g.read_emails(max_results=50)
        if not rows:
            raise ValueError("There is no unread mail")
        return confirm("hermes_file_mail", {"what": what, "ids": "\n".join(e.message_id for e in rows), "raw_query": text}, f"{ {'read': 'Mark', 'archive': 'Archive', 'trash': 'Put'}[what]} {plural(len(rows), 'mail')}{ {'read': ' as read', 'trash': ' into the bin'}.get(what, '')}?", f"{what} {plural(len(rows), 'mail')}")
    from modules.hermes.skills import _name
    g, i = _pick(he, {k: v for k, v in m.items() if k in ("it", "n", "k", "who", "about", "id")})
    row = next((e for e in DESK.rows if e.message_id == i), None) or DESK.letter
    title = f"\"{row.subject}\" from {_name(row.sender)}" if row is not None else "that mail"
    if what == "trash":
        return confirm("hermes_file_mail", {"what": what, "ids": i, "raw_query": text}, f"Put {title} into the bin?", "put that mail into the bin")
    g.change([i], what)
    return f"{done}: {title}.", {"id": i}


@SKILLS.add("hermes_attachments", rf"(?:save|download|get)(?: me)? (?:the |its |all )?(?:attachments?|files?|attached (?:files?|documents?))(?: (?:of|from|in) {_WHICH})?(?P<mail>)", check=lambda m: bool(m.get("who") or m.get("about") or m.get("n") or m.get("k") or m.get("it")) or DESK.fresh())
def attachments(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Save what is attached to a mail into Downloads/Hestia. Programs and scripts are left out, because that is how most malware comes.

    Say, for example: "save the attachments from the latest email from Raj".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Which one; the open mail when nothing is said.

    Returns:
        tuple[str, dict]: Where they are.

    Raises:
        ValueError: When nothing is attached.
    """
    _, le = _open(he, {k: v for k, v in m.items() if k in ("it", "n", "k", "who", "about")} or {"it": "it"})
    if not le.files:
        raise ValueError(f"Nothing is attached to \"{le.subject}\"")
    folder = Path(getattr(he, "downloads", "") or Path.home() / "Downloads" / "Hestia")
    folder.mkdir(parents=True, exist_ok=True)
    saved, left = [], []
    for f in le.files[:30]:
        name = _safe_name(f["name"])
        if _RISKY.search(name):
            left.append(f["name"])
            continue
        p, n = folder / name, 2
        while p.exists():
            if p.read_bytes() == f["data"]:
                break
            p, n = folder / f"{Path(name).stem} ({n}){Path(name).suffix}", n + 1
        p.write_bytes(f["data"])
        saved.append(p.name)
    out = f"Saved in {folder}: {', '.join(saved)}." if saved else "I saved nothing."
    return out + (f" I left out {', '.join(left)}: a program or a file with macros can harm the laptop. If you expected it, open the mail in your browser." if left else ""), {"folder": str(folder), "files": saved, "left_out": left}


def _safe_name(name: str) -> str:
    """A file name that stays in its folder.

    Args:
        name (str): From the mail.

    Returns:
        str: The name without a path or odd letters.
    """
    n = re.sub(r"[\x00-\x1f<>:\"/\\|?*\u202a-\u202e\u2066-\u2069]", "_", name.replace("\\", "/").split("/")[-1]).strip(" .")[-120:] or "file"
    return f"_{n}" if re.match(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\.|$)", n, re.I) else n


@SKILLS.add("hermes_mail_code", r"(?:what(?:'s| is)|get|give me|read|find|tell me)(?: me)? (?:the |my )?(?:latest |last )?(?:otp|(?:verification |login |sign-?in |security |confirmation )code)(?: (?:from|for) (?P<who>.+?))?(?: (?:in|from) my (?:e-?mail|mail))?")
def mail_code(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """The sign-in code from a mail of the last half hour. It is shown to you only; give it to nobody who calls.

    Say, for example: "what's the verification code".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who`` sent it.

    Returns:
        tuple[str, dict]: The code and who sent it.

    Raises:
        ValueError: When there is none.
    """
    from modules.hermes.skills import _name
    g, now = _post(he), datetime.now(he._tz)
    for e in g.search_emails("newer_than:1d" + (f" from:{_quoted(m['who'])}" if m.get("who") else ""), max_results=8):
        t = local(e.date, he._tz)
        if t is None or (now - t).total_seconds() > 1800:
            continue
        code = code_in(f"{e.subject}\n{e.snippet}") or code_in(f"{e.subject}\n{g.letter(e.message_id).text[:4000]}")
        if code:
            return f"{code}. From {_name(e.sender)}, {_ago(e.date, he._tz)}.", {"from": e.sender}
    raise ValueError("No mail of the last 30 minutes has a code. It may have come by SMS, or is still on its way")


@SKILLS.add("hermes_newsletters", r"(?:what|which)(?: (?:newsletters?|mailing lists?|promotions?|subscriptions?))(?: (?:do i get|am i (?:on|subscribed to)|fill my inbox|send me (?:e-?)?mails?))(?: by e?-?mail)?", r"(?:show|list)(?: me)? my (?:newsletters|mailing lists|email subscriptions)", r"who (?:sends me the most (?:e-?)?mails?|spams me)")
def newsletters(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Who sends you bulk mail, the busiest first.

    Say, for example: "which newsletters do I get".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The senders.
    """
    from modules.hermes.skills import _name
    rows = _post(he).search_emails("in:inbox unsubscribe newer_than:30d", max_results=50)
    c = Counter(_name(e.sender) for e in rows)
    if not c:
        return "I see no newsletters in your inbox of the last 30 days.", {"senders": {}}
    return "Of your latest bulk mail:\n" + "\n".join(f"- {n}: {k}" for n, k in c.most_common(12)) + "\nSay, for example, \"unsubscribe from " + c.most_common(1)[0][0] + "\".", {"senders": dict(c)}


@SKILLS.add("hermes_unsubscribe", r"unsubscribe(?: me)? (?:from )?(?P<it>it|this|that|this one|(?:this|that) (?:newsletter|mailing list|sender|e-?mail|mail))", r"unsubscribe(?: me)? from (?P<who>(?!it\b|this\b|that\b).+?)(?: (?:e-?mails?|newsletters?))?", r"stop (?P<who2>.+?) from (?:e-?mailing|sending) me(?: (?:e-?mails?|newsletters?))?")
def unsubscribe(he: Any, text: str, m: dict) -> Any:
    """Leave a mailing list in the way that the sender states for it. I never open a link from the text of a mail.

    Say, for example: "unsubscribe from Flipkart".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who``, or the open mail.

    Returns:
        Any: A question, then what was done.

    Raises:
        ValueError: When the sender offers no way.
    """
    from modules.hermes.skills import _name
    who = m.get("who") or m.get("who2") or ""
    g, le = _open(he, {"id": m["id"]} if m.get("id") else {"who": who} if who else {"it": "it"})
    if _warn(le):
        raise ValueError("That mail looks like fraud, and unsubscribing tells them that your address works. Put it into the bin instead")
    way = ways_out(le.unsubscribe)
    if not (way.get("web") and le.one_click) and not way.get("mail"):
        raise ValueError(f"{_name(le.sender)} offers no way that I can use. " + (f"Open their page yourself: {way['web']}" if way.get("web") else "Look for \"unsubscribe\" at the end of the mail, or say \"delete that email\""))
    if not m.get("sure"):
        return confirm("hermes_unsubscribe", {"id": le.id, "raw_query": text}, f"Leave the mailing list of {_name(le.sender)}{' (' + _address(le.sender) + ')' if _address(le.sender) else ''}?", f"unsubscribe from {_name(le.sender)}")
    if way.get("web") and le.one_click:
        _one_click(way["web"])
    else:
        to, _, rest = way["mail"].partition("?")
        from urllib.parse import parse_qs
        g.send(to, (parse_qs(rest).get("subject") or ["unsubscribe"])[0][:150], "unsubscribe", answer=None)
    return f"Done. {_name(le.sender)} was told to take you off the list. It can take some days.", {"status": "sent"}


def _one_click(url: str) -> None:
    """Leave a list with the single request that the standard defines (RFC 8058).

    Args:
        url (str): The address from the mail's header.

    Raises:
        PostError: When it points into your own network or doesn't work.
    """
    import ipaddress
    import socket
    from urllib.parse import urlsplit

    import requests
    host = urlsplit(url).hostname or ""
    try:
        if not all(ipaddress.ip_address(a[4][0]).is_global for a in socket.getaddrinfo(host, 443)):
            raise PostError("The sender's address for leaving points into a private network, so I don't use it")
        r = requests.post(url, data={"List-Unsubscribe": "One-Click"}, timeout=15, allow_redirects=False, headers={"User-Agent": "Hestia"})
    except (OSError, requests.RequestException) as exc:
        raise PostError("The sender's page for leaving can't be reached right now") from exc
    if r.status_code >= 400:
        raise PostError(f"The sender's page refused ({r.status_code}). Use the link at the end of the mail")


# -- people ----------------------------------------------------------------------


@SKILLS.add("hermes_contact", r"(?P<p>[A-Za-z][\w.]*(?: [A-Za-z][\w.]*)?)'?s e-?mail(?: address)? is (?P<a>\S+@\S+\.\w+)", r"(?:what(?:'s| is)|find|do you (?:know|have)) (?P<p2>[A-Za-z][\w.]*(?: [A-Za-z][\w.]*)?)'s e-?mail(?: address)?", r"(?:save|add|remember) (?P<a3>\S+@\S+\.\w+) as (?P<p3>.+)")
def contact(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Remember somebody's address, or look it up in your mail.

    Say, for example: "Priya's email is priya@example.com".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``p`` and ``a``, or ``p2``.

    Returns:
        tuple[str, dict]: The address.

    Raises:
        ValueError: When it isn't known.
    """
    who, a = m.get("p") or m.get("p3") or m.get("p2") or "", (m.get("a") or m.get("a3") or "").strip("<>.,")
    who = re.sub(r"^(?:my friend|my|the)\s+", "", who, flags=re.I)
    if a:
        book("hermes").put("contact", who.lower(), address=a, shown=who)
        return f"{who[:1].upper() + who[1:]}: {a}. \"Email {who}\" works now.", {"address": a}
    found = address_of(he, who)
    if not found:
        raise ValueError(f"I don't know it, and no mail of yours has a {who}. Tell me: \"{who}'s email is ...\"")
    return f"{who}: {found}.", {"address": found}


def address_of(he: Any, who: str, ask: bool = True) -> Optional[str]:
    """Somebody's address: one you told me, or the one you exchanged mail with.

    Args:
        he (Any): Hermes.
        who (str): The name.
        ask (bool): Whether several people of that name are a reason to give up. Defaults to ``True``.

    Returns:
        Optional[str]: The address, or None when it isn't clear.
    """
    if not who or "@" in who:
        return None
    try:
        known = book("hermes").one("contact", who.lower()) or next((r for r in book("hermes").all("contact") if r["name"].split()[0] == who.lower()), None)
        if known:
            return str(known["address"])
        if not is_hub(he._google) or not he.mail_ready():
            return None
        words = who.lower().split()
        c: Counter = Counter()
        for q, field in ((f"in:sent to:{_quoted(who)}", "to"), (f"from:{_quoted(who)}", "sender")):
            for e in he._google.search_emails(q, max_results=15):
                for name, a in re.findall(r"\"?([^\"<,]*?)\"?\s*<([^<>\s]+@[^<>\s]+)>", getattr(e, field, "") or ""):
                    if all(re.search(rf"\b{re.escape(w)}", name.lower()) for w in words) and not re.match(r"no-?reply|notification|news|info@|support@", a, re.I):
                        c[a.lower()] += 2 if field == "to" else 1
        best = c.most_common(2)
        if not best or (ask and len(best) > 1 and best[1][1] * 2 > best[0][1]):       # two people of that name, or none
            return None
        return str(best[0][0])
    except Exception:
        logger.debug("an address couldn't be looked up", exc_info=True)
        return None


# -- being told ----------------------------------------------------------------------


_WRITES = r"(?:(?:e-?mails?|writes?|replies|answers|responds|sends? (?:me )?(?:an? )?(?:e-?mail|mail))(?: (?:me|to me|back|by e?-?mail))?)"


@SKILLS.add("hermes_watch_mail", rf"(?:(?:tell|notify|alert) me|let me know) (?:when|if|as soon as) (?P<who>(?!i\b|it\b|the\b.*\b(?:timer|build|download)).+?) {_WRITES}", r"(?:(?:tell|notify|alert) me|let me know) (?:when|if|as soon as) (?:i get|there(?:'s| is)) (?:an? )?(?:new )?(?:e-?mail|mail) from (?P<who2>.+)", r"watch for (?:e-?)?mails? from (?P<who3>.+)", rf"when (?P<who4>(?!do\b|does\b|did\b|will\b|is\b|was\b|i\b).+?) {_WRITES}", r"when (?:i get|there(?:'s| is)) (?:an? )?(?:new )?(?:e-?mail|mail) from (?P<who5>.+)",
            r"(?P<imp>(?:(?:tell|notify|alert) me )?(?:about|of|when i get) important (?:e-?)?mails?)", r"(?P<off>stop (?:telling|notifying|alerting) me about) (?P<w3>.+?)(?:'s)?(?: (?:e-?)?mails?)?", r"(?P<which>who(?:se)? (?:e-?)?mails? (?:do you|are you) (?:watch|watching|tell me about))",
            check=lambda m: not m.get("off") or m["w3"].lower() in ("important", "my") or book("hermes").one("watch", m["w3"].lower()) is not None)
def watch_mail(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Be told when a person writes, or when an important mail comes. I look every three minutes.

    Say, for example: "tell me when Priya emails me".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who`` to watch; ``imp`` for important mail; ``off`` to end one.

    Returns:
        tuple[str, dict]: What is watched.
    """
    b = book("hermes")
    if m.get("which"):
        names = [r.get("shown") or r["name"] for r in b.all("watch")]
        return (f"I tell you about mail from: {', '.join(names)}." if names else "I watch for nobody's mail. Say \"tell me when Priya emails me\"."), {"watching": names}
    if m.get("off"):
        w = "important" if m["w3"].lower() in ("important", "my") else m["w3"].lower()
        r = b.one("watch", w)
        if r is None:
            raise ValueError(f"I wasn't watching for {m['w3']}")
        b.drop(r["id"])
        return f"I no longer tell you about {'important mail' if w == 'important' else m['w3'] + chr(39) + 's mail'}.", {}
    _post(he)
    who = "important" if m.get("imp") else re.sub(r"^(?:my|the)\s+", "", next((m[k] for k in ("who", "who2", "who3", "who4", "who5") if m.get(k)), ""), flags=re.I)
    b.put("watch", who.lower(), shown="important mail" if m.get("imp") else who, since=time.time())
    start_watch(he)
    return ("I'll tell you when an important mail comes: one that asks you something, is urgent, or wants a payment." if m.get("imp") else f"I'll tell you when {who} writes.") + " I look every three minutes while I'm running.", {"watching": who}


def look(he: Any, now: float) -> list[str]:
    """New mail that you wanted to hear about, each only once.

    Args:
        he (Any): Hermes.
        now (float): The time.

    Returns:
        list[str]: What to tell you.
    """
    from datetime import date

    from modules.hermes.skills import _name, _sent
    from modules.hermes.triage_skills import sort_mail
    b = book("hermes")
    watch = {r["name"]: r for r in b.all("watch")}
    if not watch or not he.mail_ready():
        return []
    known = b.one("seen_mail", "ids") or {"ids": []}
    ids, out = list(known["ids"]), []
    for e in he._google.read_emails(max_results=20):
        t = local(e.date, he._tz)
        if e.message_id in ids or t is None:
            continue
        ids.append(e.message_id)
        since = [float(r.get("since") or 0) for r in watch.values()]
        if t.timestamp() < min(since) - 60:
            continue
        line = e.sender.lower()
        hit = next((r for n, r in watch.items() if n != "important" and (all(w in line for w in n.split()) or str((b.one("contact", n) or {}).get("address", "\0")).lower() in line) and t.timestamp() >= float(r.get("since") or 0) - 60), None)
        if hit:
            out.append(f"{_name(e.sender)} wrote: {e.subject}.")
        elif "important" in watch:
            r = sort_mail(e.sender, e.subject, e.snippet, _sent(e.date) or date.today(), address_of(he, _name(e.sender), ask=False) is not None)
            if r["box"] in ("reply", "pay") or (r["box"] == "read" and r["why"] == "urgent") or any(v in line for v in he._vips):
                out.append(f"Important mail from {_name(e.sender)}: {e.subject}." + (f" {r['why'][:1].upper() + r['why'][1:]}." if r["why"] else ""))
    b.put("seen_mail", "ids", ids=ids[-400:])
    return out


def start_watch(he: Any) -> None:
    """Begin to look at the clock and for new mail, if that doesn't run yet.

    Args:
        he (Any): Hermes.
    """
    from modules.hermes.later_skills import start_clock
    start_clock(he)


# -- the connection itself -------------------------------------------------------------


@SKILLS.add("hermes_connection", r"(?P<go>(?:re)?connect|sign in to|log ?in to|link) (?:(?:to )?my |to )?(?P<w>google(?: account| calendar)?|gmail)(?: again)?", r"(?:re)?connect (?:my |to my )?(?P<w2>e-?mails?|mail(?:box)?|inbox|calendar)", r"(?:is|are) my (?:e-?mails?|mail(?:box)?|calendar|google|gmail)(?: and (?:calendar|e-?mail))? (?:connected|working|ok)(?P<ask>)",
            r"(?:what(?:'s| is) wrong with|why (?:doesn't|isn't|can't you (?:see|read))) (?:my )?(?:e-?mail|mail|calendar|gmail|google)(?P<ask2>)", r"(?:check |test )?(?:my )?(?:e-?mail|mail|calendar|google) (?:connection|status)(?P<ask3>)", check=lambda m: True)
def connection(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is connected and what is wrong with it; "connect google" opens the sign-in page.

    Say, for example: "is my email connected" or "connect google".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``go`` to sign in to Google.

    Returns:
        tuple[str, dict]: The state and what to do.

    Raises:
        ValueError: When nothing can be tried.
    """
    g = he._google
    if not is_hub(g):
        raise ValueError("Mail and calendar are switched off in the config")
    if m.get("go"):
        if g.google is None:
            raise ValueError("Google isn't switched on in the config. The easier way for mail: python scripts/connect_mail.py")

        def go() -> None:
            """Wait for the sign-in and say how it ended."""
            try:
                line = g.sign_in()
            except PostError as exc:
                line = str(exc) + "."
            he.events.publish("alert.raised", {"text": line, "urgency": "high", "kind": "google_sign_in"})
        threading.Thread(target=go, name="google-sign-in", daemon=True).start()
        return "I'm opening Google's sign-in page in your browser. Choose your account and allow what it asks; I tell you when it is done. If Google says that the app isn't verified, that is your own app: choose Advanced, then continue.", {"status": "opened"}
    said, facts = g.state()
    if m.get("w2"):
        said += "\nTo add a mailbox: python scripts/connect_mail.py. To add a calendar by its link: python scripts/connect_mail.py --calendar. Both ask for the secret in the terminal, never here."
    return said, facts
