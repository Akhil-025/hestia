"""
modules/hermes/letters.py

One mail in full, whatever mailbox it came from: its text without signature, quotation and markup, its attachments, the way to leave
the mailing list, and codes or appointments in it. Nothing here opens a link or runs anything.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from email.header import decode_header, make_header
from email.message import Message
from html.parser import HTMLParser
from typing import Any, Optional


class PostError(RuntimeError):
    """Something about mail or calendar that didn't work, in words for you."""


@dataclass(frozen=True)
class Mail:
    """A line in a list of mails. The same fields as the Google connection gives."""

    message_id: str
    subject: str
    sender: str
    snippet: str
    date: str
    to: str = ""
    unread: bool = False

    def to_dict(self) -> dict[str, str]:
        """Write it as a plain dictionary.

        Returns:
            dict[str, str]: The fields by name.
        """
        return {"message_id": self.message_id, "subject": self.subject, "sender": self.sender, "snippet": self.snippet, "date": self.date}


@dataclass
class Letter:
    """A whole mail."""

    id: str
    subject: str = ""
    sender: str = ""
    to: str = ""
    cc: str = ""
    date: str = ""
    text: str = ""
    header_id: str = ""
    references: str = ""
    reply_to: str = ""
    thread: str = ""
    unsubscribe: str = ""
    one_click: bool = False
    invite: str = ""
    files: list[dict[str, Any]] = field(default_factory=list)          # name, size, and data or the id to fetch it with


def words_of(value: Any) -> str:
    """A header in readable letters.

    Args:
        value (Any): Such as ``=?UTF-8?B?...?=``.

    Returns:
        str: The words, on one line.
    """
    try:
        return " ".join(str(make_header(decode_header(str(value or "")))).split())
    except (LookupError, ValueError, UnicodeError):
        return " ".join(str(value or "").split())


class _Plain(HTMLParser):
    """Turns a web page's text into lines."""

    _BREAK = frozenset("p div br tr li h1 h2 h3 h4 h5 h6 table blockquote".split())
    _HIDE = frozenset("style script head title".split())

    def __init__(self) -> None:
        """Start empty."""
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        """A tag begins.

        Args:
            tag (str): Its name.
            attrs (list): Its attributes.
        """
        self._hidden += tag in self._HIDE
        if tag in self._BREAK:
            self.out.append("\n")
        if tag == "li":
            self.out.append("- ")

    def handle_endtag(self, tag: str) -> None:
        """A tag ends.

        Args:
            tag (str): Its name.
        """
        if tag in self._HIDE and self._hidden:
            self._hidden -= 1
        if tag in self._BREAK:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        """Text between tags.

        Args:
            data (str): The text.
        """
        if not self._hidden:
            self.out.append(re.sub(r"\s+", " ", data))


def plain(page: str) -> str:
    """The text of an HTML mail.

    Args:
        page (str): The HTML.

    Returns:
        str: Its text.
    """
    p = _Plain()
    try:
        p.feed(page)
        p.close()
    except Exception:                                                        # a broken page still gives what came before
        return tidy(html.unescape(re.sub(r"<[^>]+>", " ", page)))
    return tidy("".join(p.out))


def tidy(text: str) -> str:
    """Text without invisible letters, long links and runs of empty lines.

    Args:
        text (str): The text.

    Returns:
        str: The same, readable.
    """
    t = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad\u034f\u2007]", "", text.replace("\r", "").replace("\xa0", " "))
    t = re.sub(r"<?(https?://([^/\s>\]]+)[^\s>\]]{40,})[>]?", lambda m: f"(link to {m[2]})", t)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(re.sub(r"[ \t]+", " ", x).strip() for x in t.split("\n"))).strip()


_QUOTE = re.compile(r"\n\s*(?:On [^\n]{6,120}(?:\n[^\n]{0,80})?wrote:|-{2,} ?(?:Original|Forwarded) [Mm]essage ?-{2,}|From: [^\n]+\n(?:Sent|Date): |_{20,}\s*\n\s*From:|>{1,2} )", re.S)


def own_part(text: str) -> str:
    """What the sender wrote, without the quoted mail under it and the signature.

    Args:
        text (str): The mail's text.

    Returns:
        str: The new part; all of it when nothing would be left.
    """
    t = "\n" + text
    cut = _QUOTE.search(t)
    out = t[:cut.start()] if cut else t
    out = re.split(r"\n-- ?\n|\nSent from my [^\n]{2,40}|\nGet Outlook for ", out)[0].strip()
    return out or text.strip()


def read(mail: Message, number: str) -> Letter:
    """A mail as it was sent, read into its parts.

    Args:
        mail (Message): The mail.
        number (str): Where it is kept.

    Returns:
        Letter: The parts.
    """
    le = Letter(number, words_of(mail["Subject"]) or "(no subject)", words_of(mail["From"]) or "Unknown", words_of(mail["To"]), words_of(mail["Cc"]), str(mail["Date"] or ""), header_id=str(mail["Message-ID"] or "").strip(),
                references=" ".join(str(mail["References"] or mail["In-Reply-To"] or "").split()), reply_to=words_of(mail["Reply-To"]), unsubscribe=" ".join(str(mail["List-Unsubscribe"] or "").split()), one_click="one-click" in str(mail["List-Unsubscribe-Post"] or "").lower())
    page = ""
    for part in mail.walk():
        if part.is_multipart():
            continue
        kind, name = part.get_content_type(), words_of(part.get_filename() or "")
        data = part.get_payload(decode=True) or b""
        if kind == "text/calendar" and not le.invite:
            le.invite = data.decode("utf-8", "replace")
        if name and (part.get_content_disposition() != "inline" or not kind.startswith("image/")):
            le.files.append({"name": name, "size": len(data), "data": data})
        elif kind in ("text/plain", "text/html"):
            try:
                t = data.decode(part.get_content_charset() or "utf-8", "replace")
            except LookupError:
                t = data.decode("utf-8", "replace")
            if kind == "text/plain" and not le.text:
                le.text = tidy(t)
            elif kind == "text/html" and not page:
                page = t
    if page and len(le.text) < 40:                                           # many senders put "see the HTML version" into the plain part
        le.text = plain(page)
    return le


_CODE_NEAR = re.compile(r"\b(?:otp|one[- ]?time (?:password|code|passcode|pin)|(?:verification|security|login|log-?in|sign-?in|confirmation|access|authentication|activation) code|passcode|code is|your code|use (?:the )?code)\b", re.I)


def code_in(text: str) -> Optional[str]:
    """The sign-in code in a mail.

    Args:
        text (str): Subject and text.

    Returns:
        Optional[str]: The code, or None.
    """
    best: Optional[tuple[int, str]] = None
    for w in _CODE_NEAR.finditer(text):
        for c in re.finditer(r"(?<![\w.,/₹$-])(?:\d{3}[ -]\d{3}|\d{4,8}|[A-Z]{1,3}-?\d{4,7}|(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,8})(?![\w/-]|[.,]\d)", text[max(0, w.start() - 90):w.end() + 160]):
            at = max(0, w.start() - 90) + c.start()
            if re.fullmatch(r"(?:19|20)\d\d", c[0]):                          # a year
                continue
            far = at - w.end() if at >= w.end() else (w.start() - at) + 25
            if best is None or far < best[0]:
                best = (far, c[0])
    return best[1] if best else None


def ways_out(header: str) -> dict[str, str]:
    """How a mailing list can be left.

    Args:
        header (str): The ``List-Unsubscribe`` line.

    Returns:
        dict[str, str]: ``web`` and ``mail`` where given.
    """
    out: dict[str, str] = {}
    for u in re.findall(r"<([^>]+)>", header or ""):
        if u.lower().startswith("https://"):
            out.setdefault("web", u.strip())
        elif u.lower().startswith("mailto:"):
            out.setdefault("mail", u[7:].strip())
    return out
