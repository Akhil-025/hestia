"""
modules/hermes/imap.py

Any mailbox with an address and an app password: Gmail, Yahoo, iCloud, Zoho, Fastmail, a college or a company. It only needs Python's own library.

Gmail understands its own search words here too; for other providers they are translated.
"""
from __future__ import annotations

import imaplib
import logging
import re
import smtplib
import socket
import ssl
import threading
import time
from datetime import date, datetime, timedelta
from email import message_from_bytes
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid, parsedate_to_datetime
from typing import Any, Optional

from modules.hermes import letters
from modules.hermes.letters import Letter, Mail, PostError

logger = logging.getLogger(__name__)
#: Address ending -> (incoming, outgoing, where to get an app password).
KNOWN: dict[str, tuple[str, str, str]] = {
    "gmail.com": ("imap.gmail.com", "smtp.gmail.com", "https://myaccount.google.com/apppasswords (needs 2-Step Verification)"),
    "googlemail.com": ("imap.gmail.com", "smtp.gmail.com", "https://myaccount.google.com/apppasswords (needs 2-Step Verification)"),
    "yahoo.com": ("imap.mail.yahoo.com", "smtp.mail.yahoo.com", "Yahoo > Account security > App passwords"), "yahoo.in": ("imap.mail.yahoo.com", "smtp.mail.yahoo.com", "Yahoo > Account security > App passwords"),
    "yahoo.co.in": ("imap.mail.yahoo.com", "smtp.mail.yahoo.com", "Yahoo > Account security > App passwords"),
    "icloud.com": ("imap.mail.me.com", "smtp.mail.me.com", "https://account.apple.com > Sign-In and Security > App-Specific Passwords"), "me.com": ("imap.mail.me.com", "smtp.mail.me.com", "https://account.apple.com > App-Specific Passwords"),
    "zoho.com": ("imap.zoho.com", "smtp.zoho.com", "Zoho > Security > App Passwords; also switch on IMAP"), "zohomail.in": ("imap.zoho.in", "smtp.zoho.in", "Zoho > Security > App Passwords; also switch on IMAP"),
    "fastmail.com": ("imap.fastmail.com", "smtp.fastmail.com", "Fastmail > Privacy & Security > App passwords"), "rediffmail.com": ("imap.rediffmail.com", "smtp.rediffmail.com", "Rediffmail settings"),
}
#: These providers let no program in with a password.
CLOSED = frozenset({"outlook.com", "hotmail.com", "live.com", "msn.com", "proton.me", "protonmail.com"})
_ROLE = {"sent": ("\\Sent", ("[Gmail]/Sent Mail", "Sent", "Sent Items", "Sent Messages", "INBOX.Sent")), "trash": ("\\Trash", ("[Gmail]/Trash", "[Gmail]/Bin", "Trash", "Deleted Items", "Deleted Messages", "INBOX.Trash")),
         "all": ("\\All", ("[Gmail]/All Mail", "Archive", "INBOX.Archive")), "archive": ("\\Archive", ("Archive", "INBOX.Archive"))}


def _q(text: str) -> str:
    """A value for an IMAP command. Nothing in it can end the command.

    Args:
        text (str): The value.

    Returns:
        str: In quotation marks.
    """
    return '"' + re.sub(r"[\r\n\x00]", " ", text).replace("\\", "\\\\").replace('"', '\\"') + '"'


def translate(query: str, today: Optional[date] = None) -> tuple[str, list[str]]:
    """Gmail's search words as an IMAP search.

    Args:
        query (str): Such as ``from:raj is:unread newer_than:7d invoice``.
        today (Optional[date]): The day that counts as today. Optional.

    Returns:
        tuple[str, list[str]]: The folder (``inbox``, ``sent`` or ``all``) and the search words.
    """
    today, where, out = today or date.today(), "all", []
    either = re.search(r"\(([^()]*\bOR\b[^()]*)\)", query)
    if either:
        query = query.replace(either[0], " ")
        sides = [x for side in re.split(r"\s+OR\s+", either[1]) if (x := translate(side, today)[1])]
        if sides:
            joined = " ".join(f"({' '.join(s)})" if len(s) > 2 else " ".join(s) for s in sides[-1:])
            for s in reversed(sides[:-1]):
                joined = f"OR {'(' + ' '.join(s) + ')' if len(s) > 2 else ' '.join(s)} {joined}"
            out.append(joined)

    def when(v: str) -> str:
        """A day in IMAP's form.

        Args:
            v (str): Such as ``2026/12/31``.

        Returns:
            str: Such as ``31-Dec-2026``.
        """
        y, m, d = (int(x) for x in re.split(r"[/-]", v))
        return f"{d:02d}-{'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()[m - 1]}-{y}"
    for m in re.finditer(r"(-?)(?:(\w+):)?(\"[^\"]*\"|\([^)]*\)|\S+)", query):
        no, key, v = m[1], (m[2] or "").lower(), m[3].strip("\"()")
        if key == "in":
            where = {"inbox": "inbox", "sent": "sent"}.get(v.lower(), "all")
        elif key == "is" and v.lower() in ("unread", "read", "starred"):
            out.append({"unread": "UNSEEN", "read": "SEEN", "starred": "FLAGGED"}[v.lower()])
        elif key in ("newer_than", "older_than") and (n := re.fullmatch(r"(\d+)([dmyh])", v)):
            day = today - timedelta(days=int(n[1]) * {"d": 1, "m": 30, "y": 365, "h": 0}[n[2]])
            out.append(f"{'SINCE' if key == 'newer_than' else 'BEFORE'} {when(day.isoformat())}")
        elif key in ("after", "before") and re.fullmatch(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}", v):
            out.append(f"{'SINCE' if key == 'after' else 'BEFORE'} {when(v)}")
        elif key in ("from", "to", "subject", "cc"):
            out.append(f"{'NOT ' if no else ''}{key.upper()} {_q(v)}")
        elif key in ("category", "has", "label", "filename"):
            continue                                                         # only Gmail knows these
        elif not key and v and v != "OR":
            out.append(f"{'NOT ' if no else ''}TEXT {_q(v)}")
    return where, out or ["ALL"]


class Mailbox:
    """One mailbox."""

    def __init__(self, address: str, password: str, name: str = "", incoming: str = "", outgoing: str = "", owner: str = "") -> None:
        """Say where it is; the connection is made when it is first needed.

        Args:
            address (str): The address.
            password (str): The app password.
            name (str): What you call it, such as "college". Defaults to the address.
            incoming (str): The IMAP server; known for common providers. Defaults to ``''``.
            outgoing (str): The SMTP server. Defaults to ``''``.
            owner (str): Your name, for the From line. Defaults to ``''``.
        """
        self.address, self.name, self.owner = address.strip().lower(), name or address, owner
        self._pass = re.sub(r"\s", "", password) if re.fullmatch(r"(?:[a-z]{4}\s){3}[a-z]{4}", password.strip()) else password           # Google shows it in four groups
        k = KNOWN.get(self.address.split("@")[-1])
        self._in, self._out = incoming or (k[0] if k else "imap." + self.address.split("@")[-1]), outgoing or (k[1] if k else "smtp." + self.address.split("@")[-1])
        self._c: Any = None
        self._at, self._used = "", 0.0
        self._can: set[str] = set()
        self._lock = threading.RLock()
        self._places: dict[str, str] = {}

    # -- connection ------------------------------------------------------------

    def _why(self, exc: Exception) -> PostError:
        """A failure in words that help.

        Args:
            exc (Exception): What happened.

        Returns:
            PostError: The words.
        """
        t = str(exc)
        if re.search(r"auth|credential|login|password|535|534", t, re.I):
            return PostError(f"{self.name} didn't accept the password. App passwords end when you change your main password. Run python scripts/connect_mail.py to enter a new one")
        if isinstance(exc, (socket.gaierror, TimeoutError, ConnectionError, OSError)):
            return PostError(f"I can't reach {self.name} right now. Is the laptop online?")
        return PostError(f"{self.name} didn't answer as it should ({type(exc).__name__})")

    def _conn(self, folder: str = "INBOX", write: bool = False) -> Any:
        """The connection, with a folder open.

        Args:
            folder (str): The folder. Defaults to ``'INBOX'``.
            write (bool): Whether something will be changed. Defaults to ``False``.

        Returns:
            Any: The IMAP connection.

        Raises:
            PostError: When it can't be made.
        """
        try:
            if self._c is not None and time.monotonic() - self._used > 60:
                try:
                    self._c.noop()
                except (imaplib.IMAP4.error, OSError):
                    self._c = None
            if self._c is None:
                self._c = imaplib.IMAP4_SSL(self._in, 993, ssl_context=ssl.create_default_context(), timeout=25)
                self._c.login(self.address, self._pass)
                _, caps = self._c.capability()                               # most servers name MOVE only after the sign-in
                self._can = {w.decode().upper() for c in caps or [] if c for w in c.split()}
                self._at = ""
            mark = f"{folder}|{write}"
            if self._at != mark:
                ok, _ = self._c.select(_q(folder), readonly=not write)
                if ok != "OK":
                    raise imaplib.IMAP4.error(f"no folder {folder}")
                self._at = mark
            self._used = time.monotonic()
            return self._c
        except (imaplib.IMAP4.error, OSError) as exc:
            self._c, self._at = None, ""
            raise self._why(exc) from exc

    def check(self) -> None:
        """Try both directions.

        Raises:
            PostError: When one doesn't work.
        """
        with self._lock:
            self._conn()
        self._smtp().quit()

    def folder(self, role: str) -> str:
        """The name of a special folder.

        Args:
            role (str): ``inbox``, ``sent``, ``trash``, ``all`` or ``archive``.

        Returns:
            str: Its name here, or "" when there is none.
        """
        if role == "inbox":
            return "INBOX"
        if not self._places:
            try:
                _, rows = self._conn().list()
            except (imaplib.IMAP4.error, OSError) as exc:
                raise self._why(exc) from exc
            names = {}
            for r in rows or []:
                if isinstance(r, bytes) and (m := re.match(r"\((?P<f>[^)]*)\) (?:\"[^\"]*\"|NIL) (?P<n>.+)$", r.decode("utf-8", "replace"))):
                    names[m["n"].strip().strip('"')] = m["f"]
            for k, (flag, usual) in _ROLE.items():
                self._places[k] = next((n for n, f in names.items() if flag.lower() in f.lower()), "") or next((u for u in usual if u in names), "")
        return self._places.get(role, "")

    # -- reading ---------------------------------------------------------------

    def search(self, query: str, most: int = 10) -> list[Mail]:
        """Look for mails.

        Args:
            query (str): In Gmail's search words.
            most (int): How many at most, the newest. Defaults to ``10``.

        Returns:
            list[Mail]: The newest first.

        Raises:
            PostError: When the mailbox can't be read.
        """
        with self._lock:
            where, words = translate(query)
            if where == "all" and not self._has_all():                       # only Gmail has one folder with everything
                out: list[Mail] = []
                for f in dict.fromkeys(x for x in ("INBOX", self.folder("archive"), self.folder("sent")) if x):
                    out += self._search_in(f, query, words, most)
                return sorted(out, key=lambda e: when_of(e.date), reverse=True)[:most]
            return self._search_in(self.folder(where) or "INBOX", query, words, most)

    def _has_all(self) -> bool:
        """Whether one folder holds every mail.

        Returns:
            bool: True if so.
        """
        return "[gmail]" in self.folder("all").lower() or "gmail.com" in self._in

    def _search_in(self, folder: str, query: str, words: list[str], most: int) -> list[Mail]:
        """Look for mails in one folder.

        Args:
            folder (str): The folder.
            query (str): In Gmail's search words.
            words (list[str]): The same for other providers.
            most (int): How many at most.

        Returns:
            list[Mail]: The newest first.

        Raises:
            PostError: When the folder can't be read.
        """
        with self._lock:
            try:
                c = self._conn(folder)
                if "gmail.com" in self._in:
                    ok, got = c.uid("SEARCH", "X-GM-RAW", _q(re.sub(r"\bin:(?:inbox|sent)\b", " ", query).strip() or "in:anywhere").encode("utf-8")) if query.isascii() else self._unicode_search(c, query)
                else:
                    text = " ".join([*words, "UNDELETED"])
                    ok, got = c.uid("SEARCH", *(("CHARSET", "UTF-8", text.encode("utf-8")) if not text.isascii() else (text,)))
                if ok != "OK":
                    raise imaplib.IMAP4.error("search refused")
                ids = (got[0] or b"").split()[-max(1, most):] if got else []
                return self._rows(c, folder, ids) if ids else []
            except (imaplib.IMAP4.error, OSError) as exc:
                self._c = None
                raise self._why(exc) from exc

    @staticmethod
    def _unicode_search(c: Any, query: str) -> tuple:
        """Gmail's search with letters beyond English.

        Args:
            c (Any): The connection.
            query (str): The search.

        Returns:
            tuple: The server's answer.
        """
        c.literal = re.sub(r"\bin:(?:inbox|sent)\b", " ", query).strip().encode("utf-8")
        return c.uid("SEARCH", "CHARSET", "UTF-8", "X-GM-RAW")

    def _rows(self, c: Any, folder: str, ids: list[bytes]) -> list[Mail]:
        """The lines for some mails.

        Args:
            c (Any): The connection.
            folder (str): The folder.
            ids (list[bytes]): The mails.

        Returns:
            list[Mail]: The newest first.
        """
        _, got = c.uid("FETCH", b",".join(ids).decode(), "(UID FLAGS BODY.PEEK[HEADER.FIELDS (SUBJECT FROM TO DATE CONTENT-TYPE CONTENT-TRANSFER-ENCODING)] BODY.PEEK[TEXT]<0.3000>)")
        rows: dict[str, dict[str, bytes]] = {}
        now = ""
        for piece in got or []:
            head = piece[0] if isinstance(piece, tuple) else piece
            if m := re.search(rb"UID (\d+)", head):
                now = m[1].decode()
                rows.setdefault(now, {"flags": head})
            if isinstance(piece, tuple) and now:
                rows[now]["head" if b"HEADER" in head else "text"] = piece[1]
        out = []
        for uid, r in rows.items():
            m2 = message_from_bytes(r.get("head", b"") + b"\r\n" + r.get("text", b""))
            try:
                le = letters.read(m2, uid)
            except Exception:                                                # a mail cut in the middle may not parse
                le = Letter(uid, letters.words_of(m2["Subject"]), letters.words_of(m2["From"]), letters.words_of(m2["To"]), "", str(m2["Date"] or ""))
            out.append(Mail(f"{self.address}|{folder}|{uid}", le.subject, le.sender, " ".join(letters.own_part(le.text).split())[:400], le.date, le.to, b"\\Seen" not in r["flags"]))
        return sorted(out, key=lambda e: when_of(e.date), reverse=True)

    def letter(self, folder: str, uid: str) -> Letter:
        """A whole mail. Reading it doesn't mark it as read.

        Args:
            folder (str): The folder.
            uid (str): The mail.

        Returns:
            Letter: It.

        Raises:
            PostError: When it is gone or can't be read.
        """
        with self._lock:
            try:
                _, got = self._conn(folder).uid("FETCH", uid, "(BODY.PEEK[])")
            except (imaplib.IMAP4.error, OSError) as exc:
                self._c = None
                raise self._why(exc) from exc
        raw = next((p[1] for p in got or [] if isinstance(p, tuple)), None)
        if not raw:
            raise PostError("That mail isn't there any more")
        return letters.read(message_from_bytes(raw), f"{self.address}|{folder}|{uid}")

    # -- changing --------------------------------------------------------------

    def change(self, folder: str, uids: list[str], what: str) -> int:
        """Change mails.

        Args:
            folder (str): Their folder.
            uids (list[str]): The mails.
            what (str): ``read``, ``unread``, ``star``, ``archive`` or ``trash``. Nothing is ever deleted for good.

        Returns:
            int: How many.

        Raises:
            PostError: When it didn't work.
        """
        if not uids:
            return 0
        ids = ",".join(u for u in uids if u.isdigit())
        with self._lock:
            try:
                target = self.folder("trash") if what == "trash" else (self.folder("archive") or self.folder("all")) if what == "archive" else ""
                if what in ("trash", "archive") and not target:
                    raise PostError(f"{self.name} has no {'bin' if what == 'trash' else 'archive'} that I can find, so I left it where it is")
                c = self._conn(folder, write=True)
                if what in ("read", "unread", "star"):
                    ok, _ = c.uid("STORE", ids, "-FLAGS" if what == "unread" else "+FLAGS", "(\\Flagged)" if what == "star" else "(\\Seen)")
                elif "MOVE" in self._can:
                    ok, _ = c.uid("MOVE", ids, _q(target))
                else:
                    ok, _ = c.uid("COPY", ids, _q(target))
                    if ok == "OK":
                        ok, _ = c.uid("STORE", ids, "+FLAGS", "(\\Deleted)")
                        if "UIDPLUS" in self._can:                      # only these, never what somebody else marked
                            c.uid("EXPUNGE", ids)
                if ok != "OK":
                    raise PostError(f"{self.name} refused that")
                return len(ids.split(","))
            except (imaplib.IMAP4.error, OSError) as exc:
                self._c = None
                raise self._why(exc) from exc

    # -- sending ---------------------------------------------------------------

    def _smtp(self) -> Any:
        """The way out.

        Returns:
            Any: The SMTP connection, signed in.

        Raises:
            PostError: When it can't be made.
        """
        try:
            try:
                s: Any = smtplib.SMTP_SSL(self._out, 465, timeout=25, context=ssl.create_default_context())
            except (OSError, smtplib.SMTPException):
                s = smtplib.SMTP(self._out, 587, timeout=25)
                s.starttls(context=ssl.create_default_context())
            s.login(self.address, self._pass)
            return s
        except (OSError, smtplib.SMTPException) as exc:
            raise self._why(exc) from exc

    def send(self, mail: EmailMessage) -> None:
        """Send a mail.

        Args:
            mail (EmailMessage): It, without From.

        Raises:
            PostError: When it surely didn't go.
        """
        del mail["From"]
        mail["From"] = formataddr((self.owner, self.address)) if self.owner else self.address
        mail["Date"], mail["Message-ID"] = formatdate(localtime=True), make_msgid(domain=self.address.split("@")[-1])
        s = self._smtp()
        try:
            refused = s.send_message(mail)
            if refused:
                raise PostError(f"It went out, but {', '.join(refused)} refused it. Check how that address is written")
        except smtplib.SMTPRecipientsRefused as exc:
            raise PostError("The address was refused, so nothing was sent. Check how it is written") from exc
        except smtplib.SMTPResponseException as exc:
            raise PostError(f"{self.name} refused the mail, so it wasn't sent") from exc
        finally:
            try:
                s.quit()
            except (OSError, smtplib.SMTPException):
                logger.debug("closing smtp", exc_info=True)


def when_of(header: str) -> float:
    """When a mail was sent, for sorting.

    Args:
        header (str): Its date line.

    Returns:
        float: Seconds since 1970; 0 when it can't be read.
    """
    try:
        return parsedate_to_datetime(header).timestamp()
    except (TypeError, ValueError, IndexError, OverflowError):
        return 0.0


def local(header: str, tz: Any) -> Optional[datetime]:
    """When a mail was sent, on your clock.

    Args:
        header (str): Its date line.
        tz (Any): Your time zone.

    Returns:
        Optional[datetime]: The time.
    """
    s = when_of(header)
    return datetime.fromtimestamp(s, tz) if s else None
