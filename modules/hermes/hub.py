"""
modules/hermes/hub.py

Everything Hermes can reach, as one: Google, mailboxes with an app password, your own calendar on this computer and calendars behind links.

It has the methods of the Google connection (``core/google_agent.py``), so the rest of Hermes needn't know where a mail or an appointment
comes from. The one difference: when something can't be read it says why. "No new mail" is only said after looking.
"""
from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timedelta
from email import message_from_bytes
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Optional

from core.google_agent import CalendarEvent
from modules.hermes import letters
from modules.hermes.agenda import Agenda
from modules.hermes.imap import Mailbox, when_of
from modules.hermes.letters import Letter, PostError

logger = logging.getLogger(__name__)
HOW = "To connect it, run: python scripts/connect_mail.py"
_AGAIN = "Say \"connect google\" and I open the sign-in page, or read docs/EMAIL.md for a way that doesn't end every week"


def is_hub(thing: Any) -> bool:
    """Whether Hermes has all its connections, and not only a bare Google one.

    Args:
        thing (Any): What Hermes was given.

    Returns:
        bool: True if so.
    """
    return isinstance(thing, Hub)


class Hub:
    """Mail and calendar from every place you connected."""

    def __init__(self, google: Any = None, boxes: Optional[list[Mailbox]] = None, agenda: Optional[Agenda] = None) -> None:
        """Put the places together.

        Args:
            google (Any): The Google connection, signed in or not. Optional.
            boxes (Optional[list[Mailbox]]): Mailboxes with an app password. Optional.
            agenda (Optional[Agenda]): Your own calendar. Optional.
        """
        self.google, self.boxes, self.agenda = google, list(boxes or []), agenda
        self._signing = threading.Lock()
        self.changed = True                                                # the clock reads the calendar again when something was entered

    # -- what is connected -----------------------------------------------------

    def is_authenticated(self) -> bool:
        """Whether Hermes can do anything. The own calendar always works.

        Returns:
            bool: True if so.
        """
        return self.agenda is not None or self.mail_ready() or self._google_on()

    def _google_on(self) -> bool:
        """Whether Google can be used now.

        Returns:
            bool: True if so.
        """
        return bool(self.google is not None and self.google.is_authenticated())

    def mail_ready(self) -> bool:
        """Whether there is a mailbox.

        Returns:
            bool: True if so.
        """
        return bool(self.boxes) or self._google_on()

    def why_not(self) -> str:
        """Why there is no mailbox.

        Returns:
            str: A sentence and what to do.
        """
        if self.google is not None and getattr(self.google, "trouble", "") and "haven't" not in self.google.trouble:
            return f"{self.google.trouble}, so I can't see your mail. {_AGAIN}"
        return f"No mailbox is connected yet. {HOW}"

    def state(self) -> tuple[str, dict]:
        """What is connected, tried just now.

        Returns:
            tuple[str, dict]: The sentences and the facts.
        """
        lines, facts = [], {"google": False, "mailboxes": [], "calendars": []}
        if self._google_on():
            self.google.list_events(max_results=1, days_ahead=1)
            bad = self.google.trouble
            facts["google"] = not bad
            lines.append(f"Google: {bad}." if bad else "Google mail and calendar: connected." + ("" if getattr(self.google, "can_modify_mailbox", False) else " I may read and send there, but not archive, mark or bin mail; \"connect google\" adds that."))
        elif self.google is not None:
            lines.append(f"Google: {self.google.trouble or 'not signed in'}. {_AGAIN}.")
        for b in self.boxes:
            try:
                b.search("in:inbox", 1)
                lines.append(f"{b.name}: connected.")
                facts["mailboxes"].append(b.name)
            except PostError as exc:
                lines.append(f"{exc}.")
        if self.agenda is not None:
            lines.append("Your own calendar on this laptop: works, with or without Google.")
            for name in self.agenda.links:
                lines.append(f"Calendar {name}: read from its link.")
                facts["calendars"].append(name)
            self.agenda.between(datetime.now(self.agenda.tz), datetime.now(self.agenda.tz) + timedelta(days=1))
            if self.agenda.trouble:
                lines.append(self.agenda.trouble + ".")
        if not self.mail_ready():
            lines.append(f"No mailbox is connected. {HOW}")
        return "\n".join(lines), facts

    def sign_in(self) -> str:
        """Open Google's page and wait for your yes there. Runs beside everything else.

        Returns:
            str: How it ended, for you.

        Raises:
            PostError: When it can't be tried.
        """
        if self.google is None:
            raise PostError(f"Google isn't set up in the config. {HOW}")
        if not self._signing.acquire(blocking=False):
            raise PostError("The sign-in page is open already. Look at your browser")
        try:
            self.google.authenticate(interactive=True, allow_changes=True)
            self.google.trouble = ""
            moved = self.hand_over()
            return "Google is connected." + (f" I also put {moved} appointment{'s' if moved > 1 else ''} from meanwhile into your Google calendar." if moved else "")
        except Exception as exc:
            logger.warning("The Google sign-in didn't work.", exc_info=True)
            raise PostError(f"The sign-in at Google didn't work ({type(exc).__name__}). In docs/EMAIL.md is what usually causes it") from exc
        finally:
            self._signing.release()

    def hand_over(self) -> int:
        """Give Google the appointments that it missed while the sign-in had ended.

        Returns:
            int: How many.
        """
        n = 0
        if self.agenda is None or not self._google_on():
            return n
        for r in self.agenda.waiting():
            if isinstance(r["start"], datetime) and self.google.create_event(title=r["title"], start_dt=r["start"].replace(tzinfo=None), end_dt=r["end"].replace(tzinfo=None), location=r["location"], description=r["notes"], recurrence=[f"RRULE:{r['rule']}"] if r["rule"] else None):
                self.agenda.drop(f"own|{r['uid']}|", all_times=True)
                n += 1
        return n

    # -- mail --------------------------------------------------------------------

    def _mail(self, ask: Any, most: int) -> list[Any]:
        """Ask every mailbox.

        Args:
            ask (Any): Takes the Google connection or a mailbox and gives mails.
            most (int): How many at most.

        Returns:
            list[Any]: The newest first.

        Raises:
            PostError: When none could be read.
        """
        if not self.mail_ready():
            raise PostError(self.why_not())
        out, bad, good = [], [], 0
        if self._google_on():
            got = list(ask(self.google) or [])
            if self.google.trouble:
                bad.append(f"{self.google.trouble}, so I can't see your mail. {_AGAIN}" if "ended" in self.google.trouble else self.google.trouble)
            else:
                out, good = got, 1
        for b in self.boxes:
            try:
                out += ask(b)
                good += 1
            except PostError as exc:
                bad.append(str(exc))
        if not good:
            raise PostError(bad[0])
        seen, rows = set(), []
        for e in sorted(out, key=lambda x: when_of(x.date), reverse=True) if good > 1 or self.boxes else out:
            key = (e.subject, e.sender, e.date)                                  # the same account connected twice
            if key not in seen or not e.date:
                seen.add(key)
                rows.append(e)
        return rows[:most]

    def read_emails(self, max_results: int = 5, unread_only: bool = True) -> list[Any]:
        """Mail in the inbox.

        Args:
            max_results (int): How many at most. Defaults to ``5``.
            unread_only (bool): Only what you haven't read. Defaults to ``True``.

        Returns:
            list[Any]: The newest first.
        """
        return self._mail(lambda x: x.search("in:inbox is:unread" if unread_only else "in:inbox", max_results) if isinstance(x, Mailbox) else x.read_emails(max_results=max_results, unread_only=unread_only), max_results)

    def search_emails(self, query: str, max_results: int = 10) -> list[Any]:
        """Search every mailbox.

        Args:
            query (str): In Gmail's search words.
            max_results (int): How many at most. Defaults to ``10``.

        Returns:
            list[Any]: The newest first.
        """
        return self._mail(lambda x: x.search(query, max_results) if isinstance(x, Mailbox) else x.search_emails(query, max_results=max_results), max_results)

    def _box(self, number: str) -> tuple[Optional[Mailbox], str, str]:
        """Where a mail is kept.

        Args:
            number (str): Its id.

        Returns:
            tuple[Optional[Mailbox], str, str]: The mailbox (None for Google), the folder and the mail.

        Raises:
            PostError: When the mailbox is gone.
        """
        if number.count("|") < 2:
            return None, "", number
        address, rest = number.split("|", 1)
        folder, uid = rest.rsplit("|", 1)
        box = next((b for b in self.boxes if b.address == address), None)
        if box is None:
            raise PostError("The mailbox of that mail isn't connected any more")
        return box, folder, uid

    def letter(self, number: str) -> Letter:
        """A whole mail.

        Args:
            number (str): Its id.

        Returns:
            Letter: It.

        Raises:
            PostError: When it can't be read.
        """
        box, folder, uid = self._box(number)
        if box is not None:
            return box.letter(folder, uid)
        if not self._google_on():
            raise PostError(self.why_not())
        raw, thread = self.google.message(number)
        if not raw:
            raise PostError(self.google.trouble or "I couldn't open that mail")
        le = letters.read(message_from_bytes(raw), number)
        le.thread = thread
        return le

    def change(self, numbers: list[str], what: str) -> int:
        """Change mails.

        Args:
            numbers (list[str]): The mails.
            what (str): ``read``, ``unread``, ``star``, ``archive`` or ``trash``.

        Returns:
            int: How many.

        Raises:
            PostError: When it isn't allowed or didn't work.
        """
        n, groups = 0, {}                                                        # type: ignore[var-annotated]
        for i in numbers:
            box, folder, uid = self._box(i)
            groups.setdefault((box.address if box else "", folder), (box, []))[1].append(uid)
        for (_, folder), (box, uids) in groups.items():
            if box is not None:
                n += box.change(folder, uids, what)
                continue
            if not self._google_on():
                raise PostError(self.why_not())
            if not self.google.can_modify_mailbox:
                raise PostError("Google has only given me the right to read and send. Say \"connect google\" once and allow changes there, then I can file your mail")
            done = self.google.change(uids, what)
            if not done:
                raise PostError(self.google.trouble or "Google didn't do that")
            n += done
        return n

    @property
    def can_modify_mailbox(self) -> bool:
        """Whether mail can be filed somewhere.

        Returns:
            bool: True if so.
        """
        return bool(self.boxes) or bool(self._google_on() and self.google.can_modify_mailbox)

    def archive_emails(self, message_ids: list[str]) -> int:
        """Take mails out of the inbox.

        Args:
            message_ids (list[str]): The mails.

        Returns:
            int: How many.
        """
        return self.change(message_ids, "archive")

    def mark_emails_read(self, message_ids: list[str]) -> int:
        """Mark mails as read.

        Args:
            message_ids (list[str]): The mails.

        Returns:
            int: How many.
        """
        return self.change(message_ids, "read")

    def send_email(self, to: str, subject: str, body: str) -> bool:
        """Send a plain mail.

        Args:
            to (str): The address.
            subject (str): The subject.
            body (str): The text.

        Returns:
            bool: True when it went.
        """
        return self.send(to, subject, body)

    def send(self, to: str, subject: str, body: str, answer: Optional[Letter] = None, files: Optional[list[str]] = None, cc: str = "") -> bool:
        """Send a mail, from the mailbox that the answered one came to.

        Args:
            to (str): The address, or several with commas.
            subject (str): The subject.
            body (str): The text.
            answer (Optional[Letter]): The mail it answers, so that both stay together. Optional.
            files (Optional[list[str]]): Files to send along. Optional.
            cc (str): Who else gets it. Defaults to ``''``.

        Returns:
            bool: True when it went.

        Raises:
            PostError: When it didn't go.
        """
        m = EmailMessage()
        m["To"], m["Subject"] = re.sub(r"[\r\n]+", " ", to), re.sub(r"[\r\n]+", " ", subject)
        if cc:
            m["Cc"] = re.sub(r"[\r\n]+", " ", cc)
        m.set_content(body)
        if answer is not None and answer.header_id:
            m["In-Reply-To"], m["References"] = answer.header_id, f"{answer.references} {answer.header_id}".strip()
        for f in files or []:
            import mimetypes
            p = Path(f)
            kind = (mimetypes.guess_type(p.name)[0] or "application/octet-stream").split("/")
            m.add_attachment(p.read_bytes(), maintype=kind[0], subtype=kind[1], filename=p.name)
        box = self._box(answer.id)[0] if answer is not None else None
        if box is None and self._google_on():
            if not self.google.send_raw(m.as_bytes(), answer.thread if answer is not None else ""):
                raise PostError(f"The mail wasn't sent. {self.google.trouble}")
            return True
        if box is None and not self.boxes:
            raise PostError(self.why_not())
        (box or self.boxes[0]).send(m)
        return True

    # -- calendar ------------------------------------------------------------------

    def _google_says(self, got: Any) -> Any:
        """An answer of Google's calendar, or the reason why there is none.

        Args:
            got (Any): What came.

        Returns:
            Any: The same.

        Raises:
            PostError: When it couldn't be read and there is no other calendar.
        """
        if self.google.trouble and self.agenda is None:
            raise PostError(self.google.trouble)
        return got

    def list_events_between(self, start_dt: datetime, end_dt: datetime, max_results: int = 50) -> list[CalendarEvent]:
        """What is in all calendars within a time.

        Args:
            start_dt (datetime): From.
            end_dt (datetime): To.
            max_results (int): How many at most. Defaults to ``50``.

        Returns:
            list[CalendarEvent]: The soonest first.
        """
        out = list(self._google_says(self.google.list_events_between(start_dt, end_dt, max_results=max_results))) if self._google_on() else []
        if self.agenda is not None:
            have = {(e.title.lower(), e.start[:16]) for e in out}                # a Google calendar that is also connected by its link
            out += [e for e in self.agenda.between(start_dt, end_dt, max_results) if (e.title.lower(), e.start[:16]) not in have]
        return sorted(out, key=lambda e: (e.start[:10], "T" in e.start, e.start))[:max_results]

    def list_events(self, max_results: int = 5, days_ahead: int = 7) -> list[CalendarEvent]:
        """What comes next in all calendars.

        Args:
            max_results (int): How many at most. Defaults to ``5``.
            days_ahead (int): How far to look. Defaults to ``7``.

        Returns:
            list[CalendarEvent]: The soonest first.
        """
        now = datetime.now(self.agenda.tz if self.agenda is not None else None).astimezone()
        return self.list_events_between(now, now + timedelta(days=days_ahead), max_results)

    def calendar_trouble(self) -> str:
        """What is missing from the appointments just read.

        Returns:
            str: A sentence, or "".
        """
        bad = []
        if self.google is not None and getattr(self.google, "trouble", "") and "haven't" not in self.google.trouble:      # never used is no news
            bad.append(f"Without your Google calendar: {self.google.trouble[:1].lower() + self.google.trouble[1:]}. \"Connect google\" brings it back")
        if self.agenda is not None and self.agenda.trouble:
            bad.append(self.agenda.trouble)
        return ". ".join(bad) + ("." if bad else "")

    def create_event(self, title: str, start_dt: datetime, end_dt: Optional[datetime] = None, location: str = "", description: str = "", recurrence: Optional[list[str]] = None, attendees: Optional[list[str]] = None) -> bool:
        """Add an appointment: to Google when that works, otherwise to your own calendar.

        Args:
            title (str): What.
            start_dt (datetime): From.
            end_dt (Optional[datetime]): To; an hour later when left out.
            location (str): Where. Defaults to ``''``.
            description (str): More words. Defaults to ``''``.
            recurrence (Optional[list[str]]): How it repeats. Optional.
            attendees (Optional[list[str]]): Who gets an invitation. Optional.

        Returns:
            bool: True when it is there.

        Raises:
            PostError: When people should be invited and Google is missing.
        """
        end_dt, self.changed = end_dt or start_dt + timedelta(hours=1), True
        if self._google_on():
            if self.google.create_event(title=title, start_dt=start_dt, end_dt=end_dt, location=location, description=description, recurrence=recurrence, attendees=attendees):
                return True
            if "ended" not in self.google.trouble and "reach" not in self.google.trouble:
                raise PostError(self.google.trouble or "Google didn't add it")
        if attendees:
            raise PostError("Invitations go out through Google, and that isn't connected. Nothing was added")
        if self.agenda is None:
            return False
        self.agenda.add(title, start_dt, end_dt, location, description, (recurrence or [""])[0], waiting=self.google is not None)
        return True

    def delete_event(self, event_id: str) -> bool:
        """Take an appointment out.

        Args:
            event_id (str): Its id.

        Returns:
            bool: Whether it is gone.

        Raises:
            PostError: When it can't be changed from here.
        """
        self.changed = True
        if event_id.startswith(("own|", "link|")):
            return bool(self.agenda is not None and self.agenda.drop(event_id))
        if not self._google_on():
            raise PostError(self.why_not())
        return bool(self.google.delete_event(event_id))

    def free_busy(self, start_dt: datetime, end_dt: datetime, emails: Optional[list[str]] = None) -> dict:
        """When you and others are busy.

        Args:
            start_dt (datetime): From.
            end_dt (datetime): To.
            emails (Optional[list[str]]): The others. Optional.

        Returns:
            dict: Who and their busy times; None for a calendar that can't be seen.
        """
        out = self.google.free_busy(start_dt, end_dt, emails) if self._google_on() else {**{e: None for e in emails or []}, "primary": []}
        if self.agenda is not None:
            mine = [(datetime.fromisoformat(e.start), datetime.fromisoformat(e.end)) for e in self.agenda.between(start_dt, end_dt) if "T" in e.start]
            out["primary"] = [*(out.get("primary") or []), *mine]
        return out

    def format_emails_for_tts(self, emails: list[Any]) -> str:
        """Mails in words.

        Args:
            emails (list[Any]): They.

        Returns:
            str: The sentences.
        """
        if not emails:
            return "Your inbox is clear — no unread emails."
        return f"You have {len(emails)} unread {'email' if len(emails) == 1 else 'emails'}."

    def format_events_for_tts(self, events: list[Any]) -> str:
        """Appointments in words.

        Args:
            events (list[Any]): They.

        Returns:
            str: The sentences.
        """
        return "You have no upcoming events." if not events else f"You have {len(events)} upcoming {'event' if len(events) == 1 else 'events'}."
