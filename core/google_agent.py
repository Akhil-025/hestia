"""
core/google_agent.py

HestiaGoogleAgent: Gmail and Google Calendar operations via Google OAuth2 APIs.

Design notes
------------
- All Google SDK imports are deferred so the module loads even when the
  optional google-api-python-client packages are absent.
- Authentication state is validated before every API call; token refresh
  is handled transparently.
- Every public method returns a typed result and never raises; errors are
  logged and surfaced as empty/False returns with structured log context.
- Timezone is configurable at construction time rather than hard-coded.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_CREDENTIALS_PATH = Path("config/google_credentials.json")
_DEFAULT_TOKEN_PATH = Path("data/google_token.json")
_DEFAULT_TIMEZONE = "UTC"

_GMAIL_SCOPES = frozenset(
    {
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
    }
)
_CALENDAR_SCOPES = frozenset(
    {
        "https://www.googleapis.com/auth/calendar.readonly",
        "https://www.googleapis.com/auth/calendar.events",
    }
)
SCOPES: list[str] = sorted(_GMAIL_SCOPES | _CALENDAR_SCOPES)
# Opt-in: lets Hestia archive / mark-read mail. Not part of SCOPES,
# so an existing token keeps working and nothing can change your mailbox unless
# you turn it on (``hermes.allow_mailbox_changes``) and re-authorise once.
GMAIL_MODIFY_SCOPE = "https://www.googleapis.com/auth/gmail.modify"

_MAX_EMAIL_RESULTS = 50
_MAX_EVENT_RESULTS = 50
_MAX_DAYS_AHEAD = 365

_TTS_EMAIL_PREVIEW = 3
_TTS_EVENT_PREVIEW = 3


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GoogleAgentError(Exception):
    """Base exception for HestiaGoogleAgent failures."""


class AuthenticationError(GoogleAgentError):
    """Raised when OAuth2 authentication cannot be completed."""


class CredentialsFileNotFoundError(AuthenticationError):
    """Raised when the OAuth2 client-secrets file is missing."""


# ---------------------------------------------------------------------------
# Domain models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Email:
    """Email record."""
    message_id: str
    subject: str
    sender: str
    snippet: str
    date: str
    to: str = ""

    @classmethod
    def from_api(cls, msg_id: str, detail: dict[str, Any]) -> "Email":
        """Build an instance from api.

        Args:
            msg_id (str): Identifier of the msg.
            detail (dict[str, Any]): The data as Google sends them.

        Returns:
            'Email': An instance from api.
        """
        headers = {
            h["name"]: h["value"]
            for h in detail.get("payload", {}).get("headers", [])
        }
        return cls(
            message_id=msg_id,
            subject=headers.get("Subject") or "(no subject)",
            sender=headers.get("From") or "Unknown",
            snippet=detail.get("snippet") or "",
            date=headers.get("Date") or "",
            to=headers.get("To") or "",
        )

    def to_dict(self) -> dict[str, str]:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict[str, str]: The fields by name.
        """
        return {
            "message_id": self.message_id,
            "subject": self.subject,
            "sender": self.sender,
            "snippet": self.snippet,
            "date": self.date,
        }


@dataclass(frozen=True)
class CalendarEvent:
    """Calendar event record."""
    event_id: str
    title: str
    start: str
    end: str
    location: str
    description: str
    attendees: tuple = ()          # (address, name, whether it is you)

    @classmethod
    def from_api(cls, raw: dict[str, Any]) -> "CalendarEvent":
        """Build an instance from api.

        Args:
            raw (dict[str, Any]): The entry as the service sends it.

        Returns:
            'CalendarEvent': An instance from api.
        """
        start = raw.get("start", {})
        end = raw.get("end", {})
        return cls(
            event_id=raw.get("id") or "",
            title=raw.get("summary") or "(no title)",
            start=start.get("dateTime") or start.get("date") or "",
            end=end.get("dateTime") or end.get("date") or "",
            location=raw.get("location") or "",
            description=raw.get("description") or "",
            attendees=tuple((str(a.get("email") or ""), str(a.get("displayName") or ""), bool(a.get("self"))) for a in raw.get("attendees") or [] if not a.get("resource")),
        )

    def to_dict(self) -> dict[str, str]:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict[str, str]: The fields by name.
        """
        return {
            "event_id": self.event_id,
            "title": self.title,
            "start": self.start,
            "end": self.end,
            "location": self.location,
            "description": self.description,
        }


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class HestiaGoogleAgent:
    """
    Handles Gmail and Google Calendar operations via Google OAuth2 APIs.

    Parameters
    ----------
    credentials_path:
        Path to the OAuth2 client-secrets JSON downloaded from Google Cloud
        Console.
    token_path:
        Path where the granted access/refresh token will be persisted.
    timezone:
        IANA timezone string used for calendar event creation (e.g.
        ``"America/New_York"``).  Defaults to ``"UTC"``.

    Usage
    -----
    ::

        agent = HestiaGoogleAgent()
        agent.authenticate()          # opens browser on first run
        emails = agent.read_emails()
        events = agent.list_events()
    """

    def __init__(
        self,
        credentials_path: str | Path = _DEFAULT_CREDENTIALS_PATH,
        token_path: str | Path = _DEFAULT_TOKEN_PATH,
        timezone: str = _DEFAULT_TIMEZONE,
        allow_mailbox_changes: bool = False,
    ) -> None:
        """Initialise the ``HestiaGoogleAgent``.

        Args:
            credentials_path (str | Path): Path to the OAuth2 client-secrets JSON downloaded from Google Cloud
                Console. Defaults to ``_DEFAULT_CREDENTIALS_PATH``.
            token_path (str | Path): Path where the granted access/refresh token will be persisted. Defaults
                to ``_DEFAULT_TOKEN_PATH``.
            timezone (str): IANA timezone string used for calendar event creation (e.g.
                ``"America/New_York"``).  Defaults to ``"UTC"``.
            allow_mailbox_changes (bool): Whether mails may be archived, marked and deleted.
                Defaults to ``False``.
        """
        self._allow_modify = bool(allow_mailbox_changes)
        self._scopes: list[str] = (
            sorted(set(SCOPES) | {GMAIL_MODIFY_SCOPE}) if self._allow_modify else list(SCOPES)
        )
        self._credentials_path = Path(credentials_path).resolve()
        self._token_path = Path(token_path).resolve()
        self._timezone = timezone
        #: Why the last call failed, in words for you; "" after one that worked. The lists below are empty either way, so whoever shows them
        #: must look here before saying "no mail".
        self.trouble: str = ""
        if not self._allow_modify and GMAIL_MODIFY_SCOPE in _granted(self._token_path):
            self._allow_modify, self._scopes = True, sorted(set(SCOPES) | {GMAIL_MODIFY_SCOPE})
        self._creds: Any = None          # google.oauth2.credentials.Credentials
        self._gmail: Any = None          # googleapiclient Resource
        self._calendar: Any = None       # googleapiclient Resource

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, interactive: bool = True, allow_changes: Optional[bool] = None) -> None:
        """Run the OAuth2 flow if required, cache the token, and build API
        service clients.

        On first call (no cached token) this opens a browser window.
        Subsequent calls reuse or silently refresh the cached token.

        Args:
            interactive (bool): Whether the browser may be opened. Without it an ended sign-in raises at once. Defaults to ``True``.
            allow_changes (Optional[bool]): Ask for the right to file mail, too. Optional; as set up.

        Raises:
            AuthenticationError: If authentication cannot be completed for any reason.
            GoogleAgentError: If the API service clients cannot be built after auth.
        """
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise AuthenticationError(
                "Google API packages are not installed. "
                "Run: pip install google-api-python-client google-auth-oauthlib"
            ) from exc

        if allow_changes:
            self._allow_modify, self._scopes = True, sorted(set(SCOPES) | {GMAIL_MODIFY_SCOPE})
        creds = self._load_cached_token(Credentials)
        creds = self._ensure_valid(creds, Request, InstalledAppFlow) if interactive else self._without_browser(creds, Request)
        self._persist_token(creds)
        self._creds = creds

        try:
            self._gmail = build("gmail", "v1", credentials=creds)
            self._calendar = build("calendar", "v3", credentials=creds)
        except Exception as exc:
            raise GoogleAgentError(
                f"Failed to build Google API service clients: {exc}"
            ) from exc

        logger.info("Google API authentication successful.")

    def _without_browser(self, creds: Any, Request: type) -> Any:
        """Renew the sign-in if that works without you.

        Args:
            creds (Any): The stored sign-in.
            Request (type): Google's class for renewing it.

        Returns:
            Any: A valid sign-in.

        Raises:
            AuthenticationError: When you have to sign in again.
        """
        if creds and creds.valid:
            return creds
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                return creds
            except Exception as exc:
                self._note(exc)
                raise AuthenticationError(self.trouble) from exc
        self.trouble = "You haven't signed in to Google yet" if not self._token_path.exists() else "Your sign-in at Google has ended"
        raise AuthenticationError(self.trouble)

    def _note(self, exc: Exception) -> None:
        """Keep why a call failed, in words for you. An ended sign-in also closes the connection.

        Args:
            exc (Exception): What happened.
        """
        t, kind = str(exc), type(exc).__name__
        status = getattr(getattr(exc, "resp", None), "status", None)
        if kind == "RefreshError" or "invalid_grant" in t or str(status) == "401":
            self.trouble = "Your sign-in at Google has ended"
            self._gmail = self._calendar = None
        elif str(status) == "403" and "insufficient" in t.lower():
            self.trouble = "Google hasn't given me the right for that"
        elif str(status) == "403" and ("has not been used" in t or "disabled" in t):
            self.trouble = "The Gmail or Calendar API is switched off in your Google Cloud project"
        elif str(status) in ("403", "429") and re.search("rate|quota", t, re.I):
            self.trouble = "Google says I asked too often. Try again in a minute"
        elif kind in ("TransportError", "ServerNotFoundError", "gaierror", "TimeoutError", "ConnectionError", "timeout"):
            self.trouble = "I can't reach Google right now. Is the laptop online?"
        else:
            self.trouble = f"Google didn't answer as it should ({status or kind})"

    def is_authenticated(self) -> bool:
        """Return ``True`` if both Gmail and Calendar clients are ready.

        Returns:
            bool: True for yes, False for no.
        """
        return self._gmail is not None and self._calendar is not None

    # ------------------------------------------------------------------
    # Gmail
    # ------------------------------------------------------------------

    def read_emails(
        self,
        max_results: int = 5,
        unread_only: bool = True,
    ) -> list[Email]:
        """Fetch recent emails from the Gmail inbox.

        Args:
            max_results: Maximum number of messages to return (capped at ``_MAX_EMAIL_RESULTS``).
            unread_only: When ``True`` the query is filtered to unread messages only.

        Returns:
            list[Email]: Empty list on error or when not authenticated.
        """
        self._require_auth()
        query = "is:unread in:inbox" if unread_only else "in:inbox"
        return self._fetch_emails(query, max_results)

    def search_emails(self, query: str, max_results: int = 10) -> list[Email]:
        """Search the whole mailbox with a Gmail search expression.

        *query* uses Gmail's own operators (``from:``, ``subject:``,
        ``after:``, ``before:``...). Unlike :meth:`read_emails` this is not
        limited to unread inbox mail. Returns an empty list on error or for
        a blank query.

        Args:
            query (str): *query* uses Gmail's own operators (``from:``, ``subject:``, ``after:``,
                ``before:``...).
            max_results (int): Maximum number of results to return. Defaults to ``10``.

        Returns:
            list[Email]: An empty list on error or for a blank query.
        """
        self._require_auth()
        if not query or not query.strip():
            return []
        return self._fetch_emails(query.strip(), max_results)

    def _fetch_emails(self, query: str, max_results: int) -> list[Email]:
        """Fetch the messages that match a Gmail search, with sender, subject and text.

        Args:
            query (str): The user's query.
            max_results (int): Maximum number of results to return.

        Returns:
            list[Email]: The messages that match a Gmail search.
        """
        max_results = _clamp(max_results, 1, _MAX_EMAIL_RESULTS)
        try:
            result: dict = (
                self._gmail.users()
                .messages()
                .list(userId="me", maxResults=max_results, q=query)
                .execute()
            )
            messages: list[dict] = result.get("messages") or []

            emails: list[Email] = []
            for msg in messages:
                detail = (
                    self._gmail.users()
                    .messages()
                    .get(
                        userId="me",
                        id=msg["id"],
                        format="metadata",
                        metadataHeaders=["Subject", "From", "To", "Date"],
                    )
                    .execute()
                )
                emails.append(Email.from_api(msg["id"], detail))

            logger.info("read_emails: fetched %d message(s).", len(emails))
            self.trouble = ""
            return emails

        except Exception as exc:
            self._note(exc)
            logger.exception("read_emails failed.")
            return []

    @property
    def can_modify_mailbox(self) -> bool:
        """True when mailbox changes were enabled in config.

        Returns:
            bool: True if mailbox changes were enabled in config, otherwise False.
        """
        return self._allow_modify

    def archive_emails(self, message_ids: list[str]) -> int:
        """Archive messages (remove the INBOX label). Returns how many were
        changed; ``0`` on failure. Nothing is deleted and archived mail stays
        searchable. Needs ``allow_mailbox_changes`` and the gmail.modify scope.

        Args:
            message_ids (list[str]): The marks of the mails.

        Returns:
            int: How many were changed.
        """
        return self._modify_labels(message_ids, remove=["INBOX"])

    def mark_emails_read(self, message_ids: list[str]) -> int:
        """Mark messages as read (remove the UNREAD label).

        Args:
            message_ids (list[str]): The marks of the mails.

        Returns:
            int: The number.
        """
        return self._modify_labels(message_ids, remove=["UNREAD"])

    def change(self, message_ids: list[str], what: str) -> int:
        """Change mails. Nothing is ever deleted for good.

        Args:
            message_ids (list[str]): The mails.
            what (str): ``read``, ``unread``, ``star``, ``archive`` or ``trash``.

        Returns:
            int: How many.
        """
        add, remove = {"read": ([], ["UNREAD"]), "unread": (["UNREAD"], []), "star": (["STARRED"], []), "archive": ([], ["INBOX"]), "trash": (["TRASH"], ["INBOX"])}[what]
        return self._modify_labels(message_ids, remove=remove, add=add)

    def message(self, message_id: str) -> tuple[bytes, str]:
        """A whole mail as it was sent.

        Args:
            message_id (str): The mail.

        Returns:
            tuple[bytes, str]: The mail and its conversation; empty when it can't be read, with the reason in ``trouble``.
        """
        self._require_auth()
        try:
            got = self._gmail.users().messages().get(userId="me", id=message_id, format="raw").execute()
            self.trouble = ""
            raw = str(got.get("raw") or "")
            return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)), str(got.get("threadId") or "")
        except Exception as exc:
            self._note(exc)
            logger.warning("message %r could not be read.", message_id, exc_info=True)
            return b"", ""

    def send_raw(self, raw: bytes, thread: str = "") -> bool:
        """Send a finished mail.

        Args:
            raw (bytes): The mail.
            thread (str): The conversation it belongs to. Defaults to ``''``.

        Returns:
            bool: Whether it went; the reason is in ``trouble``.
        """
        self._require_auth()
        try:
            self._gmail.users().messages().send(userId="me", body={"raw": base64.urlsafe_b64encode(raw).decode(), **({"threadId": thread} if thread else {})}).execute()
            self.trouble = ""
            return True
        except Exception as exc:
            self._note(exc)
            logger.warning("A mail could not be sent.", exc_info=True)
            return False

    def _modify_labels(self, message_ids: list[str], *, remove: list[str], add: Optional[list[str]] = None) -> int:
        """Change the labels of messages, in groups, if you allowed changes to the mailbox.

        Args:
            message_ids (list[str]): The marks of the mails.
            remove (list[str]): The labels to take away.
            add (Optional[list[str]]): The labels to give. Optional.

        Returns:
            int: The number.

        Raises:
            AuthenticationError: If ``not self._allow_modify``.
        """
        if not self._allow_modify:
            raise AuthenticationError(
                "Mailbox changes are not enabled (hermes.allow_mailbox_changes)."
            )
        self._require_auth()
        ids = [str(i) for i in (message_ids or []) if i]
        if not ids:
            return 0
        done = 0
        try:
            # batchModify accepts up to 1000 ids per call.
            for start in range(0, len(ids), 1000):
                chunk = ids[start:start + 1000]
                self._gmail.users().messages().batchModify(
                    userId="me", body={"ids": chunk, "removeLabelIds": remove, **({"addLabelIds": add} if add else {})}
                ).execute()
                done += len(chunk)
            logger.info("modify_labels: %d message(s), removed %s.", done, remove)
            return done
        except Exception as exc:
            self._note(exc)
            logger.exception("batchModify failed after %d message(s).", done)
            return done

    def send_email(self, to: str, subject: str, body: str) -> bool:
        """Send a plain-text email via Gmail.

        Args:
            to: Recipient address.
            subject: Email subject line.
            body: Plain-text message body.

        Returns:
            bool: ``True`` on success, ``False`` on failure.

        Raises:
            ValueError: If *to*, *subject*, or *body* are empty.
        """
        self._require_auth()
        _require_non_empty(to=to, subject=subject, body=body)

        try:
            mime = MIMEText(body, _charset="utf-8")
            mime["to"] = to
            mime["subject"] = subject
            raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()

            self._gmail.users().messages().send(
                userId="me", body={"raw": raw}
            ).execute()

            logger.info("send_email: message sent to %r.", to)
            return True

        except Exception as exc:
            self._note(exc)
            logger.exception("send_email to %r failed.", to)
            return False

    # ------------------------------------------------------------------
    # Google Calendar
    # ------------------------------------------------------------------

    def list_events(
        self,
        max_results: int = 5,
        days_ahead: int = 7,
    ) -> list[CalendarEvent]:
        """Fetch upcoming calendar events.

        Args:
            max_results: Maximum number of events (capped at ``_MAX_EVENT_RESULTS``).
            days_ahead: How many days into the future to look (capped at ``_MAX_DAYS_AHEAD``).

        Returns:
            list[CalendarEvent]: Empty list on error or when not authenticated.
        """
        self._require_auth()
        max_results = _clamp(max_results, 1, _MAX_EVENT_RESULTS)
        days_ahead = _clamp(days_ahead, 1, _MAX_DAYS_AHEAD)

        try:
            now_utc = datetime.now(timezone.utc)
            time_min = _to_rfc3339(now_utc)
            time_max = _to_rfc3339(now_utc + timedelta(days=days_ahead))

            result: dict = (
                self._calendar.events()
                .list(
                    calendarId="primary",
                    timeMin=time_min,
                    timeMax=time_max,
                    maxResults=max_results,
                    singleEvents=True,
                    orderBy="startTime",
                )
                .execute()
            )

            events = [CalendarEvent.from_api(e) for e in result.get("items") or []]
            logger.info("list_events: fetched %d event(s).", len(events))
            self.trouble = ""
            return events

        except Exception as exc:
            self._note(exc)
            logger.exception("list_events failed.")
            return []

    def create_event(
        self,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        location: str = "",
        description: str = "",
        recurrence: Optional[list[str]] = None,
        attendees: Optional[list[str]] = None,
    ) -> bool:
        """Create a new calendar event.

        Args:
            title: Event title / summary.
            start_dt: Start datetime (timezone-aware recommended).
            end_dt: End datetime; defaults to ``start_dt + 1 hour``.
            location: The place. Defaults to ``''``.
            description: More words about the appointment. Defaults to ``''``.
            recurrence: Optional list of RFC 5545 lines (e.g. ``["RRULE:FREQ=WEEKLY"]``) that makes the event
                repeat.
            attendees: Optional list of email addresses to invite. Google emails each of them an invitation
                when this is given.

        Returns:
            bool: ``True`` on success, ``False`` on failure.

        Raises:
            ValueError: If *title* is empty or *start_dt* is not a datetime.
        """
        self._require_auth()

        if not title or not title.strip():
            raise ValueError("title must be a non-empty string.")
        if not isinstance(start_dt, datetime):
            raise ValueError("start_dt must be a datetime instance.")

        effective_end = end_dt if end_dt is not None else start_dt + timedelta(hours=1)

        if effective_end <= start_dt:
            raise ValueError("end_dt must be after start_dt.")

        body: dict[str, Any] = {
            "summary": title.strip(),
            "location": location,
            "description": description,
            "start": {"dateTime": start_dt.isoformat(), "timeZone": self._timezone},
            "end": {"dateTime": effective_end.isoformat(), "timeZone": self._timezone},
        }
        if recurrence:
            body["recurrence"] = list(recurrence)
        invitees = [a.strip() for a in (attendees or []) if a and a.strip()]
        if invitees:
            body["attendees"] = [{"email": a} for a in invitees]

        try:
            if invitees:
                self._calendar.events().insert(
                    calendarId="primary", body=body, sendUpdates="all"
                ).execute()
            else:
                self._calendar.events().insert(
                    calendarId="primary", body=body
                ).execute()
            logger.info(
                "create_event: %r created at %s (%s).",
                title,
                start_dt.isoformat(),
                self._timezone,
            )
            return True

        except Exception as exc:
            self._note(exc)
            logger.exception("create_event %r failed.", title)
            return False

    def list_events_between(
        self,
        start_dt: datetime,
        end_dt: datetime,
        max_results: int = 50,
    ) -> list[CalendarEvent]:
        """Fetch events overlapping an explicit window.

        :meth:`list_events` can only look "from now, N days ahead"; conflict
        checks and slot finding need an arbitrary window. Naive datetimes
        are read as the agent's configured timezone.

        Args:
            start_dt (datetime): The start of the time.
            end_dt (datetime): The end of the time.
            max_results (int): Maximum number of results to return. Defaults to ``50``.

        Returns:
            list[CalendarEvent]: The entries, each a ``CalendarEvent``.
        """
        self._require_auth()
        max_results = _clamp(max_results, 1, _MAX_EVENT_RESULTS)
        try:
            result: dict = (
                self._calendar.events()
                .list(
                    calendarId="primary",
                    timeMin=self._aware_iso(start_dt),
                    timeMax=self._aware_iso(end_dt),
                    maxResults=max_results,
                    singleEvents=True,
                    orderBy="startTime",
                )
                .execute()
            )
            self.trouble = ""
            return [CalendarEvent.from_api(e) for e in result.get("items") or []]
        except Exception as exc:
            self._note(exc)
            logger.exception("list_events_between failed.")
            return []

    def free_busy(
        self,
        start_dt: datetime,
        end_dt: datetime,
        emails: Optional[list[str]] = None,
    ) -> dict[str, Optional[list[tuple[datetime, datetime]]]]:
        """Busy intervals for the user (key ``"primary"``) and any *emails*.


        Each value is a list of aware ``(start, end)`` datetimes, or
        ``None`` when that calendar could not be read (e.g. the attendee
        doesn't share free/busy with you) — callers must treat ``None`` as
        "unknown", never as "free". On a total API failure every key is
        ``None``.

        Args:
            start_dt (datetime): The start of the time.
            end_dt (datetime): The end of the time.
            emails (Optional[list[str]]): The people whose calendars are looked at; only yours when
                left out.

        Returns:
            Busy intervals for the user (key ``"primary"``) and any *emails*.
        """
        self._require_auth()
        ids = ["primary"] + [e for e in (emails or []) if e and e != "primary"]
        try:
            result: dict = (
                self._calendar.freebusy()
                .query(
                    body={
                        "timeMin": self._aware_iso(start_dt),
                        "timeMax": self._aware_iso(end_dt),
                        "timeZone": self._timezone,
                        "items": [{"id": i} for i in ids],
                    }
                )
                .execute()
            )
        except Exception:
            logger.exception("free_busy failed.")
            return {i: None for i in ids}

        calendars = result.get("calendars") or {}
        out: dict[str, Optional[list[tuple[datetime, datetime]]]] = {}
        for cal_id in ids:
            entry = calendars.get(cal_id)
            if not entry or entry.get("errors"):
                out[cal_id] = None
                continue
            intervals: list[tuple[datetime, datetime]] = []
            for busy in entry.get("busy") or []:
                try:
                    intervals.append(
                        (
                            datetime.fromisoformat(busy["start"].replace("Z", "+00:00")),
                            datetime.fromisoformat(busy["end"].replace("Z", "+00:00")),
                        )
                    )
                except (KeyError, ValueError):
                    logger.warning("free_busy: skipped malformed interval %r.", busy)
            out[cal_id] = intervals
        return out

    def _aware_iso(self, dt: datetime) -> str:
        """RFC 3339 string; naive datetimes are taken as the agent timezone.

        Args:
            dt (datetime): The time.

        Returns:
            str: RFC 3339 string; naive datetimes are taken as the agent timezone.
        """
        if dt.tzinfo is None:
            try:
                from zoneinfo import ZoneInfo
                dt = dt.replace(tzinfo=ZoneInfo(self._timezone))
            except Exception:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()

    def delete_event(self, event_id: str) -> bool:
        """Delete a calendar event by its API ID.

        Args:
            event_id (str): Identifier of the event.

        Returns:
            bool: ``True`` on success, ``False`` on failure.

        Raises:
            ValueError: If ``not event_id or not event_id.strip()``.
        """
        self._require_auth()
        if not event_id or not event_id.strip():
            raise ValueError("event_id must be a non-empty string.")

        try:
            self._calendar.events().delete(
                calendarId="primary", eventId=event_id
            ).execute()
            logger.info("delete_event: event %r deleted.", event_id)
            return True
        except Exception as exc:
            self._note(exc)
            logger.exception("delete_event %r failed.", event_id)
            return False

    # ------------------------------------------------------------------
    # TTS formatting
    # ------------------------------------------------------------------

    def format_emails_for_tts(self, emails: list[Email]) -> str:
        """Return a natural spoken summary of *emails*.

        Args:
            emails (list[Email]): The mails.

        Returns:
            str: The formatted emails for tts.
        """
        if not emails:
            return "Your inbox is clear — no unread emails."

        count = len(emails)
        noun = "email" if count == 1 else "emails"
        lines = [f"You have {count} unread {noun}."]

        for i, email in enumerate(emails[:_TTS_EMAIL_PREVIEW], start=1):
            sender = email.sender.split("<")[0].strip()
            lines.append(f"{i}. From {sender}: {email.subject}.")

        remainder = count - _TTS_EMAIL_PREVIEW
        if remainder > 0:
            lines.append(f"And {remainder} more.")

        return " ".join(lines)

    def format_events_for_tts(self, events: list[CalendarEvent]) -> str:
        """Return a natural spoken summary of *events*.

        Args:
            events (list[CalendarEvent]): The appointments.

        Returns:
            str: The formatted events for tts.
        """
        if not events:
            return "You have no upcoming events."

        count = len(events)
        noun = "event" if count == 1 else "events"
        lines = [f"You have {count} upcoming {noun}."]

        for i, evt in enumerate(events[:_TTS_EVENT_PREVIEW], start=1):
            time_str = _format_event_time(evt.start)
            lines.append(f"{i}. {evt.title} on {time_str}.")

        return " ".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _require_auth(self) -> None:
        """Raise if the API clients are not ready.

        Raises:
            AuthenticationError: If ``not self.is_authenticated()``.
        """
        if not self.is_authenticated():
            raise AuthenticationError(
                "Not authenticated. Call authenticate() first."
            )

    def _load_cached_token(self, Credentials: type) -> Any:
        """Return cached Credentials or None if absent / unreadable.

        Args:
            Credentials (type): Google's class for sign-in data, passed in so that it is only
                imported when needed.

        Returns:
            Any: Cached Credentials or None if absent / unreadable.
        """
        if not self._token_path.exists():
            return None
        try:
            creds = Credentials.from_authorized_user_file(
                str(self._token_path), self._scopes
            )
            # A token issued before mailbox changes were enabled lacks the
            # modify scope; treat it as absent so the consent flow runs once.
            if self._allow_modify:
                has = getattr(creds, "has_scopes", None)
                if callable(has) and not has([GMAIL_MODIFY_SCOPE]):
                    logger.info("Cached token lacks gmail.modify; re-authorising.")
                    return None
            return creds
        except Exception:
            logger.warning(
                "Cached token at %s could not be loaded; re-authorising.",
                self._token_path,
            )
            return None

    def _ensure_valid(
        self,
        creds: Any,
        Request: type,
        InstalledAppFlow: type,
    ) -> Any:
        """Refresh or re-run the OAuth flow until creds are valid.

        Args:
            creds (Any): Your sign-in at Google.
            Request (type): Google's class for renewing a sign-in, passed in so that it is only
                imported when needed.
            InstalledAppFlow (type): The installed app flow.

        Returns:
            Any: What came out of it.

        Raises:
            CredentialsFileNotFoundError: If ``not self._credentials_path.exists()``.
        """
        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                logger.debug("Token refreshed successfully.")
                return creds
            except Exception:
                logger.warning("Token refresh failed; re-authorising.")

        # Full OAuth flow
        if not self._credentials_path.exists():
            raise CredentialsFileNotFoundError(
                f"OAuth2 credentials file not found at {self._credentials_path!r}. "
                "Download it from https://console.cloud.google.com/."
            )

        flow = InstalledAppFlow.from_client_secrets_file(
            str(self._credentials_path), self._scopes
        )
        creds = flow.run_local_server(port=0, timeout_seconds=300)          # closing the browser window must not hang Hestia for ever
        logger.info("OAuth2 authorisation completed.")
        return creds

    def _persist_token(self, creds: Any) -> None:
        """Atomically write the token JSON to disk with secure permissions.

        Args:
            creds (Any): Your sign-in at Google.
        """
        self._token_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            fd, tmp = tempfile.mkstemp(
                dir=self._token_path.parent,
                suffix=".tmp"
            )

            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(creds.to_json())

                # 🔒 Restrict permissions BEFORE move
                os.chmod(tmp, 0o600)

                # Atomic replace
                os.replace(tmp, self._token_path)

                # 🔒 Ensure final file is also restricted (important on some FS)
                os.chmod(self._token_path, 0o600)

            except Exception:
                os.unlink(tmp)
                raise

        except Exception:
            logger.exception("Failed to persist token to %s.", self._token_path)
            raise

# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _granted(path: Path) -> list[str]:
    """The rights that the stored sign-in has.

    Args:
        path (Path): Its file.

    Returns:
        list[str]: Google's names of them.
    """
    try:
        got = json.loads(path.read_text(encoding="utf-8")).get("scopes") or []
        return got.split() if isinstance(got, str) else list(got)
    except (OSError, ValueError, AttributeError):
        return []


def _clamp(value: int, lo: int, hi: int) -> int:
    """Keep a number within limits.

    Args:
        value (int): The value to work on.
        lo (int): The least allowed value.
        hi (int): The greatest allowed value.

    Returns:
        int: The number.
    """
    return max(lo, min(hi, value))


def _to_rfc3339(dt: datetime) -> str:
    """Return an RFC 3339 string suitable for the Google Calendar API.

    Args:
        dt (datetime): The time.

    Returns:
        str: An RFC 3339 string suitable for the Google Calendar API.
    """
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_event_time(iso_start: str) -> str:
    """Convert an ISO-8601 start string to a spoken time label.

    Args:
        iso_start (str): When it begins, as text.

    Returns:
        str: The formatted event time.
    """
    if not iso_start:
        return "an unspecified time"
    try:
        dt = datetime.fromisoformat(iso_start.replace("Z", "+00:00"))
        return dt.strftime("%A at %I:%M %p").lstrip("0")
    except ValueError:
        return iso_start


def _require_non_empty(**kwargs: str) -> None:
    """Raise ValueError if any keyword argument is empty.

    Args:
        **kwargs (str): Extra keyword arguments, passed through.

    Raises:
        ValueError: If ``not value or not value.strip()``.
    """
    for name, value in kwargs.items():
        if not value or not value.strip():
            raise ValueError(f"{name!r} must be a non-empty string.")