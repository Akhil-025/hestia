# core/google_agent.py

[Source](../../../core/google_agent.py) · [Index](../README.md)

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

## GoogleAgentError

```python
class GoogleAgentError(Exception)
```

Base exception for HestiaGoogleAgent failures.

## AuthenticationError

```python
class AuthenticationError(GoogleAgentError)
```

Raised when OAuth2 authentication cannot be completed.

## CredentialsFileNotFoundError

```python
class CredentialsFileNotFoundError(AuthenticationError)
```

Raised when the OAuth2 client-secrets file is missing.

## Email

```python
class Email
```

Email record.

### Email.from_api

```python
from_api(msg_id: str, detail: dict[str, Any]) -> 'Email'
```

Build an instance from api.

**Arguments**

- `msg_id` (`str`): Identifier of the msg.
- `detail` (`dict[str, Any]`): The data as Google sends them.

**Returns**

- `'Email'`: An instance from api.

### Email.to_dict

```python
to_dict() -> dict[str, str]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, str]`: The fields by name.

## CalendarEvent

```python
class CalendarEvent
```

Calendar event record.

### CalendarEvent.from_api

```python
from_api(raw: dict[str, Any]) -> 'CalendarEvent'
```

Build an instance from api.

**Arguments**

- `raw` (`dict[str, Any]`): The entry as the service sends it.

**Returns**

- `'CalendarEvent'`: An instance from api.

### CalendarEvent.to_dict

```python
to_dict() -> dict[str, str]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, str]`: The fields by name.

## HestiaGoogleAgent

```python
class HestiaGoogleAgent
```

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

### HestiaGoogleAgent.__init__

```python
__init__(credentials_path: str | Path=_DEFAULT_CREDENTIALS_PATH, token_path: str | Path=_DEFAULT_TOKEN_PATH, timezone: str=_DEFAULT_TIMEZONE, allow_mailbox_changes: bool=False) -> None
```

Initialise the ``HestiaGoogleAgent``.

**Arguments**

- `credentials_path` (`str | Path`): Path to the OAuth2 client-secrets JSON downloaded from Google Cloud
  Console. Defaults to ``_DEFAULT_CREDENTIALS_PATH``.
- `token_path` (`str | Path`): Path where the granted access/refresh token will be persisted. Defaults
  to ``_DEFAULT_TOKEN_PATH``.
- `timezone` (`str`): IANA timezone string used for calendar event creation (e.g.
  ``"America/New_York"``).  Defaults to ``"UTC"``.
- `allow_mailbox_changes` (`bool`): Whether mails may be archived, marked and deleted.
  Defaults to ``False``.

### HestiaGoogleAgent.authenticate

```python
authenticate(interactive: bool=True, allow_changes: Optional[bool]=None) -> None
```

Run the OAuth2 flow if required, cache the token, and build API
service clients.

On first call (no cached token) this opens a browser window.
Subsequent calls reuse or silently refresh the cached token.

**Arguments**

- `interactive` (`bool`): Whether the browser may be opened. Without it an ended sign-in raises at once. Defaults to ``True``.
- `allow_changes` (`Optional[bool]`): Ask for the right to file mail, too. Optional; as set up.

**Raises**

- `AuthenticationError`: If authentication cannot be completed for any reason.
- `GoogleAgentError`: If the API service clients cannot be built after auth.

### HestiaGoogleAgent._without_browser

```python
_without_browser(creds: Any, Request: type) -> Any
```

Renew the sign-in if that works without you.

**Arguments**

- `creds` (`Any`): The stored sign-in.
- `Request` (`type`): Google's class for renewing it.

**Returns**

- `Any`: A valid sign-in.

**Raises**

- `AuthenticationError`: When you have to sign in again.

### HestiaGoogleAgent._note

```python
_note(exc: Exception) -> None
```

Keep why a call failed, in words for you. An ended sign-in also closes the connection.

**Arguments**

- `exc` (`Exception`): What happened.

### HestiaGoogleAgent.is_authenticated

```python
is_authenticated() -> bool
```

Return ``True`` if both Gmail and Calendar clients are ready.

**Returns**

- `bool`: True for yes, False for no.

### HestiaGoogleAgent.read_emails

```python
read_emails(max_results: int=5, unread_only: bool=True) -> list[Email]
```

Fetch recent emails from the Gmail inbox.

**Arguments**

- `max_results`: Maximum number of messages to return (capped at ``_MAX_EMAIL_RESULTS``).
- `unread_only`: When ``True`` the query is filtered to unread messages only.

**Returns**

- `list[Email]`: Empty list on error or when not authenticated.

### HestiaGoogleAgent.search_emails

```python
search_emails(query: str, max_results: int=10) -> list[Email]
```

Search the whole mailbox with a Gmail search expression.

*query* uses Gmail's own operators (``from:``, ``subject:``,
``after:``, ``before:``...). Unlike :meth:`read_emails` this is not
limited to unread inbox mail. Returns an empty list on error or for
a blank query.

**Arguments**

- `query` (`str`): *query* uses Gmail's own operators (``from:``, ``subject:``, ``after:``,
  ``before:``...).
- `max_results` (`int`): Maximum number of results to return. Defaults to ``10``.

**Returns**

- `list[Email]`: An empty list on error or for a blank query.

### HestiaGoogleAgent._fetch_emails

```python
_fetch_emails(query: str, max_results: int) -> list[Email]
```

Fetch the messages that match a Gmail search, with sender, subject and text.

**Arguments**

- `query` (`str`): The user's query.
- `max_results` (`int`): Maximum number of results to return.

**Returns**

- `list[Email]`: The messages that match a Gmail search.

### HestiaGoogleAgent.can_modify_mailbox

```python
can_modify_mailbox() -> bool
```

True when mailbox changes were enabled in config.

**Returns**

- `bool`: True if mailbox changes were enabled in config, otherwise False.

### HestiaGoogleAgent.archive_emails

```python
archive_emails(message_ids: list[str]) -> int
```

Archive messages (remove the INBOX label). Returns how many were
changed; ``0`` on failure. Nothing is deleted and archived mail stays
searchable. Needs ``allow_mailbox_changes`` and the gmail.modify scope.

**Arguments**

- `message_ids` (`list[str]`): The marks of the mails.

**Returns**

- `int`: How many were changed.

### HestiaGoogleAgent.mark_emails_read

```python
mark_emails_read(message_ids: list[str]) -> int
```

Mark messages as read (remove the UNREAD label).

**Arguments**

- `message_ids` (`list[str]`): The marks of the mails.

**Returns**

- `int`: The number.

### HestiaGoogleAgent.change

```python
change(message_ids: list[str], what: str) -> int
```

Change mails. Nothing is ever deleted for good.

**Arguments**

- `message_ids` (`list[str]`): The mails.
- `what` (`str`): ``read``, ``unread``, ``star``, ``archive`` or ``trash``.

**Returns**

- `int`: How many.

### HestiaGoogleAgent.message

```python
message(message_id: str) -> tuple[bytes, str]
```

A whole mail as it was sent.

**Arguments**

- `message_id` (`str`): The mail.

**Returns**

- `tuple[bytes, str]`: The mail and its conversation; empty when it can't be read, with the reason in ``trouble``.

### HestiaGoogleAgent.send_raw

```python
send_raw(raw: bytes, thread: str='') -> bool
```

Send a finished mail.

**Arguments**

- `raw` (`bytes`): The mail.
- `thread` (`str`): The conversation it belongs to. Defaults to ``''``.

**Returns**

- `bool`: Whether it went; the reason is in ``trouble``.

### HestiaGoogleAgent._modify_labels

```python
_modify_labels(message_ids: list[str], *, remove: list[str], add: Optional[list[str]]=None) -> int
```

Change the labels of messages, in groups, if you allowed changes to the mailbox.

**Arguments**

- `message_ids` (`list[str]`): The marks of the mails.
- `remove` (`list[str]`): The labels to take away.
- `add` (`Optional[list[str]]`): The labels to give. Optional.

**Returns**

- `int`: The number.

**Raises**

- `AuthenticationError`: If ``not self._allow_modify``.

### HestiaGoogleAgent.send_email

```python
send_email(to: str, subject: str, body: str) -> bool
```

Send a plain-text email via Gmail.

**Arguments**

- `to`: Recipient address.
- `subject`: Email subject line.
- `body`: Plain-text message body.

**Returns**

- `bool`: ``True`` on success, ``False`` on failure.

**Raises**

- `ValueError`: If *to*, *subject*, or *body* are empty.

### HestiaGoogleAgent.list_events

```python
list_events(max_results: int=5, days_ahead: int=7) -> list[CalendarEvent]
```

Fetch upcoming calendar events.

**Arguments**

- `max_results`: Maximum number of events (capped at ``_MAX_EVENT_RESULTS``).
- `days_ahead`: How many days into the future to look (capped at ``_MAX_DAYS_AHEAD``).

**Returns**

- `list[CalendarEvent]`: Empty list on error or when not authenticated.

### HestiaGoogleAgent.create_event

```python
create_event(title: str, start_dt: datetime, end_dt: Optional[datetime]=None, location: str='', description: str='', recurrence: Optional[list[str]]=None, attendees: Optional[list[str]]=None) -> bool
```

Create a new calendar event.

**Arguments**

- `title`: Event title / summary.
- `start_dt`: Start datetime (timezone-aware recommended).
- `end_dt`: End datetime; defaults to ``start_dt + 1 hour``.
- `location`: The place. Defaults to ``''``.
- `description`: More words about the appointment. Defaults to ``''``.
- `recurrence`: Optional list of RFC 5545 lines (e.g. ``["RRULE:FREQ=WEEKLY"]``) that makes the event
  repeat.
- `attendees`: Optional list of email addresses to invite. Google emails each of them an invitation
  when this is given.

**Returns**

- `bool`: ``True`` on success, ``False`` on failure.

**Raises**

- `ValueError`: If *title* is empty or *start_dt* is not a datetime.

### HestiaGoogleAgent.list_events_between

```python
list_events_between(start_dt: datetime, end_dt: datetime, max_results: int=50) -> list[CalendarEvent]
```

Fetch events overlapping an explicit window.

:meth:`list_events` can only look "from now, N days ahead"; conflict
checks and slot finding need an arbitrary window. Naive datetimes
are read as the agent's configured timezone.

**Arguments**

- `start_dt` (`datetime`): The start of the time.
- `end_dt` (`datetime`): The end of the time.
- `max_results` (`int`): Maximum number of results to return. Defaults to ``50``.

**Returns**

- `list[CalendarEvent]`: The entries, each a ``CalendarEvent``.

### HestiaGoogleAgent.free_busy

```python
free_busy(start_dt: datetime, end_dt: datetime, emails: Optional[list[str]]=None) -> dict[str, Optional[list[tuple[datetime, datetime]]]]
```

Busy intervals for the user (key ``"primary"``) and any *emails*.

Each value is a list of aware ``(start, end)`` datetimes, or
``None`` when that calendar could not be read (e.g. the attendee
doesn't share free/busy with you) — callers must treat ``None`` as
"unknown", never as "free". On a total API failure every key is
``None``.

**Arguments**

- `start_dt` (`datetime`): The start of the time.
- `end_dt` (`datetime`): The end of the time.
- `emails` (`Optional[list[str]]`): The people whose calendars are looked at; only yours when
  left out.

**Returns**

- Busy intervals for the user (key ``"primary"``) and any *emails*.

### HestiaGoogleAgent._aware_iso

```python
_aware_iso(dt: datetime) -> str
```

RFC 3339 string; naive datetimes are taken as the agent timezone.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: RFC 3339 string; naive datetimes are taken as the agent timezone.

### HestiaGoogleAgent.delete_event

```python
delete_event(event_id: str) -> bool
```

Delete a calendar event by its API ID.

**Arguments**

- `event_id` (`str`): Identifier of the event.

**Returns**

- `bool`: ``True`` on success, ``False`` on failure.

**Raises**

- `ValueError`: If ``not event_id or not event_id.strip()``.

### HestiaGoogleAgent.format_emails_for_tts

```python
format_emails_for_tts(emails: list[Email]) -> str
```

Return a natural spoken summary of *emails*.

**Arguments**

- `emails` (`list[Email]`): The mails.

**Returns**

- `str`: The formatted emails for tts.

### HestiaGoogleAgent.format_events_for_tts

```python
format_events_for_tts(events: list[CalendarEvent]) -> str
```

Return a natural spoken summary of *events*.

**Arguments**

- `events` (`list[CalendarEvent]`): The appointments.

**Returns**

- `str`: The formatted events for tts.

### HestiaGoogleAgent._require_auth

```python
_require_auth() -> None
```

Raise if the API clients are not ready.

**Raises**

- `AuthenticationError`: If ``not self.is_authenticated()``.

### HestiaGoogleAgent._load_cached_token

```python
_load_cached_token(Credentials: type) -> Any
```

Return cached Credentials or None if absent / unreadable.

**Arguments**

- `Credentials` (`type`): Google's class for sign-in data, passed in so that it is only
  imported when needed.

**Returns**

- `Any`: Cached Credentials or None if absent / unreadable.

### HestiaGoogleAgent._ensure_valid

```python
_ensure_valid(creds: Any, Request: type, InstalledAppFlow: type) -> Any
```

Refresh or re-run the OAuth flow until creds are valid.

**Arguments**

- `creds` (`Any`): Your sign-in at Google.
- `Request` (`type`): Google's class for renewing a sign-in, passed in so that it is only
  imported when needed.
- `InstalledAppFlow` (`type`): The installed app flow.

**Returns**

- `Any`: What came out of it.

**Raises**

- `CredentialsFileNotFoundError`: If ``not self._credentials_path.exists()``.

### HestiaGoogleAgent._persist_token

```python
_persist_token(creds: Any) -> None
```

Atomically write the token JSON to disk with secure permissions.

**Arguments**

- `creds` (`Any`): Your sign-in at Google.

## _granted

```python
_granted(path: Path) -> list[str]
```

The rights that the stored sign-in has.

**Arguments**

- `path` (`Path`): Its file.

**Returns**

- `list[str]`: Google's names of them.

## _clamp

```python
_clamp(value: int, lo: int, hi: int) -> int
```

Keep a number within limits.

**Arguments**

- `value` (`int`): The value to work on.
- `lo` (`int`): The least allowed value.
- `hi` (`int`): The greatest allowed value.

**Returns**

- `int`: The number.

## _to_rfc3339

```python
_to_rfc3339(dt: datetime) -> str
```

Return an RFC 3339 string suitable for the Google Calendar API.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: An RFC 3339 string suitable for the Google Calendar API.

## _format_event_time

```python
_format_event_time(iso_start: str) -> str
```

Convert an ISO-8601 start string to a spoken time label.

**Arguments**

- `iso_start` (`str`): When it begins, as text.

**Returns**

- `str`: The formatted event time.

## _require_non_empty

```python
_require_non_empty(**kwargs: str) -> None
```

Raise ValueError if any keyword argument is empty.

**Arguments**

- `**kwargs` (`str`): Extra keyword arguments, passed through.

**Raises**

- `ValueError`: If ``not value or not value.strip()``.
