# modules/hermes/hub.py

[Source](../../../../modules/hermes/hub.py) · [Index](../../README.md)

Everything Hermes can reach, as one: Google, mailboxes with an app password, your own calendar on this computer and calendars behind links.

It has the methods of the Google connection (``core/google_agent.py``), so the rest of Hermes needn't know where a mail or an appointment
comes from. The one difference: when something can't be read it says why. "No new mail" is only said after looking.

## is_hub

```python
is_hub(thing: Any) -> bool
```

Whether Hermes has all its connections, and not only a bare Google one.

**Arguments**

- `thing` (`Any`): What Hermes was given.

**Returns**

- `bool`: True if so.

## Hub

```python
class Hub
```

Mail and calendar from every place you connected.

### Hub.__init__

```python
__init__(google: Any=None, boxes: Optional[list[Mailbox]]=None, agenda: Optional[Agenda]=None) -> None
```

Put the places together.

**Arguments**

- `google` (`Any`): The Google connection, signed in or not. Optional.
- `boxes` (`Optional[list[Mailbox]]`): Mailboxes with an app password. Optional.
- `agenda` (`Optional[Agenda]`): Your own calendar. Optional.

### Hub.is_authenticated

```python
is_authenticated() -> bool
```

Whether Hermes can do anything. The own calendar always works.

**Returns**

- `bool`: True if so.

### Hub._google_on

```python
_google_on() -> bool
```

Whether Google can be used now.

**Returns**

- `bool`: True if so.

### Hub.mail_ready

```python
mail_ready() -> bool
```

Whether there is a mailbox.

**Returns**

- `bool`: True if so.

### Hub.why_not

```python
why_not() -> str
```

Why there is no mailbox.

**Returns**

- `str`: A sentence and what to do.

### Hub.state

```python
state() -> tuple[str, dict]
```

What is connected, tried just now.

**Returns**

- `tuple[str, dict]`: The sentences and the facts.

### Hub.sign_in

```python
sign_in() -> str
```

Open Google's page and wait for your yes there. Runs beside everything else.

**Returns**

- `str`: How it ended, for you.

**Raises**

- `PostError`: When it can't be tried.

### Hub.hand_over

```python
hand_over() -> int
```

Give Google the appointments that it missed while the sign-in had ended.

**Returns**

- `int`: How many.

### Hub._mail

```python
_mail(ask: Any, most: int) -> list[Any]
```

Ask every mailbox.

**Arguments**

- `ask` (`Any`): Takes the Google connection or a mailbox and gives mails.
- `most` (`int`): How many at most.

**Returns**

- `list[Any]`: The newest first.

**Raises**

- `PostError`: When none could be read.

### Hub.read_emails

```python
read_emails(max_results: int=5, unread_only: bool=True) -> list[Any]
```

Mail in the inbox.

**Arguments**

- `max_results` (`int`): How many at most. Defaults to ``5``.
- `unread_only` (`bool`): Only what you haven't read. Defaults to ``True``.

**Returns**

- `list[Any]`: The newest first.

### Hub.search_emails

```python
search_emails(query: str, max_results: int=10) -> list[Any]
```

Search every mailbox.

**Arguments**

- `query` (`str`): In Gmail's search words.
- `max_results` (`int`): How many at most. Defaults to ``10``.

**Returns**

- `list[Any]`: The newest first.

### Hub._box

```python
_box(number: str) -> tuple[Optional[Mailbox], str, str]
```

Where a mail is kept.

**Arguments**

- `number` (`str`): Its id.

**Returns**

- `tuple[Optional[Mailbox], str, str]`: The mailbox (None for Google), the folder and the mail.

**Raises**

- `PostError`: When the mailbox is gone.

### Hub.letter

```python
letter(number: str) -> Letter
```

A whole mail.

**Arguments**

- `number` (`str`): Its id.

**Returns**

- `Letter`: It.

**Raises**

- `PostError`: When it can't be read.

### Hub.change

```python
change(numbers: list[str], what: str) -> int
```

Change mails.

**Arguments**

- `numbers` (`list[str]`): The mails.
- `what` (`str`): ``read``, ``unread``, ``star``, ``archive`` or ``trash``.

**Returns**

- `int`: How many.

**Raises**

- `PostError`: When it isn't allowed or didn't work.

### Hub.can_modify_mailbox

```python
can_modify_mailbox() -> bool
```

Whether mail can be filed somewhere.

**Returns**

- `bool`: True if so.

### Hub.archive_emails

```python
archive_emails(message_ids: list[str]) -> int
```

Take mails out of the inbox.

**Arguments**

- `message_ids` (`list[str]`): The mails.

**Returns**

- `int`: How many.

### Hub.mark_emails_read

```python
mark_emails_read(message_ids: list[str]) -> int
```

Mark mails as read.

**Arguments**

- `message_ids` (`list[str]`): The mails.

**Returns**

- `int`: How many.

### Hub.send_email

```python
send_email(to: str, subject: str, body: str) -> bool
```

Send a plain mail.

**Arguments**

- `to` (`str`): The address.
- `subject` (`str`): The subject.
- `body` (`str`): The text.

**Returns**

- `bool`: True when it went.

### Hub.send

```python
send(to: str, subject: str, body: str, answer: Optional[Letter]=None, files: Optional[list[str]]=None, cc: str='') -> bool
```

Send a mail, from the mailbox that the answered one came to.

**Arguments**

- `to` (`str`): The address, or several with commas.
- `subject` (`str`): The subject.
- `body` (`str`): The text.
- `answer` (`Optional[Letter]`): The mail it answers, so that both stay together. Optional.
- `files` (`Optional[list[str]]`): Files to send along. Optional.
- `cc` (`str`): Who else gets it. Defaults to ``''``.

**Returns**

- `bool`: True when it went.

**Raises**

- `PostError`: When it didn't go.

### Hub._google_says

```python
_google_says(got: Any) -> Any
```

An answer of Google's calendar, or the reason why there is none.

**Arguments**

- `got` (`Any`): What came.

**Returns**

- `Any`: The same.

**Raises**

- `PostError`: When it couldn't be read and there is no other calendar.

### Hub.list_events_between

```python
list_events_between(start_dt: datetime, end_dt: datetime, max_results: int=50) -> list[CalendarEvent]
```

What is in all calendars within a time.

**Arguments**

- `start_dt` (`datetime`): From.
- `end_dt` (`datetime`): To.
- `max_results` (`int`): How many at most. Defaults to ``50``.

**Returns**

- `list[CalendarEvent]`: The soonest first.

### Hub.list_events

```python
list_events(max_results: int=5, days_ahead: int=7) -> list[CalendarEvent]
```

What comes next in all calendars.

**Arguments**

- `max_results` (`int`): How many at most. Defaults to ``5``.
- `days_ahead` (`int`): How far to look. Defaults to ``7``.

**Returns**

- `list[CalendarEvent]`: The soonest first.

### Hub.calendar_trouble

```python
calendar_trouble() -> str
```

What is missing from the appointments just read.

**Returns**

- `str`: A sentence, or "".

### Hub.create_event

```python
create_event(title: str, start_dt: datetime, end_dt: Optional[datetime]=None, location: str='', description: str='', recurrence: Optional[list[str]]=None, attendees: Optional[list[str]]=None) -> bool
```

Add an appointment: to Google when that works, otherwise to your own calendar.

**Arguments**

- `title` (`str`): What.
- `start_dt` (`datetime`): From.
- `end_dt` (`Optional[datetime]`): To; an hour later when left out.
- `location` (`str`): Where. Defaults to ``''``.
- `description` (`str`): More words. Defaults to ``''``.
- `recurrence` (`Optional[list[str]]`): How it repeats. Optional.
- `attendees` (`Optional[list[str]]`): Who gets an invitation. Optional.

**Returns**

- `bool`: True when it is there.

**Raises**

- `PostError`: When people should be invited and Google is missing.

### Hub.delete_event

```python
delete_event(event_id: str) -> bool
```

Take an appointment out.

**Arguments**

- `event_id` (`str`): Its id.

**Returns**

- `bool`: Whether it is gone.

**Raises**

- `PostError`: When it can't be changed from here.

### Hub.free_busy

```python
free_busy(start_dt: datetime, end_dt: datetime, emails: Optional[list[str]]=None) -> dict
```

When you and others are busy.

**Arguments**

- `start_dt` (`datetime`): From.
- `end_dt` (`datetime`): To.
- `emails` (`Optional[list[str]]`): The others. Optional.

**Returns**

- `dict`: Who and their busy times; None for a calendar that can't be seen.

### Hub.format_emails_for_tts

```python
format_emails_for_tts(emails: list[Any]) -> str
```

Mails in words.

**Arguments**

- `emails` (`list[Any]`): They.

**Returns**

- `str`: The sentences.

### Hub.format_events_for_tts

```python
format_events_for_tts(events: list[Any]) -> str
```

Appointments in words.

**Arguments**

- `events` (`list[Any]`): They.

**Returns**

- `str`: The sentences.
