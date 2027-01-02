# modules/hermes/engine.py

[Source](../../../../modules/hermes/engine.py) · [Index](../../README.md)

HermesEngine: Gmail and Google Calendar integration module.

Design notes
------------
- The Google agent is injected at construction time and validated before
  every intent; a clear 503-style response is returned when it is absent
  or unauthenticated rather than raising AttributeError deep in a handler.
- Date/time parsing is isolated in a pure helper so it can be unit-tested
  without an engine instance and extended (e.g. natural-language dates)
  without touching business logic.
- Every handler is a private method; `handle` owns only dispatch and the
  top-level auth guard.
- All response dicts conform to the BaseModule contract:
  {response: str, data: dict, confidence: float}.
- Anything that sends mail or writes to the calendar in a way the user might
  not expect (a send, an overlapping event) is held behind the orchestrator's
  confirmation mechanism and only executes on the second, ``_confirmed`` call.
- Triage, inbox-zero and schedule-gap analysis are pure functions over the
  agent's results (no LLM needed); the LLM, if one is injected, is used only to
  word email drafts.
- Things that change the outside world (booking + inviting, archiving mail)
  are opt-in and always go through the confirm step first. Archiving also
  needs the Gmail modify scope, which is only requested when
  ``hermes.allow_mailbox_changes`` is on.
- Todoist is a separate connection from Google: its intents work with a
  Todoist token and no Google login, and vice versa.

## HermesError

```python
class HermesError(Exception)
```

Base exception for HermesEngine failures.

## DateTimeParseError

```python
class DateTimeParseError(HermesError)
```

Raised when a date/time string cannot be interpreted.

## HermesEngine

```python
class HermesEngine(BaseModule)
```

Gmail and Google Calendar integration module.

Parameters
----------
google_agent:
    A ``HestiaGoogleAgent`` instance (or compatible duck-typed object).
    Injected by the orchestrator at startup.

### HermesEngine.__init__

```python
__init__(google_agent: Any=None, timezone_name: str='UTC', *, llm: Any=None, contacts: Optional[dict[str, str]]=None, vip_senders: Optional[list[str]]=None, work_hours: Optional[tuple[int, int]]=None, buffer_minutes: int=_DEFAULT_BUFFER_MINUTES, travel_minutes: int=_DEFAULT_TRAVEL_MINUTES, travel: Any=None, todoist: Any=None, allow_mailbox_changes: bool=False, digest_time: Optional[str]=None, state_path: Optional[str]=None, store_path: Optional[str]=None) -> None
```

Optional keyword settings (all default to the previous behaviour):

llm            object with ``generate(prompt, fmt=None)``; only used to
               word ``draft_email`` — a template draft is used when
               absent or when it fails.
contacts       ``{"john": "john@example.com"}``; lets "email John" work
               without the address (names are matched case-insensitively).
vip_senders    substrings of sender addresses/names always ranked high
               in triage.
work_hours     ``(9, 18)``; the window ``find_meeting_slot`` offers.
buffer_minutes minimum gap between back-to-back events before
               ``check_schedule_gaps`` flags them.
travel_minutes flat estimate added when consecutive events have
               different locations, used whenever ``travel``
               can't give a better answer.
travel         object with ``estimate(origin, destination)`` returning
               something with ``.minutes`` / ``.source`` or ``None``
               (``core.travel_time.TravelTimeEstimator``). Optional.
todoist        ``core.todoist_agent.TodoistAgent``. Optional.
allow_mailbox_changes
               lets ``inbox_zero`` archive mail after a "yes".
               The Google agent must also hold the modify scope.
digest_time    ``"08:00"``: speak the email digest once a day from this
               time via the heartbeat. ``None`` = off.
state_path     JSON file remembering the last digest date across
               restarts. ``None`` keeps it in memory only.

**Arguments**

- `google_agent` (`Any`): A ``HestiaGoogleAgent`` instance (or compatible duck-typed object). Injected
  by the orchestrator at startup. Optional.
- `timezone_name` (`str`): The name of the time zone, such as ``Asia/Kolkata``. Defaults to
  ``'UTC'``.
- `llm` (`Any`): Language-model client. Optional.
- `contacts` (`Optional[dict[str, str]]`): Names and their e-mail addresses. Optional.
- `vip_senders` (`Optional[list[str]]`): People whose mails are always important. Optional.
- `work_hours` (`Optional[tuple[int, int]]`): Your working hours. Optional.
- `buffer_minutes` (`int`): The minutes to keep free around appointments. Defaults to
  ``_DEFAULT_BUFFER_MINUTES``.
- `travel_minutes` (`int`): How many minutes to plan for the way. Defaults to
  ``_DEFAULT_TRAVEL_MINUTES``.
- `travel` (`Any`): Travel_minutes flat estimate added when consecutive events have different locations,
  used whenever ``travel`` can't give a better answer. Optional.
- `todoist` (`Any`): Todoist, if it is set up. Optional.
- `allow_mailbox_changes` (`bool`): Whether mails may be archived, marked and deleted.
  Defaults to ``False``.
- `digest_time` (`Optional[str]`): When the daily summary comes, as ``HH:MM``. Optional.
- `state_path` (`Optional[str]`): The file that remembers the last run. Optional.
- `store_path` (`Optional[str]`): The file for what must be remembered. Optional.

### HermesEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### HermesEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to the appropriate handler.

Returns a "not connected" response when the Google agent is absent
or unauthenticated.  Never raises.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine.query_mail_waiting

```python
query_mail_waiting(params: dict) -> Optional[list]
```

Unread mail that wants an answer or a payment, for the day's decisions.

**Arguments**

- `params` (`dict`): ``most`` (default 12).

**Returns**

- `Optional[list]`: ``who``, ``subject``, ``why``, ``kind`` (``reply`` or ``pay``), ``text`` (the preview), ``due``
  and ``score``, the most pressing first; None when Gmail isn't connected or can't be read.

### HermesEngine.query_open_tasks

```python
query_open_tasks(params: dict) -> Optional[list]
```

Open Todoist tasks, for the day's decisions.

**Arguments**

- `params` (`dict`): Unused.

**Returns**

- `Optional[list]`: ``content``, ``due`` (ISO or "") and ``priority`` (4 is the most urgent); None when Todoist isn't
  connected or can't be read.

### HermesEngine.query_mail_with

```python
query_mail_with(params: dict) -> Optional[list]
```

Recent mail with one person or company, both ways, without the full text.

**Arguments**

- `params` (`dict`): ``who`` (a name, address or domain) and ``days`` (1 to 180, default 60).

**Returns**

- `Optional[list]`: ``day`` (ISO), ``mine`` (whether you wrote it), ``who``, ``subject`` and ``text`` (the preview),
  newest first; None when Gmail isn't connected or can't be read.

### HermesEngine.query_promises_due

```python
query_promises_due(params: dict) -> list
```

Promises from the log that are late or due soon.

**Arguments**

- `params` (`dict`): ``days`` ahead (default 2).

**Returns**

- `list`: ``id``, ``by`` (``me`` or ``them``), ``who``, ``text`` and ``due`` of each.

### HermesEngine.query_upcoming_events

```python
query_upcoming_events(params: dict) -> Optional[list]
```

Calendar events in the next few days, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): ``days`` (1 to 14, default 1).

**Returns**

- `Optional[list]`: Event dicts (``title``, ``start``, ``end``, ``location``), or None when no calendar
  is connected or it can't be read.

### HermesEngine.get_context

```python
get_context() -> dict
```

Tell the other modules whether mail and Todoist are connected.

**Returns**

- `dict`: A dictionary with ``hermes_connected`` and ``todoist_connected``.

### HermesEngine._is_ready

```python
_is_ready() -> bool
```

Return True when the Google agent exists and is authenticated.

**Returns**

- `bool`: True if the Google agent exists and is authenticated, otherwise False.

### HermesEngine.mail_ready

```python
mail_ready() -> bool
```

Whether a mailbox is connected.

**Returns**

- `bool`: True if so.

### HermesEngine._todoist_ready

```python
_todoist_ready() -> bool
```

Whether Todoist is connected.

**Returns**

- `bool`: True if Todoist is connected, otherwise False.

### HermesEngine._dispatch

```python
_dispatch(intent: str, entities: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._store

```python
_store()
```

The store for templates and follow-ups, opened on first use.

**Returns**

- The store for templates and follow-ups, opened on first use.

### HermesEngine._save_template

```python
_save_template(entities: dict) -> dict
```

Answer requests such as "save an email template called late: Hi {name}, I'm running
{minutes} minutes late".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._use_template

```python
_use_template(entities: dict) -> dict
```

Fill a template. With every placeholder filled and a known recipient it goes to the normal send flow,
which asks for a "yes" first; otherwise the draft is shown with what is still missing.

Say, for example: "use the late email template for priya, 10 minutes".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._list_templates

```python
_list_templates() -> dict
```

Answer requests such as "what email templates do i have".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._follow_up

```python
_follow_up(entities: dict) -> dict
```

Answer requests such as "remind me if priya doesn't reply about the invoice in 3 days".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._check_replies

```python
_check_replies() -> int
```

Close follow-ups whose person has emailed since. Only when Gmail is connected. Returns how many closed.

**Returns**

- `int`: How many closed.

### HermesEngine._list_follow_ups

```python
_list_follow_ups() -> dict
```

Answer requests such as "who am i waiting to hear back from".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine.run_background_jobs

```python
run_background_jobs() -> int
```

Announce follow-ups that fell due without a reply, once each (``email.reply_overdue``).

Hermes only reports it; Hestia decides whether and when to tell you.

**Returns**

- `int`: How many were announced on this run.

### HermesEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Follow-ups that are due and still unanswered (checked in Gmail first, when connected).

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### HermesEngine._meeting_load

```python
_meeting_load(entities: dict) -> dict
```

Hours in meetings against working hours for today, this week or next week.

Say, for example: "how much of my week is meetings".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._read_email

```python
_read_email(entities: dict) -> dict
```

Fetch recent emails and return a TTS-ready summary.

Say, for example: "check my mail" or "do I have any new emails".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._send_email

```python
_send_email(entities: dict) -> dict
```

Validate recipients / body and send a plain-text email.

Two-phase, gated by the orchestrator's confirmation mechanism (see
HestiaOrchestrator._resolve_pending): the first call — entities has
no "_confirmed" flag yet — validates the request and returns a
preview + confirmation question WITHOUT calling Google's API. Only
the second call, made by the orchestrator itself after the user's
next reply reads as a clear "yes", actually sends anything. This
matters specifically because Hestia is voice-driven: a single
misheard recipient or body should never be enough to put a real
message in someone's inbox.

Say, for example: "email John and tell him I'll be late".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._list_events

```python
_list_events(entities: dict) -> dict
```

Fetch upcoming calendar events and return a TTS-ready summary.

Say, for example: "what's on my calendar today" or "what meetings do I have tomorrow".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._create_event

```python
_create_event(entities: dict) -> dict
```

Parse entities, build a datetime, and create a calendar event.

Say, for example: "schedule a meeting with Sarah at 3pm tomorrow" or "schedule a meeting
with sarah at 11pm on 25/11/2026".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._delete_events

```python
_delete_events(entities: dict) -> dict
```

Clear events for a date window and report how many were removed.

Google Calendar's list endpoint (as wrapped by list_events) only
supports "the next N days starting now", not an arbitrary specific
date. A naive implementation of "today"/"tomorrow"/an explicit date
would have to pick a days-ahead window and trust that everything in
it belongs to the target day — which is only true for "today". Any
other target ("tomorrow", "2026-12-25", ...) needs a wider window to
reach that far, and without filtering, that wider window's *entire*
contents get deleted: "clear tomorrow's schedule" would wipe out a
full week, not just tomorrow.

To avoid that, a recognised single-day target (today / tomorrow /
an explicit date literal) is resolved to a concrete date, events are
fetched over a window wide enough to include it, and the result is
filtered down to just that day before anything is deleted. Only a
bare `days` entity (e.g. "clear the next 3 days") skips the
single-day filter and clears the whole window, since that's an
explicit multi-day request rather than a single ambiguous date.

Say, for example: "clear my schedule" or "clear todays schedule".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._resolve_recipient

```python
_resolve_recipient(to: str) -> Optional[str]
```

Return a real address for *to* (an address or a configured
contact name), or None if it can't be resolved safely.

**Arguments**

- `to` (`str`): The person as you named them.

**Returns**

- `Optional[str]`: A real address for *to* (an address or a configured contact name), or
  None if it can't be resolved safely.

### HermesEngine._events_in_window

```python
_events_in_window(start: datetime, end: datetime) -> list[Any]
```

Events overlapping [start, end). Uses the agent's explicit-window
call when it has one, otherwise a days-ahead fetch (which can only
look forward from now).

**Arguments**

- `start` (`datetime`): Start of the range.
- `end` (`datetime`): End of the range.

**Returns**

- `list[Any]`: Events overlapping [start, end).

### HermesEngine._ev_id

```python
_ev_id(ev: Any) -> Optional[str]
```

The id of an event.

**Arguments**

- `ev` (`Any`): The appointment.

**Returns**

- `Optional[str]`: The id of an event.

### HermesEngine._event_ids_in_window

```python
_event_ids_in_window(start: datetime, duration_min: int) -> set
```

Ids already present in the window — snapshot BEFORE creating, so the
new event can be told apart from older same-title ones (a leftover
'gym' made the move flow remember a stale id and fail with HTTP 410).

**Arguments**

- `start` (`datetime`): Start of the range.
- `duration_min` (`int`): How long it takes, in minutes.

**Returns**

- `set`: The entries, each once.

### HermesEngine._verify_event_created

```python
_verify_event_created(title: str, start: datetime, duration_min: int, exclude: Optional[set]=None) -> Optional[bool]
```

True if an event with *title* now exists at *start*; False if the
lookup worked and it is absent; None if it could not be checked.

**Arguments**

- `title` (`str`): The title.
- `start` (`datetime`): The start of the time.
- `duration_min` (`int`): How long it takes, in minutes.
- `exclude` (`Optional[set]`): Appointments that were there before. Optional.

**Returns**

- `Optional[bool]`: True if an event with *title* now exists at *start*, otherwise False.

### HermesEngine._update_last_event

```python
_update_last_event(entities: dict) -> dict
```

"Make it 6 instead" / "move it to Friday": change the event this
module created most recently, using its own remembered result (not
the NLU prompt). The new event is created and verified BEFORE the
old one is deleted, so a failure never loses the original.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._conflicts_for

```python
_conflicts_for(start: datetime, end: datetime) -> list[Any]
```

Timed events that overlap [start, end). All-day events are not
treated as conflicts. A failed lookup returns [] (never blocks).

**Arguments**

- `start` (`datetime`): Start of the range.
- `end` (`datetime`): End of the range.

**Returns**

- `list[Any]`: The entries, each a ``Any``.

### HermesEngine._fetch_unread

```python
_fetch_unread(count: int) -> Optional[list[Any]]
```

Fetch the unread messages.

**Arguments**

- `count` (`int`): How many mails to fetch.

**Returns**

- `Optional[list[Any]]`: The unread messages. None if ``Exception`` is caught.

### HermesEngine._triage

```python
_triage(emails: list[Any]) -> list[dict[str, Any]]
```

Sort messages by how much they matter.

**Arguments**

- `emails` (`list[Any]`): The mails.

**Returns**

- `list[dict[str, Any]]`: The group it belongs to.

### HermesEngine._email_digest

```python
_email_digest(entities: dict) -> dict
```

Rank unread mail by urgency and speak a short digest.

Say, for example: "how urgent is my inbox" or "give me my email digest".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine.check_email_digest

```python
check_email_digest(now: Optional[datetime]=None) -> Optional[str]
```

Heartbeat hook: the spoken digest, at most once a day.

Returns text to speak or ``None``. Quiet when the feature is off, it
is before ``digest_time`` or more than six hours past it, today's
digest was already given, Google isn't connected (retried on a later
tick), or there is nothing unread. Safe to call on every tick.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### HermesEngine._load_state

```python
_load_state() -> dict[str, Any]
```

Read which messages were already reported.

**Returns**

- `dict[str, Any]`: Which messages were already reported.

### HermesEngine._save_state

```python
_save_state() -> None
```

Save which messages were already reported.

### HermesEngine._inbox_zero

```python
_inbox_zero(entities: dict) -> dict
```

Batch plan for unread mail: a suggested action per message.

By default this is a plan only. With ``hermes.allow_mailbox_changes``
on (which also asks Google for the Gmail modify scope), "archive the
low-priority ones" archives the messages triaged as ``archive`` —
newsletters, promotions, receipts, automated mail — after a "yes".
Nothing is ever deleted (archived mail stays in All Mail), and mail
triaged as read/reply is never touched. Snooze stays a suggestion:
Gmail's API has no snooze.

Say, for example: "help me get to inbox zero" or "archive the low priority emails in my
inbox".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._can_change_mailbox

```python
_can_change_mailbox() -> bool
```

Whether Hestia may change your mailbox.

**Returns**

- `bool`: True if Hestia may change your mailbox, otherwise False.

### HermesEngine._archive_preview

```python
_archive_preview(items: list[dict[str, Any]]) -> dict
```

Show which messages would be archived, and ask.

**Arguments**

- `items` (`list[dict[str, Any]]`): Items to work on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._archive_confirmed

```python
_archive_confirmed(entities: dict) -> dict
```

Archive the messages after your yes.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._draft_email

```python
_draft_email(entities: dict) -> dict
```

Turn a short instruction into a draft and hand it to the normal
send flow, so a draft can never go out without a spoken "yes".

Say, for example: "draft an email to priya@example.com saying I can't make it, suggest
Thursday instead" or "write a reply thanking Sam for the report".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._compose

```python
_compose(instruction: str, name: str, subject: str, tone: str) -> tuple[str, str]
```

Metis's wording when Metis is available, otherwise a template.

Writing is Metis's job (and Metis knows your voice), so the wording is
asked of Metis as a plan step. The ``_llm`` path below is kept for a
Hermes built on its own, without an orchestrator.

**Arguments**

- `instruction` (`str`): What you want to have written.
- `name` (`str`): Name to use.
- `subject` (`str`): Subject line.
- `tone` (`str`): How it should sound, such as ``friendly``.

**Returns**

- `tuple[str, str]`: The values, in a fixed order: ``str``, ``str``.

### HermesEngine._search_email

```python
_search_email(entities: dict) -> dict
```

Search by sender / subject / date range, not just 'unread'.

Say, for example: "dig out the emails from Raj about the invoice" or "go through my email for anything
from the bank last week".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._check_schedule_gaps

```python
_check_schedule_gaps(entities: dict) -> dict
```

Flag overlapping and back-to-back events on one day.

When two consecutive events have different locations, travel time is
added to the buffer: a driving-time lookup when a travel provider is
configured (``hermes.travel.provider``), otherwise (or if the lookup
fails) a flat ``travel_minutes`` allowance. The reply says which.

Say, for example: "do I have any back to back meetings tomorrow" or "do I have any gaps in
my schedule today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._lookup_travel

```python
_lookup_travel(origin: str, destination: str) -> Optional[tuple[int, str]]
```

(minutes, source) from the travel estimator, or None to use the flat
allowance. Never raises.

**Arguments**

- `origin` (`str`): Where you start.
- `destination` (`str`): Where you are going.

**Returns**

- `Optional[tuple[int, str]]`: (minutes, source) from the travel estimator, or None to use
  the flat allowance.

### HermesEngine._find_meeting_slot

```python
_find_meeting_slot(entities: dict) -> dict
```

Propose up to three free slots inside working hours, using free/busy
for you and any attendees whose calendars are visible to you.

Say, for example: "find a time for a 45 minute meeting with sam@example.com tomorrow" or
"when am I free this week for an hour".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._todoist_tasks

```python
_todoist_tasks() -> Optional[list[TodoistTask]]
```

Fetch the open tasks from Todoist.

**Returns**

- `Optional[list[TodoistTask]]`: The open tasks from Todoist. None if ``TodoistError`` is
  caught or ``Exception`` is caught.

### HermesEngine._todoist_fail

```python
_todoist_fail() -> dict
```

Say why Todoist didn't answer.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._today

```python
_today() -> date
```

Today's date.

**Returns**

- `date`: Today's date.

### HermesEngine._task_phrase

```python
_task_phrase(t: TodoistTask, today: date) -> str
```

Write a task with its date and priority.

**Arguments**

- `t` (`TodoistTask`): The task.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `str`: A task with its date and priority.

### HermesEngine._todoist_list

```python
_todoist_list(entities: dict) -> dict
```

List your tasks in Todoist.

Say, for example: "what's on my todoist today" or "any overdue tasks in todoist".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._todoist_prioritize

```python
_todoist_prioritize(entities: dict) -> dict
```

Rank everything open: overdue, then due today, then by Todoist
priority. Read-only: it doesn't change anything in Todoist.

Say, for example: "what should I tackle first in todoist".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._todoist_add

```python
_todoist_add(entities: dict) -> dict
```

Add a task in Todoist.

Say, for example: "add buy printer ink to todoist for tomorrow" or "add a task to todoist to
call the bank, priority 1".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._todoist_complete

```python
_todoist_complete(entities: dict) -> dict
```

Tick off a task in Todoist.

Say, for example: "mark call the bank as done in todoist".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._book_meeting_slot

```python
_book_meeting_slot(entities: dict) -> dict
```

Put one of the times ``find_meeting_slot`` just proposed on the
calendar and invite the attendees.

Two-phase like ``send_email``: the first call previews, only the
confirmed second call creates the event (which makes Google email the
invitations). The slot is re-checked against your calendar first.

Say, for example: "book the first one" or "go with the second slot and call it project
sync".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HermesEngine._book_confirmed

```python
_book_confirmed(entities: dict) -> dict
```

Book the meeting after your yes.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _parse_datetime

```python
_parse_datetime(date_str: str, time_str: str, tz: 'ZoneInfo') -> datetime
```

Combine a date string and a time string into a naive local datetime.

Supported date formats
----------------------
- ``"today"`` / ``""``     → today's date (in *tz*)
- ``"tomorrow"``           → tomorrow's date (in *tz*)
- ``"YYYY-MM-DD"``         → ISO date literal
- ``"DD/MM/YYYY"`` or ``"DD-MM-YYYY"`` → day-first literal (the format
  users type unprompted; the NLU doesn't always normalise this to ISO)

Supported time format
---------------------
- ``"HH:MM"`` (24-hour) or ``"3pm"``/``"3:30pm"`` (12-hour)

**Arguments**

- `date_str` (`str`): The day as you said it.
- `time_str` (`str`): The time as you said it.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `datetime`: A **naive** datetime representing the wall-clock time the user meant, e.g. "3pm tomorrow" →
  15:00 on tomorrow's date, with no tzinfo attached. This is intentional:
  HestiaGoogleAgent.create_event sends this via isoformat() alongside an explicit "timeZone" field,
  and the Google Calendar API interprets an offset-less dateTime as local time *in that timeZone*.
  If we attached tzinfo=UTC here (as previously), isoformat() would embed a "+00:00" offset that the
  API treats as authoritative, silently shifting every event by the difference between UTC and the
  user's actual timezone — e.g. "3pm" in Asia/Kolkata (UTC+5:30) would be created as 3pm UTC =
  8:30pm IST.

**Raises**

- `DateTimeParseError`: If either string cannot be interpreted.

## _resolve_date

```python
_resolve_date(date_str: str, tz: 'ZoneInfo') -> date
```

Resolve ``"today"`` / ``"tomorrow"`` / an explicit date literal to a
concrete ``date`` in *tz*.

Shared by ``_parse_datetime`` (event creation) and ``HermesEngine.
_delete_events`` (so "clear tomorrow's schedule" can filter to exactly
that day instead of trusting a blind days-ahead window — see
``_delete_events`` for why that distinction matters).

**Arguments**

- `date_str` (`str`): Raises: DateTimeParseError: If *date_str* cannot be interpreted.
- `tz` (`'ZoneInfo'`): The time zone.

**Returns**

- `date`: The date.

**Raises**

- `DateTimeParseError`: If *date_str* cannot be interpreted.

## _parse_date_literal

```python
_parse_date_literal(date_str: str) -> Optional[date]
```

Parse a YYYY-MM-DD or DD/MM/YYYY (also DD-MM-YYYY) date literal.
Returns None — never raises — if neither format matches, so callers can
produce one consistent DateTimeParseError.

**Arguments**

- `date_str` (`str`): The day as you said it.

**Returns**

- `Optional[date]`: The parsed date literal.

## _parse_time

```python
_parse_time(time_str: str) -> Optional[time]
```

Parse a time string in either 24-hour ("HH:MM") or 12-hour
("3pm", "3:30 pm") format. Returns None if the string can't be
interpreted, rather than raising, so callers can decide how to react.

**Arguments**

- `time_str` (`str`): The time as you said it.

**Returns**

- `Optional[time]`: The parsed time.

## _truncate

```python
_truncate(text: str, max_len: int) -> str
```

Shorten *text* for a spoken/displayed confirmation preview.

**Arguments**

- `text` (`str`): The text.
- `max_len` (`int`): How many characters at most.

**Returns**

- `str`: The finished text.

## _clamp_int

```python
_clamp_int(value: Any, lo: int, hi: int) -> int
```

Coerce *value* to int and clamp it to [lo, hi].

**Arguments**

- `value` (`Any`): The value.
- `lo` (`int`): The least allowed value.
- `hi` (`int`): The greatest allowed value.

**Returns**

- `int`: The number.

## _truthy

```python
_truthy(value: Any) -> bool
```

Whether a value means yes.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `bool`: True if a value means yes, otherwise False.

## _parse_clock_setting

```python
_parse_clock_setting(value: Any) -> Optional[time]
```

'08:30' / '8:30' / '8' -> time; anything unreadable disables the feature.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[time]`: The parsed clock setting.

## _parse_choice

```python
_parse_choice(value: Any, n: int) -> Optional[int]
```

'first', 'the second one', 2, 'last' -> zero-based index within n slots.

**Arguments**

- `value` (`Any`): The value to work on.
- `n` (`int`): How many there are to choose from.

**Returns**

- `Optional[int]`: The parsed choice.

## _parse_todoist_priority

```python
_parse_todoist_priority(value: Any) -> Optional[int]
```

Words or p1-p4 (as shown in the Todoist app) -> API priority (4 = urgent).
Unknown or missing -> None (leave Todoist's default).

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[int]`: The parsed todoist priority.

## _email_to_dict

```python
_email_to_dict(email: Any) -> dict[str, str]
```

Convert an Email dataclass or dict to a plain dict.

**Arguments**

- `email` (`Any`): The mail.

**Returns**

- `dict[str, str]`: The converted value.

## _event_to_dict

```python
_event_to_dict(event: Any) -> dict[str, str]
```

Convert a CalendarEvent dataclass or dict to a plain dict.

**Arguments**

- `event` (`Any`): The event to handle.

**Returns**

- `dict[str, str]`: The converted value.

## _event_falls_on

```python
_event_falls_on(event: Any, target: date, tz: 'ZoneInfo') -> bool
```

Return True if *event*'s start falls on *target* (in *tz*).

Used by ``HermesEngine._delete_events`` to narrow a days-ahead fetch
down to a single requested day. ``start`` is either an all-day date
literal ("2026-08-07") or a full RFC 3339 datetime, per
``CalendarEvent.from_api`` / the Google Calendar API. Malformed or
missing start values are treated as a non-match (excluded, not
deleted) rather than raising, so one bad event can't abort the whole
clear operation.

**Arguments**

- `event` (`Any`): The appointment.
- `target` (`date`): The day.
- `tz` (`'ZoneInfo'`): The time zone.

**Returns**

- `bool`: True if *event*'s start falls on *target* (in *tz*), otherwise False.

## _ok

```python
_ok(response: str, data: Optional[dict[str, Any]]=None, confidence: float=0.95) -> dict[str, Any]
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict[str, Any]]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.95``.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _why

```python
_why(exc: Exception, otherwise: str) -> str
```

The reason for a failure, when it was written for you.

**Arguments**

- `exc` (`Exception`): What happened.
- `otherwise` (`str`): What to say when it wasn't.

**Returns**

- `str`: The sentence.

## _err

```python
_err(response: str) -> dict[str, Any]
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _unclear

```python
_unclear(response: str) -> dict[str, Any]
```

Says that something may or may not have happened.

**Arguments**

- `response` (`str`): The words.

**Returns**

- `dict[str, Any]`: Response dict.

## _proven

```python
_proven(out: dict) -> dict
```

Marks a send that neither succeeded nor was left unclear as not done.

**Arguments**

- `out` (`dict`): The reply.

**Returns**

- `dict`: The reply, with a status.

## _clarify

```python
_clarify(question: str, *, slot: Optional[str]=None, entities: Optional[dict[str, Any]]=None) -> dict[str, Any]
```

Ask for one missing piece of information.

`slot`/`entities` are optional: when supplied, the
orchestrator holds this as a PendingSlotFill and feeds the user's
verbatim next reply into `entities[slot]` before re-dispatching
straight back to this same handler — so "Who should I send it to?"
followed by "raj@example.com" actually completes the email instead of
the reply vanishing into a fresh, unrelated classification. Omit both
for a clarification that doesn't cleanly reduce to one entity key
(e.g. "I couldn't understand that date" — the fix isn't a single
verbatim slot value in the same way).

**Arguments**

- `question` (`str`): The user's question.
- `slot` (`Optional[str]`): The time or detail. Optional.
- `entities` (`Optional[dict[str, Any]]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _aware

```python
_aware(dt: datetime, tz: 'ZoneInfo') -> datetime
```

Naive datetimes are read as wall-clock time in *tz*.

**Arguments**

- `dt` (`datetime`): The time.
- `tz` (`'ZoneInfo'`): The time zone.

**Returns**

- `datetime`: Naive datetimes are read as wall-clock time in *tz*.

## _parse_iso

```python
_parse_iso(value: str, tz: 'ZoneInfo') -> Optional[datetime]
```

Read a time, in the given zone when it names none.

**Arguments**

- `value` (`str`): The value to work on.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `Optional[datetime]`: The parsed iso.

## _event_bounds

```python
_event_bounds(event: Any, tz: 'ZoneInfo') -> Optional[tuple[datetime, datetime]]
```

Aware (start, end) of a *timed* event; None for all-day or malformed
events. A missing end is taken as one hour after the start.

**Arguments**

- `event` (`Any`): The event to handle.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `Optional[tuple[datetime, datetime]]`: In this order: ``s`` and ``e``.

## _clock

```python
_clock(iso: str, tz: 'ZoneInfo') -> str
```

Write a time of day.

**Arguments**

- `iso` (`str`): The time as text.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `str`: A time of day.

## _follow_up_days

```python
_follow_up_days(value: Any, raw: str='') -> int
```

Days until a follow-up is due: "3", "in 3 days", "a week", "tomorrow", "next week". Default 3, 1-60.

**Arguments**

- `value` (`Any`): The value to work on.
- `raw` (`str`): Your own words. Defaults to ``''``.

**Returns**

- `int`: Days until a follow-up is due: "3", "in 3 days", "a week", "tomorrow", "next week".

## _day_label

```python
_day_label(day: date, tz: 'ZoneInfo') -> str
```

Name a day the way people say it.

**Arguments**

- `day` (`date`): The day to use.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `str`: A day the way people say it.

## _sender_name

```python
_sender_name(sender: str) -> str
```

The name in a sender, without the address.

**Arguments**

- `sender` (`str`): The sender as the mail names him.

**Returns**

- `str`: The name in a sender, without the address.

## _short_date

```python
_short_date(header: str) -> str
```

Write the day of a message.

**Arguments**

- `header` (`str`): The date as the mail has it.

**Returns**

- `str`: The day of a message.

## _gmail_quote

```python
_gmail_quote(value: str) -> str
```

Put quotes around a search word with spaces.

**Arguments**

- `value` (`str`): The value to work on.

**Returns**

- `str`: The finished text.

## _split_attendees

```python
_split_attendees(value: Any) -> list[str]
```

Read a list of people who are invited.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `list[str]`: A list of people who are invited.

## _parse_duration_minutes

```python
_parse_duration_minutes(value: Any, *, default: int, lo: int=5, hi: int=720) -> int
```

'30', '45 minutes', '1 hour', '1h30', 'half an hour', 'an hour' → minutes.
Unreadable or out-of-range values give *default*.

**Arguments**

- `value` (`Any`): The value to work on.
- `default` (`int`): Unreadable or out-of-range values give *default*.
- `lo` (`int`): The least allowed value. Defaults to ``5``.
- `hi` (`int`): The greatest allowed value. Defaults to ``720``.

**Returns**

- `int`: The parsed duration minutes.

## _search_date_range

```python
_search_date_range(entities: dict, tz: 'ZoneInfo') -> tuple[Optional[date], Optional[date]]
```

(after, before) as dates; *before* is exclusive, as in Gmail's
``before:``. Raises DateTimeParseError for text it can't read.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `tz` (`'ZoneInfo'`): Time zone to use.

**Returns**

- `tuple[Optional[date], Optional[date]]`: In this order: ``after`` and ``before``.

**Raises**

- `DateTimeParseError`: If ``after and before and (before <= after)``.

## _sentence

```python
_sentence(text: str) -> str
```

Turn a phrase into a full sentence.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

## _template_draft

```python
_template_draft(instruction: str, name: str, subject: str='') -> tuple[str, str]
```

Deterministic fallback draft. Recognises a few common intents and
otherwise restates the instruction politely; it never invents details.

**Arguments**

- `instruction` (`str`): What you want to have written.
- `name` (`str`): Name to use.
- `subject` (`str`): Subject line. Defaults to ``''``.

**Returns**

- `tuple[str, str]`: Deterministic fallback draft.

## _assemble

```python
_assemble(greeting: str, lines: list[str]) -> str
```

Put greeting, sentences and ending together.

**Arguments**

- `greeting` (`str`): The first line of the mail.
- `lines` (`list[str]`): Lines of text.

**Returns**

- `str`: The finished text.

## _triage_email

```python
_triage_email(email: Any, vips: Optional[list[str]]=None) -> dict[str, Any]
```

Score one email for urgency from its sender, subject and snippet.

A transparent keyword heuristic (no model, no network): ``priority`` is
``high`` / ``normal`` / ``low``, ``reasons`` says why, and ``action`` is
the suggested next step — ``read``, ``reply``, ``snooze`` or ``archive``.

**Arguments**

- `email` (`Any`): The mail.
- `vips` (`Optional[list[str]]`): People whose mails are always important. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``score``, ``priority``, ``reasons`` and ``action``.

## _recurrence_text

```python
_recurrence_text(entities: dict) -> str
```

The user's repeat phrase, from an entity or (fallback) the raw query.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The user's repeat phrase, from an entity or (fallback) the raw query.

## _build_rrule

```python
_build_rrule(text: str, *, count: Any=None, until: Any=None, start: Optional[datetime]=None, tz: Optional['ZoneInfo']=None) -> Optional[list[str]]
```

Translate a phrase like 'every weekday' into ``["RRULE:..."]``, or None
when it can't be understood. ``count`` wins over ``until`` (RFC 5545 forbids both).

**Arguments**

- `text` (`str`): The text to work on.
- `count` (`Any`): ``count`` wins over ``until`` (RFC 5545 forbids both). Optional.
- `until` (`Any`): ``count`` wins over ``until`` (RFC 5545 forbids both). Optional.
- `start` (`Optional[datetime]`): Start of the range. Optional.
- `tz` (`Optional['ZoneInfo']`): Time zone to use. Optional.

**Returns**

- `Optional[list[str]]`: The translated text.
