# modules/chronos/engine.py

[Source](../../../../modules/chronos/engine.py) · [Index](../../README.md)

ChronosEngine: time, date, weather, and reminder module.

Design notes
------------
- All datetime operations use timezone-aware objects (UTC internally,
  local-tz for display) to avoid DST ambiguity.
- Weather fetching is isolated in pure helpers; the engine delegates and
  handles failures without coupling to HTTP internals.
- Reminder parsing is decomposed into focused private methods: task
  extraction, datetime parsing, and validation are each independently
  testable.
- City coordinates live in a typed constant; callers can extend it by
  subclassing or by injecting a config dict.
- Every public method conforms to the BaseModule response contract:
  {response: str, data: dict, confidence: float}.

Extended reminders
------------------------------------
The engine is a thin intent router. The rules live in sibling modules so
they can be tested without HTTP, threads or a real clock:

  recurrence.py  recurring rules, natural-language parsing, time zones
  reminders.py   ReminderService: firing, snooze, holidays, location, ICS
  agenda.py      "what's on my plate" aggregation + weather concerns
  ics.py         iCalendar reading/writing

The extended behaviour needs the Mnemosyne database. Without it (no memory
object, or one that predates the extended schema) the engine keeps its
original one-shot behaviour.

## ChronosError

```python
class ChronosError(Exception)
```

Base exception for ChronosEngine failures.

## WeatherFetchError

```python
class WeatherFetchError(ChronosError)
```

Raised when the weather API call fails.

## ReminderParseError

```python
class ReminderParseError(ChronosError)
```

Raised when a reminder time cannot be parsed.

## ChronosEngine

```python
class ChronosEngine(ChronosPlanningMixin, BaseModule)
```

Time, date, weather, and reminder module.

Parameters
----------
memory:
    Optional Mnemosyne memory engine for persisting reminders and
    reading user preferences (location, timezone).
city_coords:
    Optional mapping of ``{city_name_lower: (lat, lon)}`` that extends
    or overrides ``_CITY_COORDS``.
local_tz:
    IANA timezone string for local-time display (e.g. ``"Asia/Kolkata"``).
    Defaults to UTC when omitted or invalid.
hermes, artemis, dionysus:
    Optional sibling modules used by the "what's on my plate" aggregator
    and weather-triggered suggestions. They are
    usually attached after construction with ``attach_sources`` because
    Chronos is registered before they exist.
notify:
    ``callable(text)`` used to announce fired reminders. Defaults to
    emitting ``speak`` on the event bus.
clock:
    Zero-arg callable returning the current aware datetime (tests).
skip_public_holidays:
    When True, reminders that skip holidays also skip *public* holidays
    (looked up via Nager.Date); user-marked days always count.
holiday_country:
    ISO country code for public-holiday lookups (default ``IN``).
exports_dir:
    Where ICS exports are written (default ``data/exports``).
default_snooze_minutes:
    Length of a snooze when the user doesn't say.
proactive_weather:
    When True the scheduler warns once each morning if rain threatens an
    outdoor plan in today's agenda.

### ChronosEngine.__init__

```python
__init__(memory: Any=None, city_coords: Optional[CityCoords]=None, local_tz: Optional[str]=None, *, store: Any=None, hermes: Any=None, artemis: Any=None, dionysus: Any=None, notify: Optional[Callable[[str], None]]=None, clock: Optional[Callable[[], datetime]]=None, skip_public_holidays: bool=False, holiday_country: Optional[str]=None, exports_dir: Optional[str]=None, default_snooze_minutes: float=10, proactive_weather: bool=False, data_dir: Optional[str]=None, work_hours: tuple=(9, 18)) -> None
```

Initialise the ``ChronosEngine``.

**Arguments**

- `memory` (`Any`): Unused; kept so older callers still work. Chronos keeps its own database and reads
  preferences from Mnemosyne through the Query Port.
- `city_coords` (`Optional[CityCoords]`): Optional mapping of ``{city_name_lower: (lat, lon)}`` that
  extends or overrides ``_CITY_COORDS``.
- `local_tz` (`Optional[str]`): IANA timezone string for local-time display (e.g. ``"Asia/Kolkata"``).
  Defaults to UTC when omitted or invalid.
- `store` (`Any`): Chronos's reminder store (``modules/chronos/store.py``). When omitted, one is opened under
  *data_dir* if that is given; with neither, reminders are one-shot and not saved. Optional.
- `hermes` (`Any`): Unused; calendar events come from Hermes's ``upcoming_events`` query. Optional.
- `artemis` (`Any`): Unused; goals come from Artemis's ``active_goals`` query. Optional.
- `dionysus` (`Any`): Unused; indoor ideas are asked of Dionysus through a plan step. Optional.
- `notify` (`Optional[Callable[[str], None]]`): ``callable(text)`` used to announce fired reminders.
  Defaults to emitting ``speak`` on the event bus.
- `clock` (`Optional[Callable[[], datetime]]`): Zero-arg callable returning the current aware datetime
  (tests). Optional.
- `skip_public_holidays` (`bool`): When True, reminders that skip holidays also skip *public* holidays
  (looked up via Nager.Date); user-marked days always count. Defaults to ``False``.
- `holiday_country` (`Optional[str]`): ISO country code for public-holiday lookups (default ``IN``).
- `exports_dir` (`Optional[str]`): Where ICS exports are written (default ``data/exports``).
- `default_snooze_minutes` (`float`): Length of a snooze when the user doesn't say. Defaults to ``10``.
- `proactive_weather` (`bool`): When True the scheduler warns once each morning if rain threatens an
  outdoor plan in today's agenda. Defaults to ``False``.
- `data_dir` (`Optional[str]`): Path of the data folder. Optional.
- `work_hours` (`tuple`): Your working hours. Defaults to ``(9, 18)``.

### ChronosEngine.attach_sources

```python
attach_sources(hermes: Any=None, artemis: Any=None, dionysus: Any=None) -> None
```

Kept so older wiring still runs; it does nothing.

The agenda reads calendar events and goals through the Query Port, and
indoor ideas are asked of Dionysus through a plan step, so Chronos keeps
no reference to those modules.

**Arguments**

- `hermes` (`Any`): Ignored. Optional.
- `artemis` (`Any`): Ignored. Optional.
- `dionysus` (`Any`): Ignored. Optional.

### ChronosEngine.ask

```python
ask(module: str, name: str, params: Optional[dict]=None, default: Any=None) -> Any
```

Ask another module a read-only question (used by the agenda's sources).

**Arguments**

- `module` (`str`): The module that owns the data.
- `name` (`str`): Query name.
- `params` (`Optional[dict]`): Query parameters. Optional.
- `default` (`Any`): Returned when the query is unavailable. Optional.

**Returns**

- `Any`: The answer, or *default*.

### ChronosEngine.query_free_time_today

```python
query_free_time_today(params: dict) -> dict
```

Free time left today, from your reminders, calendar and time blocks, for other modules.

**Arguments**

- `params` (`dict`): ``window`` as ``[start_hour, end_hour]`` (default 8 to 23).

**Returns**

- `dict`: ``minutes`` free in total, ``longest`` free stretch in minutes, and ``next_free`` (ISO) or None.

### ChronosEngine.query_due_reminders

```python
query_due_reminders(params: dict) -> list[dict]
```

Reminders that are due now and not yet done, for other modules through the Query Port.

**Arguments**

- `params` (`dict`): Unused; present for the Query Port's calling convention.

**Returns**

- `list[dict]`: The due reminder rows.

### ChronosEngine.query_day_load

```python
query_day_load(params: dict) -> dict[str, int]
```

How many pending reminders fall on each coming day, for the Oracle's collision check.

**Arguments**

- `params` (`dict`): ``days`` ahead to look (default 14).

**Returns**

- `dict[str, int]`: ISO date (in your time zone) to number of reminders.

### ChronosEngine.export_reminders

```python
export_reminders() -> list[dict]
```

Every reminder in Chronos's database, for CSV/JSON export.

**Returns**

- `list[dict]`: One dict per reminder, any status; empty when reminders aren't saved.

### ChronosEngine.on_location_event

```python
on_location_event(envelope: dict) -> None
```

Handle Mnemosyne's ``location.changed`` event.

**Arguments**

- `envelope` (`dict`): The event envelope.

### ChronosEngine.extended

```python
extended() -> bool
```

True when the database-backed reminder features are available.

**Returns**

- `bool`: True if the database-backed reminder features are available, otherwise False.

### ChronosEngine._now_in

```python
_now_in(tz: Any) -> datetime
```

The present time in a zone.

**Arguments**

- `tz` (`Any`): Time zone to use.

**Returns**

- `datetime`: The present time in a zone.

### ChronosEngine.dashboard_data

```python
dashboard_data(horizon_days: int=7) -> dict
```

Today's agenda plus the reminders due over the next *horizon_days*.

Read-only and structured, for the web dashboard. Today's list
is the full agenda (reminders, calendar events, goals due). The look
ahead is reminders only: asking the calendar for each future day would
mean a Google round-trip per day every time the page refreshes.

**Arguments**

- `horizon_days` (`int`): How many days ahead. Defaults to ``7``.

**Returns**

- `dict`: A dictionary with ``date``, ``timezone``, ``holiday``, ``today``, ``notes`` and
  ``upcoming``.

### ChronosEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### ChronosEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Dispatch an intent to the appropriate handler.

Never raises; all errors produce a graceful response dict.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine.inbox_items

```python
inbox_items() -> list[dict]
```

Reminders that are overdue (urgent) or due in the next 24 hours. Read-only.

**Returns**

- `list[dict]`: Reminders that are overdue (urgent) or due in the next 24 hours.

### ChronosEngine.get_context

```python
get_context() -> dict
```

Return a lightweight time context for NLU enrichment.

**Returns**

- `dict`: A dictionary with ``current_time``, ``current_date``, ``hour``, ``day_of_week``
  and ``timezone``.

### ChronosEngine._dispatch

```python
_dispatch(intent: str, entities: dict, context: dict) -> dict
```

Route *intent* to the handler that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._raw

```python
_raw(entities: dict) -> str
```

Your words, as they were said.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: Your words, as they were said.

### ChronosEngine._home_label

```python
_home_label() -> str
```

What your place is called in answers.

**Returns**

- `str`: What your place is called in answers.

### ChronosEngine._world_time

```python
_world_time(entities: dict) -> Optional[dict]
```

Answer what time it is elsewhere.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### ChronosEngine._convert_time

```python
_convert_time(entities: dict) -> dict
```

Answer requests such as "what's 3 pm IST in London time".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._meeting_planner

```python
_meeting_planner(entities: dict) -> dict
```

Find a time for a meeting that suits people in several time zones.

Say, for example: "best time for a call with London and New York".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._countdown_board

```python
_countdown_board()
```

The countdowns, opened on first use.

**Returns**

- The countdowns, opened on first use.

### ChronosEngine._date_math

```python
_date_math(entities: dict) -> dict
```

Answer questions about dates: how long until, how long since, which weekday.

Say, for example: "how many days until 15 January".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._countdown

```python
_countdown(entities: dict) -> dict
```

Count the days until something.

Say, for example: "count down to my thesis defence on 20 January".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._timer_board

```python
_timer_board()
```

The timers, opened on first use.

**Returns**

- The timers, opened on first use.

### ChronosEngine._timer

```python
_timer(entities: dict) -> dict
```

Start, show, halt or stop timers.

Say, for example: "set a timer for 10 minutes for the pasta" or "set a timer for 1 minute
for the pasta".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._stopwatch_intent

```python
_stopwatch_intent(entities: dict) -> dict
```

Start, halt or read the stopwatch.

Say, for example: "start a stopwatch".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._day_from

```python
_day_from(raw: str)
```

The day that a sentence speaks of; today without one.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- The day that a sentence speaks of; today without one.

### ChronosEngine._find_free_time

```python
_find_free_time(entities: dict) -> dict
```

Answer requests such as "when am I free tomorrow afternoon for 2 hours".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._place_for

```python
_place_for(entities: dict) -> tuple[str, float, float]
```

The place that a request means, with its coordinates.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[str, float, float]`: The place that a request means, with its coordinates.

### ChronosEngine._air_quality

```python
_air_quality(entities: dict) -> dict
```

Say how clean the air is.

Say, for example: "how's the air quality in Pune".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._sun_times

```python
_sun_times(entities: dict) -> dict
```

Say when the sun rises and sets.

Say, for example: "when is sunset today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._get_time

```python
_get_time() -> dict
```

Say what time it is.

Say, for example: "what time is it".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._get_date

```python
_get_date() -> dict
```

Say what day it is.

Say, for example: "what is todays date" or "what's the date today".

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._get_weather

```python
_get_weather(entities: dict, context: dict) -> dict
```

Answer requests such as "aaj Mumbai mein mausam kaisa hai".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._set_reminder

```python
_set_reminder(entities: dict) -> dict
```

Answer requests such as "kal shaam 6 baje dentist appointment ka reminder set karo".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._set_reminder_exact

```python
_set_reminder_exact(entities: dict) -> Optional[dict]
```

Store a reminder another module asked for with an exact time (``task`` plus ISO ``due``).

Plan steps from other modules (Ares's review dates, Apollo's regimen) pass the time already
worked out, so no wording needs parsing.

**Arguments**

- `entities` (`dict`): ``task`` and ``due`` (ISO 8601 date-time); anything else goes the normal way.

**Returns**

- `Optional[dict]`: The response, or None when the request isn't in this form.

### ChronosEngine._set_reminder_basic

```python
_set_reminder_basic(entities: dict) -> dict
```

The original one-shot behaviour (no extended database).

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._create_one_shot

```python
_create_one_shot(work: str, task_hint: Any, date_hint: str, time_hint: str, now: datetime, rtz: Any, tz_name: Optional[str], skip_holidays: bool) -> dict
```

Build a one shot.

**Arguments**

- `work` (`str`): The work.
- `task_hint` (`Any`): What the reminder is about.
- `date_hint` (`str`): The day as you said it.
- `time_hint` (`str`): The time as you said it.
- `now` (`datetime`): Current time (injectable for tests).
- `rtz` (`Any`): The time zone of the reminder.
- `tz_name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``.
- `skip_holidays` (`bool`): Whether to move on to the next day when it is a holiday.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._create_recurring

```python
_create_recurring(rule: Recurrence, remaining: str, task_hint: Any, now: datetime, rtz: Any, tz_name: Optional[str], skip_holidays: bool) -> dict
```

Build a recurring.

**Arguments**

- `rule` (`Recurrence`): The rule to apply.
- `remaining` (`str`): What is left of the request.
- `task_hint` (`Any`): What the reminder is about.
- `now` (`datetime`): Current time (injectable for tests).
- `rtz` (`Any`): The time zone of the reminder.
- `tz_name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``.
- `skip_holidays` (`bool`): Whether to move on to the next day when it is a holiday.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._create_place_reminder

```python
_create_place_reminder(task: str, label: str) -> dict
```

Build a place reminder.

**Arguments**

- `task` (`str`): The task.
- `label` (`str`): Label text.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._lookup_place

```python
_lookup_place(label: str) -> Optional[tuple[str, float, float]]
```

The coordinates of a place you saved, also under a similar name.

**Arguments**

- `label` (`str`): Label text.

**Returns**

- `Optional[tuple[str, float, float]]`: The coordinates of a place you saved, also under a
  similar name. None when there is nothing to give.

### ChronosEngine._device_location

```python
_device_location() -> Optional[tuple[float, float]]
```

Where your phone is, if it told.

**Returns**

- `Optional[tuple[float, float]]`: Where your phone is, if it told. None if ``not
  isinstance(loc, dict)`` or ``(KeyError, TypeError, ValueError)`` is caught.

### ChronosEngine._need_extended

```python
_need_extended(what: str) -> dict
```

Say that reminders don't work without the memory module.

**Arguments**

- `what` (`str`): What is missing.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._list_reminders

```python
_list_reminders(entities: dict) -> dict
```

Answer requests such as "what reminders do I have".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._cancel_reminder

```python
_cancel_reminder(entities: dict) -> dict
```

Answer requests such as "cancel the gym reminder".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._cancel_rows

```python
_cancel_rows(rows: list[dict[str, Any]], now: datetime) -> dict
```

Cancel some reminders and say which.

**Arguments**

- `rows` (`list[dict[str, Any]]`): Database rows.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._ask_which

```python
_ask_which(rows: list[dict[str, Any]], verb: str, now: datetime) -> dict
```

Ask which of several reminders is meant.

**Arguments**

- `rows` (`list[dict[str, Any]]`): Database rows.
- `verb` (`str`): What you want to do, such as "delete".
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._snooze_reminder

```python
_snooze_reminder(entities: dict) -> dict
```

Answer requests such as "snooze that for 10 minutes".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._get_agenda

```python
_get_agenda(entities: dict) -> dict
```

Say what is planned for a day.

Say, for example: "what's on my plate today" or "what does my day look like tomorrow".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._weekly_focus

```python
_weekly_focus(entities: dict) -> dict
```

Rank the next seven days' goals, deadlines, reminders and streaks
into the few that need attention. Read-only; works with whichever
sources are attached.

Say, for example: "what actually needs my attention this week" or "based on my notes and my
mood, what should I focus on today".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._mark_holiday

```python
_mark_holiday(entities: dict, *, add: bool) -> dict
```

Answer requests such as "mark tomorrow as a holiday".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `add` (`bool`): Whether to add the day (True) or to take it away.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._save_place

```python
_save_place(entities: dict) -> dict
```

Answer requests such as "save my location as home".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._export_calendar

```python
_export_calendar(entities: dict) -> dict
```

Answer requests such as "export my reminders to a calendar file".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._import_calendar

```python
_import_calendar(entities: dict) -> dict
```

Answer requests such as "import reminders from my calendar file".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._weather_plan

```python
_weather_plan(entities: dict) -> dict
```

Say whether the weather spoils your plans, and what to do instead.

Say, for example: "will the rain ruin my plans today" or "is it going to rain during my run
tomorrow".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ChronosEngine._indoor_alternative

```python
_indoor_alternative(concern: 'agenda_mod.WeatherConcern') -> Optional[str]
```

Ask Dionysus's outing planner for an indoor alternative.

**Arguments**

- `concern` (`'agenda_mod.WeatherConcern'`): What the weather would spoil.

**Returns**

- `Optional[str]`: The finished text. None when there is nothing to give.

### ChronosEngine._forecast_for

```python
_forecast_for(entities: dict) -> dict[str, Any]
```

Fetch the forecast for the place of a request.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict[str, Any]`: The forecast for the place of a request.

### ChronosEngine._resolve_coords

```python
_resolve_coords(entities: dict) -> tuple[str, float, float]
```

Find the coordinates for a request: the named place, your saved one, or the usual.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `tuple[str, float, float]`: In this order: ``_DEFAULT_LOCATION``, ``_DEFAULT_LAT`` and
  ``_DEFAULT_LON``.

### ChronosEngine._maybe_proactive_weather

```python
_maybe_proactive_weather(now: Optional[datetime]=None) -> Optional[str]
```

Once each morning, warn if rain threatens an outdoor plan today.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: Once each morning, warn if rain threatens an outdoor plan today. None
  when there is nothing to give.

### ChronosEngine.poll_once

```python
poll_once() -> list
```

Fire everything that is due right now and announce it. Anything
overdue by more than the grace period (Hestia was off) is announced
once, flagged as missed, rather than dropped.

**Returns**

- `list`: The entries, as a list.

### ChronosEngine.on_location

```python
on_location(lat: float, lon: float, *_ignored: Any) -> list
```

Feed a device position in (registered as a Mnemosyne location
listener). Fires location reminders whose place was just reached.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `*_ignored` (`Any`): Anything else; not used.

**Returns**

- `list`: The entries, as a list.

### ChronosEngine._announce

```python
_announce(fired: list) -> None
```

Say the reminders that are due.

**Arguments**

- `fired` (`list`): The reminders that are due now.

### ChronosEngine._safe_notify

```python
_safe_notify(text: str, urgent: bool=False) -> None
```

Announce something, at once when it is urgent.

**Arguments**

- `text` (`str`): The text to work on.
- `urgent` (`bool`): Whether it must be said at once. Defaults to ``False``.

### ChronosEngine.start_scheduler

```python
start_scheduler(interval: Optional[float]=None) -> bool
```

Start the background reminder loop. Returns False when there's
nothing to schedule (no database) or it's already running. The first
pass runs immediately, which is the startup catch-up.

**Arguments**

- `interval` (`Optional[float]`): How many seconds between two looks. Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### ChronosEngine.stop_scheduler

```python
stop_scheduler(timeout: float=2.0) -> None
```

Stop looking for due reminders.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Defaults to ``2.0``.

### ChronosEngine.scheduler_running

```python
scheduler_running() -> bool
```

Whether due reminders are being looked for.

**Returns**

- `bool`: True if due reminders are being looked for, otherwise False.

### ChronosEngine._get_holiday

```python
_get_holiday(entities: dict) -> dict
```

Answer "is <date> a public holiday" or "what holidays are there
in <country>". Defaults to today's local date and
``_DEFAULT_COUNTRY`` when not specified in entities.

Say, for example: "is tomorrow a public holiday" or "is 2026-01-26 a holiday in India".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _now

```python
_now(tz: Any) -> datetime
```

Return the current moment as a timezone-aware datetime.

**Arguments**

- `tz` (`Any`): Time zone to use.

**Returns**

- `datetime`: The current moment as a timezone-aware datetime.

## _default_notify

```python
_default_notify(text: str, urgent: bool=False) -> None
```

Announce *text* through the event bus (the assistant speaks it). Reminders are marked urgent, so they get
through focus mode / do-not-disturb; other announcements are held.

**Arguments**

- `text` (`str`): The text.
- `urgent` (`bool`): Whether it must be said at once. Defaults to ``False``.

## _resolve_tz

```python
_resolve_tz(tz_str: Optional[str]) -> Any
```

Return a ZoneInfo object for *tz_str*, falling back to UTC on failure.

**Arguments**

- `tz_str` (`Optional[str]`): The time zone as you said it.

**Returns**

- `Any`: A ZoneInfo object for *tz_str*, falling back to UTC on failure.

## _squash

```python
_squash(text: str) -> str
```

Remove needless spaces.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The finished text.

## _zone_label

```python
_zone_label(tz_name: Optional[str]) -> str
```

'Europe/London' -> 'London time' for speech.

**Arguments**

- `tz_name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``.

**Returns**

- `str`: The text.

## _has_clock_time

```python
_has_clock_time(text: str) -> bool
```

Return whether there is clock time.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if there is clock time, otherwise False.

## _fmt_duration

```python
_fmt_duration(td: timedelta) -> str
```

Write a length of time in words.

**Arguments**

- `td` (`timedelta`): The length of time.

**Returns**

- `str`: The formatted duration.

## _row_summary

```python
_row_summary(row: dict[str, Any]) -> dict[str, Any]
```

Keep the fields of a reminder that matter outside.

**Arguments**

- `row` (`dict[str, Any]`): Database row.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

## _clean_task_hint

```python
_clean_task_hint(hint: Any, now: datetime, tz: Any) -> Optional[str]
```

An NLU task hint may still carry scheduling words ("study every
weekday"); strip them so they don't end up in the label.

**Arguments**

- `hint` (`Any`): What the reminder is about, as you said it.
- `now` (`datetime`): Current time (injectable for tests).
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[str]`: The cleaned task hint.

## _arrival_phrase

```python
_arrival_phrase(label: str) -> str
```

"home" -> "get home", "office" -> "get to the office", else "get to X".

**Arguments**

- `label` (`str`): Label text.

**Returns**

- `str`: The text.

## _normalise_place

```python
_normalise_place(label: str) -> str
```

Write a place's name so that spellings can be compared.

**Arguments**

- `label` (`str`): Label text.

**Returns**

- `str`: The cleaned place.

## _extract_place

```python
_extract_place(text: str) -> tuple[Optional[str], str]
```

Find a "when I get <place>" clause. Returns ``(label, text_without_it)``.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[Optional[str], str]`: The parsed place.

## _place_label_from_text

```python
_place_label_from_text(entity: str, raw: str) -> Optional[str]
```

Name for a place being saved: an explicit entity, else phrasing like
'this is home', 'save this location as the gym', 'I'm at the office'.

**Arguments**

- `entity` (`str`): What was read out of the request.
- `raw` (`str`): Your own words.

**Returns**

- `Optional[str]`: Name for a place being saved: an explicit entity, else phrasing like 'this is
  home', 'save this location as the gym', 'I'm at the office'. None when there is nothing
  to give.

## _command_hint

```python
_command_hint(raw: str, task_entity: Any=None, extra_noise: frozenset[str]=frozenset()) -> str
```

Isolate which reminder a management command refers to: the NLU's task
entity if usable, else *raw* with command/filler words trimmed off both ends.

**Arguments**

- `raw` (`str`): Your own words.
- `task_entity` (`Any`): What the reminder is about. Optional.
- `extra_noise` (`frozenset[str]`): Words to leave out as well. Defaults to ``frozenset()``.

**Returns**

- `str`: The text.

## _day_phrase

```python
_day_phrase(d: date, today: date) -> str
```

Name a day the way people say it.

**Arguments**

- `d` (`date`): The day.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `str`: A day the way people say it.

## _resolve_day

```python
_resolve_day(raw: str, date_hint: str, now: datetime) -> date
```

Which calendar day a request is about; today when nothing is said.

**Arguments**

- `raw` (`str`): Your own words.
- `date_hint` (`str`): The day as you said it.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `date`: Which calendar day a request is about; today when nothing is said.

## _extract_day_range

```python
_extract_day_range(raw: str, date_hint: str, now: datetime) -> Optional[list[date]]
```

Every calendar day a holiday request covers, or ``None`` if no date
could be found. Handles a single day, "from X to Y", "next week" and
"this weekend".

**Arguments**

- `raw` (`str`): Your own words.
- `date_hint` (`str`): The day as you said it.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[list[date]]`: The parsed day range.

## _holiday_label

```python
_holiday_label(raw: str, entity: Any=None) -> Optional[str]
```

Read the name of a holiday; None when none was given.

**Arguments**

- `raw` (`str`): Your own words.
- `entity` (`Any`): What was read out of the request. Optional.

**Returns**

- `Optional[str]`: The name of a holiday.

## _activity_from_text

```python
_activity_from_text(raw: str) -> str
```

Find an outdoor activity in a sentence.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `str`: An outdoor activity in a sentence.

## _fetch_weather

```python
_fetch_weather(lat: float, lon: float) -> dict[str, Any]
```

Call the Open-Meteo API and return current conditions as the legacy ``current_weather`` dict
(``temperature``, ``windspeed``, ``weathercode``, ...).

Asks for both the legacy ``current_weather=true`` block and the newer ``current=`` variables Open-Meteo now
documents, in one request, and accepts whichever comes back, so weather keeps working if the legacy flag is
ever retired.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- `dict[str, Any]`: What was collected, with ``str`` keys.

**Raises**

- `WeatherFetchError`: On any network, HTTP, or JSON-parse error, or when neither block is present.

## _fetch_forecast

```python
_fetch_forecast(lat: float, lon: float, tz_name: str='UTC', days: int=3) -> dict[str, Any]
```

Hourly rain probability + weather code from Open-Meteo, with timestamps
expressed in *tz_name* (the shape ``agenda.assess_agenda`` reads).

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `tz_name` (`str`): The name of the time zone, such as ``Asia/Kolkata``. Defaults to ``'UTC'``.
- `days` (`int`): Number of days. Defaults to ``3``.

**Returns**

- `dict[str, Any]`: Hourly rain probability + weather code from Open-Meteo, with timestamps
  expressed in *tz_name* (the shape ``agenda.assess_agenda`` reads).

**Raises**

- `WeatherFetchError`: On any network, HTTP, or JSON-parse error, or an unusable response.

## _search_raw_datetime

```python
_search_raw_datetime(raw: str, naive_base: datetime, settings: dict[str, Any]) -> Optional[datetime]
```

Find a date/time fragment anywhere inside *raw* and return the
datetime it parses to, or ``None`` if nothing trustworthy is found.

``search_dates()`` is used only to *locate* candidate fragments; each
candidate is re-parsed on its own with ``dateparser.parse()`` since
the datetimes ``search_dates()`` attaches to embedded matches are
unreliable (e.g. it can silently drop an explicit time like "9am"
and substitute the current time). Candidates are also required to
contain a digit or an unambiguous temporal keyword
(``_TEMPORAL_KEYWORD_RE``) — without that filter, ordinary words in
the reminder's task text (a name like "May" or "August") are
regularly mistaken for dates.

Among valid candidates, the first one that re-parses to a moment
strictly after *naive_base* is returned, so a stray false-positive
fragment earlier in the sentence doesn't shadow a real, later one.

**Arguments**

- `raw` (`str`): Your own words.
- `naive_base` (`datetime`): The time from which "in two hours" counts.
- `settings` (`dict[str, Any]`): Settings mapping.

**Returns**

- `Optional[datetime]`: The time that was found.

## _extract_task

```python
_extract_task(raw: str, task_hint: Optional[str]) -> str
```

Derive a human-readable task label from the raw query or NLU entity.

Strategy
--------
1. Use *task_hint* if it is a valid, non-trivial string.
2. Extract the phrase after the word "to" in *raw* (``"remind me to X"``).
3. Strip noise words and time suffixes from *raw*.
4. Fall back to ``_TASK_FALLBACK``.

**Arguments**

- `raw` (`str`): Extract the phrase after the word "to" in *raw* (``"remind me to X"``).
- `task_hint` (`Optional[str]`): Use *task_hint* if it is a valid, non-trivial string.

**Returns**

- `str`: The parsed task.

## _impossible_date

```python
_impossible_date(text: str) -> str
```

A sentence about a day that doesn't exist, such as 31 February. The date parser would quietly move it.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `str`: The sentence, or "" when every day named exists.

## _parse_reminder_time

```python
_parse_reminder_time(raw: str, date_hint: str, time_hint: str, base: datetime) -> datetime
```

Parse a due-datetime for a reminder from available string inputs.

Resolution order
----------------
1. Locate a date/time-bearing fragment anywhere inside the full *raw*
   query and parse that fragment on its own (handles sentences like
   "remind me to call John at 3pm tomorrow", where the surrounding
   task text stops ``dateparser.parse()`` from matching the string
   as a whole).
2. ``dateparser`` on the combination of *date_hint* and *time_hint*.
3. Named time-of-day matching against *time_hint* (morning, evening …).

Returns a timezone-aware datetime in the same timezone as *base*.

**Arguments**

- `raw` (`str`): Your own words.
- `date_hint` (`str`): ``dateparser`` on the combination of *date_hint* and *time_hint*.
- `time_hint` (`str`): ``dateparser`` on the combination of *date_hint* and *time_hint*.
- `base` (`datetime`): Returns a timezone-aware datetime in the same timezone as *base*.

**Returns**

- `datetime`: The parsed reminder time.

**Raises**

- `ReminderParseError`: When no strategy can produce a valid future datetime.

## _ok

```python
_ok(response: str, data: Optional[dict[str, Any]]=None, confidence: float=0.9) -> dict[str, Any]
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict[str, Any]]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _err

```python
_err(response: str) -> dict[str, Any]
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.

## _clarify

```python
_clarify(question: str) -> dict[str, Any]
```

Build a question back to you.

**Arguments**

- `question` (`str`): The user's question.

**Returns**

- `dict[str, Any]`: Response dict with the reply text under ``response``.
