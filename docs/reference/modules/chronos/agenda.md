# modules/chronos/agenda.py

[Source](../../../../modules/chronos/agenda.py) · [Index](../../README.md)

Pure helpers behind two Chronos features that combine several sources:

  - "What's on my plate today": one timeline merging Chronos reminders,
       Hermes calendar events and Artemis goals that are due.
  - Weather-triggered suggestions: spot outdoor plans in that timeline
       and check them against an hourly forecast.

Nothing here performs I/O of its own. Sources are passed in (a
``ReminderService``, a Hermes-shaped module, an Artemis-shaped module) and a
forecast is passed in as a plain dict, so every rule can be tested with
fakes. A source that is absent or fails contributes a *note* rather than
breaking the whole answer.

## AgendaItem

```python
class AgendaItem
```

Agenda item record.

### AgendaItem.sort_key

```python
sort_key() -> tuple
```

Untimed items first (they're "today, any time"), then by clock.

**Returns**

- `tuple`: Untimed items first (they're "today, any time"), then by clock.

### AgendaItem.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## Agenda

```python
class Agenda
```

Agenda record.

## _day_bounds

```python
_day_bounds(day: date, tz: Any) -> tuple[datetime, datetime]
```

The first moment of a day and of the next.

**Arguments**

- `day` (`date`): The day to use.
- `tz` (`Any`): Time zone to use.

**Returns**

- `tuple[datetime, datetime]`: The first moment of a day and of the next.

## reminder_items

```python
reminder_items(service: ReminderService, day: date, tz: Any, now: datetime) -> tuple[list[AgendaItem], int]
```

Pending Chronos reminders that fall on *day* (every occurrence of a
recurring one). Returns ``(items, skipped_for_holiday)``.

**Arguments**

- `service` (`ReminderService`): Keeps your reminders.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone to use.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `tuple[list[AgendaItem], int]`: In this order: ``items`` and ``skipped``.

## _parse_event_time

```python
_parse_event_time(value: Any, tz: Any) -> tuple[Optional[datetime], bool]
```

Read when an event is, and whether it takes the whole day.

Gives (aware datetime or None, is_all_day).

**Arguments**

- `value` (`Any`): The value to work on.
- `tz` (`Any`): Time zone to use.

**Returns**

- `tuple[Optional[datetime], bool]`: The parsed event time.

## calendar_items

```python
calendar_items(hermes: Any, day: date, tz: Any, today: date) -> tuple[list[AgendaItem], Optional[str]]
```

Calendar events on *day* via a Hermes-shaped module. Returns
``(items, note)``; *note* explains why the calendar contributed nothing.

**Arguments**

- `hermes` (`Any`): The Hermes email and calendar engine.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone to use.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `tuple[list[AgendaItem], Optional[str]]`: Calendar events on *day* via a Hermes-shaped module.

## goal_items

```python
goal_items(artemis: Any, day: date) -> list[AgendaItem]
```

Active Artemis goals due on/before *day* (overdue ones flagged) plus
a heads-up for goals due within a week that are under half done.

**Arguments**

- `artemis` (`Any`): The Artemis habit engine.
- `day` (`date`): The day it is about.

**Returns**

- `list[AgendaItem]`: Active Artemis goals due on/before *day* (overdue ones flagged) plus a
  heads-up for goals due within a week that are under half done.

## build_agenda

```python
build_agenda(service: Optional[ReminderService], day: date, tz: Any, now: datetime, *, hermes: Any=None, artemis: Any=None, blocks: Any=None) -> Agenda
```

Merge every available source for *day*. *service* may be ``None``
(no memory module): calendar events and goals still work.

**Arguments**

- `service` (`Optional[ReminderService]`): *service* may be ``None`` (no memory module): calendar events and
  goals still work.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone to use.
- `now` (`datetime`): Current time (injectable for tests).
- `hermes` (`Any`): The Hermes email and calendar engine. Optional.
- `artemis` (`Any`): The Artemis habit engine. Optional.
- `blocks` (`Any`): Chronos's time blocks (modules/chronos/blocks.py). Optional.

**Returns**

- `Agenda`: The ``Agenda``.

## day_label

```python
day_label(day: date, today: date) -> str
```

Name a day as "today", "tomorrow" or by its date.

**Arguments**

- `day` (`date`): The day to use.
- `today` (`date`): Today's date (injectable for tests).

**Returns**

- `str`: A day as "today", "tomorrow" or by its date.

## format_agenda

```python
format_agenda(agenda: Agenda, today: date, tz: Any, *, spoken_limit: int=8) -> str
```

Write a day as sentences.

**Arguments**

- `agenda` (`Agenda`): The day to write out.
- `today` (`date`): Today's date (injectable for tests).
- `tz` (`Any`): Time zone to use.
- `spoken_limit` (`int`): How many to read out. Defaults to ``8``.

**Returns**

- `str`: The formatted agenda.

## _format_item

```python
_format_item(item: AgendaItem, tz: Any) -> str
```

Write one entry of the day.

**Arguments**

- `item` (`AgendaItem`): The item to work on.
- `tz` (`Any`): Time zone to use.

**Returns**

- `str`: The formatted item.

## is_outdoor

```python
is_outdoor(text: str) -> bool
```

Return whether outdoor.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if outdoor, otherwise False.

## WeatherConcern

```python
class WeatherConcern
```

Weather concern record.

### WeatherConcern.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## _hourly_slots

```python
_hourly_slots(forecast: dict[str, Any], tz: Any) -> list[tuple[datetime, int, int]]
```

Forecast dict (Open-Meteo hourly, requested in the user's timezone)
-> [(aware hour start, precipitation probability %, weather code)].

**Arguments**

- `forecast` (`dict[str, Any]`): The weather forecast.
- `tz` (`Any`): Time zone to use.

**Returns**

- `list[tuple[datetime, int, int]]`: The entries, each a ``tuple``.

## rain_outlook

```python
rain_outlook(forecast: dict[str, Any], day: date, tz: Any) -> Optional[tuple[int, str]]
```

Peak rain probability between 08:00 and 20:00 on *day* and the hour it
happens, or ``None`` when the forecast doesn't cover that day.

**Arguments**

- `forecast` (`dict[str, Any]`): The weather forecast.
- `day` (`date`): The day it is about.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[tuple[int, str]]`: Peak rain probability between 08:00 and 20:00 on *day* and the
  hour it happens, or ``None`` when the forecast doesn't cover that day.

## assess_item

```python
assess_item(item: AgendaItem, forecast: dict[str, Any], tz: Any) -> Optional[WeatherConcern]
```

Return a concern if rain/snow/storm is likely while *item* takes place.

**Arguments**

- `item` (`AgendaItem`): The entry.
- `forecast` (`dict[str, Any]`): The weather forecast.
- `tz` (`Any`): Time zone to use.

**Returns**

- `Optional[WeatherConcern]`: A concern if rain/snow/storm is likely while *item* takes place.
  None when there is nothing to give.

## assess_agenda

```python
assess_agenda(items: list[AgendaItem], forecast: dict[str, Any], tz: Any) -> list[WeatherConcern]
```

Find outdoor plans that the weather could spoil.

**Arguments**

- `items` (`list[AgendaItem]`): Items to work on.
- `forecast` (`dict[str, Any]`): The weather forecast.
- `tz` (`Any`): Time zone to use.

**Returns**

- `list[WeatherConcern]`: The entries, each a ``WeatherConcern``.

## format_concerns

```python
format_concerns(concerns: list[WeatherConcern], tz: Any) -> str
```

Say what the weather would spoil.

**Arguments**

- `concerns` (`list[WeatherConcern]`): What the weather would spoil.
- `tz` (`Any`): Time zone to use.

**Returns**

- `str`: The formatted concerns.

## FocusItem

```python
class FocusItem
```

Focus item record.

### FocusItem.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## WeekFocus

```python
class WeekFocus
```

Week focus record.

## _events_in_window

```python
_events_in_window(hermes: Any, tz: Any, today: date, days: int) -> tuple[list[tuple[datetime, Optional[datetime], bool, str]], Optional[str]]
```

Calendar events across the window as ``(start, end, all_day, title)``.

**Arguments**

- `hermes` (`Any`): The Hermes email and calendar engine.
- `tz` (`Any`): Time zone to use.
- `today` (`date`): Today's date (injectable for tests).
- `days` (`int`): Number of days.

**Returns**

- Calendar events across the window as ``(start, end, all_day, title)``.

## _busy_days

```python
_busy_days(events: list, today: date, window_end: date) -> set[date]
```

Days in [today, window_end] too full to count as open: an all-day
event, or timed events adding up to _BUSY_DAY_HOURS or more.

**Arguments**

- `events` (`list`): Events to work on.
- `today` (`date`): Today's date (injectable for tests).
- `window_end` (`date`): The last day to look at.

**Returns**

- `set[date]`: Days in [today, window_end] too full to count as open: an all-day event, or timed
  events adding up to _BUSY_DAY_HOURS or more.

## build_week_focus

```python
build_week_focus(service: Optional[ReminderService], tz: Any, now: datetime, *, hermes: Any=None, artemis: Any=None, days: int=_FOCUS_WINDOW_DAYS, limit: int=_FOCUS_LIMIT) -> WeekFocus
```

Rank what needs attention over the next *days* days. Any source that is
missing or fails just contributes a note; the rest still answer.

**Arguments**

- `service` (`Optional[ReminderService]`): Keeps your reminders.
- `tz` (`Any`): Time zone to use.
- `now` (`datetime`): Current time (injectable for tests).
- `hermes` (`Any`): The Hermes email and calendar engine. Optional.
- `artemis` (`Any`): The Artemis habit engine. Optional.
- `days` (`int`): How many days to look at. Defaults to ``_FOCUS_WINDOW_DAYS``.
- `limit` (`int`): Maximum number of items to return. Defaults to ``_FOCUS_LIMIT``.

**Returns**

- `WeekFocus`: The ``WeekFocus``.

## format_week_focus

```python
format_week_focus(focus: WeekFocus) -> str
```

Say what matters most this week.

**Arguments**

- `focus` (`WeekFocus`): What matters this week.

**Returns**

- `str`: The formatted week focus.
