# modules/chronos/reminders.py

[Source](../../../../modules/chronos/reminders.py) · [Index](../../README.md)

ReminderService: the scheduling brain behind Chronos reminders.

Everything that needs to *decide* something about a stored reminder lives
here, so ``ChronosEngine`` stays a thin intent router and the rules can be
tested with a fake clock and an in-memory database:

  - firing recurring reminders and advancing them to the next slot
  - location-triggered reminders (arm when away, fire on arrival)
  - snooze (postpone a waiting reminder, or re-arm one that fired)
  - per-reminder timezone (every wall-clock calculation uses the
             reminder's own zone, not the global one)
  - holiday-aware scheduling (user-marked days, optionally public
             holidays): skip a recurring occurrence, or roll a one-shot to
             the next non-holiday day
  - missed-reminder handling: anything overdue by more than a grace
             period is fired *once*, flagged as missed, and announced as a
             single digest instead of being silently dropped
  - ICS export / import glue around ``chronos.ics``

The service talks to a ``MnemosyneDB``-shaped store (see
``modules/mnemosyne/db.py``); it never touches SQL itself. It performs no
speaking or printing - ``tick()`` and ``on_location()`` *return* what fired
and the caller decides how to announce it.

## parse_iso

```python
parse_iso(value: Any, default_tz: Any=timezone.utc) -> Optional[datetime]
```

Parse a stored ISO timestamp into an aware datetime (naive values are
read in *default_tz*). Returns ``None`` for empty/garbage input.

**Arguments**

- `value` (`Any`): The value to work on.
- `default_tz` (`Any`): The time zone of times that name none. Defaults to ``timezone.utc``.

**Returns**

- `Optional[datetime]`: The parsed iso.

## to_iso

```python
to_iso(dt: datetime) -> str
```

ISO string with whole-second precision (what the store compares on).

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: ISO string with whole-second precision (what the store compares on).

## haversine_m

```python
haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float
```

Great-circle distance in metres.

**Arguments**

- `lat1` (`float`): How far north the first place is.
- `lon1` (`float`): How far east the first place is.
- `lat2` (`float`): How far north the second place is.
- `lon2` (`float`): How far east the second place is.

**Returns**

- `float`: The number.

## describe_when

```python
describe_when(dt: Optional[datetime], tz: Any, now: datetime) -> str
```

'today at 9:00 AM', 'tomorrow at 7:00 AM', 'Friday at 6:00 PM',
'Monday, October 12 at 9:00 AM'.

**Arguments**

- `dt` (`Optional[datetime]`): The time.
- `tz` (`Any`): Time zone to use.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `str`: The text.

## Fired

```python
class Fired
```

One reminder occurrence that the scheduler just claimed.

### Fired.to_dict

```python
to_dict() -> dict[str, Any]
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict[str, Any]`: The fields by name.

## ImportResult

```python
class ImportResult
```

Import result record.

## ReminderService

```python
class ReminderService
```

Parameters
----------
store:
    A ``MnemosyneDB``-shaped object (``add_reminder_full``,
    ``get_due_reminders_full``, ``claim_reminder`` ...).
default_tz:
    tzinfo used for reminders that carry no timezone of their own.
clock:
    Zero-arg callable returning the current aware datetime. Tests inject
    a fake; production uses UTC now.
public_holiday_lookup:
    Optional ``callable(iso_date) -> Optional[str]`` returning a holiday
    name. When given, public holidays count as holidays for reminders
    flagged ``skip_holidays`` (user-marked days always count).

### ReminderService.__init__

```python
__init__(store: Any, default_tz: Any=timezone.utc, *, clock: Optional[Callable[[], datetime]]=None, public_holiday_lookup: Optional[Callable[[str], Optional[str]]]=None, missed_grace: timedelta=MISSED_GRACE, default_snooze: timedelta=DEFAULT_SNOOZE) -> None
```

Initialise the ``ReminderService``.

**Arguments**

- `store` (`Any`): A ``MnemosyneDB``-shaped object (``add_reminder_full``, ``get_due_reminders_full``,
  ``claim_reminder`` ...).
- `default_tz` (`Any`): Tzinfo used for reminders that carry no timezone of their own. Defaults to
  ``timezone.utc``.
- `clock` (`Optional[Callable[[], datetime]]`): Zero-arg callable returning the current aware datetime.
  Tests inject a fake; production uses UTC now. Optional.
- `public_holiday_lookup` (`Optional[Callable[[str], Optional[str]]]`): Optional ``callable(iso_date) ->
  Optional[str]`` returning a holiday name. When given, public holidays count as holidays for
  reminders flagged ``skip_holidays`` (user-marked days always count).
- `missed_grace` (`timedelta`): How late a reminder may still be given. Defaults to
  ``MISSED_GRACE``.
- `default_snooze` (`timedelta`): How long a reminder is put off when you don't say it.
  Defaults to ``DEFAULT_SNOOZE``.

### ReminderService.now

```python
now() -> datetime
```

The present time.

**Returns**

- `datetime`: The present time.

### ReminderService.zone_for

```python
zone_for(row: dict[str, Any]) -> Any
```

The time zone of a reminder.

**Arguments**

- `row` (`dict[str, Any]`): Database row.

**Returns**

- `Any`: The time zone of a reminder.

### ReminderService.tz_name_for

```python
tz_name_for(row: dict[str, Any]) -> str
```

The name of a reminder's time zone.

**Arguments**

- `row` (`dict[str, Any]`): Database row.

**Returns**

- `str`: The name of a reminder's time zone.

### ReminderService._due_of

```python
_due_of(row: dict[str, Any]) -> Optional[datetime]
```

When a reminder is due.

**Arguments**

- `row` (`dict[str, Any]`): Database row.

**Returns**

- `Optional[datetime]`: When a reminder is due.

### ReminderService._rule_of

```python
_rule_of(row: dict[str, Any]) -> Optional[Recurrence]
```

How a reminder repeats; None when it happens once.

**Arguments**

- `row` (`dict[str, Any]`): Database row.

**Returns**

- `Optional[Recurrence]`: How a reminder repeats; None when it happens once.

### ReminderService.holiday_label

```python
holiday_label(day: date) -> Optional[str]
```

Why *day* counts as a holiday (a user label or public-holiday
name), or ``None`` if it doesn't.

**Arguments**

- `day` (`date`): The day it is about.

**Returns**

- `Optional[str]`: Why *day* counts as a holiday (a user label or public-holiday name), or
  ``None`` if it doesn't.

### ReminderService.next_non_holiday

```python
next_non_holiday(due: datetime, tz: Any) -> tuple[datetime, int]
```

Roll *due* forward whole days (same wall-clock time) until it is
not a holiday. Returns ``(new_due, days_rolled)``.

**Arguments**

- `due` (`datetime`): When it is due.
- `tz` (`Any`): Time zone to use.

**Returns**

- `tuple[datetime, int]`: The values, in a fixed order: ``datetime``, ``int``.

### ReminderService.create

```python
create(text: str, due: Optional[datetime], *, tz_name: Optional[str]=None, rule: Optional[Recurrence]=None, skip_holidays: bool=False, place: Optional[dict[str, Any]]=None, ics_uid: Optional[str]=None, snooze_of: Optional[int]=None, snooze_count: int=0) -> int
```

Persist a reminder. *place* is ``{label, lat, lon, radius_m, armed}``
for a location reminder (which has no *due*).

**Arguments**

- `text` (`str`): The text to work on.
- `due` (`Optional[datetime]`): *place* is ``{label, lat, lon, radius_m, armed}`` for a location
  reminder (which has no *due*).
- `tz_name` (`Optional[str]`): The name of the time zone, such as ``Asia/Kolkata``. Optional.
- `rule` (`Optional[Recurrence]`): The rule to apply. Optional.
- `skip_holidays` (`bool`): Whether to move on to the next day when it is a holiday. Defaults
  to ``False``.
- `place` (`Optional[dict[str, Any]]`): *place* is ``{label, lat, lon, radius_m, armed}`` for a location
  reminder (which has no *due*). Optional.
- `ics_uid` (`Optional[str]`): The mark that the calendar gave the entry. Optional.
- `snooze_of` (`Optional[int]`): The reminder that was put off. Optional.
- `snooze_count` (`int`): How often it was put off. Defaults to ``0``.

**Returns**

- `int`: The number.

### ReminderService.tick

```python
tick(now: Optional[datetime]=None) -> list[Fired]
```

Fire every due time-based reminder exactly once and return them.

Safe to call from several threads/processes: each reminder is claimed
with a compare-and-swap in the store, and only the caller that wins
the claim gets it back.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[Fired]`: The entries, each a ``Fired``.

### ReminderService._process_due

```python
_process_due(row: dict[str, Any], now: datetime) -> Optional[Fired]
```

Handle a due reminder: announce it, skip it on a holiday, or move it to its next time.

**Arguments**

- `row` (`dict[str, Any]`): Database row.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[Fired]`: The ``Fired``. None when there is nothing to give.

### ReminderService._skip_for_holiday

```python
_skip_for_holiday(row: dict[str, Any], due: datetime, tz: Any, rule: Optional[Recurrence], now: datetime) -> None
```

Move a reminder past a holiday.

**Arguments**

- `row` (`dict[str, Any]`): Database row.
- `due` (`datetime`): When it is due.
- `tz` (`Any`): Time zone to use.
- `rule` (`Optional[Recurrence]`): The rule to apply.
- `now` (`datetime`): Current time (injectable for tests).

### ReminderService.arm_if_outside

```python
arm_if_outside(reminder_id: int, lat: float, lon: float) -> bool
```

Arm a freshly created location reminder if the device is already
away from the place (otherwise it must first leave, then return).

**Arguments**

- `reminder_id` (`int`): Identifier of the reminder.
- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.

**Returns**

- `bool`: True for yes, False for no.

### ReminderService.on_location

```python
on_location(lat: float, lon: float, now: Optional[datetime]=None) -> list[Fired]
```

Feed a device position in. Arms location reminders while the
device is away and fires them when it comes within their radius.

**Arguments**

- `lat` (`float`): Latitude in degrees.
- `lon` (`float`): Longitude in degrees.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[Fired]`: The entries, each a ``Fired``.

### ReminderService.snooze

```python
snooze(*, reminder_id: Optional[int]=None, text_hint: Optional[str]=None, duration: Optional[timedelta]=None, now: Optional[datetime]=None) -> dict[str, Any]
```

Snooze a reminder.

* A reminder that already fired (the usual "snooze it"): a one-shot
  copy is scheduled *duration* from now, linked back to the original
  via ``snooze_of`` so a recurring series is left untouched.
* A reminder that is still waiting: its due time is pushed back.

Returns ``{"ok": bool, ...}``; on failure ``reason`` is one of
``none`` (nothing to snooze), ``cancelled``, ``location``.

**Arguments**

- `reminder_id` (`Optional[int]`): Identifier of the reminder. Optional.
- `text_hint` (`Optional[str]`): Words from the reminder. Optional.
- `duration` (`Optional[timedelta]`): For how long. Optional.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``ok``, ``mode``, ``id``, ``text``, ``due``, ``tz``,
  ``duration`` and ``snooze_count``.

### ReminderService._is_fired_instance

```python
_is_fired_instance(row: dict[str, Any], since: datetime) -> bool
```

Return whether fired instance.

**Arguments**

- `row` (`dict[str, Any]`): Database row.
- `since` (`datetime`): The present time.

**Returns**

- `bool`: True if fired instance, otherwise False.

### ReminderService.list_pending

```python
list_pending() -> list[dict[str, Any]]
```

The open reminders.

**Returns**

- `list[dict[str, Any]]`: The open reminders.

### ReminderService.recently_missed

```python
recently_missed(days: int=7, now: Optional[datetime]=None) -> list[dict[str, Any]]
```

Reminders that came due while Hestia was off.

**Arguments**

- `days` (`int`): Number of days. Defaults to ``7``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[dict[str, Any]]`: Reminders that came due while Hestia was off.

### ReminderService.find_pending

```python
find_pending(text_hint: str) -> list[dict[str, Any]]
```

Find open reminders by their words.

**Arguments**

- `text_hint` (`str`): Words from the reminder.

**Returns**

- `list[dict[str, Any]]`: Open reminders by their words.

### ReminderService.cancel

```python
cancel(reminder_id: int) -> bool
```

Cancel a reminder.

**Arguments**

- `reminder_id` (`int`): Identifier of the reminder.

**Returns**

- `bool`: True if that was done, otherwise False.

### ReminderService.describe_row

```python
describe_row(row: dict[str, Any], now: Optional[datetime]=None) -> str
```

One line for a reminder, suitable for speech.

**Arguments**

- `row` (`dict[str, Any]`): Database row.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `str`: The text.

### ReminderService.format_fired

```python
format_fired(fired: list[Fired], now: Optional[datetime]=None) -> list[str]
```

Turn fired reminders into spoken lines. On-time ones are announced
individually; all missed ones are folded into a single digest.

**Arguments**

- `fired` (`list[Fired]`): The reminders that are due now.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[str]`: The formatted fired.

### ReminderService.export_ics

```python
export_ics(now: Optional[datetime]=None) -> tuple[str, int, list[str]]
```

Serialise pending reminders. Returns ``(ics_text, exported, notes)``;
*notes* explain anything that could not be represented.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `tuple[str, int, list[str]]`: The values, in a fixed order: ``str``, ``int``,
  ``list[str]``.

### ReminderService.import_ics

```python
import_ics(text: str, now: Optional[datetime]=None) -> ImportResult
```

Import VEVENT/VTODO items as reminders (see ``chronos.ics``).

**Arguments**

- `text` (`str`): The text to work on.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `ImportResult`: The ``ImportResult``.

### ReminderService._import_item

```python
_import_item(it: 'ics_mod.ParsedItem', now: datetime, result: ImportResult) -> None
```

Take over one entry of a calendar file.

**Arguments**

- `it` (`'ics_mod.ParsedItem'`): The entry of the calendar.
- `now` (`datetime`): Current time (injectable for tests).
- `result` (`ImportResult`): Result to inspect.
