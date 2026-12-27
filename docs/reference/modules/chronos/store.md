# modules/chronos/store.py

[Source](../../../../modules/chronos/store.py) · [Index](../../README.md)

Chronos's own database: reminders (one-shot, recurring, snoozed, location and
holiday-aware), the days you mark as holidays, and named places for location
reminders. Lives at ``data/chronos/chronos.db``.

These tables used to sit in Mnemosyne's database. :func:`migrate_from` copies
existing rows across once, the first time Chronos opens its own store; the
old tables are left untouched.

The method names match the reminder API ``ReminderService`` and the Chronos
engine already use, so nothing above this layer changed.

## ChronosStore

```python
class ChronosStore
```

SQLite store for reminders, holidays and places.

### ChronosStore.__init__

```python
__init__(db_path: str) -> None
```

Open or create the store.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file (``:memory:`` for tests).

### ChronosStore.close

```python
close() -> None
```

Close the database.

### ChronosStore.add_reminder

```python
add_reminder(text, due_time)
```

Legacy simple insert. Returns the new row id.

**Arguments**

- `text`: The text to work on.
- `due_time`: When the reminder is due.

**Returns**

- The number of the new entry.

### ChronosStore.add_reminder_full

```python
add_reminder_full(text, due_time, *, recurrence=None, tz=None, skip_holidays=False, place_label=None, place_lat=None, place_lon=None, radius_m=None, armed=False, snooze_of=None, snooze_count=0, ics_uid=None) -> int
```

Insert a reminder with the extended (Chronos) attributes.

**Arguments**

- `text`: The text to work on.
- `due_time`: When the reminder is due.
- `recurrence`: The rule for repeating. Optional.
- `tz`: Time zone to use. Optional.
- `skip_holidays` (`bool`): Whether to move on to the next day when it is a holiday. Defaults
  to ``False``.
- `place_label`: The place's name. Optional.
- `place_lat`: How far north the place is. Optional.
- `place_lon`: How far east the place is. Optional.
- `radius_m`: How close you must be, in metres. Optional.
- `armed` (`bool`): Whether it is ready to go off. Defaults to ``False``.
- `snooze_of`: The reminder that was put off. Optional.
- `snooze_count` (`int`): How often it was put off. Defaults to ``0``.
- `ics_uid`: The mark that the calendar gave the entry. Optional.

**Returns**

- `int`: The number of the new entry.

### ChronosStore.get_reminder

```python
get_reminder(reminder_id)
```

Read one reminder.

**Arguments**

- `reminder_id`: Identifier of the reminder.

**Returns**

- One reminder.

### ChronosStore.list_reminders

```python
list_reminders(status='pending')
```

Reminders with the given status (None = every status), soonest
first; location-only reminders (no due time) sort last.

**Arguments**

- `status` (`str`): The state to look for or to set. Defaults to ``'pending'``.

**Returns**

- Reminders with the given status (None = every status), soonest first; location-only
  reminders (no due time) sort last.

### ChronosStore.get_due_reminders

```python
get_due_reminders(now_iso=None)
```

Legacy view for callers that only understand ``(id, text)`` pairs
(the pre-Chronos-scheduler heartbeat path).

Deliberately EXCLUDES recurring and location reminders: a caller
that just speaks the text and marks the row done would silently
destroy a recurring series, so those are left for the Chronos
scheduler (``get_due_reminders_full`` + ``advance_reminder``).

**Arguments**

- `now_iso`: The present time as text. Optional.

**Returns**

- Legacy view for callers that only understand ``(id, text)`` pairs (the
  pre-Chronos-scheduler heartbeat path).

### ChronosStore.get_due_reminders_full

```python
get_due_reminders_full(now_iso=None)
```

Every pending time-based reminder that is due, as full row dicts,
oldest due first.

**Arguments**

- `now_iso`: The present time as text. Optional.

**Returns**

- Every pending time-based reminder that is due, as full row dicts, oldest due first.

### ChronosStore.get_location_reminders

```python
get_location_reminders()
```

Pending reminders triggered by arriving somewhere.

**Returns**

- Pending reminders triggered by arriving somewhere.

### ChronosStore.mark_reminder_done

```python
mark_reminder_done(reminder_id, fired_at=None)
```

Mark a reminder as done.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `fired_at`: When the reminder was given. Optional.

### ChronosStore.claim_reminder

```python
claim_reminder(reminder_id, fired_at, *, missed=False)
```

Atomically move a *pending* one-shot reminder to 'done'.

Returns True only for the caller that actually flipped it, so two
concurrent schedulers (Chronos's thread and the heartbeat) can never
both speak the same reminder.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `fired_at`: When the reminder was given.
- `missed` (`bool`): Whether it came too late. Defaults to ``False``.

**Returns**

- How many entries were changed.

### ChronosStore.advance_reminder

```python
advance_reminder(reminder_id, expected_due, new_due, new_recurrence, fired_at, *, skipped=0, fired=True, missed=False)
```

Move a recurring reminder to its next occurrence (compare-and-swap on
the due time it was read with, so it can't double-advance).

``new_due=None`` ends the series (status -> 'done'). ``fired=False``
is used when an occurrence was skipped (holiday) rather than spoken,
so ``fired_at`` is left as it was.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `expected_due`: When it was due; the change is only made when that is still so.
- `new_due`: When it is due next.
- `new_recurrence`: The rule from now on.
- `fired_at`: ``fired=False`` is used when an occurrence was skipped (holiday) rather than spoken, so
  ``fired_at`` is left as it was.
- `skipped` (`int`): Whether it was passed over instead of given. Defaults to ``0``.
- `fired` (`bool`): Whether the reminder was really given. Defaults to ``True``.
- `missed` (`bool`): Whether it came too late. Defaults to ``False``.

**Returns**

- How many entries were changed.

### ChronosStore.reschedule_reminder

```python
reschedule_reminder(reminder_id, due_time, *, skipped=0)
```

Set a new due time on a pending reminder (snooze / holiday roll).

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `due_time`: When the reminder is due.
- `skipped` (`int`): Whether it was passed over instead of given. Defaults to ``0``.

**Returns**

- How many entries were changed.

### ChronosStore.set_reminder_status

```python
set_reminder_status(reminder_id, status)
```

Change a reminder's state.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `status`: The state to look for or to set.

**Returns**

- How many entries were changed.

### ChronosStore.set_reminder_armed

```python
set_reminder_armed(reminder_id, armed=True)
```

Note whether a reminder is waiting for its time.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `armed` (`bool`): Whether it is ready to go off. Defaults to ``True``.

### ChronosStore.claim_location_reminder

```python
claim_location_reminder(reminder_id, fired_at)
```

Atomically fire an armed, pending location reminder.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `fired_at`: When the reminder was given.

**Returns**

- How many entries were changed.

### ChronosStore.most_recent_fired_reminder

```python
most_recent_fired_reminder(since_iso=None)
```

The reminder that fired most recently (optionally not before
*since_iso*) - what "snooze it" refers to.

**Arguments**

- `since_iso`: Only from this time on, as text. Optional.

**Returns**

- The reminder that fired most recently (optionally not before *since_iso*) - what "snooze
  it" refers to.

### ChronosStore.find_reminders_by_text

```python
find_reminders_by_text(needle, status='pending')
```

Find reminders by their words.

**Arguments**

- `needle`: The words to look for.
- `status` (`str`): The state to look for or to set. Defaults to ``'pending'``.

**Returns**

- The value of ``[dict(r) for r in cur.fetchall()]``.

### ChronosStore.find_reminder_by_ics_uid

```python
find_reminder_by_ics_uid(uid)
```

Find the reminder that came from a calendar entry.

**Arguments**

- `uid`: The mark that the calendar gave the entry.

**Returns**

- The reminder that came from a calendar entry.

### ChronosStore.reminder_exists

```python
reminder_exists(text, due_time)
```

True if a *pending* reminder with this text and the same instant exists.

**Arguments**

- `text`: The text to work on.
- `due_time`: When the reminder is due.

**Returns**

- True if a *pending* reminder with this text and the same instant exists.

### ChronosStore.add_holiday

```python
add_holiday(day_iso, label=None)
```

Returns True if newly added, False if it was already marked (the
label is refreshed either way).

**Arguments**

- `day_iso`: The day as ``YYYY-MM-DD``.
- `label`: Label text. Optional.

**Returns**

- True if newly added, False if it was already marked (the label is refreshed either way).

### ChronosStore.remove_holiday

```python
remove_holiday(day_iso)
```

Remove a holiday of yours.

**Arguments**

- `day_iso`: The day as ``YYYY-MM-DD``.

**Returns**

- How many entries were changed.

### ChronosStore.list_holidays

```python
list_holidays(from_day=None)
```

Your own holidays, perhaps only the coming ones.

**Arguments**

- `from_day`: Only from this day on. Optional.

**Returns**

- Your own holidays, perhaps only the coming ones.

### ChronosStore.get_holiday

```python
get_holiday(day_iso)
```

The user's label for *day_iso* ("" if marked without one), or
None if it isn't marked.

**Arguments**

- `day_iso`: The day as ``YYYY-MM-DD``.

**Returns**

- The user's label for *day_iso* ("" if marked without one), or None if it isn't marked.

### ChronosStore.set_place

```python
set_place(label, lat, lon)
```

Save a place with its coordinates.

**Arguments**

- `label`: Label text.
- `lat`: Latitude in degrees.
- `lon`: Longitude in degrees.

### ChronosStore.get_place

```python
get_place(label)
```

Read a place you saved.

**Arguments**

- `label`: Label text.

**Returns**

- A place you saved.

### ChronosStore.list_places

```python
list_places()
```

The places you saved.

**Returns**

- The places you saved.

## migrate_from

```python
migrate_from(old_db: str, store: ChronosStore) -> int
```

Copy reminders, holidays and places from an older database, once.

Rows are copied only when the store is empty (no reminders, holidays or
places), so calling this on every start is safe.

**Arguments**

- `old_db` (`str`): Database that may hold the old tables (Mnemosyne's).
- `store` (`ChronosStore`): Chronos's store.

**Returns**

- `int`: Number of rows copied.
