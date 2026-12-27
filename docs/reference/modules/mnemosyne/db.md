# modules/mnemosyne/db.py

[Source](../../../../modules/mnemosyne/db.py) · [Index](../../README.md)

SQLite3 wrapper for Mnemosyne database. Thread-safe, no ORM, uses only standard library.

## MnemosyneDB

```python
class MnemosyneDB
```

Mnemosyne DB.

### MnemosyneDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``MnemosyneDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### MnemosyneDB.push_interaction

```python
push_interaction(user_text, hestia_response, intent, source_device='hestia') -> int
```

Save what you said and what Hestia answered.

**Arguments**

- `user_text`: What you said.
- `hestia_response`: What Hestia answered.
- `intent`: Intent name.
- `source_device` (`str`): The device you spoke to. Defaults to ``'hestia'``.

**Returns**

- `int`: The number of the new entry.

### MnemosyneDB.get_unsummarised

```python
get_unsummarised(limit: int=50) -> list[dict]
```

Conversations that aren't part of a summary yet.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: Conversations that aren't part of a summary yet.

### MnemosyneDB.mark_summarised

```python
mark_summarised(ids: list[int]) -> None
```

Mark conversations as summed up.

**Arguments**

- `ids` (`list[int]`): The marks of the entries.

### MnemosyneDB.set_fact

```python
set_fact(key, value, source='user', confidence=1.0) -> None
```

Save a fact, or replace the one with this name.

**Arguments**

- `key`: Lookup key.
- `value`: The value to work on.
- `source` (`str`): Where the data came from. Defaults to ``'user'``.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``1.0``.

### MnemosyneDB.get_fact

```python
get_fact(key) -> Optional[str]
```

Read a fact.

**Arguments**

- `key`: Lookup key.

**Returns**

- `Optional[str]`: A fact.

### MnemosyneDB.get_fact_row

```python
get_fact_row(key) -> Optional[dict]
```

Full metadata for one fact (value/source/confidence/created_at/...), not just its value.

**Arguments**

- `key`: Lookup key.

**Returns**

- `Optional[dict]`: Full metadata for one fact (value/source/confidence/created_at/...), not
  just its value.

### MnemosyneDB.get_all_facts

```python
get_all_facts(limit: int=100, offset: int=0) -> list[dict]
```

The facts, page by page.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.
- `offset` (`int`): How many to skip. Defaults to ``0``.

**Returns**

- `list[dict]`: The facts, page by page.

### MnemosyneDB._like

```python
_like(term: str) -> str
```

LIKE pattern for a literal substring (escapes % and _).

**Arguments**

- `term` (`str`): The word to look for.

**Returns**

- `str`: LIKE pattern for a literal substring (escapes % and _).

### MnemosyneDB.search_facts

```python
search_facts(term: str, limit: int=20) -> list[dict]
```

Facts whose key or value contains *term* (case-insensitive).

**Arguments**

- `term` (`str`): The word to look for.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: Facts whose key or value contains *term* (case-insensitive).

### MnemosyneDB.search_interactions

```python
search_interactions(term: str, limit: int=20) -> list[dict]
```

Past exchanges (notes included) whose text contains *term*, newest first.

**Arguments**

- `term` (`str`): The word to look for.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: Past exchanges (notes included) whose text contains *term*, newest first.

### MnemosyneDB.delete_fact

```python
delete_fact(key) -> None
```

Delete a fact.

**Arguments**

- `key`: Lookup key.

### MnemosyneDB.touch_fact

```python
touch_fact(key: str) -> None
```

Record that *key* was just referenced/recalled: bump its access
count, refresh last_accessed, and clear any stale flag — being
recalled is direct evidence the fact is still relevant, which is
exactly the signal the decay job (get_stale_facts) needs to not
re-flag it next run.

**Arguments**

- `key` (`str`): Lookup key.

### MnemosyneDB.get_stale_facts

```python
get_stale_facts(cutoff_iso: str) -> list[dict]
```

Facts last accessed before *cutoff_iso* and not already flagged stale.

**Arguments**

- `cutoff_iso` (`str`): Only what is on the right side of this time.

**Returns**

- `list[dict]`: Facts last accessed before *cutoff_iso* and not already flagged stale.

### MnemosyneDB.flag_stale

```python
flag_stale(keys: list[str]) -> int
```

Mark the given fact keys stale=1. Returns the number updated.

**Arguments**

- `keys` (`list[str]`): The names of the details to try, in this order.

**Returns**

- `int`: How many entries were changed.

### MnemosyneDB.get_flagged_stale_facts

```python
get_flagged_stale_facts(limit: int=50) -> list[dict]
```

Facts that haven't been used for long and may be outdated.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: Facts that haven't been used for long and may be outdated.

### MnemosyneDB.set_fact_importance

```python
set_fact_importance(key: str, importance: float) -> bool
```

Set an explicit importance weight (0..1). Returns False if the key doesn't exist.

**Arguments**

- `key` (`str`): Lookup key.
- `importance` (`float`): How important it is.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### MnemosyneDB.get_facts_for_scoring

```python
get_facts_for_scoring(limit: int=200) -> list[dict]
```

A candidate pool for importance-based ranking: every field
`MnemosyneEngine._score_fact` needs, capped at *limit* rows so the
Python-side scoring pass (see engine.py — deliberately NOT done
as a giant SQL expression, for testability and tunability) stays
cheap even with a large fact table.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``200``.

**Returns**

- `list[dict]`: A candidate pool for importance-based ranking: every field
  `MnemosyneEngine._score_fact` needs, capped at *limit* rows so the Python-side
  scoring pass (see engine.py — deliberately NOT done as a giant SQL expression, for
  testability and tunability) stays cheap even with a large fact table.

### MnemosyneDB.search_fact_keys

```python
search_fact_keys(pattern: str) -> list[str]
```

Keys matching *pattern* as a SQL LIKE substring (case-insensitive
by SQLite's default LIKE collation for ASCII). Used by "forget
everything about X" to find candidate keys before deleting.

**Arguments**

- `pattern` (`str`): A part of the name to look for.

**Returns**

- `list[str]`: Keys matching *pattern* as a SQL LIKE substring (case-insensitive by SQLite's
  default LIKE collation for ASCII).

### MnemosyneDB.delete_facts

```python
delete_facts(keys: list[str]) -> int
```

Delete multiple fact rows by key. Returns the number actually deleted.

**Arguments**

- `keys` (`list[str]`): The names of the details to try, in this order.

**Returns**

- `int`: How many entries were changed.

### MnemosyneDB.get_interactions_on_date

```python
get_interactions_on_date(date_str: str) -> list[dict]
```

Interactions whose pushed_at falls on the calendar date *date_str*
(YYYY-MM-DD), independent of what timezone pushed_at was recorded
in relative to the caller's — the comparison is a plain string
prefix match against the ISO timestamp, matching how pushed_at is
actually stored (CURRENT_TIMESTAMP, UTC, ISO-ish).

**Arguments**

- `date_str` (`str`): The day as you said it.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### MnemosyneDB.get_facts_created_on_date

```python
get_facts_created_on_date(date_str: str) -> list[dict]
```

What was learned on a day.

**Arguments**

- `date_str` (`str`): The day as you said it.

**Returns**

- `list[dict]`: What was learned on a day.

### MnemosyneDB.get_interactions_between

```python
get_interactions_between(start_utc: str, end_utc: str) -> list[dict]
```

start_utc <= pushed_at < end_utc ('YYYY-MM-DD HH:MM:SS' UTC); handles ranges and local days that straddle UTC midnight.

**Arguments**

- `start_utc` (`str`): The start of the time, in UTC.
- `end_utc` (`str`): The end of the time, in UTC.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### MnemosyneDB.get_facts_created_between

```python
get_facts_created_between(start_utc: str, end_utc: str) -> list[dict]
```

What was learned in a period.

**Arguments**

- `start_utc` (`str`): The start of the time, in UTC.
- `end_utc` (`str`): The end of the time, in UTC.

**Returns**

- `list[dict]`: What was learned in a period.

### MnemosyneDB.get_latest_summary_time

```python
get_latest_summary_time(topic: str) -> Optional[str]
```

created_at of the newest summary with this exact topic, or None.

**Arguments**

- `topic` (`str`): The subject.

**Returns**

- `Optional[str]`: The text.

### MnemosyneDB.get_oldest_summary_time

```python
get_oldest_summary_time() -> Optional[str]
```

When the first summary was written.

**Returns**

- `Optional[str]`: When the first summary was written.

### MnemosyneDB.get_summaries_since

```python
get_summaries_since(since: str, exclude_topics: tuple=()) -> list[dict]
```

Summaries created at/after *since*, oldest first, minus the given (digest) topics.

**Arguments**

- `since` (`str`): Only from this time on.
- `exclude_topics` (`tuple`): What to leave out. Defaults to ``()``.

**Returns**

- `list[dict]`: Summaries created at/after *since*, oldest first, minus the given (digest)
  topics.

### MnemosyneDB.count_stale_facts

```python
count_stale_facts() -> int
```

Count the facts that may be outdated.

**Returns**

- `int`: The computed stale facts.

### MnemosyneDB.clear_stale

```python
clear_stale(keys: Optional[list]=None) -> int
```

Un-flag stale facts (all if *keys* is None). Also resets last_accessed:
"keep" means the fact is still wanted, so the decay job must not
re-flag it on its very next run.

**Arguments**

- `keys` (`Optional[list]`): The names of the details to try, in this order. Optional.

**Returns**

- `int`: How many entries were changed.

### MnemosyneDB.add_summary

```python
add_summary(period_start, period_end, content, topic, interaction_count) -> int
```

Save the summary of a period.

**Arguments**

- `period_start`: When the time begins.
- `period_end`: When the time ends.
- `content`: Content to work on.
- `topic`: The subject.
- `interaction_count`: How many exchanges were summed up.

**Returns**

- `int`: The number of the new entry.

### MnemosyneDB.get_recent_summaries

```python
get_recent_summaries(n: int=10) -> list[dict]
```

The latest summaries.

**Arguments**

- `n` (`int`): How many items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The latest summaries.

### MnemosyneDB.add_goal

```python
add_goal(text, due_date=None) -> int
```

Save a goal.

**Arguments**

- `text`: The text to work on.
- `due_date`: The day by which it should be done. Optional.

**Returns**

- `int`: The number of the new entry.

### MnemosyneDB.get_goals

```python
get_goals(status='active') -> list[dict]
```

The goals in a certain state.

**Arguments**

- `status` (`str`): The state to look for or to set. Defaults to ``'active'``.

**Returns**

- `list[dict]`: The goals in a certain state.

### MnemosyneDB.complete_goal

```python
complete_goal(goal_id: int) -> None
```

Mark a goal as reached.

**Arguments**

- `goal_id` (`int`): Identifier of the goal.

### MnemosyneDB.cancel_goal

```python
cancel_goal(goal_id: int) -> None
```

Mark a goal as given up.

**Arguments**

- `goal_id` (`int`): Identifier of the goal.

### MnemosyneDB.add_semantic_ref

```python
add_semantic_ref(table_name, row_id, chroma_id, embedding_type) -> None
```

Note which vector belongs to which record.

**Arguments**

- `table_name`: The name of the table.
- `row_id`: Identifier of the row.
- `chroma_id`: Identifier of the chroma.
- `embedding_type`: Which kind of search entry it is.

### MnemosyneDB.get_chroma_id

```python
get_chroma_id(table_name, row_id, embedding_type) -> Optional[str]
```

Find the vector of a record.

**Arguments**

- `table_name`: The name of the table.
- `row_id`: Identifier of the row.
- `embedding_type`: Which kind of search entry it is.

**Returns**

- `Optional[str]`: The vector of a record.

### MnemosyneDB.get_recent_interactions

```python
get_recent_interactions(limit: int=5)
```

The latest exchanges, the oldest first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- The latest exchanges, the oldest first.

### MnemosyneDB.get_interactions_since

```python
get_interactions_since(since: str, limit: int=1000) -> list[dict]
```

Return up to `limit` interactions with pushed_at > since, oldest
first. Unlike filtering a fixed-size `get_recent_interactions()`
fetch client-side, this queries directly so a caller
can page through it (by repeatedly calling with the last-seen
pushed_at) without silently skipping rows when is
larger than any single fetch.

**Arguments**

- `since` (`str`): Only from this time on.
- `limit` (`int`): Maximum number of items to return. Defaults to ``1000``.

**Returns**

- `list[dict]`: Up to `limit` interactions with pushed_at > since, oldest first.

### MnemosyneDB.get_recent_interactions_excluding

```python
get_recent_interactions_excluding(limit: int, exclude_intents: list[str]) -> list[dict]
```

The latest exchanges without certain intents, the oldest first.

**Arguments**

- `limit` (`int`): Maximum number of items to return.
- `exclude_intents` (`list[str]`): What to leave out.

**Returns**

- `list[dict]`: The latest exchanges without certain intents, the oldest first.

### MnemosyneDB.get_interactions_in_window

```python
get_interactions_in_window(start_utc: str, end_utc: str, exclude_intents: list[str], limit: int=20) -> list[dict]
```

Interactions with start_utc <= pushed_at < end_utc ("YYYY-MM-DD HH:MM:SS", UTC).

**Arguments**

- `start_utc` (`str`): The start of the time, in UTC.
- `end_utc` (`str`): The end of the time, in UTC.
- `exclude_intents` (`list[str]`): What to leave out.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: Interactions with start_utc <= pushed_at < end_utc ("YYYY-MM-DD HH:MM:SS",
  UTC).

### MnemosyneDB.get_by_intent

```python
get_by_intent(intent: str, limit: int=10)
```

The latest exchanges about one kind of request.

**Arguments**

- `intent` (`str`): Intent name.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- The latest exchanges about one kind of request.

### MnemosyneDB.delete_by_intent

```python
delete_by_intent(intent: str) -> int
```

Delete all interaction_log rows with the given intent. Returns rows deleted.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `int`: How many entries were changed.

### MnemosyneDB.get_notes_with_ids

```python
get_notes_with_ids(limit: int=500) -> list[dict]
```

Saved notes with their row ids, newest first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``500``.

**Returns**

- `list[dict]`: ``id``, ``query`` and ``response`` for each note.

### MnemosyneDB.delete_notes_by_id

```python
delete_notes_by_id(ids: list[int]) -> int
```

Delete particular notes. Rows that aren't notes are never touched.

**Arguments**

- `ids` (`list[int]`): The notes' row ids.

**Returns**

- `int`: How many were deleted.

### MnemosyneDB.get_top_facts

```python
get_top_facts(limit: int=5)
```

The facts that matter most.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- The facts that matter most.

### MnemosyneDB.get_interaction_stats

```python
get_interaction_stats() -> dict
```

Count the exchanges and the kinds of requests.

**Returns**

- `dict`: A dictionary with ``total``, ``notes`` and ``unique_intents``.

### MnemosyneDB.get_memory_stats

```python
get_memory_stats() -> dict
```

Facts / active goals / summaries counts, queried under the DB lock.

**Returns**

- `dict`: A dictionary with ``facts``, ``stale_facts``, ``goals``, ``summaries`` and
  ``interactions``.

### MnemosyneDB.get_db_size_bytes

```python
get_db_size_bytes() -> int
```

Total on-disk size of the SQLite database, including the WAL and
shared-memory sidecar files (`-wal`/`-shm`) — this connection runs
in WAL mode (see __init__), so recently-written data can live in
those files rather than the main `.db` file until the next
checkpoint. Reporting only the main file's size would understate
actual disk usage right after a burst of writes.

**Returns**

- `int`: The number.

### MnemosyneDB.add_reminder

```python
add_reminder(text, due_time)
```

Legacy simple insert. Returns the new row id.

**Arguments**

- `text`: The text to work on.
- `due_time`: When the reminder is due.

**Returns**

- The number of the new entry.

### MnemosyneDB.add_reminder_full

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

### MnemosyneDB.get_reminder

```python
get_reminder(reminder_id)
```

Read one reminder.

**Arguments**

- `reminder_id`: Identifier of the reminder.

**Returns**

- One reminder.

### MnemosyneDB.list_reminders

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

### MnemosyneDB.get_due_reminders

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

### MnemosyneDB.get_due_reminders_full

```python
get_due_reminders_full(now_iso=None)
```

Every pending time-based reminder that is due, as full row dicts,
oldest due first.

**Arguments**

- `now_iso`: The present time as text. Optional.

**Returns**

- Every pending time-based reminder that is due, as full row dicts, oldest due first.

### MnemosyneDB.get_location_reminders

```python
get_location_reminders()
```

Pending reminders triggered by arriving somewhere.

**Returns**

- Pending reminders triggered by arriving somewhere.

### MnemosyneDB.mark_reminder_done

```python
mark_reminder_done(reminder_id, fired_at=None)
```

Mark a reminder as done.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `fired_at`: When the reminder was given. Optional.

### MnemosyneDB.claim_reminder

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

### MnemosyneDB.advance_reminder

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

### MnemosyneDB.reschedule_reminder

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

### MnemosyneDB.set_reminder_status

```python
set_reminder_status(reminder_id, status)
```

Change a reminder's state.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `status`: The state to look for or to set.

**Returns**

- How many entries were changed.

### MnemosyneDB.set_reminder_armed

```python
set_reminder_armed(reminder_id, armed=True)
```

Note whether a reminder is waiting for its time.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `armed` (`bool`): Whether it is ready to go off. Defaults to ``True``.

### MnemosyneDB.claim_location_reminder

```python
claim_location_reminder(reminder_id, fired_at)
```

Atomically fire an armed, pending location reminder.

**Arguments**

- `reminder_id`: Identifier of the reminder.
- `fired_at`: When the reminder was given.

**Returns**

- How many entries were changed.

### MnemosyneDB.most_recent_fired_reminder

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

### MnemosyneDB.find_reminders_by_text

```python
find_reminders_by_text(needle, status='pending')
```

Find reminders by their words.

**Arguments**

- `needle`: The words to look for.
- `status` (`str`): The state to look for or to set. Defaults to ``'pending'``.

**Returns**

- The value of ``[dict(r) for r in cur.fetchall()]``.

### MnemosyneDB.find_reminder_by_ics_uid

```python
find_reminder_by_ics_uid(uid)
```

Find the reminder that came from a calendar entry.

**Arguments**

- `uid`: The mark that the calendar gave the entry.

**Returns**

- The reminder that came from a calendar entry.

### MnemosyneDB.reminder_exists

```python
reminder_exists(text, due_time)
```

True if a *pending* reminder with this text and the same instant exists.

**Arguments**

- `text`: The text to work on.
- `due_time`: When the reminder is due.

**Returns**

- True if a *pending* reminder with this text and the same instant exists.

### MnemosyneDB.add_holiday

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

### MnemosyneDB.remove_holiday

```python
remove_holiday(day_iso)
```

Remove a holiday of yours.

**Arguments**

- `day_iso`: The day as ``YYYY-MM-DD``.

**Returns**

- How many entries were changed.

### MnemosyneDB.list_holidays

```python
list_holidays(from_day=None)
```

Your own holidays, perhaps only the coming ones.

**Arguments**

- `from_day`: Only from this day on. Optional.

**Returns**

- Your own holidays, perhaps only the coming ones.

### MnemosyneDB.get_holiday

```python
get_holiday(day_iso)
```

The user's label for *day_iso* ("" if marked without one), or
None if it isn't marked.

**Arguments**

- `day_iso`: The day as ``YYYY-MM-DD``.

**Returns**

- The user's label for *day_iso* ("" if marked without one), or None if it isn't marked.

### MnemosyneDB.set_place

```python
set_place(label, lat, lon)
```

Save a place with its coordinates.

**Arguments**

- `label`: Label text.
- `lat`: Latitude in degrees.
- `lon`: Longitude in degrees.

### MnemosyneDB.get_place

```python
get_place(label)
```

Read a place you saved.

**Arguments**

- `label`: Label text.

**Returns**

- A place you saved.

### MnemosyneDB.list_places

```python
list_places()
```

The places you saved.

**Returns**

- The places you saved.
