# modules/dionysus/db.py

[Source](../../../../modules/dionysus/db.py) · [Index](../../README.md)

What you watched, heard and liked, your lists, routines and friends (SQLite).

## DionysusDB

```python
class DionysusDB
```

Dionysus DB.

### DionysusDB.__init__

```python
__init__(db_path: str)
```

Initialise the ``DionysusDB``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### DionysusDB._init_schema

```python
_init_schema()
```

Create the tables that don't exist yet, and add newer columns.

### DionysusDB.log

```python
log(type_: str, title: str, detail: str='', rating: float=None) -> int
```

Save a recommendation.

**Arguments**

- `type_` (`str`): Which kind it is.
- `title` (`str`): Title text.
- `detail` (`str`): More about it. Defaults to ``''``.
- `rating` (`float`): Your rating. Optional.

**Returns**

- `int`: The number of the new entry.

### DionysusDB.dismiss

```python
dismiss(title: str) -> None
```

Note that you don't want a recommendation.

**Arguments**

- `title` (`str`): Title text.

### DionysusDB.dismissed_titles

```python
dismissed_titles(type_: str, expire_days: Optional[float]=None) -> list[str]
```

Titles the user dismissed. With ``expire_days`` set, dismissals older
than that many days no longer count, so a title can come
back after a long enough gap. ``None`` or 0 means never expire.

**Arguments**

- `type_` (`str`): Which kind it is.
- `expire_days` (`Optional[float]`): With ``expire_days`` set, dismissals older than that many days no
  longer count, so a title can come back after a long enough gap. Optional.

**Returns**

- `list[str]`: Titles the user dismissed.

### DionysusDB.mark_seen

```python
mark_seen(title: str, type_: str='movie') -> bool
```

Mark the most recent matching recommendation as watched/seen.

Returns True if a row was updated, False if no matching (type,
title) recommendation exists. Matching is case-insensitive since
the title usually round-trips through an LLM.

**Arguments**

- `title` (`str`): Title text.
- `type_` (`str`): Which kind it is. Defaults to ``'movie'``.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### DionysusDB.seen_titles

```python
seen_titles(type_: str) -> list[str]
```

The titles that were suggested before.

**Arguments**

- `type_` (`str`): Which kind it is.

**Returns**

- `list[str]`: The titles that were suggested before.

### DionysusDB.list_add

```python
list_add(kind: str, title: str, note: str='') -> Optional[int]
```

Add *title* to the *kind* list. None if it is already there (and not finished).

**Arguments**

- `kind` (`str`): Which kind it is.
- `title` (`str`): The title.
- `note` (`str`): Note text. Defaults to ``''``.

**Returns**

- `Optional[int]`: The number of the new entry.

### DionysusDB.list_open

```python
list_open(kind: Optional[str]=None) -> list[dict]
```

What is still open on your list.

**Arguments**

- `kind` (`Optional[str]`): Kind of item. Optional.

**Returns**

- `list[dict]`: What is still open on your list.

### DionysusDB.list_finished

```python
list_finished(kind: Optional[str]=None, since: Optional[str]=None) -> list[dict]
```

What you finished, perhaps since a day.

**Arguments**

- `kind` (`Optional[str]`): Kind of item. Optional.
- `since` (`Optional[str]`): Only from this time on. Optional.

**Returns**

- `list[dict]`: What you finished, perhaps since a day.

### DionysusDB.list_find

```python
list_find(title: str, kind: Optional[str]=None) -> Optional[dict]
```

The open item best matching *title*: exact (case-insensitive), else the only one containing it.

**Arguments**

- `title` (`str`): The title.
- `kind` (`Optional[str]`): Kind of item. Optional.

**Returns**

- `Optional[dict]`: The open item best matching *title*: exact (case-insensitive), else the
  only one containing it.

### DionysusDB.list_finish

```python
list_finish(item_id: int, rating: Optional[float]=None) -> None
```

Mark something as finished, with a rating if you gave one.

**Arguments**

- `item_id` (`int`): Identifier of the item.
- `rating` (`Optional[float]`): Your rating. Optional.

### DionysusDB.set_feedback

```python
set_feedback(title: str, value: int, type_: Optional[str]=None) -> Optional[dict]
```

Record +1 (more like this) or -1 (less like this) on the most recent
matching recommendation. Matching is case-insensitive. ``type_=None``
matches any type. Returns ``{"title", "type"}`` of the row updated, or
None if nothing matched.

**Arguments**

- `title` (`str`): Title text.
- `value` (`int`): The value to work on.
- `type_` (`Optional[str]`): Which kind it is. Optional.

**Returns**

- `Optional[dict]`: A dictionary with ``title`` and ``type``. None if ``row is None``.

### DionysusDB.latest

```python
latest(type_: Optional[str]=None) -> Optional[dict]
```

Most recently logged recommendation (optionally of one type).

**Arguments**

- `type_` (`Optional[str]`): Which kind it is. Optional.

**Returns**

- `Optional[dict]`: Most recently logged recommendation (optionally of one type).

### DionysusDB.feedback_titles

```python
feedback_titles(type_: str, value: int, limit: int=8) -> list[str]
```

Distinct titles with the given feedback (+1 / -1), newest first.

**Arguments**

- `type_` (`str`): Which kind it is.
- `value` (`int`): The value to work on.
- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.

**Returns**

- `list[str]`: Distinct titles with the given feedback (+1 / -1), newest first.

### DionysusDB.recent_titles

```python
recent_titles(type_: str, limit: int=10) -> list[str]
```

Distinct recently logged titles, including dismissed ones, so
"surprise me" can tell what the user's current taste looks like.

**Arguments**

- `type_` (`str`): Which kind it is.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[str]`: Distinct recently logged titles, including dismissed ones, so "surprise me"
  can tell what the user's current taste looks like.

### DionysusDB.add_routine

```python
add_routine(label: str, schedule: str, reminder_id: Optional[str]=None) -> int
```

Save a regular break.

**Arguments**

- `label` (`str`): Label text.
- `schedule` (`str`): When it is done.
- `reminder_id` (`Optional[str]`): Identifier of the reminder. Optional.

**Returns**

- `int`: The number of the new entry.

### DionysusDB.list_routines

```python
list_routines() -> list[dict]
```

Your regular breaks.

**Returns**

- `list[dict]`: Your regular breaks.

### DionysusDB.get_history

```python
get_history(type_: str, limit: int=20) -> list[dict]
```

The latest suggestions.

**Arguments**

- `type_` (`str`): Which kind it is.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: The latest suggestions.

### DionysusDB.upsert_person

```python
upsert_person(grp: str, person: str, fields: dict) -> None
```

Create or update one person; only the keys present in ``fields`` change.

**Arguments**

- `grp` (`str`): The group the person belongs to.
- `person` (`str`): The person's name.
- `fields` (`dict`): What to save about the person.

### DionysusDB.get_group

```python
get_group(grp: str) -> list[dict]
```

The people of a group with what they like.

**Arguments**

- `grp` (`str`): The group the person belongs to.

**Returns**

- `list[dict]`: The people of a group with what they like.

### DionysusDB.count_group_people

```python
count_group_people(grp: str) -> int
```

Count the people of a group.

**Arguments**

- `grp` (`str`): The group the person belongs to.

**Returns**

- `int`: The computed group people.

### DionysusDB.delete_person

```python
delete_person(grp: str, person: str) -> bool
```

Remove a person from a group.

**Arguments**

- `grp` (`str`): The group the person belongs to.
- `person` (`str`): The person's name.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### DionysusDB.delete_group

```python
delete_group(grp: str) -> int
```

Remove a whole group.

**Arguments**

- `grp` (`str`): The group the person belongs to.

**Returns**

- `int`: How many entries were changed.
