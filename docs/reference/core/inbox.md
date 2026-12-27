# core/inbox.py

[Source](../../../core/inbox.py) · [Index](../README.md)

core/inbox.py - one inbox for everything that wants your attention

Two kinds of item land here:

* **Live items from modules.** Any module can define ``inbox_items() -> list[dict]``; the orchestrator calls each
  one when you open the inbox. Each item is ``{"key", "title", "detail"?, "kind"?, "priority"? (0 low, 1 normal,
  2 urgent), "due"? (ISO)}``; ``key`` must be stable (a reminder id, a bill name + month) so an item you have seen
  stays seen. When a module stops reporting an item (the reminder fired, the bill was paid), it leaves the inbox.
  Modules that provide items: Chronos (reminders due in the next day or overdue), Artemis (streaks that end unless
  you do the habit today), Pluto (bills due this week, budgets past 80%), Mnemosyne (facts due for review),
  Prometheus (watched pages that changed), Ares (decisions due for review), Hermes (follow-ups still unanswered).
* **Held notifications.** Alerts that arrive while focus mode / do-not-disturb is on are stored here instead of being
  read out in one long burst afterwards.

Items are kept in ``data/inbox.db``. Opening the inbox marks what it showed as seen; "clear my inbox" marks
everything seen. Seen items stay out of the inbox; held notifications are deleted after 14 days.

## _now

```python
_now() -> str
```

The present time in UTC, as text.

**Returns**

- `str`: The present time in UTC, as text.

## _clean_item

```python
_clean_item(module: str, raw: Any) -> Optional[dict]
```

Check an item that a module offers for the inbox; None when it has no title.

**Arguments**

- `module` (`str`): The module to work with.
- `raw` (`Any`): The entry as the module gave it.

**Returns**

- `Optional[dict]`: The cleaned item.

## InboxStore

```python
class InboxStore
```

Inbox store.

### InboxStore.__init__

```python
__init__(db_path: Optional[str | Path]=None) -> None
```

Initialise the ``InboxStore``.

**Arguments**

- `db_path` (`Optional[str | Path]`): Path of the SQLite database file. Optional.

### InboxStore.hold

```python
hold(text: str, module: str='') -> None
```

Store a notification that arrived while focus mode was on.

**Arguments**

- `text` (`str`): The text to work on.
- `module` (`str`): The module to work with. Defaults to ``''``.

### InboxStore.add

```python
add(source: str, key: str, title: str, kind: str='', detail: str='', priority: int=1) -> None
```

Keep one item a module raised (through core/attention.py) until you have seen it.

Pushed items are not part of any module's live list, so a module's next
refresh never clears them; they are pruned like held notifications.

**Arguments**

- `source` (`str`): The module that raised it (shown with the item).
- `key` (`str`): Stable key; the same key is stored once.
- `title` (`str`): What to show.
- `kind` (`str`): Item kind. Defaults to ``''``.
- `detail` (`str`): Why it is here. Defaults to ``''``.
- `priority` (`int`): 0 low, 1 normal, 2 urgent. Defaults to ``1``.

### InboxStore.sync_module

```python
sync_module(module: str, items: Iterable[Any]) -> int
```

Replace *module*'s live items with *items*: new ones are added, ones it no longer reports are marked
gone, and ones you already saw stay seen. Returns how many it reported.

**Arguments**

- `module` (`str`): The name of the module.
- `items` (`Iterable[Any]`): The entries that are open now.

**Returns**

- `int`: How many it reported.

### InboxStore.mark_seen

```python
mark_seen(ids: Iterable[int]) -> None
```

Mark some items as seen.

**Arguments**

- `ids` (`Iterable[int]`): The numbers of the entries.

### InboxStore.mark_module_seen

```python
mark_module_seen(module: str) -> int
```

Mark all items of one module as seen.

**Arguments**

- `module` (`str`): The module to work with.

**Returns**

- `int`: How many entries were changed.

### InboxStore.mark_all_seen

```python
mark_all_seen() -> int
```

Mark everything as seen.

**Returns**

- `int`: How many entries were changed.

### InboxStore.prune

```python
prune(keep_days: int=_KEEP_HELD_DAYS) -> int
```

Delete finished entries that are old.

**Arguments**

- `keep_days` (`int`): Whether to keep days. Defaults to ``_KEEP_HELD_DAYS``.

**Returns**

- `int`: How many entries were changed.

### InboxStore.unseen

```python
unseen(limit: int=50) -> list[dict]
```

List the unseen items, the most urgent first.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.

**Returns**

- `list[dict]`: The unseen items.

### InboxStore.unseen_count

```python
unseen_count() -> int
```

Count the unseen items.

**Returns**

- `int`: How many unseen items.

## get_store

```python
get_store(db_path: Optional[str | Path]=None) -> InboxStore
```

The process-wide inbox (created on first use; *db_path* only matters the first time).

**Arguments**

- `db_path` (`Optional[str | Path]`): The file of the database. Optional.

**Returns**

- `InboxStore`: The process-wide inbox (created on first use; *db_path* only matters the first
  time).

## refresh

```python
refresh(store: InboxStore, providers: dict[str, Callable[[], Any]]) -> dict[str, str]
```

Ask every provider for its items and sync them. Returns {module: error} for providers that failed (their
previous items are kept rather than wiped).

**Arguments**

- `store` (`InboxStore`): Storage backend.
- `providers` (`dict[str, Callable[[], Any]]`): Providers to try, in order.

**Returns**

- `dict[str, str]`: What was collected, with ``str`` keys.

## format_inbox

```python
format_inbox(items: list[dict], max_items: int=12) -> str
```

Write the inbox as a list, the urgent first.

**Arguments**

- `items` (`list[dict]`): Items to work on.
- `max_items` (`int`): How many to give at most. Defaults to ``12``.

**Returns**

- `str`: The formatted inbox.
