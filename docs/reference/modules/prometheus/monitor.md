# modules/prometheus/monitor.py

[Source](../../../../modules/prometheus/monitor.py) · [Index](../../README.md)

Page monitors for Hephaestus (scheduled checks, change
detection).

Three small, separately testable pieces:

  validate_monitor_url()  refuses URLs a standing, unattended job must never
                          fetch (local/private addresses, embedded logins).
  analyse_change()        decides whether a new snapshot is a *meaningful*
                          change versus the last one. Pure, no I/O.
  MonitorStore            SQLite persistence: monitors, last snapshot, and a
                          queue of alerts that survives a restart.

What counts as meaningful
-------------------------
Pages churn constantly (view counters, clocks, rotating banners), so "the text
differs" is never enough. The rules are deliberately simple and explainable:

  * keywords given      -> alert only when a keyword *newly appears*.
  * price tracking      -> alert when the price falls, or first reaches the
                           target. A rise updates the baseline silently.
  * neither             -> alert when at least ``min_changed_words`` alphabetic
                           words were added/removed. Digits-only changes
                           (counters, timestamps) never count by themselves,
                           and re-ordering the same words is not a change.

The first successful check only records a baseline; it never alerts (except a
price already at or under the target).

## validate_monitor_url

```python
validate_monitor_url(url: str) -> tuple[Optional[str], Optional[str]]
```

Return ``(clean_url, None)`` or ``(None, reason)``.

Only http(s) URLs to public-looking hosts are accepted: a monitor runs
unattended and repeatedly, so it must not be steerable at the router page,
a local service, or a link carrying credentials. This checks the address
as written; it does not resolve DNS, so a public name that points at a
private address is not caught.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `tuple[Optional[str], Optional[str]]`: ``(clean_url, None)`` or ``(None, reason)``.

## host_of

```python
host_of(url: str) -> str
```

The site in an address.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `str`: The site in an address.

## normalize

```python
normalize(text: str) -> str
```

Collapse all whitespace; the only normalisation snapshots get.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## extract_price

```python
extract_price(text: str) -> tuple[Optional[float], str]
```

First currency amount in *text* as ``(value, symbol)``, else ``(None, "")``.

**Arguments**

- `text` (`str`): The page's text.

**Returns**

- `tuple[Optional[float], str]`: The parsed price.

## format_price

```python
format_price(value: float, symbol: str='') -> str
```

Write a price with its currency.

**Arguments**

- `value` (`float`): The value to work on.
- `symbol` (`str`): Ticker symbol. Defaults to ``''``.

**Returns**

- `str`: The formatted price.

## _alpha_counter

```python
_alpha_counter(text: str) -> Counter
```

Count the words of a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Counter`: The ``Counter``.

## word_changes

```python
word_changes(old: str, new: str) -> tuple[int, int]
```

``(added, removed)`` counts of alphabetic words, ignoring order.

**Arguments**

- `old` (`str`): The old text.
- `new` (`str`): The new text.

**Returns**

- `tuple[int, int]`: The values, in a fixed order: ``int``, ``int``.

## change_excerpt

```python
change_excerpt(old: str, new: str, limit: int=90) -> str
```

A short 'what's new' phrase for the alert, or ``""`` when the pages
are too large to diff cheaply.

**Arguments**

- `old` (`str`): The old text.
- `new` (`str`): The new text.
- `limit` (`int`): How many characters it may have. Defaults to ``90``.

**Returns**

- `str`: A short 'what's new' phrase for the alert, or ``""`` when the pages are too large to
  diff cheaply.

## analyse_change

```python
analyse_change(old_text: Optional[str], new_text: str, *, keywords: tuple[str, ...] | list[str]=(), track_price: bool=False, old_price: Optional[float]=None, target_price: Optional[float]=None, min_changed_words: int=DEFAULT_MIN_CHANGED_WORDS) -> dict[str, Any]
```

Compare a new snapshot with the previous one.

Returns ``{"alerts": [str, ...], "price": float|None, "symbol": str,
"baseline": bool}``. ``old_text is None`` means this is the first check.

**Arguments**

- `old_text` (`Optional[str]`): The page's text at the last look.
- `new_text` (`str`): The page's text now.
- `keywords` (`tuple[str, ...] | list[str]`): The words you wait for. Defaults to ``()``.
- `track_price` (`bool`): Whether to watch the price. Defaults to ``False``.
- `old_price` (`Optional[float]`): The price at the last look. Optional.
- `target_price` (`Optional[float]`): The price you wait for. Optional.
- `min_changed_words` (`int`): Minimum changed words. Defaults to ``DEFAULT_MIN_CHANGED_WORDS``.

**Returns**

- `dict[str, Any]`: A dictionary with ``alerts``, ``price``, ``symbol`` and ``baseline``.

## _iso

```python
_iso(dt: datetime) -> str
```

Write a time as text in UTC.

**Arguments**

- `dt` (`datetime`): The time.

**Returns**

- `str`: A time as text in UTC.

## _parse

```python
_parse(ts: Optional[str]) -> Optional[datetime]
```

Read a time that was saved as text.

**Arguments**

- `ts` (`Optional[str]`): The time.

**Returns**

- `Optional[datetime]`: The parsed value.

## MonitorStore

```python
class MonitorStore
```

SQLite store for page monitors and their pending alerts.

Same conventions as modules/ares/db.py: one connection, one lock, WAL when
on disk, schema created idempotently on open.

### MonitorStore.__init__

```python
__init__(db_path: str=':memory:', max_monitors: int=20) -> None
```

Initialise the ``MonitorStore``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file. Defaults to ``':memory:'``.
- `max_monitors` (`int`): Maximum monitors. Defaults to ``20``.

### MonitorStore.add

```python
add(*, name: str, url: str, now: datetime, keywords=(), track_price=False, target_price: Optional[float]=None, selector: Optional[str]=None, scraper: Optional[str]=None, interval_minutes: int=DEFAULT_INTERVAL_MINUTES) -> int
```

Watch a page.

**Arguments**

- `name` (`str`): Name to use.
- `url` (`str`): URL to fetch or open.
- `now` (`datetime`): Current time (injectable for tests).
- `keywords`: The words you wait for. Defaults to ``()``.
- `track_price` (`bool`): Whether to watch the price. Defaults to ``False``.
- `target_price` (`Optional[float]`): The price you wait for. Optional.
- `selector` (`Optional[str]`): Which part of the page to watch. Optional.
- `scraper` (`Optional[str]`): The reader for this site. Optional.
- `interval_minutes` (`int`): How often to look, in minutes. Defaults to
  ``DEFAULT_INTERVAL_MINUTES``.

**Returns**

- `int`: The number of the new entry.

**Raises**

- `ValueError`: If ``self._conn.execute('SELECT COUNT(*) FROM monitors').fetchone()[0] >...``.

### MonitorStore.list

```python
list() -> list[dict]
```

The pages that are watched.

**Returns**

- `list[dict]`: The pages that are watched.

### MonitorStore.find

```python
find(text: str) -> list[dict]
```

Monitors whose name or URL matches *text* (exact first, else substring).

**Arguments**

- `text` (`str`): The page's text.

**Returns**

- `list[dict]`: Monitors whose name or URL matches *text* (exact first, else substring).

### MonitorStore.price_history

```python
price_history(monitor_id: int, limit: int=500) -> list[dict]
```

Prices seen for *monitor_id*, oldest first: [{"checked_at", "price", "currency"}].

**Arguments**

- `monitor_id` (`int`): The number of the watched page.
- `limit` (`int`): Maximum number of items to return. Defaults to ``500``.

**Returns**

- `list[dict]`: Prices seen for *monitor_id*, oldest first: [{"checked_at", "price",
  "currency"}].

### MonitorStore.remove

```python
remove(monitor_id: int) -> bool
```

Stop watching a page.

**Arguments**

- `monitor_id` (`int`): Identifier of the monitor.

**Returns**

- `bool`: True if there was something to change, otherwise False.

### MonitorStore.due

```python
due(now: datetime, slack_minutes: int=5) -> list[dict]
```

Monitors never checked, or whose interval (less *slack*) has elapsed.
The slack stops a 30-minute heartbeat from skipping a 30-minute monitor
because the tick landed a few seconds early.

**Arguments**

- `now` (`datetime`): Current time (injectable for tests).
- `slack_minutes` (`int`): How many minutes early a page may be looked at. Defaults to ``5``.

**Returns**

- `list[dict]`: Monitors never checked, or whose interval (less *slack*) has elapsed.

### MonitorStore.record_success

```python
record_success(monitor_id: int, *, snapshot: str, now: datetime, changed: bool, price: Optional[float], currency: str) -> None
```

Save what a page looks like now.

**Arguments**

- `monitor_id` (`int`): Identifier of the monitor.
- `snapshot` (`str`): The page's text now.
- `now` (`datetime`): Current time (injectable for tests).
- `changed` (`bool`): Whether the page looks different from last time.
- `price` (`Optional[float]`): The price on the page.
- `currency` (`str`): Currency code.

### MonitorStore.record_failure

```python
record_failure(monitor_id: int, now: datetime) -> tuple[int, bool]
```

Count a failed check. Returns ``(consecutive_failures, should_alert)``;
the alert fires once per failure streak, not on every retry.

**Arguments**

- `monitor_id` (`int`): Identifier of the monitor.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `tuple[int, bool]`: The values, in a fixed order: ``int``, ``bool``.

### MonitorStore.add_alert

```python
add_alert(monitor_id: Optional[int], text: str, now: datetime) -> None
```

Save news about a page.

**Arguments**

- `monitor_id` (`Optional[int]`): Identifier of the monitor.
- `text` (`str`): The text to work on.
- `now` (`datetime`): Current time (injectable for tests).

### MonitorStore.pending_alerts

```python
pending_alerts() -> list[dict]
```

News that you haven't been told.

**Returns**

- `list[dict]`: News that you haven't been told.

### MonitorStore.mark_delivered

```python
mark_delivered(alert_ids: list[int]) -> None
```

Note that news was told.

**Arguments**

- `alert_ids` (`list[int]`): The numbers of the news that was told.

### MonitorStore._row

```python
_row(r: sqlite3.Row) -> dict
```

Turn a table row into a watched page.

**Arguments**

- `r` (`sqlite3.Row`): The row of the table.

**Returns**

- `dict`: A dictionary with the details.
