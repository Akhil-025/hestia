# modules/pluto/throttle.py

[Source](../../../../modules/pluto/throttle.py) · [Index](../../README.md)

Visibility into market-data API throttling.

Pluto's price lookups (Yahoo Finance charts, CoinGecko, Yahoo news) are
unauthenticated, best-effort endpoints that rate-limit without notice. Before
this module a 429 just looked like any other failure: the retry loop spent
its attempts, logged a warning nobody reads, and the user got "couldn't fetch
price history". ThrottleMonitor records what happened per source so Pluto can
say "Yahoo Finance is rate-limiting requests, try again in about 40 seconds"
instead.

What it tracks, per source name (e.g. "yahoo_chart", "coingecko", "yahoo_news"):

* requests, successes, throttled (HTTP 429), other errors, retries
* the server's Retry-After, when it sent one, as a deadline
* the most recent outcome, which decides ``is_throttled``

It only observes. It never sleeps and never blocks; the one thing callers do
with it is ``cooldown_remaining()``, to skip a request that is certain to be
refused while a Retry-After is still running.

Thread-safe (the web UI and the heartbeat both call into Pluto). The module
level ``MONITOR`` is shared so every fetcher reports to one place.

## parse_retry_after

```python
parse_retry_after(value: Any) -> Optional[float]
```

Seconds from a Retry-After header (delta-seconds form), else None.

The HTTP-date form is rare for these APIs and is ignored rather than
guessed at. Negative, non-finite or non-numeric values give None.

**Arguments**

- `value` (`Any`): The value to work on.

**Returns**

- `Optional[float]`: The parsed retry after.

## _SourceStats

```python
class _SourceStats
```

Source stats.

### _SourceStats.__init__

```python
__init__() -> None
```

Initialise the ``_SourceStats``.

## ThrottleMonitor

```python
class ThrottleMonitor
```

Throttle monitor.

### ThrottleMonitor.__init__

```python
__init__(cooldown_s: float=DEFAULT_COOLDOWN_S, clock: Callable[[], float]=time.time) -> None
```

Initialise the ``ThrottleMonitor``.

**Arguments**

- `cooldown_s` (`float`): How many seconds to wait before the next try or message. Defaults to
  ``DEFAULT_COOLDOWN_S``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.

### ThrottleMonitor._stats

```python
_stats(source: str) -> _SourceStats
```

The record of a source, made on first use.

**Arguments**

- `source` (`str`): Where the data came from.

**Returns**

- `_SourceStats`: The record of a source, made on first use.

### ThrottleMonitor.record_success

```python
record_success(source: str) -> None
```

Note that a source answered.

**Arguments**

- `source` (`str`): Where the data came from.

### ThrottleMonitor.record_throttled

```python
record_throttled(source: str, retry_after: Optional[float]=None, detail: str='') -> None
```

Note that a source asked to be left alone for a while.

**Arguments**

- `source` (`str`): Where the data came from.
- `retry_after` (`Optional[float]`): How many seconds to wait before the next try. Optional.
- `detail` (`str`): What the source said. Defaults to ``''``.

### ThrottleMonitor.record_error

```python
record_error(source: str, detail: str='') -> None
```

Note that a source failed.

**Arguments**

- `source` (`str`): Where the data came from.
- `detail` (`str`): What the source said. Defaults to ``''``.

### ThrottleMonitor.record_retry

```python
record_retry(source: str) -> None
```

Note that a source was asked again.

**Arguments**

- `source` (`str`): Where the data came from.

### ThrottleMonitor.note_http

```python
note_http(source: str, status_code: Any, headers: Any=None) -> bool
```

Record an HTTP response. Returns True when it was a 429.

Only a real int 429 counts, so a test double whose ``status_code`` is
a Mock is read as "not throttled" rather than guessed at.

**Arguments**

- `source` (`str`): Where the data came from.
- `status_code` (`Any`): Only a real int 429 counts, so a test double whose ``status_code`` is a Mock is
  read as "not throttled" rather than guessed at.
- `headers` (`Any`): What the service sent along. Optional.

**Returns**

- `bool`: True if that was done, otherwise False.

### ThrottleMonitor.cooldown_remaining

```python
cooldown_remaining(source: str) -> float
```

Seconds until a known Retry-After/cooldown ends; 0 when none.

**Arguments**

- `source` (`str`): Where the data came from.

**Returns**

- `float`: Seconds until a known Retry-After/cooldown ends; 0 when none.

### ThrottleMonitor.is_throttled

```python
is_throttled(source: str) -> bool
```

True while the latest outcome is a 429 and its cooldown is running.

**Arguments**

- `source` (`str`): Where the data came from.

**Returns**

- `bool`: True for yes, False for no.

### ThrottleMonitor.snapshot

```python
snapshot() -> dict[str, dict]
```

Which sources ask to be left alone, and for how long.

**Returns**

- `dict[str, dict]`: Which sources ask to be left alone, and for how long.

### ThrottleMonitor.reset

```python
reset() -> None
```

Forget what the sources said.

### ThrottleMonitor.describe

```python
describe(retry_settings: Optional[dict]=None) -> str
```

Plain-language status for the chat reply.

**Arguments**

- `retry_settings` (`Optional[dict]`): How often and how long it is tried again. Optional.

**Returns**

- `str`: The text.

## get_monitor

```python
get_monitor() -> ThrottleMonitor
```

The shared record of refused requests.

**Returns**

- `ThrottleMonitor`: The shared record of refused requests.
