# modules/pluto/alerts.py

[Source](../../../../modules/pluto/alerts.py) · [Index](../../README.md)

Price-movement and news alerts.

Opt-in: nothing is fetched until the user sets a threshold with
``set_price_alert`` (so a heartbeat tick never makes surprise network calls).
Once on, ``check()`` is called from the heartbeat and:

* looks at the stocks you hold plus a watchlist (at most MAX_WATCH names) and
  speaks when one has moved by at least the threshold percent between its last
  two daily closes, once per ticker per day per direction;
* optionally checks recent headlines for those names and speaks when a headline
  from the last two days contains a risk or event word (probe, downgrade, results,
  acquisition ...). That is keyword matching, not reading: the alert quotes the
  headline so you can judge it, and says it is only a keyword match.

It stays quiet in quiet hours (nothing is recorded, so the alert comes out later),
checks at most every CHECK_INTERVAL_S, stops at the first throttled response
instead of hammering the data source, and never raises.

## _name_ok

```python
_name_ok(raw: Any) -> Optional[str]
```

Tidy a name; None when nothing is left of it.

**Arguments**

- `raw` (`Any`): The name to check.

**Returns**

- `Optional[str]`: The tidied value.

## PriceAlerts

```python
class PriceAlerts
```

Price alerts.

### PriceAlerts.__init__

```python
__init__(db: Any, history_fn: Callable=fetch_price_history, news_fn: Optional[Callable[[str], list]]=None, now_fn: Callable[[], datetime]=datetime.now, clock: Callable[[], float]=time.monotonic)
```

Initialise the ``PriceAlerts``.

**Arguments**

- `db` (`Any`): Database handle.
- `history_fn` (`Callable`): Fetches past prices. Defaults to ``fetch_price_history``.
- `news_fn` (`Optional[Callable[[str], list]]`): Fetches headlines. Optional.
- `now_fn` (`Callable[[], datetime]`): Gives the present time; for tests. Defaults to
  ``datetime.now``.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to
  ``time.monotonic``.

### PriceAlerts._threshold

```python
_threshold() -> Optional[float]
```

The daily change that is worth a message; None when that is off.

**Returns**

- `Optional[float]`: The daily change that is worth a message; None when that is off.

### PriceAlerts._watch

```python
_watch() -> list[str]
```

The shares you follow.

**Returns**

- `list[str]`: The shares you follow.

### PriceAlerts.configure

```python
configure(entities: dict) -> dict
```

Set or show the alert: threshold, watch/unwatch a ticker, news on/off.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PriceAlerts._status

```python
_status(changed: list) -> str
```

Say which alerts are on.

**Arguments**

- `changed` (`list`): The signals that changed.

**Returns**

- `str`: The finished text.

### PriceAlerts._names

```python
_names() -> list[str]
```

The shares to watch: what you hold and what you follow.

**Returns**

- `list[str]`: The shares to watch: what you hold and what you follow.

### PriceAlerts.check

```python
check() -> Optional[str]
```

Look whether a price moved enough to tell you.

**Returns**

- `Optional[str]`: The text. None when there is nothing to give.

### PriceAlerts._news_items

```python
_news_items(names: list[str], now: datetime) -> list[tuple[str, str]]
```

Turn fresh headlines into alerts.

**Arguments**

- `names` (`list[str]`): The names.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `list[tuple[str, str]]`: The entries, each a ``tuple``.

## _reply

```python
_reply(text: str, confidence: float=0.9, data: Optional[dict]=None) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.
- `data` (`Optional[dict]`): Input data. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
