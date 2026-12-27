# core/web_live.py

[Source](../../../core/web_live.py) · [Index](../README.md)

core/web_live.py - live updates for the web UI (feeds ).

What this is
------------
A small in-memory hub. Things that happen in Hestia (a message was handled, a
reminder fired, a module announced something) are published to it; browsers
that have the dashboard open receive them over one long-lived HTTP response
(``GET /api/live/stream``, Server-Sent Events) instead of polling.

Why Server-Sent Events and not a WebSocket
------------------------------------------
A WebSocket was the obvious choice. The web UI is served by waitress, which
cannot upgrade a connection to a WebSocket, and everything the page needs is
one-way (server -> browser): browsers send their messages through the normal
``POST /api/chat`` routes. SSE does exactly that job over plain HTTP, works
with waitress and Flask's dev server unchanged, reconnects by itself, and
resumes from the last event it saw. If two-way traffic is ever needed, this
hub's ``publish`` / ``subscribe`` interface is the part to put a WebSocket
transport in front of.

Limits (deliberate)
-------------------
* Each open stream holds one server thread, so the number of simultaneous
  streams is capped (``max_subscribers``); the (n+1)th gets HTTP 429 and the
  page falls back to polling.
* The hub remembers only the last ``max_events`` events, in memory. It is a
  live view, not a log: the interaction history is still Mnemosyne's job.
* A slow browser never blocks the rest of Hestia: each subscriber has a
  bounded queue and, when it overflows, the oldest events are dropped and the
  browser is told to refresh (``resync``).

## _now_iso

```python
_now_iso() -> str
```

The present time in UTC, as text.

**Returns**

- `str`: The present time in UTC, as text.

## module_for

```python
module_for(intent: str) -> str
```

Which module owns *intent* (``"core"`` when unknown).

Read from the intent registry so the feed uses the same names as ``/help``
and the routing log. Imported lazily: the registry package pulls in the
routing engine, which a test or a stripped-down install may not have.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `str`: Which module owns *intent* (``"core"`` when unknown).

## Subscription

```python
class Subscription
```

One browser's view of the hub. Always ``close()`` it (use try/finally).

### Subscription.__init__

```python
__init__(hub: 'LiveHub', backlog: list[dict], queue_size: int) -> None
```

Initialise the ``Subscription``.

**Arguments**

- `hub` (`'LiveHub'`): The server that the open pages listen to.
- `backlog` (`list[dict]`): Events that a page missed while it was away.
- `queue_size` (`int`): How many events wait for a page at most.

### Subscription._offer

```python
_offer(ev: dict) -> None
```

Hand an event to the page; the oldest one is dropped when the page is too slow.

**Arguments**

- `ev` (`dict`): The event.

### Subscription.get

```python
get(timeout: float) -> Optional[dict]
```

Next event, or None if nothing arrived within *timeout* seconds.

**Arguments**

- `timeout` (`float`): How many seconds to wait.

**Returns**

- `Optional[dict]`: Next event, or None if nothing arrived within *timeout* seconds.

### Subscription.close

```python
close() -> None
```

Stop listening.

## LiveHub

```python
class LiveHub
```

Live hub.

### LiveHub.__init__

```python
__init__(max_events: int=200, max_subscribers: int=6, queue_size: int=100) -> None
```

Initialise the ``LiveHub``.

**Arguments**

- `max_events` (`int`): Maximum events. Defaults to ``200``.
- `max_subscribers` (`int`): Maximum subscribers. Defaults to ``6``.
- `queue_size` (`int`): How many events wait for a page at most. Defaults to ``100``.

### LiveHub.origin

```python
origin(name: str) -> Iterator[None]
```

Tag every interaction logged by *this thread* inside the block.

The web chat route wraps its call to the pipeline in
``with hub.origin("web")``. ``interaction_logged`` is emitted
synchronously in the thread that handled the query, so the handler
below can read the tag back. That lets the Chat tab show messages that
came from the voice loop or Telegram without echoing its own.

**Arguments**

- `name` (`str`): Name to use.

**Yields**

- `None`: Each item in turn.

### LiveHub.current_origin

```python
current_origin() -> str
```

Which part of Hestia the current event comes from.

**Returns**

- `str`: Which part of Hestia the current event comes from.

### LiveHub.publish

```python
publish(type_: str, **payload: Any) -> dict
```

Record an event and hand it to every open stream. Never raises.

**Arguments**

- `type_` (`str`): The name of the event.
- `**payload` (`Any`): Extra keyword arguments, passed through.

**Returns**

- `dict`: A dictionary with the details.

### LiveHub.recent

```python
recent(limit: int=50, types: Optional[tuple[str, ...]]=None) -> list[dict]
```

Newest-last copies of the remembered events.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``50``.
- `types` (`Optional[tuple[str, ...]]`): Only events with these names. Optional.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### LiveHub.subscribe

```python
subscribe(last_id: Any=None) -> Optional[Subscription]
```

Open a stream. *last_id* replays events newer than it (reconnects).

Returns None when the connection cap is reached.

**Arguments**

- `last_id` (`Any`): *last_id* replays events newer than it (reconnects). Optional.

**Returns**

- `Optional[Subscription]`: A stream. None if ``len(self._subs) >= self.max_subscribers``.

### LiveHub._unsubscribe

```python
_unsubscribe(sub: Subscription) -> None
```

Forget a page that was closed.

**Arguments**

- `sub` (`Subscription`): The page that listens.

### LiveHub.subscriber_count

```python
subscriber_count() -> int
```

How many open pages are listening.

**Returns**

- `int`: How many open pages are listening.

### LiveHub.sse

```python
sse(ev: dict) -> str
```

Write an event the way browsers receive a live stream.

**Arguments**

- `ev` (`dict`): The event.

**Returns**

- `str`: An event the way browsers receive a live stream.

### LiveHub.stream

```python
stream(sub: Subscription, heartbeat: float=15.0, should_stop: Optional[Callable[[], bool]]=None) -> Iterator[str]
```

The body of the HTTP response: SSE frames until the client leaves.

A comment line every *heartbeat* seconds keeps proxies from closing an
idle connection and is also how a vanished client is noticed (the
write fails, the generator is closed, ``finally`` frees the slot).

**Arguments**

- `sub` (`Subscription`): The page that listens.
- `heartbeat` (`float`): After how many quiet seconds a sign of life is sent. Defaults to
  ``15.0``.
- `should_stop` (`Optional[Callable[[], bool]]`): Says whether to end. Optional.

**Yields**

- `str`: Each item in turn.

### LiveHub.attach_bus

```python
attach_bus(bus: Any) -> None
```

Listen to the bus for ``interaction_logged`` and ``speak``.

Idempotent. Handlers swallow every exception: ``emit_sync`` raises if a
listener does, and a broken live feed must never fail a user's query.

**Arguments**

- `bus` (`Any`): Event bus to publish to.

### LiveHub.detach_bus

```python
detach_bus() -> None
```

Stop listening to Hestia's events.
