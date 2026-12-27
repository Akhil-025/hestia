# core/event_queue.py

[Source](../../../core/event_queue.py) · [Index](../README.md)

A small durable local queue that lets Hestia's processes talk to each other
(and the cross-process half).

Why SQLite and not Redis/ZeroMQ
-------------------------------
The goal is "a local queue, without going all the way to Docker microservices".
SQLite in WAL mode is already a dependency, survives a process crash (a message
sent while the receiver restarts is still there when it comes back), needs no
server, and is plenty for the volume of one person talking to one assistant.
It is polled (default every 100 ms), so latency is roughly that. It is not a
high-throughput broker and is not meant to be.

Model
-----
* ``publish(topic, payload)`` appends to a log table.
* ``consume(consumer, topics)`` returns events newer than that consumer's saved
  cursor, so each named consumer sees each event once, and a consumer that was
  down simply catches up. Different consumers each get their own copy.
* ``QueueRPC`` builds request/reply on top: ``call()`` publishes ``rpc.<name>``
  with a correlation id and waits for ``rpc.reply.<id>``.
* ``EventBridge`` mirrors chosen topics between this queue and a process's
  in-memory ``EventBus``. Events that arrive from the queue are tagged so they
  are never exported again (no echo loops).
* Old rows are purged (default after 1 hour).

## EventQueue

```python
class EventQueue
```

The shared log. One instance per process; the file is shared.

### EventQueue.__init__

```python
__init__(path: 'str | Path'=DEFAULT_PATH, origin: Optional[str]=None, retention_seconds: float=RETENTION_SECONDS) -> None
```

Initialise the ``EventQueue``.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on. Defaults to ``DEFAULT_PATH``.
- `origin` (`Optional[str]`): The program that sent it. Optional.
- `retention_seconds` (`float`): How long events are kept, in seconds. Defaults to
  ``RETENTION_SECONDS``.

### EventQueue._conn

```python
_conn() -> sqlite3.Connection
```

Open the queue's database once for each thread.

**Returns**

- `sqlite3.Connection`: The queue's database once for each thread.

### EventQueue.publish

```python
publish(topic: str, payload: Any=None, origin: Optional[str]=None) -> int
```

Write an event into the queue.

**Arguments**

- `topic` (`str`): The name of the event.
- `payload` (`Any`): Request or event payload. Optional.
- `origin` (`Optional[str]`): The program that sent it. Optional.

**Returns**

- `int`: The number of the new entry.

### EventQueue.latest_id

```python
latest_id() -> int
```

The number of the newest event.

**Returns**

- `int`: The number of the newest event.

### EventQueue.start_from_now

```python
start_from_now(consumer: str) -> None
```

Create the consumer's cursor at the current end if it has none, so a
brand-new consumer doesn't replay history.

**Arguments**

- `consumer` (`str`): Who reads the queue.

### EventQueue.start_from_beginning

```python
start_from_beginning(consumer: str) -> None
```

Create the consumer's cursor at the start of the log if it has none.

**Arguments**

- `consumer` (`str`): Who reads the queue.

### EventQueue.consume

```python
consume(consumer: str, topics: Optional[Iterable[str]]=None, limit: int=100) -> list[dict]
```

New events for *consumer* (optionally only *topics*, where a trailing
``*`` is a prefix match). The cursor advances past everything scanned,
including events filtered out, so they aren't re-read.

**Arguments**

- `consumer` (`str`): Who reads the queue.
- `topics` (`Optional[Iterable[str]]`): The names of the events. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``100``.

**Returns**

- `list[dict]`: New events for *consumer* (optionally only *topics*, where a trailing ``*``
  is a prefix match).

### EventQueue._maybe_purge

```python
_maybe_purge() -> None
```

Delete events that are past their keeping time, at most once a minute.

### EventQueue.stats

```python
stats() -> dict
```

Count the waiting events and how far each reader is.

**Returns**

- `dict`: A dictionary with ``events``, ``latest_id``, ``consumers`` and ``path``.

## _topic_in

```python
_topic_in(topic: str, patterns: list) -> bool
```

Whether a topic is among some patterns; ``*`` at the end stands for anything.

**Arguments**

- `topic` (`str`): The name of the event.
- `patterns` (`list`): The names of events that are wanted; ``*`` fits any.

**Returns**

- `bool`: True if a topic is among some patterns, otherwise False.

## QueueWorker

```python
class QueueWorker
```

Polls the queue on a daemon thread and hands each event to a callback.

### QueueWorker.__init__

```python
__init__(queue: EventQueue, consumer: str, topics: Optional[Iterable[str]], callback: Callable[[dict], None], interval: float=POLL_INTERVAL, from_beginning: bool=False) -> None
```

Initialise the ``QueueWorker``.

**Arguments**

- `queue` (`EventQueue`): The queue between the programs.
- `consumer` (`str`): Who reads the queue.
- `topics` (`Optional[Iterable[str]]`): The names of the events.
- `callback` (`Callable[[dict], None]`): Function to call.
- `interval` (`float`): How many seconds between two looks. Defaults to ``POLL_INTERVAL``.
- `from_beginning` (`bool`): Whether to read old events too, or only new ones. Defaults to
  ``False``.

### QueueWorker.start

```python
start() -> None
```

Begin to read the queue in the background.

### QueueWorker.stop

```python
stop(timeout: float=2.0) -> None
```

Stop reading the queue.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Defaults to ``2.0``.

### QueueWorker.poll_once

```python
poll_once() -> int
```

Fetch the new events and hand them on.

**Returns**

- `int`: The new events and hand them on.

### QueueWorker._run

```python
_run() -> None
```

Read the queue again and again until told to stop.

## RPCTimeout

```python
class RPCTimeout(Exception)
```

RPC timeout.

## QueueRPC

```python
class QueueRPC
```

Request/reply over the queue.

``serve(name, handler)`` (core side) answers requests; ``call(name, payload)``
(voice side) sends one and waits for the answer. Requests are consumed by a
single named server, so each is answered once.

### QueueRPC.__init__

```python
__init__(queue: EventQueue, consumer: str, interval: float=POLL_INTERVAL) -> None
```

Initialise the ``QueueRPC``.

**Arguments**

- `queue` (`EventQueue`): The queue between the programs.
- `consumer` (`str`): Who reads the queue.
- `interval` (`float`): How many seconds between two looks. Defaults to ``POLL_INTERVAL``.

### QueueRPC.serve

```python
serve(name: str, handler: Callable[[dict], Any]) -> QueueWorker
```

Answer questions that other programs ask by this name.

**Arguments**

- `name` (`str`): Name to use.
- `handler` (`Callable[[dict], Any]`): Handler to call.

**Returns**

- `QueueWorker`: The ``QueueWorker``.

### QueueRPC.call

```python
call(name: str, body: Optional[dict]=None, timeout: float=120.0) -> Any
```

Ask another program a question and wait for the answer.

**Arguments**

- `name` (`str`): Name to use.
- `body` (`Optional[dict]`): Body text. Optional.
- `timeout` (`float`): Timeout in seconds. Defaults to ``120.0``.

**Returns**

- `Any`: The value of ``rep.get('result')``.

**Raises**

- `RPCTimeout`: When nothing above fits.
- `RuntimeError`: When nothing above fits.

## EventBridge

```python
class EventBridge
```

Mirrors selected topics between an in-memory ``EventBus`` and the queue.

``export``: bus topics sent out to the queue. ``imports``: queue topics
re-emitted onto the local bus. A re-emitted event carries ``_remote=True``
in its payload and is never exported again, so exporting and importing the
same topic in two processes cannot echo forever.

### EventBridge.__init__

```python
__init__(bus, queue: EventQueue, consumer: str, export: Iterable[str]=(), imports: Iterable[str]=(), interval: float=POLL_INTERVAL) -> None
```

Initialise the ``EventBridge``.

**Arguments**

- `bus`: Event bus to publish to.
- `queue` (`EventQueue`): The queue between the programs.
- `consumer` (`str`): Who reads the queue.
- `export` (`Iterable[str]`): ``export``: bus topics sent out to the queue. Defaults to ``()``.
- `imports` (`Iterable[str]`): ``imports``: queue topics re-emitted onto the local bus. Defaults to
  ``()``.
- `interval` (`float`): How many seconds between two looks. Defaults to ``POLL_INTERVAL``.

### EventBridge._make_exporter

```python
_make_exporter(topic: str) -> Callable
```

Build a exporter.

**Arguments**

- `topic` (`str`): The name of the event.

**Returns**

- `Callable`: A exporter.

### EventBridge._on_event

```python
_on_event(ev: dict) -> None
```

React to event.

**Arguments**

- `ev` (`dict`): The event.

### EventBridge.start

```python
start() -> None
```

Begin to pass events between the programs.

### EventBridge.stop

```python
stop() -> None
```

Stop passing events between the programs.
