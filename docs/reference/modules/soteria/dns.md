# modules/soteria/dns.py

[Source](../../../../modules/soteria/dns.py) · [Index](../../README.md)

The filter for the home Wi-Fi. Every device asks for a site's address before it can reach it. When the router sends those
questions here, ads, trackers, telemetry and known malware sites get no address, on every device at once.

* Only devices in private networks get answers, so this can never become an open resolver on the internet.
* Questions go out encrypted (DNS over TLS, or HTTPS when a network blocks that). They never go out in plain text.
* Which sites you visit isn't written down. Kept are the numbers per day and the names that were blocked.

## Bad

```python
class Bad(ValueError)
```

Not a DNS message.

## read_name

```python
read_name(data: bytes, at: int) -> tuple[str, int]
```

Read a name, following pointers.

**Arguments**

- `data` (`bytes`): The message.
- `at` (`int`): Where it starts.

**Returns**

- `tuple[str, int]`: The name in small letters and where the message goes on.

**Raises**

- `Bad`: For a broken name.

## question

```python
question(data: bytes) -> tuple[int, str, int, int]
```

What a message asks.

**Arguments**

- `data` (`bytes`): The message.

**Returns**

- `tuple[int, str, int, int]`: Its number, the name, the type, and where the question ends.

**Raises**

- `Bad`: When it isn't one plain question.

## records

```python
records(data: bytes) -> list[tuple[int, int, int, Any]]
```

The answers in a message.

**Arguments**

- `data` (`bytes`): The message.

**Returns**

- `list[tuple[int, int, int, Any]]`: Type, where its lifetime stands, the lifetime, and the address or name for the types that matter here.

**Raises**

- `Bad`: For a broken message.

## reply

```python
reply(asked: bytes, end: int, address: str='', code: int=0, ttl: int=60) -> bytes
```

Write an answer.

**Arguments**

- `asked` (`bytes`): The question.
- `end` (`int`): Where it ends.
- `address` (`str`): The address to give; none when empty. Defaults to ``''``.
- `code` (`int`): 0 fine, 2 failed, 3 no such name, 5 refused. Defaults to ``0``.
- `ttl` (`int`): How many seconds it may be kept. Defaults to ``60``.

**Returns**

- `bytes`: The message.

## parse_list

```python
parse_list(text: str) -> set[str]
```

The names in a block list: one per line, a hosts file, or the ``||name^`` form.

**Arguments**

- `text` (`str`): The list.

**Returns**

- `set[str]`: The names.

## ask_for

```python
ask_for(name: str, number: int=1) -> bytes
```

A question for the address of a name.

**Arguments**

- `name` (`str`): The name.
- `number` (`int`): Its number. Defaults to ``1``.

**Returns**

- `bytes`: The message.

## ours

```python
ours(address: str) -> bool
```

Whether an address belongs to a home network, this computer, or a private network such as Tailscale.

**Arguments**

- `address` (`str`): The address to look at.

**Returns**

- `bool`: True if so.

## Upstream

```python
class Upstream
```

Asks the resolvers outside, encrypted, and keeps a connection open in every thread.

### Upstream.__init__

```python
__init__(servers: Iterable[tuple]=UPSTREAMS, context: Optional[ssl.SSLContext]=None, wait: float=4.0) -> None
```

Set up.

**Arguments**

- `servers` (`Iterable[tuple]`): Protocol, address, port and certificate name. Defaults to ``UPSTREAMS``.
- `context` (`Optional[ssl.SSLContext]`): Certificates to trust; the system's when omitted. Optional.
- `wait` (`float`): Seconds for each. Defaults to ``4.0``.

### Upstream.__call__

```python
__call__(asked: bytes) -> bytes
```

Get an answer from the first server that works.

**Arguments**

- `asked` (`bytes`): The question.

**Returns**

- `bytes`: The answer.

**Raises**

- `OSError`: When none answers.

### Upstream._close

```python
_close(s: tuple) -> None
```

Forget this thread's connection to a server.

**Arguments**

- `s` (`tuple`): The server.

### Upstream._ask

```python
_ask(s: tuple, asked: bytes, fresh: bool) -> bytes
```

Ask one server.

**Arguments**

- `s` (`tuple`): The server.
- `asked` (`bytes`): The question.
- `fresh` (`bool`): Open a new connection.

**Returns**

- `bytes`: Its answer.

**Raises**

- `OSError`: When it doesn't answer.

## _exact

```python
_exact(c: Any, n: int) -> bytes
```

Read exactly so many bytes.

**Arguments**

- `c` (`Any`): The connection.
- `n` (`int`): How many.

**Returns**

- `bytes`: The bytes.

**Raises**

- `OSError`: When the other side stops early.

## Filter

```python
class Filter
```

Decides about every question, answers it, and counts.

### Filter.__init__

```python
__init__(folder: Any, ask: Optional[Callable[[bytes], bytes]]=None, who: Callable[[str], str]=lambda ip: ip, clock: Callable[[], float]=time.time) -> None
```

Set up; nothing listens yet.

**Arguments**

- `folder` (`Any`): Where the lists are kept.
- `ask` (`Optional[Callable[[bytes], bytes]]`): Asks the outside; ``Upstream`` when omitted. Optional.
- `who` (`Callable[[str], str]`): A lasting name for an address, such as the device's hardware address.
- `clock` (`Callable[[], float]`): The time; for tests. Defaults to ``time.time``.

### Filter.load

```python
load(which: Iterable[str]) -> int
```

Read the lists that were downloaded before.

**Arguments**

- `which` (`Iterable[str]`): Their short names.

**Returns**

- `int`: How many names are blocked now.

### Filter.size

```python
size() -> int
```

How many names are blocked.

**Returns**

- `int`: The number.

### Filter.refresh

```python
refresh(which: Iterable[str], get: Optional[Callable[[str], bytes]]=None) -> dict[str, str]
```

Download the lists. One that comes back empty or much shorter is not used.

**Arguments**

- `which` (`Iterable[str]`): Their short names.
- `get` (`Optional[Callable[[str], bytes]]`): Fetches an address; for tests. Optional.

**Returns**

- `dict[str, str]`: What went wrong, by list; empty when all is well.

### Filter.load_family

```python
load_family() -> list[str]
```

Read the lists that the family rules need.

**Returns**

- `list[str]`: Those that aren't there yet.

### Filter._rules_for

```python
_rules_for(device: str) -> dict
```

The family rules of a device.

**Arguments**

- `device` (`str`): Its lasting name.

**Returns**

- `dict`: They; empty when it has none.

### Filter.bedtime

```python
bedtime(device: str) -> bool
```

Whether it is time to sleep for a device.

**Arguments**

- `device` (`str`): Its lasting name.

**Returns**

- `bool`: True if so.

### Filter._safe_for

```python
_safe_for(name: str, device: str) -> str
```

The strict address of a search engine, for a device that shall get it.

**Arguments**

- `name` (`str`): The name that was asked for.
- `device` (`str`): Who asks.

**Returns**

- `str`: The name to ask for instead; "" when nothing changes.

### Filter._forget

```python
_forget() -> None
```

Drop the kept answers, after a rule changed.

### Filter._in

```python
_in(name: str, names: Iterable[str]) -> str
```

The entry that covers a name: itself or a parent.

**Arguments**

- `name` (`str`): The name.
- `names` (`Iterable[str]`): A set of names.

**Returns**

- `str`: The entry; empty when there is none.

### Filter.verdict

```python
verdict(name: str, device: str='') -> tuple[str, str]
```

Why a name would be blocked for a device.

**Arguments**

- `name` (`str`): The name.
- `device` (`str`): The device's lasting name. Defaults to ``''``.

**Returns**

- `tuple[str, str]`: The group and the entry that covers it; both empty when it is let through.

### Filter.rule

```python
rule(what: str, name: str) -> str
```

Add one of your own rules.

**Arguments**

- `what` (`str`): ``allow``, ``block`` or ``forget``.
- `name` (`str`): A site, also as an address with ``https://``.

**Returns**

- `str`: The site as it was understood.

**Raises**

- `ValueError`: When it isn't a site.

### Filter.answer

```python
answer(asked: bytes, client: str='127.0.0.1', wait: bool=True) -> Optional[bytes]
```

Answer one question.

**Arguments**

- `asked` (`bytes`): The message.
- `client` (`str`): Who asks. Defaults to this computer.
- `wait` (`bool`): Whether the outside may be asked. Defaults to ``True``.

**Returns**

- `Optional[bytes]`: The answer; empty bytes when there is none to give, None when only the outside knows.

### Filter._note

```python
_note(device: str, group: str='', name: str='', again: bool=False) -> None
```

Count a question.

**Arguments**

- `device` (`str`): Who asked.
- `group` (`str`): Why it was blocked; empty when it wasn't. Defaults to ``''``.
- `name` (`str`): What was blocked. Defaults to ``''``.
- `again` (`bool`): The question itself was counted already. Defaults to ``False``.

### Filter.take

```python
take() -> dict
```

The numbers since the last time, and start again from zero.

**Returns**

- `dict`: ``count``, ``names`` and ``by``.

### Filter.start

```python
start(addresses: Iterable[str], port: int=53) -> list[tuple[str, int]]
```

Listen for questions.

**Arguments**

- `addresses` (`Iterable[str]`): This computer's addresses in your networks.
- `port` (`int`): The port; 0 picks one, for tests. Defaults to ``53``.

**Returns**

- `list[tuple[str, int]]`: Where it listens.

**Raises**

- `OSError`: When it can't listen anywhere.

### Filter.stop

```python
stop() -> None
```

Stop listening.

### Filter._udp

```python
_udp(sock: socket.socket, pool: ThreadPoolExecutor, room: threading.BoundedSemaphore, stop: threading.Event) -> None
```

Take questions until told to stop. What is known here is answered at once; the rest goes to helpers.

**Arguments**

- `sock` (`socket.socket`): Where they arrive.
- `pool` (`ThreadPoolExecutor`): The helpers.
- `room` (`threading.BoundedSemaphore`): How many may wait.
- `stop` (`threading.Event`): Ends it.

### Filter._send

```python
_send(sock: socket.socket, asked: bytes, got: Optional[bytes], who: tuple) -> None
```

Send an answer; one too long for this way tells the asker to come back with TCP.

**Arguments**

- `sock` (`socket.socket`): The socket.
- `asked` (`bytes`): The question.
- `got` (`Optional[bytes]`): The answer.
- `who` (`tuple`): Who asked.

### Filter._tcp

```python
_tcp(sock: socket.socket, pool: ThreadPoolExecutor, room: threading.BoundedSemaphore, stop: threading.Event) -> None
```

The same for long answers.

**Arguments**

- `sock` (`socket.socket`): Where they connect.
- `pool` (`ThreadPoolExecutor`): The helpers.
- `room` (`threading.BoundedSemaphore`): How many may wait.
- `stop` (`threading.Event`): Ends it.

## _inside

```python
_inside(address: str) -> bool
```

Whether an address points into a home network or this computer. 0.0.0.0 and Tailscale's own range don't count.

**Arguments**

- `address` (`str`): The address to look at.

**Returns**

- `bool`: True if so.

## _own_reverse

```python
_own_reverse(name: str) -> bool
```

Whether a reverse name asks about an address in your home.

**Arguments**

- `name` (`str`): Such as ``5.1.168.192.in-addr.arpa``.

**Returns**

- `bool`: True if so.

## _aged

```python
_aged(rest: bytes, seconds: int) -> bytes
```

A kept answer with its lifetimes shortened by the time that passed.

**Arguments**

- `rest` (`bytes`): The answer without its number.
- `seconds` (`int`): How long ago it came.

**Returns**

- `bytes`: The answer.

## _download

```python
_download(url: str) -> bytes
```

Fetch a list.

**Arguments**

- `url` (`str`): Its address.

**Returns**

- `bytes`: The list.

**Raises**

- `OSError`: When it can't be fetched or is far too long.
