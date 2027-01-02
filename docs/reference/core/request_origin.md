# core/request_origin.py

[Source](../../../core/request_origin.py) · [Index](../README.md)

Whether the request being handled came from this computer or from somewhere else.

The Telegram bot and the web UI (for a browser on another device) mark their
requests as remote. Tethys reads the mark, so nobody can change the laptop from
a phone unless you allow that, and Aeolus reads who asked, so a family member
can be limited to some devices. A request nobody marked is local: voice, the
terminal and a browser on this computer.

It also keeps the request as you typed it. Hestia lower-cases what you say before
the modules see it, which is wrong for a script, a file name or a confirmation
phrase; ``as_typed`` gives the capitals back.

## Asker

```python
class Asker
```

The phone a request came from, when it can do things itself.

## asker

```python
asker() -> Optional[Asker]
```

The phone that asks, if it can do things itself.

**Returns**

- `Optional[Asker]`: The phone, or None for every other request.

## remember_typed

```python
remember_typed(text: str) -> None
```

Keep the request as it came in, for this request only.

**Arguments**

- `text` (`str`): What you typed or said.

## turn

```python
turn() -> int
```

How many requests came in since the start, from anybody. Two requests followed each other when their numbers do.

**Returns**

- `int`: The number of the present one.

## as_typed

```python
as_typed(text: str) -> str
```

A lower-cased text with the capitals you typed.

**Arguments**

- `text` (`str`): The request, or a part of it.

**Returns**

- `str`: The same words as typed; *text* unchanged when they aren't in the current request.

## remote_origin

```python
remote_origin() -> str
```

Where the current request came from, if not from this computer.

**Returns**

- `str`: Such as ``"telegram"``; empty for a local request.

## is_guest

```python
is_guest() -> bool
```

Whether the person asking is a guest or family member rather than you.

**Returns**

- `bool`: True for a member of the household with limited rights.

## is_shared

```python
is_shared() -> bool
```

Whether the request comes from a speaker that can't tell who is asking, such as an Echo.

**Returns**

- `bool`: True if anyone in the room could have asked.

## stays_silent

```python
stays_silent(module: str, intent: str='') -> bool
```

Whether a module doesn't answer the present request, because anyone in the room could hear it.

**Arguments**

- `module` (`str`): The module's name.
- `intent` (`str`): What is asked. Defaults to ``''``.

**Returns**

- `bool`: True if the module, or this ability of it, is private and the speaker is shared.

## request_user

```python
request_user() -> str
```

Who sent the current request, when the channel can tell people apart.

**Returns**

- `str`: The Telegram chat id; empty for every other channel.

## request_from

```python
request_from(origin: Optional[str], user: Any='', phone: Optional[Asker]=None) -> Iterator[None]
```

Mark everything done in this block as asked from *origin*.

**Arguments**

- `origin` (`Optional[str]`): Such as ``"telegram"``; empty or None for this computer. Optional.
- `user` (`Any`): Who asked, such as a Telegram chat id. Defaults to ``''``.
- `phone` (`Optional[Asker]`): The phone that asks, when it can do things itself. Optional.

**Yields**

- `None`: Nothing.

## stream_from

```python
stream_from(origin: Optional[str], fn: Callable[[str], Iterable[Any]], user: Any='', phone: Optional[Asker]=None) -> Callable[[str], Iterator[Any]]
```

Wrap a streaming handler so it is marked in whichever thread it runs.

**Arguments**

- `origin` (`Optional[str]`): Where the request came from. Optional.
- `fn` (`Callable[[str], Iterable[Any]]`): Takes the text and yields the reply.
- `user` (`Any`): Who asked. Defaults to ``''``.
- `phone` (`Optional[Asker]`): The phone that asks. Optional.

**Returns**

- `Callable[[str], Iterator[Any]]`: The same handler, marked.

## web_origin

```python
web_origin(address: Optional[str], headers: Any) -> str
```

The origin of a web request.

A request that came through a proxy or tunnel counts as remote even though it arrives from this computer.

**Arguments**

- `address` (`Optional[str]`): The client's address.
- `headers` (`Any`): The request headers.

**Returns**

- `str`: ``"web"`` for another device; empty for this computer.
