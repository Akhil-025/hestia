"""
core/request_origin.py

Whether the request being handled came from this computer or from somewhere else.

The Telegram bot and the web UI (for a browser on another device) mark their
requests as remote. Tethys reads the mark, so nobody can change the laptop from
a phone unless you allow that, and Aeolus reads who asked, so a family member
can be limited to some devices. A request nobody marked is local: voice, the
terminal and a browser on this computer.

It also keeps the request as you typed it. Hestia lower-cases what you say before
the modules see it, which is wrong for a script, a file name or a confirmation
phrase; ``as_typed`` gives the capitals back.
"""
from __future__ import annotations

import re
import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional

_remote: contextvars.ContextVar[str] = contextvars.ContextVar("hestia_request_origin", default="")
_user: contextvars.ContextVar[str] = contextvars.ContextVar("hestia_request_user", default="")


_asker: contextvars.ContextVar[Optional["Asker"]] = contextvars.ContextVar("hestia_request_asker", default=None)
_typed: contextvars.ContextVar[str] = contextvars.ContextVar("hestia_request_typed", default="")


#: Says whether a chat or user belongs to a guest; ``main.py`` sets it once the household is known.
guest_check: Callable[[str], bool] = lambda user: False
#: Speakers that anyone in the room can ask, such as an Echo, with a function that says which module and intent stay silent there.
shared_speakers: dict[str, Callable[[str, str], bool]] = {}


@dataclass
class Asker:
    """The phone a request came from, when it can do things itself."""

    can: frozenset
    contacts: bool = False                      # it looks numbers up by itself (Hestia's Android app)
    todo: list = field(default_factory=list)    # what it should do once it has the answer
    device: str = ""                            # its id in the device hub, when it has one


def asker() -> Optional[Asker]:
    """The phone that asks, if it can do things itself.

    Returns:
        Optional[Asker]: The phone, or None for every other request.
    """
    return _asker.get()


_count = 0


def remember_typed(text: str) -> None:
    """Keep the request as it came in, for this request only.

    Args:
        text (str): What you typed or said.
    """
    global _count
    _typed.set(text or "")
    _count += 1


def turn() -> int:
    """How many requests came in since the start, from anybody. Two requests followed each other when their numbers do.

    Returns:
        int: The number of the present one.
    """
    return _count


def as_typed(text: str) -> str:
    """A lower-cased text with the capitals you typed.

    Args:
        text (str): The request, or a part of it.

    Returns:
        str: The same words as typed; *text* unchanged when they aren't in the current request.
    """
    whole = _typed.get()
    low = whole.lower()
    i = low.find(text.lower()) if text and len(low) == len(whole) else -1
    if i >= 0:
        return whole[i:i + len(text)]
    words = {w.lower(): w for w in whole.split()} if text and whole else {}                     # a slip was repaired in between: word by word
    return re.sub(r"\S+", lambda m: words.get(m[0].lower(), m[0]), text) if words else text


def remote_origin() -> str:
    """Where the current request came from, if not from this computer.

    Returns:
        str: Such as ``"telegram"``; empty for a local request.
    """
    return _remote.get()


def is_guest() -> bool:
    """Whether the person asking is a guest or family member rather than you.

    Returns:
        bool: True for a member of the household with limited rights.
    """
    return bool(guest_check(request_user()))


def is_shared() -> bool:
    """Whether the request comes from a speaker that can't tell who is asking, such as an Echo.

    Returns:
        bool: True if anyone in the room could have asked.
    """
    return request_user() in shared_speakers


def stays_silent(module: str, intent: str = "") -> bool:
    """Whether a module doesn't answer the present request, because anyone in the room could hear it.

    Args:
        module (str): The module's name.
        intent (str): What is asked. Defaults to ``''``.

    Returns:
        bool: True if the module, or this ability of it, is private and the speaker is shared.
    """
    rule = shared_speakers.get(request_user())
    return rule is not None and bool(rule(module, intent))


def request_user() -> str:
    """Who sent the current request, when the channel can tell people apart.

    Returns:
        str: The Telegram chat id; empty for every other channel.
    """
    return _user.get()


@contextmanager
def request_from(origin: Optional[str], user: Any = "", phone: Optional[Asker] = None) -> Iterator[None]:
    """Mark everything done in this block as asked from *origin*.

    Args:
        origin (Optional[str]): Such as ``"telegram"``; empty or None for this computer. Optional.
        user (Any): Who asked, such as a Telegram chat id. Defaults to ``''``.
        phone (Optional[Asker]): The phone that asks, when it can do things itself. Optional.

    Yields:
        None: Nothing.
    """
    tokens = (_remote, _remote.set(origin or "")), (_user, _user.set(str(user or ""))), (_asker, _asker.set(phone))
    try:
        yield
    finally:
        for var, token in tokens:
            try:
                var.reset(token)
            except ValueError:                    # a generator closed from another context
                var.set(None if var is _asker else "")


def stream_from(origin: Optional[str], fn: Callable[[str], Iterable[Any]], user: Any = "", phone: Optional[Asker] = None) -> Callable[[str], Iterator[Any]]:
    """Wrap a streaming handler so it is marked in whichever thread it runs.

    Args:
        origin (Optional[str]): Where the request came from. Optional.
        fn (Callable[[str], Iterable[Any]]): Takes the text and yields the reply.
        user (Any): Who asked. Defaults to ``''``.
        phone (Optional[Asker]): The phone that asks. Optional.

    Returns:
        Callable[[str], Iterator[Any]]: The same handler, marked.
    """
    def run(text: str) -> Iterator[Any]:
        """Run the handler with the mark set.

        Args:
            text (str): The request.

        Yields:
            Any: Each piece of the reply.
        """
        pieces = iter(())
        with request_from(origin, user, phone):
            pieces = iter(fn(text))
        while True:
            with request_from(origin, user, phone):            # set again for each step: a caller may resume us elsewhere
                try:
                    piece = next(pieces)
                except StopIteration:
                    return
            yield piece
    return run


def web_origin(address: Optional[str], headers: Any) -> str:
    """The origin of a web request.

    A request that came through a proxy or tunnel counts as remote even though it arrives from this computer.

    Args:
        address (Optional[str]): The client's address.
        headers (Any): The request headers.

    Returns:
        str: ``"web"`` for another device; empty for this computer.
    """
    if any(headers.get(h) for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Cf-Connecting-Ip")):
        return "web"
    a = (address or "").removeprefix("::ffff:")
    return "" if a == "::1" or a.startswith("127.") else "web"
