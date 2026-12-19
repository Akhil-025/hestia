"""
core/trace.py

Request tracing: one ``correlation_id`` follows a user request through routing,
plans, events and every module it touches, and a ``causation_id`` records which
event led to the current piece of work.

Both live in context variables, so they follow the code path (including
threads started with :func:`run_in_context`) without being passed by hand.
"""
from __future__ import annotations

import contextlib
import contextvars
import uuid
from typing import Any, Callable, Iterator, Optional

_correlation: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("hestia_correlation", default=None)
_causation: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("hestia_causation", default=None)


def new_id() -> str:
    """Return a new random identifier.

    Returns:
        str: A 32-character hexadecimal id.
    """
    return uuid.uuid4().hex


def current_correlation() -> Optional[str]:
    """Return the correlation id of the request being handled, if any.

    Returns:
        Optional[str]: The correlation id, or None outside a traced request.
    """
    return _correlation.get()


def current_causation() -> Optional[str]:
    """Return the id of the event that caused the current work, if any.

    Returns:
        Optional[str]: The event id, or None when the work was not triggered by an event.
    """
    return _causation.get()


@contextlib.contextmanager
def request(correlation_id: Optional[str] = None) -> Iterator[str]:
    """Trace one request: everything inside shares one correlation id.

    An id already in force is kept, so nested calls (a plan step inside a
    request) stay on the same trace.

    Args:
        correlation_id (Optional[str]): Id to use; a new one is made when omitted and none is active.

    Yields:
        str: The correlation id in force inside the block.
    """
    cid = correlation_id or _correlation.get() or new_id()
    token = _correlation.set(cid)
    try:
        yield cid
    finally:
        _correlation.reset(token)


@contextlib.contextmanager
def caused_by(envelope: dict) -> Iterator[None]:
    """Mark the work inside the block as caused by *envelope*.

    The envelope's correlation id is adopted too, so a chain of events keeps
    the id of the request that started it.

    Args:
        envelope (dict): The event envelope being handled.

    Yields:
        None: Nothing; the ids are set for the duration of the block.
    """
    cause = envelope.get("uid") or envelope.get("id")
    tok_cause = _causation.set(str(cause) if cause is not None else None)
    tok_corr = _correlation.set(envelope.get("correlation_id") or _correlation.get())
    try:
        yield
    finally:
        _causation.reset(tok_cause)
        _correlation.reset(tok_corr)


def run_in_context(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap *fn* so it runs with the trace ids that are active now.

    Use it when handing work to another thread.

    Args:
        fn (Callable[..., Any]): The function to wrap.

    Returns:
        Callable[..., Any]: A function that runs *fn* inside a copy of the current context.
    """
    ctx = contextvars.copy_context()

    def _run(*args: Any, **kwargs: Any) -> Any:
        """Run the wrapped function in the captured context.

        Args:
            *args: Extra positional arguments, passed through.
            **kwargs: Extra keyword arguments, passed through.

        Returns:
            Any: Whatever the wrapped function returns.
        """
        return ctx.run(fn, *args, **kwargs)

    return _run
