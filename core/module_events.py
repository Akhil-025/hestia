"""
core/module_events.py

Module-to-module events through the bus, without modules ever
calling each other.

Why
---
``core/event_bus.py`` also carries front-end notifications (``speak``,
``wake_detected``, ``morning_brief_requested``). This layer adds facts that
modules publish about what they have done, so "when I log a workout, Artemis
should know" never needs one module to import another, which the architecture
forbids.

The contract
------------
* A module PUBLISHES with ``self.events.publish("expense_logged", {...})``. The
  orchestrator injects ``module.events`` when the module registers. The topic on
  the bus is ``"<module>.<event>"`` (``"pluto.expense_logged"``).
* A module SUBSCRIBES by declaring a class attribute::

      EVENT_SUBSCRIPTIONS = {"pluto.expense_logged": "on_expense_logged"}

  and a method ``on_expense_logged(self, envelope: dict) -> None``. A pattern
  ending in ``.*`` (``"pluto.*"``) matches every event from that module.
* The subscriber is given a plain-data *envelope*, never a reference to the
  publisher: ``id`` (increasing int), ``uid`` (globally unique), ``topic``,
  ``type`` (the canonical ``noun.verb`` name from ``contracts/events``),
  ``source``, ``ts``, ``payload``, ``subject_ref``, ``schema_version``,
  ``correlation_id`` (the user request), ``causation_id`` (the event that led
  to this one) and ``sensitivity``.
* Contracts (``core/event_contracts.py``): an event with a contract may only be
  published by its owner and only with a valid payload; anything else is
  refused and recorded. A subscription may name the topic
  (``artemis.habit_completed``) or the type (``habit.completed``).
* Delivery is at-least-once safe: each subscriber ignores an envelope ``uid``
  it has already handled.
* Delivery is asynchronous (the bus's worker pool), so a slow or failing
  subscriber can never delay or break the publisher, and a module is never
  handed its own events back. A failing subscriber counts toward its module's
  circuit breaker (the same breakers a normal dispatch uses), and the failure
  is recorded in the ledger as a dead letter instead of vanishing into a log.
* The orchestrator itself publishes ``intent.handled`` for every dispatched
  intent: ``{"module", "intent", "ok", "ms"}``.

Subscriber methods run on bus worker threads: they must be thread-safe.
"""
from __future__ import annotations

import itertools
import logging
import re
import threading
import time
from collections import Counter, deque
from typing import Any, Callable, Deque, Optional

logger = logging.getLogger(__name__)

_EVENT_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")

_ids = itertools.count(1)


def make_envelope(topic: str, source: str, payload: Any, *, type_name: Optional[str] = None,
                  subject_ref: Optional[dict] = None, schema_version: int = 1,
                  sensitivity: str = "normal") -> dict:
    """Build an event envelope.

    The correlation and causation ids are taken from the current trace
    (``core/trace.py``).

    Args:
        topic (str): Bus topic, ``<module>.<event>``.
        source (str): The publishing module.
        payload (Any): Event payload; None becomes ``{}``.
        type_name (Optional[str]): Canonical ``noun.verb`` type; defaults to the topic.
        subject_ref (Optional[dict]): Reference to the thing the event is about, such as
            ``{"noun": "expense", "id": 42}``. Optional.
        schema_version (int): Version of the payload schema. Defaults to ``1``.
        sensitivity (str): ``normal``, ``private`` or ``secret``. Defaults to ``'normal'``.

    Returns:
        dict: A dictionary with ``id``, ``uid``, ``topic``, ``type``, ``source``, ``ts``,
            ``payload``, ``subject_ref``, ``schema_version``, ``correlation_id``, ``causation_id``
            and ``sensitivity``.
    """
    from core import trace
    return {
        "id": next(_ids), "uid": trace.new_id(), "topic": topic, "type": type_name or topic,
        "source": source, "ts": time.time(), "payload": payload if payload is not None else {},
        "subject_ref": subject_ref, "schema_version": schema_version,
        "correlation_id": trace.current_correlation(), "causation_id": trace.current_causation(),
        "sensitivity": sensitivity,
    }


class EventLedger:
    """Bounded record of what was published and what failed to be delivered.

    Subscribes to the bus wildcard, so it sees every event from every source
    (including the audio/heartbeat ones), but only keeps the envelope metadata
    for module events and counts the rest.
    """

    def __init__(self, size: int = 200) -> None:
        """Initialise the ``EventLedger``.

        Args:
            size (int): How many events to remember. Defaults to ``200``.
        """
        self._lock = threading.Lock()
        self._recent: Deque[dict] = deque(maxlen=size)
        self._dead: Deque[dict] = deque(maxlen=size)
        self._refused: Deque[dict] = deque(maxlen=size)
        self._counts: Counter = Counter()

    def __call__(self, data: Any) -> None:       # bus wildcard callback
        """Listen to every event without doing anything, so that the event bus passes them all on.

        Args:
            data (Any): Input data.
        """
        pass

    def record_published(self, envelope: dict) -> None:
        """Note that an event was sent, without its content.

        Args:
            envelope (dict): The message with its number, sender and content.
        """
        with self._lock:
            self._counts[envelope["topic"]] += 1
            self._recent.append({k: envelope.get(k) for k in ("id", "topic", "type", "source", "ts", "correlation_id")})

    def record_dead_letter(self, envelope: dict, subscriber: str, error: BaseException) -> None:
        """Note that a listener failed to handle an event.

        Args:
            envelope (dict): The message with its number, sender and content.
            subscriber (str): Who should have heard it.
            error (BaseException): What went wrong.
        """
        with self._lock:
            self._dead.append({
                "id": envelope.get("id"), "topic": envelope.get("topic"),
                "subscriber": subscriber, "error": f"{type(error).__name__}: {error}",
                "ts": time.time(),
            })

    def record_refused(self, source: str, event: str, reason: str) -> None:
        """Record an event a module tried to publish but was not allowed to.

        Args:
            source (str): The module that tried to publish.
            event (str): The event name or type.
            reason (str): Why it was refused.
        """
        with self._lock:
            self._refused.append({"source": source, "event": event, "reason": reason, "ts": time.time()})

    def refused(self) -> list[dict]:
        """Return the refused publishes, oldest first.

        Returns:
            list[dict]: One dict per refusal with ``source``, ``event``, ``reason`` and ``ts``.
        """
        with self._lock:
            return list(self._refused)

    def recent(self, limit: int = 20) -> list[dict]:
        """List the latest events.

        Args:
            limit (int): Maximum number of items to return. Defaults to ``20``.

        Returns:
            list[dict]: The latest events.
        """
        with self._lock:
            return list(self._recent)[-limit:]

    def dead_letters(self) -> list[dict]:
        """List the events that a listener failed on.

        Returns:
            list[dict]: The events that a listener failed on.
        """
        with self._lock:
            return list(self._dead)

    def counts(self) -> dict[str, int]:
        """Count the events of each topic.

        Returns:
            dict[str, int]: What was collected, with ``str`` keys.
        """
        with self._lock:
            return dict(self._counts)

    def summary(self) -> str:
        """Say in a sentence how many events were sent and which were most common.

        Returns:
            str: The finished text.
        """
        counts, dead = self.counts(), self.dead_letters()
        if not counts:
            return "No module events have been published yet."
        top = ", ".join(f"{t} x{n}" for t, n in Counter(counts).most_common(5))
        tail = f" {len(dead)} delivery failure(s) recorded." if dead else ""
        return f"{sum(counts.values())} module event(s) published; most common: {top}.{tail}"


class ModuleEventPort:
    """The publishing handle a module gets as ``self.events``."""

    def __init__(self, bus, module: str, ledger: Optional[EventLedger] = None) -> None:
        """Initialise the ``ModuleEventPort``.

        Args:
            bus: Event bus to publish to.
            module (str): The module to work with.
            ledger (Optional[EventLedger]): Remembers which events were handled. Optional.
        """
        self._bus = bus
        self._module = module
        self._ledger = ledger

    def publish(self, event: str, payload: Optional[dict] = None, *,
                subject_ref: Optional[dict] = None) -> Optional[int]:
        """Publish an event from this module.

        *event* is the module-local name (``habit_completed``, published as
        ``<module>.habit_completed``) or a contracted type (``alert.raised``).
        Never raises: publishing must not break a handler that has already done
        its real work, so a refused event is logged and recorded instead.

        Args:
            event (str): Event name or contracted type.
            payload (Optional[dict]): Event payload. Optional.
            subject_ref (Optional[dict]): Reference to the thing the event is about. Optional.

        Returns:
            Optional[int]: The envelope id, or None when the event was refused.
        """
        if not isinstance(event, str) or not _EVENT_RE.match(event):
            logger.warning("%s: ignoring event with invalid name %r.", self._module, event)
            return None
        from core.event_contracts import registry
        contract = registry().resolve(self._module, event)
        payload = payload if payload is not None else {}
        if contract is None:
            if "." in event:
                logger.warning("%s: %r is not a contracted event type; refused.", self._module, event)
                self._refuse(event, "no contract for this type")
                return None
            env = make_envelope(f"{self._module}.{event}", self._module, payload, subject_ref=subject_ref)
        else:
            if not contract.may_publish(self._module):
                logger.warning("%s may not publish %s (owned by %s).", self._module, contract.type_name, contract.owner)
                self._refuse(contract.type_name, f"owned by {contract.owner}")
                return None
            problems = contract.validate_payload(payload)
            if problems:
                logger.warning("%s: refused %s: %s", self._module, contract.type_name, "; ".join(problems))
                self._refuse(contract.type_name, "; ".join(problems))
                return None
            env = make_envelope(contract.topic_for(self._module), self._module, payload,
                                type_name=contract.type_name, subject_ref=subject_ref,
                                schema_version=contract.schema_version, sensitivity=contract.sensitivity)
        publish_envelope(self._bus, self._ledger, env)
        return env["id"]

    def _refuse(self, event: str, reason: str) -> None:
        """Record a refused publish in the ledger.

        Args:
            event (str): The event name or type that was refused.
            reason (str): Why it was refused.
        """
        if self._ledger is not None:
            self._ledger.record_refused(self._module, event, reason)


def publish_envelope(bus, ledger: Optional[EventLedger], env: dict) -> None:
    """Note an event in the ledger and send it to whoever listens.

    Args:
        bus: Event bus to publish to.
        ledger (Optional[EventLedger]): Remembers which events were handled.
        env (dict): The environment variables; the real ones when left out.
    """
    if ledger is not None:
        ledger.record_published(env)
    try:
        bus.emit(env["topic"], env)
    except Exception:
        logger.exception("Could not publish %s.", env.get("topic"))


def _bus_key(pattern: str) -> str:
    """Return the bus event a subscription *pattern* must listen on.

    Wildcards and shared contract types listen on ``*``; a contracted type
    listens on its contract's topic; anything else is already a topic.

    Args:
        pattern (str): The subscription pattern.

    Returns:
        str: The bus event name to register on.
    """
    if _is_wild(pattern):
        return "*"
    from core.event_contracts import registry
    contract = registry().get(pattern)
    if contract is not None:
        return "*" if "*" in contract.topic else contract.topic
    return pattern


def topic_matches(pattern: str, topic: str) -> bool:
    """Whether an event's topic fits a pattern such as ``apollo.*``.

    Args:
        pattern (str): Pattern to match.
        topic (str): The name of the event.

    Returns:
        bool: True if an event's topic fits a pattern such as ``apollo.*``, otherwise False.
    """
    if pattern == "*":
        return True
    if pattern.endswith(".*"):
        return topic.startswith(pattern[:-1])
    return pattern == topic


def _is_wild(pattern: str) -> bool:
    """Return whether wild.

    Args:
        pattern (str): Pattern to match.

    Returns:
        bool: True if wild, otherwise False.
    """
    return pattern == "*" or pattern.endswith(".*")


def valid_pattern(pattern: str) -> bool:
    """Whether a pattern is well formed.

    Args:
        pattern (str): Pattern to match.

    Returns:
        bool: True if a pattern is well formed, otherwise False.
    """
    if pattern == "*":
        return True
    base = pattern[:-2] if pattern.endswith(".*") else pattern
    return bool(_EVENT_RE.match(base)) and "." in pattern


class ModuleEventWiring:
    """Connects modules' ``EVENT_SUBSCRIPTIONS`` to the bus.

    Owned by the orchestrator. ``guard`` is the orchestrator's circuit-breaker
    hook: ``guard.before(module)`` raises when the module's breaker is open,
    ``guard.success(module)`` / ``guard.failure(module)`` record the outcome.
    """

    def __init__(self, bus, guard, ledger: Optional[EventLedger] = None) -> None:
        """Initialise the ``ModuleEventWiring``.

        Args:
            bus: Event bus to publish to.
            guard: Notices events that answer each other without end.
            ledger (Optional[EventLedger]): Remembers which events were handled. Optional.
        """
        self.bus = bus
        self.guard = guard
        self.ledger = ledger or EventLedger()
        self._subs: dict[str, list[tuple[str, Callable]]] = {}
        self._lock = threading.Lock()

    def attach(self, module) -> list[str]:
        """Give *module* its publishing port and subscribe its handlers.
        Returns the patterns subscribed. Bad declarations are skipped with a
        warning rather than failing registration.

        Args:
            module: The module.

        Returns:
            list[str]: The patterns subscribed.
        """
        name = module.name
        try:
            module.events = ModuleEventPort(self.bus, name, self.ledger)
        except Exception:        # a module using __slots__, say
            logger.debug("Could not set .events on %s.", name)
        declared = getattr(module, "EVENT_SUBSCRIPTIONS", None) or {}
        self.detach(name)
        patterns: list[str] = []
        for pattern, method_name in declared.items():
            handler = getattr(module, method_name, None)
            if not valid_pattern(pattern) or not callable(handler):
                logger.warning("%s: skipping subscription %r -> %r (invalid pattern or missing method).",
                               name, pattern, method_name)
                continue
            cb = self._make_callback(name, pattern, handler)
            key = _bus_key(pattern)
            self.bus.on(key, cb)
            with self._lock:
                self._subs.setdefault(name, []).append((key, cb))
            patterns.append(pattern)
        return patterns

    def detach(self, name: str) -> None:
        """Stop a module from listening.

        Args:
            name (str): Name to use.
        """
        with self._lock:
            subs = self._subs.pop(name, [])
        for key, cb in subs:
            try:
                self.bus.off(key, cb)
            except Exception:
                logging.getLogger(__name__).debug("ignored error in detach", exc_info=True)

    def _make_callback(self, module: str, pattern: str, handler: Callable) -> Callable:
        """Build a callback.

        Args:
            module (str): The module to work with.
            pattern (str): Pattern to match.
            handler (Callable): Handler to call.

        Returns:
            Callable: A callback.
        """
        seen: dict = {}
        seen_lock = threading.Lock()

        def _deliver(data: Any) -> None:
            """Hand an event to a module's handler, through its circuit breaker.

            Args:
                data (Any): Input data.
            """
            if not isinstance(data, dict) or "topic" not in data or "source" not in data:
                return                     # not a module envelope (e.g. "speak")
            if data["source"] == module:
                return
            if not (topic_matches(pattern, data["topic"])
                    or (data.get("type") and data["type"] != data["topic"] and topic_matches(pattern, data["type"]))):
                return
            uid = data.get("uid")
            if uid is not None:
                with seen_lock:
                    if uid in seen:
                        return             # redelivered: handlers must be idempotent, so skip it
                    seen[uid] = None
                    if len(seen) > 4096:
                        seen.pop(next(iter(seen)))
            try:
                self.guard.before(module)
            except Exception:
                self.ledger.record_dead_letter(data, module, RuntimeError("module breaker open"))
                return
            try:
                from core import trace
                with trace.caused_by(data):
                    handler(data)
            except Exception as exc:
                logger.exception("%s failed handling %s.", module, data.get("topic"))
                self.guard.failure(module)
                self.ledger.record_dead_letter(data, module, exc)
                return
            self.guard.success(module)
        _deliver.__qualname__ = f"{module}.event[{pattern}]"
        return _deliver

    def subscriptions(self) -> dict[str, list[str]]:
        """List which module listens to what.

        Returns:
            dict[str, list[str]]: Which module listens to what.
        """
        with self._lock:
            return {m: [cb.__qualname__.split("[", 1)[1].rstrip("]") for _, cb in subs] for m, subs in self._subs.items()}
