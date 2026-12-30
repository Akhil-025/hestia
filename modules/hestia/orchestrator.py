"""
modules/hestia/orchestrator.py

HestiaOrchestrator: routes queries through Hecate to registered modules.

Responsibilities
----------------
- Accept module registrations during startup.
- Accept a Hecate routing engine.
- For each query: normalise intent → enrich context → dispatch → optionally
  synthesise → update rolling context → return a plain string response.

Hestia (main.py) owns initialisation and wiring.
Orchestrator owns dispatch logic only.
"""
from __future__ import annotations

import re
import threading
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from modules.base import BaseModule
from modules.hecate.engine import HecateEngine
from modules.hecate.intent_registry import strip_module_prefix as _strip_module_prefix
from modules.hecate.intent_registry import (
    DESTRUCTIVE, EXTERNAL, INTENT_MODULE_MAP, ORCHESTRATOR_CONFIRMED, READ, WRITE, risk_for,
)


def _registry_name(module: str, intent: str) -> str:
    """The registry's name for *intent* as dispatched to *module*. Dispatch strips the module prefix
    ("iris_forget_faces" -> "forget_faces"), but the risk table and ORCHESTRATOR_CONFIRMED use registry names, so
    checking the stripped name let five destructive intents skip their confirmation step.

    Args:
        module (str): The name of the module.
        intent (str): What the request is about, such as ``chronos_set_reminder``.

    Returns:
        str: The registry's name for *intent* as dispatched to *module*.
    """
    if intent in INTENT_MODULE_MAP:
        return intent
    prefixed = f"{module}_{intent}"
    return prefixed if INTENT_MODULE_MAP.get(prefixed) == module else intent
from core import later
from core.circuit_breaker import CircuitBreakerOpen, CircuitBreakerRegistry
from core.entity_coerce import coerce_entities

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Module-prefix stripping now lives in modules/hecate/intent_registry.py —
# a single source of truth shared with Hecate's router and the NLU's intent
# whitelist, instead of a fourth independent copy of the same prefix tuple
# living here. See that file's module docstring for the drift this used to
# cause (intents that existed in a module's own _INTENTS set but were
# missing from one or more of these copies, making them unreachable).

_FALLBACK_DECISION: dict[str, Any] = {
    "primary": "core",
    "secondary": [],
    "confidence": 0.5,
    "reason": "hecate unavailable",
    "synthesize": False,
}

_MAX_RECENT_INTENTS = 10
_GENERIC_ERROR = "I'm sorry, something went wrong. Please try again."

# ---------------------------------------------------------------------------
# Confirmation gating
# ---------------------------------------------------------------------------
# Some intents are irreversible or externally visible enough (sending an
# email, deleting every saved note, forgetting a remembered fact) that a
# single misheard word from STT — or a bad NLU guess — shouldn't be enough
# to actually do them. Those handlers don't perform the action on their
# first call; instead they return `needs_confirmation=True` with the
# `confirm_intent`/`confirm_entities` needed to actually execute it, and the
# orchestrator holds that as pending state until the very next query either
# confirms or cancels it (or it expires, below). See
# HestiaOrchestrator._execute_confirmed / _classify_yes_no.
_CONFIRMATION_TTL_SECONDS = 120

# Phrases that cancel a pending slot-fill instead of being taken as the
# literal missing value — "never mind" as an email recipient
# would be a strange thing to actually try sending to.
_CANCEL_PHRASES = frozenset({
    "never mind", "nevermind", "cancel", "forget it", "nvm", "stop",
})

_AFFIRMATIVE_PHRASES: frozenset[str] = frozenset(
    {
        "yes", "yeah", "yea", "yep", "yup", "confirm", "confirmed",
        "do it", "send it", "go ahead", "sure", "please do",
        "affirmative", "ok", "okay", "correct", "proceed",
    }
)
_NEGATIVE_PHRASES: frozenset[str] = frozenset(
    {
        "no", "nope", "nah", "cancel", "don't", "do not", "stop",
        "never mind", "nevermind", "negative", "abort",
    }
)
def _classify_yes_no(text: str) -> Optional[bool]:
    """Read a short reply as yes or no. Only clear words count.

    Args:
        text (str): The reply.

    Returns:
        Optional[bool]: True for yes, False for no, None for anything else.
    """
    reply = " ".join(text.casefold().replace("’", "'").replace(",", " ").split())
    reply = reply.rstrip(".!").strip()
    if reply in _NEGATIVE_PHRASES | {"no thanks", "cancel that", "cancel it"}:
        return False
    if reply in _AFFIRMATIVE_PHRASES | {"yes please", "ok go ahead", "okay go ahead"}:
        return True
    return None


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class OrchestratorError(Exception):
    """Base exception for orchestrator failures."""


class ModuleNotRegisteredError(OrchestratorError):
    """Raised when a required module is not found in the registry."""


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass
class DispatchResult:
    """Normalised output from a module's handle() call."""

    response: str
    data: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    context_update: dict[str, Any] = field(default_factory=dict)
    # Confirmation-gating fields — see "Confirmation gating" above. Unset
    # (needs_confirmation=False) for the overwhelming majority of handlers;
    # only irreversible/externally-visible actions set these.
    needs_confirmation: bool = False
    confirm_intent: Optional[str] = None
    confirm_entities: dict[str, Any] = field(default_factory=dict)
    confirm_label: str = "do that"


@dataclass
class PendingSlotFill:
    """
    A single missing entity value a module is waiting on.

    Distinct from PendingConfirmation: that one waits for a yes/no verdict
    on an already-fully-specified action; this one waits for the ONE
    piece of information (a recipient, a title, a body) a module said it
    was missing before it could even form a request to confirm. The
    entire next raw query is taken verbatim as that value — see
    HestiaOrchestrator._resolve_pending_slot for why that's the right
    contract here even though it isn't for yes/no.
    """

    module: str
    intent: str
    entities: dict[str, Any]
    missing_slot: str
    created_at: float


def _who_asks() -> tuple[str, str, str]:
    """Where a request comes from, so that only the same place can answer a question it raised.

    Returns:
        tuple[str, str, str]: The channel, the person or chat, and the device; all empty at this computer.
    """
    from core.request_origin import asker, remote_origin, request_user
    phone = asker()
    return remote_origin(), str(request_user() or ""), str(getattr(phone, "device", "") or "")


#: Words that answer a question; other words an answer can begin with ("go", "stop", "cancel") also begin requests.
_ANSWER_WORDS = frozenset("yes yeah yep yup sure ok okay no nope nah".split())


@dataclass
class PendingConfirmation:
    """
    A confirmation-gated action awaiting the user's next reply.

    Held as single, instance-level state on the orchestrator (not per-
    session) because Hestia is a single-user, single-conversation
    assistant — see HestiaOrchestrator's class docstring.
    """

    module: str
    intent: str
    entities: dict[str, Any]
    label: str
    created_at: float
    asked_by: tuple = field(default_factory=_who_asks)


@dataclass
class OrchestratorContext:
    """
    Rolling context passed to every module on each turn.

    Kept as a dataclass so the shape is explicit and type-checked.
    """

    recent_intents: list[str] = field(default_factory=list)
    entities: dict[str, Any] = field(default_factory=dict)
    active_modules: list[str] = field(default_factory=list)
    time_context: dict[str, Any] = field(default_factory=dict)
    memory_context: dict[str, Any] = field(default_factory=dict)
    # Wall-clock time of the last dispatch, used to detect a
    # session gap — see maybe_expire_session below. 0.0 means "no turn
    # yet", which is deliberately never treated as a gap on the very first
    # query of a run.
    last_active: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """The conversation so far as a plain dict, as the modules get it.

        Returns:
            dict[str, Any]: A dictionary with ``recent_intents``, ``entities``, ``active_modules``,
                ``time_context`` and ``memory_context``.
        """
        return {
            "recent_intents": list(self.recent_intents),
            "entities": dict(self.entities),
            "active_modules": list(self.active_modules),
            "time_context": dict(self.time_context),
            "memory_context": dict(self.memory_context),
        }

    def push_intent(self, intent: str) -> None:
        """Remember what was asked last; only the latest stay.

        Args:
            intent (str): Intent name.
        """
        self.recent_intents.append(intent)
        if len(self.recent_intents) > _MAX_RECENT_INTENTS:
            self.recent_intents = self.recent_intents[-_MAX_RECENT_INTENTS:]

    def apply_update(self, update: dict[str, Any]) -> None:
        """Take over what a module wants to be remembered; unknown fields are refused.

        Args:
            update (dict[str, Any]): The incoming Telegram update.
        """
        for key, value in update.items():
            if hasattr(self, key):
                if key == "recent_intents" and not isinstance(value, list):
                    continue
                setattr(self, key, value)
            else:
                logger.warning(
                    "context_update contains unknown key %r; ignoring.", key
                )

    def maybe_expire_session(self, now: float, ttl_seconds: float) -> bool:
        """Clear conversational state (recent_intents, entities,
        time_context, memory_context — everything EXCEPT active_modules,
        which is process-lifetime registration state, not conversation
        state) if more than *ttl_seconds* has elapsed since the last turn.

        Returns True if a reset happened. Called at the top of every
        dispatch: without this, "add it to my list" three
        hours after an unrelated conversation about a completely different
        topic still had that topic's entities and recent_intents sitting
        in context, because nothing ever cleared them between turns short
        of a full restart.

        Args:
            now (float): Current time (injectable for tests).
            ttl_seconds (float): How many seconds it counts.

        Returns:
            bool: True if that was done, otherwise False.
        """
        if ttl_seconds <= 0 or self.last_active <= 0.0:
            self.last_active = now
            return False

        gap = now - self.last_active
        self.last_active = now
        if gap <= ttl_seconds:
            return False

        self.recent_intents = []
        self.entities = {}
        self.time_context = {}
        self.memory_context = {}
        logger.info(
            "Session expired after a %.0fs gap (ttl=%.0fs); conversational "
            "context reset.", gap, ttl_seconds,
        )
        return True


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class HestiaOrchestrator:
    """
    Routes all queries through Hecate to registered modules.

    Thread-safety
    -------------
    Thread-safe for context mutations via an internal lock.

    Concurrent dispatch calls are allowed, but may observe slightly stale
    context snapshots (eventual consistency model). If strict consistency
    is required, wrap dispatch() with an external lock.
    """

    def __init__(
        self,
        ollama_cfg: Optional[dict] = None,
        session_ttl_seconds: float = 1800.0,
    ) -> None:
        """Initialise the ``HestiaOrchestrator``.

        Args:
            ollama_cfg (Optional[dict]): Ollama settings (``model``, ``host``, ``port``). Optional.
            session_ttl_seconds (float): After how many quiet seconds a conversation ends. Defaults
                to ``1800.0``.
        """
        self._modules: dict[str, BaseModule] = {}
        # Modules that didn't start, with the reason in a sentence; a request for one gets that instead of a guess.
        self.unavailable: dict[str, str] = {}
        #: Takes the result of work that went on in the background (request, text); set by main.py.
        self.deliver: Optional[Callable[[str, str], None]] = None
        #: Says whether the language model can't be reached; set by main.py.
        self.model_down: Optional[Callable[[], bool]] = None
        self._hecate: Optional[HecateEngine] = None
        # Optional tension-surfacing layer (core/consensus.py);
        # None means off. It only ever appends a note to a reply.
        self._consensus: Optional[Any] = None
        # Orchestrator-level reasoning that spans modules
        # (core/conference.py, core/whatif.py). The orchestrator is the only
        # component holding every module, so it is where these are convened;
        # None means off, and CoreModule then answers honestly that it can't.
        self._conference: Optional[Any] = None
        self._whatif: Optional[Any] = None
        self._ctx = OrchestratorContext()
        # Default 30 minutes: long enough that a normal back-
        # and-forth conversation is never interrupted, short enough that
        # coming back to Hestia after lunch starts a clean context instead
        # of carrying entities from a three-hour-old unrelated topic.
        # 0 (or negative) disables expiry entirely — useful for tests that
        # want deterministic context across dispatch() calls regardless of
        # wall-clock time.
        self.session_ttl_seconds = float(session_ttl_seconds)
        self._lock = threading.Lock()
        # Set only while a confirmation-gated action (see "Confirmation
        # gating" above) is awaiting the user's yes/no on the *next* query.
        self._pending: Optional[PendingConfirmation] = None
        # Separate from self._pending (see PendingSlotFill's
        # docstring) — the two are mutually exclusive at any moment (a
        # module response sets at most one of needs_confirmation /
        # needs_clarification-with-missing_slot), but kept as distinct
        # attributes rather than a tagged union so each resolution path
        # stays simple and independently testable.
        self._pending_slot: Optional[PendingSlotFill] = None
        # Used by _synthesize() so synthesis honours the configured model/host/port
        # instead of silently falling back to core.ollama_client's hardcoded defaults.
        self._ollama_cfg: dict = ollama_cfg or {}
        # Last decision Hecate returned, kept so the routing log and the
        # "why did you route this there?" intent can
        # report the module actually chosen and Hecate's stated reason.
        # dispatch() returns only a response string, so without this the
        # routing decision was observable in debug logs and nowhere else.
        self._last_decision: Optional[dict[str, Any]] = None
        # Per-module circuit breakers. A module whose
        # handle() keeps raising is skipped entirely — with a fast, honest
        # fallback — for a cooldown window instead of being called fresh
        # (and failing slowly) on every query that routes to it.
        self._breakers = CircuitBreakerRegistry()
        # Module-to-module events (core/module_events.py);
        # None until attach_event_bus() is called.
        self._events: Optional[Any] = None
        # Shadow-mode comparison of a new handler against the
        # current one (core/shadow.py); None means off.
        self._shadow: Optional[Any] = None
        # Read-only cross-module questions (core/query_port.py). Each module's
        # manifest.yaml lists the queries it may offer.
        from core.query_port import QueryPort
        self.query_port = QueryPort()
        try:
            from core.manifest import load_all
            for man in load_all().values():
                self.query_port.allow(man.module, [q["name"] for q in man.queries_exposed])
        except Exception:
            logger.warning("Could not read module manifests; queries are not allow-listed.", exc_info=True)
        # Multi-step plans run by Hecate (core/plans.py); attach_plans() makes them persistent.
        self._plans: Optional[Any] = None

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_hecate(self, hecate: HecateEngine) -> None:
        """Attach the Hecate routing engine.

        Args:
            hecate (HecateEngine): Hecate, who decides which module answers.

        Raises:
            TypeError: If ``not isinstance(hecate, HecateEngine)``.
        """
        if not isinstance(hecate, HecateEngine):
            raise TypeError(f"Expected HecateEngine, got {type(hecate).__name__!r}.")
        self._hecate = hecate
        logger.info("Hecate engine registered.")

    def register(self, module: BaseModule) -> None:
        """Register a module.

        Call once per module during Hestia startup.

        Args:
            module (BaseModule): Raises: TypeError: If *module* does not implement BaseModule.

        Raises:
            TypeError: If *module* does not implement BaseModule.
        """
        if not isinstance(module, BaseModule):
            raise TypeError(
                f"{module!r} does not implement BaseModule."
            )
        name = module.name
        if name in self._modules:
            logger.warning(
                "Module %r is already registered; replacing.", name
            )
        self._modules[name] = module
        if name not in self._ctx.active_modules:
            self._ctx.active_modules.append(name)
        if self._events is not None:
            self._events.attach(module)
        try:
            self.query_port.register_module(module)
        except Exception:
            logger.warning("Could not register %s's queries.", name, exc_info=True)
        try:
            from core.module_ports import ModuleActions, ModuleQueries, ModuleTeam
            module.queries = ModuleQueries(self.query_port, name)
            module.actions = ModuleActions(self, name)
            module.team = ModuleTeam(self, name)
        except Exception:
            logger.debug("Could not bind ports on %s.", name, exc_info=True)
        logger.debug("Registered module: %s", name)

    def unregister(self, name: str) -> None:
        """Remove a module from the registry at runtime.

        Args:
            name (str): Name to use.
        """
        self._modules.pop(name, None)
        if self._events is not None:
            self._events.detach(name)
        self.query_port.unregister_module(name)
        if name in self._ctx.active_modules:
            self._ctx.active_modules.remove(name)
        logger.info("Unregistered module: %s", name)

    def attach_plans(self, store_path: Optional[str] = None, policy_path: Optional[str] = None) -> Any:
        """Create the plan runner, keeping plans and the autonomy policy on disk when paths are given.

        Args:
            store_path (Optional[str]): SQLite file for plans. Optional; in memory when omitted.
            policy_path (Optional[str]): JSON file for autonomy levels and the trust ledger. Optional.

        Returns:
            Any: The ``PlanRunner``.
        """
        from pathlib import Path as _Path
        from core.autonomy import AutonomyPolicy
        from core.plans import PlanRunner, PlanStore
        self._plans = PlanRunner(
            self.call_module, self._modules.get,
            policy=AutonomyPolicy(_Path(policy_path) if policy_path else None),
            store=PlanStore(_Path(store_path) if store_path else None),
        )
        return self._plans

    @property
    def plans(self) -> Any:
        """The plan runner, created in memory on first use if ``attach_plans`` was not called.

        Returns:
            Any: The ``PlanRunner``.
        """
        if self._plans is None:
            self.attach_plans()
        return self._plans

    @property
    def registered_modules(self) -> list[str]:
        """Names of all currently registered modules.

        Returns:
            list[str]: Names of all currently registered modules.
        """
        return list(self._modules)

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def attach_consensus(self, consensus: Optional[Any]) -> None:
        """Install (or clear, with None) the tension-surfacing layer.

        Args:
            consensus (Optional[Any]): Finds out whether modules agree.
        """
        self._consensus = consensus

    def attach_conference(self, conference: Optional[Any]) -> None:
        """Install (or clear, with None) the multi-module conference.

        Args:
            conference (Optional[Any]): Lets several modules talk something over.
        """
        self._conference = conference

    def inbox_providers(self) -> dict[str, Any]:
        """{module name: its ``inbox_items`` callable} for every registered module that offers one.
        The orchestrator holds the modules, so it is the one place that can gather them; no module reads another.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.
        """
        out: dict[str, Any] = {}
        for name, mod in list(self._modules.items()):
            fn = getattr(mod, "inbox_items", None)
            if callable(fn):
                out[name] = fn
        return out

    def daily_score_providers(self) -> dict[str, Any]:
        """{module name: its ``daily_score_parts`` callable}, gathered here like inbox_providers.

        Returns:
            dict[str, Any]: What was collected, with ``str`` keys.
        """
        return {name: fn for name, mod in list(self._modules.items())
                if callable(fn := getattr(mod, "daily_score_parts", None))}

    def attach_whatif(self, whatif: Optional[Any]) -> None:
        """Install (or clear, with None) the what-if simulator.

        Args:
            whatif (Optional[Any]): Answers questions that begin with "what if".
        """
        self._whatif = whatif

    def attach_event_bus(self, bus: Optional[Any]) -> Optional[Any]:
        """Let modules publish and subscribe to each other's events.

        Gives every registered module (and any registered later) a ``.events``
        publishing port and subscribes its ``EVENT_SUBSCRIPTIONS``; see
        core/module_events.py. Pass None to turn it off. Returns the wiring
        (its ``.ledger`` is the record of what was published).

        Args:
            bus (Optional[Any]): Event bus to publish to.

        Returns:
            Optional[Any]: The wiring . None if ``bus is None``.
        """
        from core.module_events import ModuleEventWiring
        if self._events is not None:
            for name in list(self._events.subscriptions()):
                self._events.detach(name)
        if bus is None:
            self._events = None
            return None
        breakers = self._breakers

        class _Guard:
            """Keeps the circuit breakers informed while events are delivered."""
            @staticmethod
            def before(name): 
                """Refuse to call a module whose breaker is open.

                Args:
                    name: Name to use.
                """
                breakers.before_call(name)
            @staticmethod
            def success(name): 
                """Note that a module handled the event.

                Args:
                    name: Name to use.
                """
                breakers.record_success(name)
            @staticmethod
            def failure(name): 
                """Note that a module failed on the event.

                Args:
                    name: Name to use.
                """
                breakers.record_failure(name)

        self._events = ModuleEventWiring(bus, _Guard)
        for mod in self._modules.values():
            self._events.attach(mod)
        return self._events

    def attach_classifier(self, classifier: Optional[Any]) -> None:
        """Give Hecate the trained intent classifier; None removes it.

        Args:
            classifier (Optional[Any]): The fast classifier.
        """
        if self._hecate is not None:
            self._hecate.attach_classifier(classifier)

    def attach_shadow(self, recorder: Optional[Any]) -> None:
        """Install (or clear, with None) the shadow-mode recorder.

        Args:
            recorder (Optional[Any]): Compares two ways of deciding.
        """
        self._shadow = recorder
        if recorder is not None:
            recorder.set_runner(
                lambda module, intent, entities, context:
                self.call_module(module, intent, entities, context))

    @property
    def event_ledger(self) -> Optional[Any]:
        """The record of events between modules, if it is kept.

        Returns:
            Optional[Any]: The record of events between modules, if it is kept.
        """
        return self._events.ledger if self._events is not None else None

    def _publish_handled(self, module: str, intent: str, ok: bool, ms: float) -> None:
        """Publish ``intent.handled`` (never raises).

        Args:
            module (str): The module to work with.
            intent (str): Intent name.
            ok (bool): Whether it went well.
            ms (float): How long it took, in milliseconds.
        """
        if self._events is None:
            return
        try:
            from core.module_events import make_envelope, publish_envelope
            env = make_envelope("intent.handled", "orchestrator",
                                {"module": module, "intent": intent, "ok": ok, "ms": round(ms, 1)})
            publish_envelope(self._events.bus, self._events.ledger, env)
        except Exception:
            logger.debug("Could not publish intent.handled.", exc_info=True)

    #: core.policy.Policy and core.ledger.Ledger; set by main.py, None in tests and scripts.
    policy: Any = None
    ledger: Any = None
    #: modules.hecate.conductor.Conductor; set by main.py. Leads several modules at once and finds a stand-in for one that fails.
    conductor: Any = None

    #: Told which module begins and ends to work, for the screen that shows it; set by main.py.
    on_work: Optional[Callable[[str, str, bool], None]] = None

    def _act(self, mod: Any, name: str, intent: str, entities: dict, context: Optional[dict]) -> Any:
        """``_acts``, and the screen shows who is at work.

        Args:
            mod (Any): The module.
            name (str): Its name.
            intent (str): Intent name, with or without the module's prefix.
            entities (dict): The details.
            context (Optional[dict]): Conversation context.

        Returns:
            Any: The module's answer, or a refusal.
        """
        tell = self.on_work
        if tell is None:
            return self._acts(mod, name, intent, entities, context)
        try:
            tell(name, intent, True)
        except Exception:
            logger.debug("the screen couldn't be told", exc_info=True)
        try:
            return self._acts(mod, name, intent, entities, context)
        finally:
            try:
                tell(name, intent, False)
            except Exception:
                logger.debug("the screen couldn't be told", exc_info=True)

    def _acts(self, mod: Any, name: str, intent: str, entities: dict, context: Optional[dict]) -> Any:
        """Let a module answer, if your rules allow it, and note down everything that had consequences.

        Args:
            mod (Any): The module.
            name (str): Its name.
            intent (str): Intent name, with or without the module's prefix.
            entities (dict): The details.
            context (Optional[dict]): Conversation context.

        Returns:
            Any: The module's answer, or a refusal.
        """
        from core.request_origin import stays_silent
        from core.telemetry import span
        if stays_silent(name, intent):
            return {"response": "That stays off this speaker, because anyone in the room can ask it. Ask me on your phone or your laptop.", "data": {"status": "refused"}, "confidence": 0.9, "refused": True}
        if self.policy is None and self.ledger is None:
            with span("hestia.module", module=name, intent=intent):
                return mod.handle(intent, entities, context)
        from core.request_origin import remote_origin, request_user
        from modules.hecate.intent_registry import INTENT_MODULE_MAP, risk_for
        full = next((i for i in (intent, f"{name}_{intent}") if i in INTENT_MODULE_MAP), intent)
        risk, origin = risk_for(full), str((context or {}).get("origin") or "")
        role = origin if origin in ("agent", "job") else "guest" if self._guest(request_user()) else "device" if remote_origin() else "owner"
        if self.policy is not None:
            v = self.policy.allows(role, full, name, risk)
            if not v.ok:
                if self.ledger is not None:
                    self.ledger.write(full, who=role, allowed="no", outcome=v.why)
                return {"response": v.why, "data": {"status": "refused"}, "confidence": 0.9, "refused": True}
        with span("hestia.module", module=name, intent=full, role=role):
            try:
                out = mod.handle(intent, entities, context)
            except Exception as exc:
                if risk != "READ" and self.ledger is not None:
                    self.ledger.write(full, who=role, allowed="yes", outcome=f"failed: {type(exc).__name__}", details=entities)
                raise
        if risk != "READ" and self.ledger is not None:
            waits = isinstance(out, dict) and out.get("needs_confirmation")
            self.ledger.write(full, who=role, allowed="waiting for a yes" if waits else "yes", outcome="asked first" if waits else "refused" if isinstance(out, dict) and (out.get("error") or out.get("refused")) else "done", details=entities)
        return out

    #: Whether a user has access to only part of the house; set by main.py.
    _guest: Any = staticmethod(lambda user: False)

    def call_module(
        self, name: str, intent: str, entities: dict, context: Optional[dict] = None,
    ) -> Optional[dict]:
        """Ask one registered module a question on behalf of a layer that
        spans modules (the conference). Goes through the same per-module
        circuit breaker as a normal dispatch, never raises, and returns the
        module's response dict, or None if it can't be asked.

        This is the one sanctioned way for cross-module reasoning to read a
        module: a module never holds another module, the orchestrator does.

        Args:
            name (str): Name to use.
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (Optional[dict]): Conversation context (recent turns, user details and similar). Optional.

        Returns:
            Optional[dict]: Response dict with the reply text under ``response``.
        """
        mod = self._modules.get(name)
        if mod is None:
            return None
        try:
            if not mod.can_handle(intent):
                return None
            self._breakers.before_call(name)
        except CircuitBreakerOpen:
            return None
        except Exception:
            logger.exception("call_module: %r refused %r.", name, intent)
            return None
        try:
            raw = self._act(mod, name, intent, coerce_entities(entities), dict(context or {}))
        except Exception:
            logger.exception("call_module: %r raised for %r.", name, intent)
            self._breakers.record_failure(name)
            return None
        self._breakers.record_success(name)
        return raw if isinstance(raw, dict) else None

    def dispatch(self, raw_query: str, nlu_result: dict[str, Any]) -> str:
        """Route a query to the appropriate module and return a response string.

        Runs inside a request trace (``core/trace.py``), so every event, plan step
        and Query Port read caused by this query shares one correlation id.

        Args:
            raw_query (str): The user's text.
            nlu_result (dict[str, Any]): The NLU result for it.

        Returns:
            str: The reply text.
        """
        from core import trace
        from modules.hecate.intent_registry import canonical_intent
        if isinstance(nlu_result, dict) and nlu_result.get("intent"):
            renamed = canonical_intent(str(nlu_result["intent"]))
            if renamed != nlu_result["intent"]:
                nlu_result = {**nlu_result, "intent": renamed}
        with trace.request():
            return self._dispatch_untraced(raw_query, nlu_result)

    def _dispatch_untraced(self, raw_query: str, nlu_result: dict[str, Any]) -> str:
        """Route a query to the appropriate module and return a response string.

        Steps
        -----
        1. Normalise the intent (strip module prefix).
        2. Ask Hecate for a routing decision.
        3. Enrich context from secondary modules.
        4. Dispatch to the primary module.
        5. Optionally synthesise secondary context into the response.
        6. Update rolling context.

        Never raises; all internal errors produce a graceful string response.

        Args:
            raw_query (str): Your own words.
            nlu_result (dict[str, Any]): What was understood of the request.

        Returns:
            str: The text.
        """
        t_start = time.perf_counter()

        # Session expiry: clears recent_intents/entities/
        # time_context/memory_context after a long enough gap since the
        # last turn, so "add it to the list" three hours later doesn't
        # inherit entities from an unrelated earlier topic. Deliberately
        # separate from the pending-confirmation TTL a few lines below
        # (_CONFIRMATION_TTL_SECONDS, checked inside _resolve_pending) —
        # that one guards a specific yes/no exchange and already has its
        # own, shorter, window; this one is about general conversational
        # drift and reuses the same "time since last turn" measurement for
        # both, via the single last_active timestamp.
        with self._lock:
            self._ctx.maybe_expire_session(time.time(), self.session_ttl_seconds)

        # A missing-entity clarification from the previous turn takes
        # priority over normal routing, same reasoning as the pending
        # confirmation check just below.
        if nlu_result.get("source") == "urgent":                       # nothing that waits for an answer may swallow an emergency
            with self._lock:
                self._pending_slot = self._pending = None
        if self._is_new_request(raw_query, nlu_result):
            logger.info("A new request came instead of the missing %r; that question is dropped.", self._pending_slot.missing_slot)
            with self._lock:
                self._pending_slot = None
        pending_slot_response = self._resolve_pending_slot(raw_query)
        if pending_slot_response is not None:
            return pending_slot_response

        # A confirmation-gated action from the previous turn takes priority
        # over normal routing — this query is presumed to be the user's
        # answer to "send it?" / "delete them?" / etc., not a new request.
        pending_response = self._resolve_pending(raw_query, str(nlu_result.get("intent") or "chat"))
        if pending_response is not None:
            return pending_response

        raw_intent: str = nlu_result.get("intent") or "chat"
        # Intent convention: NLU emits prefixed intents (e.g. "ares_analyse_risk").
        # The orchestrator strips the module prefix *here*, before dispatching, so
        # modules register unprefixed intents in their _INTENTS sets (e.g. "analyse_risk").
        # Do NOT put prefixed names in a module's _INTENTS — can_handle() receives stripped names.
        intent = _strip_module_prefix(raw_intent)
        entities: dict[str, Any] = dict(nlu_result.get("entities") or {})
        # The language model saw the request in lower case. What it took out of it (a title, a name, "5 kN") gets the
        # capitals you typed back.
        entities = {k: as_typed(v) if isinstance(v, str) else v for k, v in entities.items()}
        entities["raw_query"] = as_typed(str(nlu_result["read_as"])) if nlu_result.get("read_as") else raw_query      # without "yaar" and "for me"
        if nlu_result.get("corrected") and (nlu_result.get("source") == "skill" or intent in ("set_reminder", "create_event", "chronos_timer", "timer", "get_weather")):
            entities["corrected"] = str(nlu_result["corrected"])       # "in 5 mintues" can't be read as a time

        decision = self._route(raw_query, nlu_result)
        primary_name: str = decision.get("primary") or "core"

        if nlu_result.get("clarify"):
            return str(nlu_result["clarify"])
        # Hecate looks at words too, and may find an order in "what would happen if I said I drank 500 ml".
        from core import stance
        final = next((i for i in (decision.get("intent"), f"{primary_name}_{decision.get('intent')}") if i in INTENT_MODULE_MAP), None) or raw_intent
        if nlu_result.get("source") != "pending_reply" and (held := stance.held_back(raw_query, final)):
            return stance.say(held, raw_query)

        # Nothing claimed an ambiguous "search X": ask where to look rather
        # than answering with a generic chat reply.
        if primary_name == "core":
            from core.clarify import clarification_for
            ask = clarification_for(raw_query, raw_intent,
                                    float(nlu_result.get("confidence") or 0.0))
            if ask:
                return ask

        # Hecate's text-trigger tiers (e.g. "mnemosyne trigger") match on the
        # raw query, not on nlu_result["intent"] — which is frequently just
        # "chat" for those phrasings. When Hecate supplies an explicit
        # `intent` override, use it instead of the NLU-derived one so the
        # primary module's can_handle()/handle() actually see an intent they
        # declare, rather than silently losing the routing decision to the
        # can_handle()-mismatch recovery path (which lands on "core" chat).
        override_intent = decision.get("intent")
        if isinstance(override_intent, str) and override_intent:
            intent = override_intent
        secondary_names: list[str] = [
            n for n in (decision.get("secondary") or []) if n != primary_name
        ]
        synthesize: bool = bool(decision.get("synthesize", False))

        logger.debug(
            "Hecate → primary=%s secondary=%s synthesize=%s reason=%r",
            primary_name,
            secondary_names,
            synthesize,
            decision.get("reason"),
        )

        # Build a per-request context snapshot
        with self._lock:
            context = self._ctx.as_dict()
        context, secondary_ctx_cache = self._enrich_context(context, secondary_names)

        # Shadow mode: for an intent with a rule, either serve the
        # baseline and compare the candidate off-path, or serve the candidate
        # and compare the baseline, or (live) just serve the candidate.
        shadow_rule = None
        baseline_target = (primary_name, intent)
        if self._shadow is not None:
            try:
                shadow_rule = self._shadow.rules.rule_for(intent)
            except Exception:
                shadow_rule = None
        candidate_target = None
        if shadow_rule is not None:
            candidate_target = (shadow_rule.candidate_module, shadow_rule.candidate_intent)
            if shadow_rule.mode in ("canary", "live"):
                primary_name, intent = candidate_target

        t_primary = time.perf_counter()
        # Primary dispatch
        response = self._dispatch_primary(
            primary_name=primary_name,
            intent=intent,
            raw_intent=raw_intent,
            entities=entities,
            context=context,
            raw_query=raw_query,
            nlu_result=nlu_result,
        )
        if shadow_rule is not None and shadow_rule.mode in ("shadow", "canary"):
            try:
                served_text = response.response if isinstance(response, DispatchResult) else str(response)
                served_ms = (time.perf_counter() - t_primary) * 1000
                if shadow_rule.mode == "shadow":
                    served_by, other = "baseline", candidate_target
                else:
                    served_by, other = "candidate", baseline_target
                self._shadow.observe(
                    shadow_rule, query=raw_query, entities=dict(entities), context=dict(context),
                    served_by=served_by, served_target=(primary_name, intent),
                    served_text=served_text, served_ms=served_ms, other_target=other)
            except Exception:
                logger.exception("Shadow comparison failed; reply unaffected.")

        if isinstance(response, DispatchResult) and response.needs_confirmation:
            # The module validated the request but deliberately did NOT
            # perform it (see "Confirmation gating"). Hold it as pending and
            # hand the confirmation question back as this turn's response —
            # the actual action only runs if the *next* query reads as a
            # clear "yes" (see _resolve_pending).
            with self._lock:
                self._pending = PendingConfirmation(
                    module=primary_name,
                    intent=response.confirm_intent or intent,
                    entities=dict(response.confirm_entities or entities),
                    label=response.confirm_label,
                    created_at=time.time(),
                )
                self._ctx.push_intent(raw_intent)
            logger.info(
                "Pending confirmation set: module=%s intent=%s label=%r",
                primary_name, response.confirm_intent or intent, response.confirm_label,
            )
            return response.response

        if (
            isinstance(response, DispatchResult)
            and response.data.get("needs_clarification")
            and response.data.get("missing_slot")
        ):
            # The module recognised the intent but is missing exactly one
            # required piece of information — see
            # modules/hermes/engine.py's _clarify() for the producing
            # side. Hold it and hand the question back as this turn's
            # response; _resolve_pending_slot consumes the next query
            # verbatim as that value.
            with self._lock:
                self._pending_slot = PendingSlotFill(
                    module=primary_name,
                    intent=intent,
                    entities=dict(response.data.get("slot_entities") or entities),
                    missing_slot=response.data["missing_slot"],
                    created_at=time.time(),
                )
                self._ctx.push_intent(raw_intent)
            logger.info(
                "Pending slot-fill set: module=%s intent=%s missing_slot=%s",
                primary_name, intent, response.data["missing_slot"],
            )
            return response.response

        if isinstance(response, DispatchResult):
            self._stand_in(response, primary_name, raw_intent, raw_query)
            # Synthesis
            if synthesize and secondary_names:
                secondary_ctx = secondary_ctx_cache
                if secondary_ctx:
                    response.response = self._synthesize(
                        raw_query,
                        primary_name,
                        response.response,
                        secondary_ctx,
                    )

            # Cross-module reasoning: Hecate sent these to core
            # because no single module owns them; the real answer is built
            # here, where every module is reachable. Anything that goes wrong
            # leaves core's own honest "couldn't" reply in place.
            if primary_name == "core" and intent in ("conference", "what_if"):
                self._cross_module_reply(
                    response, intent, raw_query, entities, decision, context
                )

            # Tension surfacing: append-only, whitelisted intents
            # only, and never allowed to break the reply it decorates.
            if self._consensus is not None:
                try:
                    response.response = self._consensus.annotate(
                        intent, response.response
                    )
                except Exception:
                    logger.exception("consensus annotate failed; reply unchanged.")

            # Roll context forward (thread-safe)
            with self._lock:
                self._ctx.apply_update(response.context_update)
                self._ctx.push_intent(raw_intent)

            elapsed = (time.perf_counter() - t_start) * 1000
            logger.debug(
                "dispatch() complete in %.1f ms → %r…",
                elapsed,
                response.response[:60],
            )
            return response.response

        # String fallback (should not normally reach here)
        with self._lock:
            self._ctx.push_intent(raw_intent)
        return response  # type: ignore[return-value]

    def _stand_in(self, response: "DispatchResult", name: str, intent: str, raw_query: str) -> None:
        """When a lookup failed because its source is down, let another module that can deliver the same answer it.

        Args:
            response ('DispatchResult'): The failed answer; replaced in place.
            name (str): The module that failed.
            intent (str): What it was asked for.
            raw_query (str): Your request.
        """
        down = response.data.get("status") in ("unreachable", "offline", "not_set_up", "missing_package", "error", "module_unavailable")
        if self.conductor is None or not down or risk_for(_registry_name(name, intent)) != "READ":
            return
        try:
            got = self.conductor.rescue(_registry_name(name, intent), raw_query)
        except Exception:
            logger.exception("Nobody could stand in for %s.", name)
            return
        if got:
            response.response = f"{got['response']}\n({name.capitalize()} couldn't be reached for this, so {str(got['module']).capitalize()} answered.)"
            response.data, response.confidence = {**dict(got.get("data") or {}), "stood_in": got["module"]}, float(got.get("confidence") or 0.7)

    def try_stream_chat(self, raw_query: str, nlu_result: dict[str, Any]):
        """Return a generator of text chunks for a plain conversational turn
        that can be streamed straight into TTS as it's produced, or
        ``None`` when this turn needs the full dispatch() machinery
        instead.

        Streams "core module, chat intent, nothing pending confirmation"
        turns — including ones Hecate flagged for secondary-module
        synthesis. In the blocking dispatch() path, synthesis costs a
        second, fully-blocking LLM call after the first has already
        finished (see _synthesize()); here, secondary context is folded
        into the *same* streamed generation via core.stream_chat's
        context_block (see its docstring), so synthesis no longer
        disqualifies a turn from streaming. Any other case (any other
        primary module, a non-chat intent, an awaited yes/no) still
        returns None and the caller falls back to the ordinary blocking
        dispatch(). That keeps this additive: it never changes *what*
        gets answered, only whether — and how — the answer gets to start
        speaking before the whole thing exists.

        Args:
            raw_query (str): Your own words.
            nlu_result (dict[str, Any]): What was understood of the request.

        Returns:
            A generator of text chunks for a plain conversational turn that can be streamed straight
                into TTS as it's produced.
        """
        with self._lock:
            if self._pending is not None:
                # A confirmation is awaiting this exact reply — that flow
                # needs dispatch()'s _resolve_pending handling, not a
                # fresh chat completion.
                return None

        raw_intent: str = nlu_result.get("intent") or "chat"
        intent = _strip_module_prefix(raw_intent)

        decision = self._route(raw_query, nlu_result)
        primary_name: str = decision.get("primary") or "core"

        override_intent = decision.get("intent")
        if isinstance(override_intent, str) and override_intent:
            intent = override_intent

        secondary_names = [
            n for n in (decision.get("secondary") or []) if n != primary_name
        ]
        synthesize = bool(decision.get("synthesize", False))

        if primary_name != "core" or intent != "chat":
            return None

        core = self._modules.get("core")
        if core is None or not hasattr(core, "stream_chat"):
            return None

        # Mirrors dispatch()'s own gate on when synthesis actually runs
        # ("if synthesize and secondary_names:") — if either is missing,
        # there's nothing to fold in and this is just plain chat.
        context_block = ""
        if synthesize and secondary_names:
            with self._lock:
                context = self._ctx.as_dict()
            _, secondary_ctx_cache = self._enrich_context(context, secondary_names)
            if secondary_ctx_cache:
                context_block = _build_context_block(secondary_ctx_cache)

        def _generator():
            """Pass the answer on while it is written, and note the intent at the end.

            Yields:
                Each item in turn.
            """
            try:
                yield from core.stream_chat(raw_query, context_block)
            finally:
                with self._lock:
                    self._ctx.push_intent(raw_intent)

        return _generator()

    # ------------------------------------------------------------------
    # Private – confirmation gating
    # ------------------------------------------------------------------

    def _is_new_request(self, raw_query: str, nlu_result: dict[str, Any]) -> bool:
        """Whether the words after a question ("What's the email address for Priya?") are another request instead of the answer.

        "What time is it" was taken as the address, and so was everything after it. Only a request that is certain counts:
        one that a fixed phrase or a labelled example recognised, never the language model's opinion.

        Args:
            raw_query (str): Your words.
            nlu_result (dict[str, Any]): What was understood of them.

        Returns:
            bool: True to forget the question.
        """
        pending = self._pending_slot
        intent = str(nlu_result.get("intent") or "chat")
        if pending is None or intent in ("chat", "general_chat", "exit_hestia") or nlu_result.get("clarify"):
            return False
        if raw_query.strip().lower().rstrip(".!") in _CANCEL_PHRASES or _classify_yes_no(raw_query) is not None:
            return False
        source = str(nlu_result.get("source") or "fast")
        if source in ("nlu", "last_turn", "classifier", "classifier_stage1", "cache", "llm_unavailable"):
            return False
        slot = pending.missing_slot
        if slot in ("answer", "choice", "typed"):               # a quiz, a list or a confirmation: its own module knows what the words mean
            from modules.hecate.intent_registry import module_for_intent
            if module_for_intent(intent) == pending.module:
                return False
        if slot in ("to", "choice", "typed"):
            return True
        return source != "alias" and len(raw_query.split()) > 1    # what a mail should say may begin like a request

    def _resolve_pending_slot(self, raw_query: str) -> Optional[str]:
        """If a module is waiting on exactly one missing entity value from a
        previous turn's clarifying question, consume this query VERBATIM
        as that value and re-dispatch straight to the module, bypassing
        Hecate and the NLU.

        The whole-query-is-the-answer contract is deliberate, not a
        shortcut: after "Who should I send it to?", running the reply
        back through intent classification would be actively wrong — "raj
        at gmail dot com" or "the usual group" isn't a new command, it's
        an answer, and the NLU has no slot for "email recipient" to put it
        in anyway. A wrong fill here costs exactly what a wrong fill would
        have cost if the user had gotten it right the first time — for
        send_email specifically, the existing yes/no confirmation gate
        still stands between this and anything actually being sent.

        Returns None if there is nothing pending (or it just expired), in
        which case *raw_query* should be routed normally instead.

        Args:
            raw_query (str): Returns None if there is nothing pending (or it just expired), in which case
                *raw_query* should be routed normally instead.

        Returns:
            Optional[str]: The text. None if ``pending is None`` or ``module is None``.
        """
        with self._lock:
            pending = self._pending_slot
            if pending is not None and (
                time.time() - pending.created_at > _CONFIRMATION_TTL_SECONDS
            ):
                logger.info(
                    "Pending slot-fill for %s.%s (%s) expired unanswered.",
                    pending.module, pending.intent, pending.missing_slot,
                )
                self._pending_slot = None
                pending = None

        if pending is None:
            return None

        with self._lock:
            self._pending_slot = None

        value = raw_query.strip()
        if not value:
            return "I still didn't catch that — want to try again, or say 'never mind'?"
        if value.lower() in _CANCEL_PHRASES:
            logger.info(
                "Pending slot-fill for %s.%s cancelled by user.",
                pending.module, pending.intent,
            )
            return "Okay, never mind."

        module = self._modules.get(pending.module)
        if module is None:
            logger.warning(
                "Pending slot-fill module %r no longer registered.", pending.module
            )
            return None

        filled_entities = dict(pending.entities)
        filled_entities[pending.missing_slot] = value
        filled_entities.setdefault("raw_query", raw_query)

        logger.info(
            "Slot filled: module=%s intent=%s slot=%s -> re-dispatching.",
            pending.module, pending.intent, pending.missing_slot,
        )

        try:
            with self._lock:
                context = self._ctx.as_dict()
            raw_result = self._act(module, pending.module, pending.intent, coerce_entities(filled_entities), context)
        except Exception:
            logger.exception(
                "Slot-filled re-dispatch to %s.%s raised.",
                pending.module, pending.intent,
            )
            return _GENERIC_ERROR

        result = _to_dispatch_result(raw_result)

        # The re-dispatch can itself lead straight into the existing
        # yes/no confirmation gate (filling "to" for send_email does
        # exactly this) or into ANOTHER missing slot ("to" filled, "body"
        # still empty) — chain into the same two pending states dispatch()
        # itself sets, rather than leaving the conversation with no way to
        # continue.
        if result.needs_confirmation:
            with self._lock:
                self._pending = PendingConfirmation(
                    module=pending.module,
                    intent=result.confirm_intent or pending.intent,
                    entities=dict(result.confirm_entities or filled_entities),
                    label=result.confirm_label,
                    created_at=time.time(),
                )
            return result.response

        if result.data.get("needs_clarification") and result.data.get("missing_slot"):
            with self._lock:
                self._pending_slot = PendingSlotFill(
                    module=pending.module,
                    intent=pending.intent,
                    entities=dict(result.data.get("slot_entities") or filled_entities),
                    missing_slot=result.data["missing_slot"],
                    created_at=time.time(),
                )
            return result.response

        return result.response

    def is_pending_reply(self, text: str) -> bool:
        """True if a confirmation is pending and *text* is a clear yes/no.

        Args:
            text (str): The text.

        Returns:
            bool: True if a confirmation is pending and *text* is a clear yes/no, otherwise False.
        """
        return self._pending is not None and _classify_yes_no(text) is not None

    def _resolve_pending(self, raw_query: str, intent: str = "chat") -> Optional[str]:
        """If a confirmation-gated action is awaiting a reply, consume this
        query as that reply and return the resulting response string.
        Returns None if there is nothing pending (or it just expired), in
        which case *raw_query* should be routed normally instead.

        An ambiguous reply (neither a clear yes nor a clear no) silently
        drops the pending action rather than guessing — e.g. asking a
        follow-up question about something unrelated must not later have a
        stray "yes" accidentally send the email. The user simply has to
        re-ask if they actually wanted it.

        Args:
            raw_query (str): Returns None if there is nothing pending (or it just expired), in which case
                *raw_query* should be routed normally instead.
            intent (str): What the words were recognised as. Defaults to ``'chat'``.

        Returns:
            Optional[str]: The text. None when there is nothing to give.
        """
        with self._lock:
            pending = self._pending
            if pending is not None and (time.time() - pending.created_at) > _CONFIRMATION_TTL_SECONDS:
                logger.info(
                    "Pending confirmation for %s.%s expired unanswered.",
                    pending.module, pending.intent,
                )
                self._pending = None
                pending = None

        if pending is None:
            return None

        verdict = _classify_yes_no(raw_query)
        here = _who_asks()
        if getattr(pending, "asked_by", here) != here and not (not any(pending.asked_by) and here[0] == "telegram"):          # the bot itself lets only the owner answer for this computer
            if verdict is None:
                return None
            return "That question was asked somewhere else, so it can only be answered there. I did nothing."
        with self._lock:
            if self._pending is not pending:
                return "That request is no longer pending."
            self._pending = None
            if time.time() - pending.created_at > _CONFIRMATION_TTL_SECONDS:
                return "Confirmation expired. Please start again."
        if verdict is True:
            return self._execute_confirmed(pending)
        if verdict is False:
            return f"Okay, I won't {pending.label}."
        leads = {p.split()[0] for p in _AFFIRMATIVE_PHRASES | _NEGATIVE_PHRASES}
        first = re.match(r"[\w'’]+", raw_query.strip().casefold())
        if first and first[0].replace("’", "'") in leads:
            if intent not in ("chat", "general_chat") and len(raw_query.split()) > 1 and first[0].lower() not in _ANSWER_WORDS:
                return None                                              # "stop tracking my running habit" is a request of its own
            return f"Action cancelled. I didn't {pending.label}. Please say your request again in full."
        return None

    def _execute_confirmed(self, pending: PendingConfirmation) -> str:
        """Actually perform a previously-confirmed action by re-dispatching
        straight to the module that asked for confirmation, bypassing
        Hecate — the routing decision was already made when the
        confirmation question was first asked.

        Args:
            pending (PendingConfirmation): The step that waits for your yes.

        Returns:
            str: The text.
        """
        entities = dict(pending.entities)
        entities["_confirmed"] = True
        raw_query = str(entities.get("raw_query") or "")

        with self._lock:
            context = self._ctx.as_dict()

        response = self._dispatch_primary(
            primary_name=pending.module,
            intent=pending.intent,
            raw_intent=pending.intent,
            entities=entities,
            context=context,
            raw_query=raw_query,
            nlu_result={"intent": pending.intent, "entities": entities, "confidence": 1.0},
        )

        if isinstance(response, DispatchResult):
            with self._lock:
                self._ctx.apply_update(response.context_update)
                self._ctx.push_intent(pending.intent)
            logger.info(
                "Confirmed action executed: module=%s intent=%s",
                pending.module, pending.intent,
            )
            return response.response

        with self._lock:
            self._ctx.push_intent(pending.intent)
        return response  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Private – routing
    # ------------------------------------------------------------------

    @property
    def circuit_breaker_status(self) -> dict[str, dict]:
        """Per-module circuit breaker state, for diagnostics.

        Returns:
            dict[str, dict]: What was collected, with ``str`` keys.
        """
        return self._breakers.snapshot()

    @property
    def last_decision(self) -> Optional[dict[str, Any]]:
        """The most recent routing decision, or None before the first query.

        A copy, so a caller inspecting it (the routing log, the
        explain_routing intent) can't mutate the orchestrator's state.

        Returns:
            Optional[dict[str, Any]]: The most recent routing decision, or None before the first
                query.
        """
        with self._lock:
            return dict(self._last_decision) if self._last_decision else None

    def _route(self, raw_query: str, nlu_result: dict[str, Any]) -> dict[str, Any]:
        """Return a Hecate routing decision, falling back gracefully.

        Args:
            raw_query (str): Your own words.
            nlu_result (dict[str, Any]): What was understood of the request.

        Returns:
            dict[str, Any]: A Hecate routing decision.
        """
        decision: dict[str, Any]
        if self._hecate is None:
            logger.debug("Hecate not registered; using fallback decision.")
            decision = _FALLBACK_DECISION.copy()
        else:
            try:
                with self._lock:
                    active_modules = list(self._ctx.active_modules)

                decision = self._hecate.decide(raw_query, nlu_result, active_modules)
            except Exception:
                logger.exception("Hecate.decide() failed; using fallback decision.")
                decision = _FALLBACK_DECISION.copy()

        with self._lock:
            self._last_decision = dict(decision)
        return decision

    def _cross_module_reply(
        self,
        response: "DispatchResult",
        intent: str,
        raw_query: str,
        entities: dict[str, Any],
        decision: dict[str, Any],
        context: dict[str, Any],
    ) -> None:
        """Replace *response* in place with the conference / what-if result
        when that layer is attached and produced one. Never raises.

        Args:
            response ('DispatchResult'): What the first module answered.
            intent (str): Intent name.
            raw_query (str): Your own words.
            entities (dict[str, Any]): Entities the NLU extracted for this request.
            decision (dict[str, Any]): Which modules answer.
            context (dict[str, Any]): Conversation context (recent turns, user details and similar).
        """
        try:
            if intent == "conference":
                seats = list(decision.get("conference") or [])
                if self._conference is None or len(seats) < 2:
                    return
                result = self._conference.convene(raw_query, seats, context)
            else:
                if self._whatif is None:
                    return
                result = self._whatif.project(raw_query, entities)
            text = str((result or {}).get("response") or "").strip()
            if not text:
                return
            response.response = text
            response.data = dict((result or {}).get("data") or {})
            response.confidence = float((result or {}).get("confidence") or response.confidence)
        except Exception:
            logger.exception("%s failed; keeping the plain reply.", intent)

    # ------------------------------------------------------------------
    # Private – context enrichment
    # ------------------------------------------------------------------

    def _enrich_context(
        self, context: dict[str, Any], module_names: list[str]
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Update *context* in-place with each secondary module's get_context().

        Failures are logged and skipped; a partial enrichment is always
        better than aborting the request.

        Args:
            context (dict[str, Any]): What is known around the request.
            module_names (list[str]): The names of the modules.

        Returns:
            tuple[dict[str, Any], dict[str, dict[str, Any]]]: In this order: ``context`` and
                ``cache``.
        """
        from core.request_origin import stays_silent
        cache: dict[str, dict[str, Any]] = {}
        for name in module_names:
            mod = self._modules.get(name)
            if stays_silent(name):
                continue
            if mod is None:
                logger.debug("Secondary module %r not registered; skipping.", name)
                continue
            try:
                ctx = mod.get_context()
                if isinstance(ctx, dict):
                    context.update(ctx)
                    if ctx:
                        cache[name] = ctx
                else:
                    logger.warning(
                        "Module %r get_context() returned %s, expected dict; skipping.",
                        name,
                        type(ctx).__name__,
                    )
            except Exception:
                logger.exception(
                    "get_context() raised for module %r; skipping.", name
                )
        return context, cache

 
    # ------------------------------------------------------------------
    # Private – primary dispatch
    # ------------------------------------------------------------------

    def _dispatch_primary(
        self,
        *,
        primary_name: str,
        intent: str,
        raw_intent: str,
        entities: dict[str, Any],
        context: dict[str, Any],
        raw_query: str,
        nlu_result: dict[str, Any],
    ) -> DispatchResult | str:
        """Invoke the primary module's handle() and return a DispatchResult.

        Falls back to chat on routing or capability mismatches.

        Args:
            primary_name (str): The module that answered first.
            intent (str): Intent name.
            raw_intent (str): The intent as the model wrote it.
            entities (dict[str, Any]): Entities the NLU extracted for this request.
            context (dict[str, Any]): Conversation context (recent turns, user details and similar).
            raw_query (str): Your own words.
            nlu_result (dict[str, Any]): What was understood of the request.

        Returns:
            DispatchResult | str: The module's answer.
        """
        mod = self._modules.get(primary_name)
        if mod is None:
            logger.warning(
                "Primary module %r not registered; falling back to chat.",
                primary_name,
            )
            return self._chat_fallback(nlu_result, raw_query)

        if not mod.can_handle(intent):
            # Hecate's routing guess doesn't match what the named module
            # actually declares — most commonly because the NLU model
            # emitted a plausible-looking but wrong module prefix (e.g.
            # "pluto_get_calendar_event" for a calendar query, which
            # Hecate's Tier-X prefix match routes straight to pluto without
            # ever checking whether pluto declares "get_calendar_event").
            # Before giving up and falling back to chat — which silently
            # discards the user's actual request — check whether any OTHER
            # registered module declares this (stripped) intent and
            # dispatch there instead.
            owner = INTENT_MODULE_MAP.get(raw_intent, primary_name)
            if owner in self.unavailable:
                return DispatchResult(response=self.unavailable[owner], data={"status": "module_unavailable", "module": owner}, confidence=0.9)
            alternate = self._find_alternate_module(intent, exclude=primary_name)
            if alternate is not None:
                alt_name, alt_mod = alternate
                logger.warning(
                    "Hecate routed intent %r to module %r, which doesn't "
                    "declare it; module %r does — dispatching there instead.",
                    raw_intent, primary_name, alt_name,
                )
                primary_name, mod = alt_name, alt_mod
            else:
                logger.warning(
                    "Module %r cannot handle intent %r; falling back to chat.",
                    primary_name,
                    raw_intent,
                )
                return self._chat_fallback(nlu_result, raw_query)

        try:
            self._breakers.before_call(primary_name)
        except CircuitBreakerOpen as exc:
            logger.warning(
                "Skipping module %r: %s", primary_name, exc,
            )
            return DispatchResult(
                response=(
                    f"The {primary_name} module has been failing repeatedly, "
                    f"so I'm giving it a short break — try again in about "
                    f"{max(int(exc.retry_after), 1)}s."
                ),
                confidence=0.3,
            )

        # Risk-class gate: destructive intents
        # whose module has no confirmation flow of its own are held until the
        # user says yes; the confirmed re-dispatch carries _confirmed=True.
        registry_intent = _registry_name(primary_name, intent)
        if (registry_intent in ORCHESTRATOR_CONFIRMED
                and risk_for(registry_intent) == DESTRUCTIVE
                and not (entities or {}).get("_confirmed")):
            label = intent.replace("_", " ")
            subject = next((str(entities[k]).strip() for k in
                            ("name", "habit", "goal", "title", "content", "topic")
                            if (entities or {}).get(k)), "")
            if subject:
                label = f"{label}: {subject}"
            elif raw_query:
                label = f"{label} (you said: \"{raw_query.strip()}\")"
            return DispatchResult(
                response=f"This will {label}. Say yes to confirm, or no to cancel.",
                confidence=0.9,
                needs_confirmation=True,
                confirm_intent=intent,
                confirm_entities=dict(entities or {}),
                confirm_label=label,
            )

        t_call = time.perf_counter()
        # Snapshot the module's local data before a destructive action, so "undo that" can put back
        # exactly what it removed (core/undo.py). Never blocks or fails the action itself.
        undo_pending = None
        risk = risk_for(registry_intent)
        if risk in (DESTRUCTIVE, WRITE) and registry_intent not in _NOT_UNDOABLE:
            try:
                from core.undo import UNDO
                undo_pending = UNDO.begin(primary_name, mod, registry_intent, intent.replace("_", " ") if risk == DESTRUCTIVE else _short(entities.get("raw_query")) or intent.replace("_", " "),
                                          track_added=risk == WRITE, words=str(entities.get("raw_query") or ""))
            except Exception:
                logger.debug("undo snapshot skipped", exc_info=True)
        try:
            entities = coerce_entities(entities)
            if registry_intent in later.SLOW and self.deliver is not None:
                raw_result = later.run(lambda: self._act(mod, primary_name, intent, entities, context), _short(entities.get("raw_query")) or intent.replace("_", " "), self.deliver)
            else:
                raw_result = self._act(mod, primary_name, intent, entities, context)
            raw_result = _model_silent(raw_result, self.model_down)
        except NotImplementedError:
            logger.error(
                "Module %r raised NotImplementedError for intent %r.",
                primary_name,
                intent,
            )
            # Not a transient failure — the module deliberately doesn't
            # implement this path (e.g. HecateEngine.handle() itself) — so
            # it must never count toward that module's circuit breaker;
            # doing so would eventually trip a breaker over a call shape
            # that eventual retries can never fix.
            return _GENERIC_ERROR
        except Exception:
            logger.exception(
                "Module %r handle() raised for intent %r.",
                primary_name,
                intent,
            )
            self._breakers.record_failure(primary_name)
            self._publish_handled(primary_name, intent, False, (time.perf_counter() - t_call) * 1000)
            return (
                f"Sorry, the {primary_name} module hit an error while handling "
                f"'{intent}'. The details are in the log \u2014 you could try "
                f"rephrasing the request."
            )

        self._breakers.record_success(primary_name)
        self._publish_handled(primary_name, intent, True, (time.perf_counter() - t_call) * 1000)
        done = isinstance(raw_result, dict) and not raw_result.get("needs_confirmation") and float(raw_result.get("confidence") or 0) >= 0.85
        kept = None
        if undo_pending is not None:
            try:
                from core.undo import UNDO
                kept = UNDO.commit(undo_pending)
                if kept is not None and risk == DESTRUCTIVE and isinstance(raw_result, dict) \
                        and isinstance(raw_result.get("response"), str) and raw_result["response"]:
                    raw_result = dict(raw_result)
                    raw_result["response"] += " (Say \"undo that\" within a few minutes if that was a mistake.)"
            except Exception:
                logger.debug("undo journal commit skipped", exc_info=True)
        asked = re.match(r"\W*(?:who|what|which|where|when|why|how|is|are|do|does|did|can|show|list|check|tell me)\b", str(entities.get("raw_query") or ""), re.I)
        if (risk == EXTERNAL or primary_name in ("aeolus", "tethys") and risk != READ and not asked) and done \
                and str((raw_result.get("data") or {}).get("status") or "ok") in ("ok", "done", "sent"):
            from core.undo import UNDO
            UNDO.barrier(primary_name, registry_intent, _short(entities.get("raw_query")) or intent.replace("_", " "))
        elif risk == WRITE and done and kept is None and not asked and registry_intent not in _NOT_UNDOABLE and primary_name not in ("aeolus", "tethys"):
            from core.undo import UNDO
            UNDO.barrier(primary_name, registry_intent, _short(entities.get("raw_query")) or intent.replace("_", " "), inside=True)          # never let "undo that" reach past it to something older
        return _to_dispatch_result(raw_result)

    def _find_alternate_module(
        self, intent: str, exclude: str
    ) -> Optional[tuple[str, BaseModule]]:
        """Look for a registered module (other than *exclude*) whose
        ``can_handle(intent)`` returns True.

        Used only as a recovery path when Hecate's routing decision names
        a module that doesn't actually support the (prefix-stripped)
        intent — see ``_dispatch_primary``. Every module's ``can_handle``
        is exact-set membership (never a wildcard), so this can't
        accidentally hijack an unrelated query; it only catches genuinely
        misrouted-but-validly-named intents.

        Args:
            intent (str): Intent name.
            exclude (str): The module that must not be chosen.

        Returns:
            Optional[tuple[str, BaseModule]]: In this order: ``name`` and ``candidate``. None when
                there is nothing to give.
        """
        for name, candidate in self._modules.items():
            if name == exclude:
                continue
            try:
                if candidate.can_handle(intent):
                    return name, candidate
            except Exception:
                logger.exception(
                    "can_handle() raised for module %r while searching "
                    "for an alternate handler of intent %r.", name, intent,
                )
        return None

    # ------------------------------------------------------------------
    # Private – synthesis
    # ------------------------------------------------------------------

    def _synthesize(
        self,
        query: str,
        primary_name: str,
        primary_response: str,
        secondary_context: dict[str, dict[str, Any]],
    ) -> str:
        """Ask the LLM to merge the primary response with secondary context.

        Returns *primary_response* unchanged if synthesis fails.

        Args:
            query (str): The user's query.
            primary_name (str): The module that answered first.
            primary_response (str): Returns *primary_response* unchanged if synthesis fails.
            secondary_context (dict[str, dict[str, Any]]): What the other modules know.

        Returns:
            str: The finished text.
        """
        from core.ollama_client import generate  # late import – optional dep

        context_block = _build_context_block(secondary_context)
        prompt = _build_synthesis_prompt(query, primary_name, primary_response, context_block)

        try:
            t0 = time.perf_counter()
            result = generate(
                prompt,
                model=self._ollama_cfg.get("model", "mistral"),
                host=self._ollama_cfg.get("host", "127.0.0.1"),
                port=self._ollama_cfg.get("port", 11434),
                timeout=5,
            )
            logger.debug("Synthesis took %.2f ms", (time.perf_counter() - t0)*1000)
            if result and result.strip():
                return result.strip()
            logger.warning("Synthesis returned empty result; using primary response.")
        except Exception:
            logger.exception("Synthesis LLM call failed; using primary response.")

        return primary_response

    # ------------------------------------------------------------------
    # Private – chat fallback
    # ------------------------------------------------------------------

    def _chat_fallback(self, nlu_result: dict[str, Any], raw_query: str = "") -> str:
        """Answer as in a conversation when no module can.

        Args:
            nlu_result (dict[str, Any]): What was understood of the request.
            raw_query (str): Your own words. Defaults to ``''``.

        Returns:
            str: The finished text.
        """
        owner = INTENT_MODULE_MAP.get(str(nlu_result.get("intent") or "chat"))
        if owner and owner != "core" and owner not in self._modules:                # a model asked about mail it can't see makes some up
            return self.unavailable.get(owner) or f"That belongs to {owner.capitalize()}, which isn't running, so I can't do it. Ask me \"module status\"."
        core = self._modules.get("core")
        if core and core.can_handle("chat"):
            try:
                return core.handle("chat", {"raw_query": raw_query, "query": raw_query}, {})["response"]
            except Exception:
                logger.exception("Core chat fallback failed.")
        return "I'm not sure how to help with that."


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

#: Undoing, plans and the emergency stop keep books of their own.
_NOT_UNDOABLE = frozenset({"undo_last", "undo_list", "plan_approve", "plan_undo", "plan_cancel", "safety_stop", "safety_resume", "report_mistake", "team_lesson", "answer_quiz", "review_study"})


_SILENT_RE = re.compile(r"^(?:I had trouble \w+|I couldn't polish that|I had the language model try|The model on this computer gave no text|I couldn't break|.{0,60}because no language model answers)", re.I)


def _model_silent(raw: Any, down: Optional[Callable[[], bool]]) -> Any:
    """Name the reason when an ability failed because the language model doesn't run.

    Args:
        raw (Any): The module's reply.
        down (Optional[Callable[[], bool]]): Says whether the model can't be reached. Optional.

    Returns:
        Any: The reply, with the reason where it is certain.
    """
    if down is None or not isinstance(raw, dict) or not _SILENT_RE.match(str(raw.get("response") or "")) or not down():
        return raw
    return {**raw, "response": "That needs my language model, and it isn't running. Start Ollama and ask me again.", "data": {**(raw.get("data") or {}), "status": "unreachable"}}


def _short(text: Any) -> str:
    """A request as a label.

    Args:
        text (Any): The request.

    Returns:
        str: At most sixty characters.
    """
    t = " ".join(str(text or "").split())
    return t if len(t) <= 60 else t[:57].rstrip() + "..."


def _to_dispatch_result(raw: Any) -> DispatchResult:
    """Coerce a module's handle() return value to a DispatchResult.

    Modules are expected to return a dict with at least a ``response`` key,
    but we handle strings and unexpected types defensively.

    Args:
        raw (Any): What the module gave back.

    Returns:
        DispatchResult: The value as dispatch result.
    """
    if isinstance(raw, DispatchResult):
        return raw

    if isinstance(raw, dict):
        return DispatchResult(
            response=str(raw.get("response") or ""),
            data=raw.get("data") or {},
            confidence=float(raw.get("confidence") or 0.0),
            context_update=raw.get("context_update") or {},
            needs_confirmation=bool(raw.get("needs_confirmation", False)),
            confirm_intent=raw.get("confirm_intent"),
            confirm_entities=raw.get("confirm_entities") or {},
            confirm_label=str(raw.get("confirm_label") or "do that"),
        )

    if isinstance(raw, str):
        logger.debug("Module returned a bare string; wrapping in DispatchResult.")
        return DispatchResult(response=raw)

    logger.warning(
        "Module returned unexpected type %s; converting to string.",
        type(raw).__name__,
    )
    return DispatchResult(response=str(raw))


def _build_context_block(secondary_context: dict[str, dict[str, Any]]) -> str:
    """Render secondary context dicts as a readable block for the prompt.

    Args:
        secondary_context (dict[str, dict[str, Any]]): What the other modules know.

    Returns:
        str: The finished text.
    """
    parts: list[str] = []
    for mod_name, ctx in secondary_context.items():
        if not ctx:
            continue
        lines = "\n".join(f"  {k}: {v}" for k, v in ctx.items())
        parts.append(f"[{mod_name.upper()} CONTEXT]\n{lines}")
    return "\n\n".join(parts)


def _build_synthesis_prompt(
    query: str,
    primary_name: str,
    primary_response: str,
    context_block: str,
) -> str:
    """Build the LLM synthesis prompt.

    Args:
        query (str): The user's query.
        primary_name (str): The module that answered first.
        primary_response (str): What that module answered.
        context_block (str): What other modules know about it.

    Returns:
        str: The LLM synthesis prompt.
    """
    extra = (
        f"Additional context from other sources:\n{context_block}\n\n"
        if context_block
        else ""
    )
    return (
        f'The user asked: "{query}"\n\n'
        f"Primary answer from {primary_name}:\n{primary_response}\n\n"
        f"{extra}"
        "Synthesize this into a single, coherent, natural response in 2–3 sentences. "
        "Use the additional context to enrich the answer where relevant. "
        "Do not mention source names. Just answer the question directly."
    )


# Per-module call, error and latency counters (core/metrics.py). Wrapping _dispatch_primary keeps modules, and
# the mocks tests use for them, untouched. METRICS is imported here so tests can patch modules.hestia.orchestrator.METRICS.
from core.request_origin import as_typed
from core.metrics import METRICS, instrument_orchestrator_class  # noqa: E402

instrument_orchestrator_class(HestiaOrchestrator)

