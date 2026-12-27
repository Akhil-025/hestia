"""What every module has in common.

A module inherits from ``BaseModule`` and answers requests in ``handle``. ``CONTRIBUTING.md`` shows how to
write one.
"""

# modules/base.py

import re
from abc import ABC, abstractmethod
from typing import Optional

# Intent naming convention: modules register UNPREFIXED, snake_case intents
# in their `_INTENTS` set/frozenset (e.g. "analyse_risk", not "ares_analyse_risk").
# The NLU layer emits module-prefixed intents (e.g. "ares_analyse_risk"); the
# orchestrator strips the module prefix via `_strip_module_prefix()` before
# calling `can_handle()` / `handle()`. Modules therefore never see the prefix.
_INTENT_RE = re.compile(r'^[a-z][a-z0-9_]*$')


class _NoEvents:
    """Stand-in until the orchestrator registers the module and injects the real port (core/module_events.py), so a
    module built on its own (tests, scripts) can publish without checking first. Publishing is never an error.
    """

    def publish(self, event: str, payload: Optional[dict] = None, **kwargs) -> None:
        """Accept and drop an event (no bus is attached yet).

        Args:
            event (str): Event name or contracted type.
            payload (Optional[dict]): Event payload. Optional.
            **kwargs: Extra publish options such as ``subject_ref``, ignored.
        """
        return None


def _offer_skills(cls: type) -> None:
    """Let an engine answer its skills' intents before its own.

    Args:
        cls (type): An engine class with ``SKILLS`` set and its own ``can_handle`` and ``handle``.
    """
    import functools
    import importlib
    own_can, own_handle, path = cls.can_handle, cls.handle, cls.SKILLS

    def skills():
        """The engine's skills, loaded on first use so that a skills file may import the engine's helpers.

        Returns:
            Skills: The set.
        """
        return importlib.import_module(path).SKILLS

    @functools.wraps(own_can)
    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*, as a skill or itself.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, as a skill or itself, otherwise False.
        """
        return skills().find(intent) is not None or own_can(self, intent)

    @functools.wraps(own_handle)
    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer *intent* with a skill if it is one, else with the engine.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context.

        Returns:
            dict: The response envelope.
        """
        s = skills()
        return s.handle(self, intent, entities or {}) if s.find(intent) else own_handle(self, intent, entities, context)

    cls.can_handle, cls.handle = can_handle, handle


class BaseModule(ABC):
    """
    Mandatory contract for every Hestia module.
    Hestia calls only: can_handle(), handle(), get_context().
    Internal methods (query, search, remember, etc.) are private implementation details.

    Intent naming convention: `_INTENTS` (if defined by a subclass) must contain
    unprefixed, lowercase snake_case intent names (e.g. "analyse_risk"). Do NOT
    include the module prefix (e.g. "ares_") — the orchestrator strips it before
    dispatching, so a prefixed entry in `_INTENTS` will never match.
    """
    name: str = "base"
    # Replaced per instance by the orchestrator's ModuleEventPort when the module is registered.
    events = _NoEvents()
    # Read-only questions to other modules and requests for them to act (core/module_ports.py);
    # replaced per instance by the orchestrator when the module is registered.
    from core.module_ports import NullActions as _NullActions, NullQueries as _NullQueries, NullTeam as _NullTeam
    queries = _NullQueries()
    actions = _NullActions()
    # What the other modules are good at, through Hecate: self.team.ask("overview", "entropy").
    team = _NullTeam()
    del _NullActions, _NullQueries, _NullTeam
    # Read-only questions other modules may ask through the Query Port (core/query_port.py):
    # {"query_name": "method_name"}. Each must also be listed in the module's manifest.yaml.
    QUERIES: dict = {}
    # The module that holds this engine's deeper abilities (core/skills.py), such as "modules.pluto.skills".
    SKILLS: str = ""

    def __init_subclass__(cls, **kwargs) -> None:
        """Hook run when a subclass is created.

        Args:
            **kwargs: Extra keyword arguments, passed through.

        Raises:
            ValueError: If ``not _INTENT_RE.match(intent)``.
        """
        super().__init_subclass__(**kwargs)
        if cls.__dict__.get("SKILLS"):
            _offer_skills(cls)
        intents = getattr(cls, "_INTENTS", None)
        if intents:
            for intent in intents:
                if not _INTENT_RE.match(intent):
                    raise ValueError(
                        f"{cls.__name__}._INTENTS contains invalid intent {intent!r}. "
                        "Use unprefixed snake_case (e.g. 'analyse_risk', not 'ares_analyse_risk')."
                    )

    @abstractmethod
    def can_handle(self, intent: str) -> bool:
        """Return True if this module can process the given intent.

        Args:
            intent (str): Intent name.
        """
        ...

    @abstractmethod
    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Process the intent and return a response dict.
        Must always return:
            {
                "response": str,        # spoken/displayed output
                "data": dict,           # structured payload (may be empty)
                "confidence": float,    # 0.0–1.0
            }
        Optionally include:
            "context_update": dict      # merged into Hestia's shared context

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).
        """
        ...

    def get_context(self) -> dict:
        """Return ambient context this module wants to share with others.
        Called by Hestia before dispatching to secondary modules.
        Default: empty — override where useful.

        Returns:
            dict: Ambient context this module wants to share with others.
        """
        return {}