"""
core/module_ports.py

The ports a module uses to work with other modules, next to ``events``:

* ``self.queries.ask(module, name, params)``: a read-only question answered
  through the Query Port (``core/query_port.py``).
* ``self.team.ask(strength, topic)``: something this module lacks and another one is good at ("the basics of entropy"). Hecate
  knows who, and asks the next when the first has nothing (``modules/hecate/conductor.py``).
* ``self.actions.request(intent, entities)``: ask for something to be *done*
  by the intent's owner. Hecate turns it into a one-step plan
  (``core/plans.py``). Inside a request the user made, a step the autonomy
  policy lets run alone runs straight away and its reply comes back;
  otherwise the plan is saved as a proposal and waits for the user.

Until the orchestrator binds real ports, modules hold the null versions below,
so a module built on its own (as in tests) still works: queries return their
default and action requests return None.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class NullQueries:
    """Query port used before a module is registered: every answer is the default."""

    def ask(self, module: str, name: str, params: Optional[dict] = None, default: Any = None) -> Any:
        """Return *default*; nothing is connected yet.

        Args:
            module (str): The module that owns the data.
            name (str): Query name.
            params (Optional[dict]): Query parameters. Optional.
            default (Any): Value to fall back to. Optional.

        Returns:
            Any: *default*.
        """
        return default


class NullActions:
    """Action port used before a module is registered: nothing happens."""

    #: False: the module is running on its own, with no orchestrator to ask.
    bound = False

    def request(self, intent: str, entities: Optional[dict] = None, label: str = "") -> Optional[dict]:
        """Do nothing; nothing is connected yet.

        Args:
            intent (str): Registry intent to run.
            entities (Optional[dict]): Its entities. Optional.
            label (str): Short description for previews. Defaults to ``''``.

        Returns:
            Optional[dict]: Always None.
        """
        return None

    def propose(self, title: str, steps: list) -> Optional[str]:
        """Do nothing; nothing is connected yet.

        Args:
            title (str): What the plan is for.
            steps (list): Plan steps.

        Returns:
            Optional[str]: Always None.
        """
        return None


class NullTeam:
    """Team port used before a module is registered: nobody is there to help."""

    def ask(self, strength: str, topic: str) -> str:
        """Get nothing; nothing is connected yet.

        Args:
            strength (str): What is lacking.
            topic (str): The subject.

        Returns:
            str: Always empty.
        """
        return ""

    def look(self, request: str) -> str:
        """Get nothing; nothing is connected yet.

        Args:
            request (str): A question in plain words.

        Returns:
            str: Always empty.
        """
        return ""


class ModuleTeam:
    """A module's way to the strengths of the others, through Hecate."""

    def __init__(self, orchestrator: Any, caller: str) -> None:
        """Bind to the orchestrator for one calling module.

        Args:
            orchestrator (Any): The orchestrator, which knows Hecate's conductor.
            caller (str): The module that will be asking.
        """
        self._orch, self._caller = orchestrator, caller

    def ask(self, strength: str, topic: str) -> str:
        """Get what another module is good at. Lookups only; never raises.

        Args:
            strength (str): Of ``modules/hecate/strengths.py``, such as ``overview`` or ``money``.
            topic (str): The subject.

        Returns:
            str: The text, or empty when nobody can help.
        """
        head = getattr(self._orch, "conductor", None)
        if head is None or not topic:
            return ""
        try:
            return str(head.help(self._caller, strength, topic).get("text") or "")
        except Exception:
            logger.warning("%s asked the team for %s in vain.", self._caller, strength, exc_info=True)
            return ""

    def look(self, request: str) -> str:
        """Put a question to Hestia as if you had asked it, and get the answer of whichever module knows. It only looks, never changes.

        Args:
            request (str): Such as "what is on my calendar tomorrow".

        Returns:
            str: The answer, or empty when no module has one.
        """
        agent = getattr((getattr(self._orch, "_modules", None) or {}).get("core"), "agent", None)
        if agent is None or not request:
            return ""
        try:
            return agent.look(request, sure=True)
        except Exception:
            logger.warning("%s asked \"%s\" in vain.", self._caller, request[:80], exc_info=True)
            return ""


class ModuleQueries:
    """A module's read-only window onto other modules."""

    def __init__(self, port: Any, caller: str) -> None:
        """Bind the shared Query Port to one calling module.

        Args:
            port (Any): The orchestrator's ``QueryPort``.
            caller (str): The module that will be asking.
        """
        self._port, self._caller = port, caller

    def ask(self, module: str, name: str, params: Optional[dict] = None, default: Any = None) -> Any:
        """Ask another module a read-only question; never raises.

        Args:
            module (str): The module that owns the data.
            name (str): Query name.
            params (Optional[dict]): Query parameters. Optional.
            default (Any): Returned when the query is unavailable. Optional.

        Returns:
            Any: A copy of the answer, or *default*.
        """
        return self._port.try_ask(module, name, params, caller=self._caller, default=default)


class ModuleActions:
    """A module's way of asking other modules to act, through Hecate's plans."""

    #: True: requests reach the other modules through the orchestrator.
    bound = True

    def propose(self, title: str, steps: list) -> Optional[str]:
        """Save a plan that waits for the user's go-ahead; nothing runs now.

        Args:
            title (str): What the plan is for.
            steps (list): Plan steps (dicts with ``intent`` and ``args``).

        Returns:
            Optional[str]: The plan id, or None when the plan was refused.
        """
        from core.plans import PlanError
        try:
            return self._orch.plans.create(title, steps, origin="proposal").id
        except PlanError as exc:
            logger.warning("%s proposed a plan that was refused: %s", self._caller, exc)
            return None

    def __init__(self, orchestrator: Any, caller: str) -> None:
        """Bind to the orchestrator for one calling module.

        Args:
            orchestrator (Any): The orchestrator, which owns the plan runner.
            caller (str): The module that will be asking.
        """
        self._orch, self._caller = orchestrator, caller

    def request(self, intent: str, entities: Optional[dict] = None, label: str = "") -> Optional[dict]:
        """Ask the owner of *intent* to run it.

        Args:
            intent (str): Registry intent to run.
            entities (Optional[dict]): Its entities. Optional.
            label (str): Short description for previews. Defaults to ``''``.

        Returns:
            Optional[dict]: The owner's response (``response``, ``data``, ``confidence``) when the step ran now;
                ``{"proposed": plan_id, "response": ...}`` when it must wait for the user; None when the request was
                refused or the step failed.
        """
        from core import trace
        from core.plans import PlanError
        runner = self._orch.plans
        origin = "rule" if trace.current_correlation() else "proposal"
        try:
            plan = runner.create(label or f"{self._caller}: {intent.replace('_', ' ')}",
                                 [{"intent": intent, "args": dict(entities or {}), "label": label}], origin=origin)
        except PlanError as exc:
            logger.warning("%s asked for %s, refused: %s", self._caller, intent, exc)
            return None
        if origin == "rule":
            plan = runner.run(plan.id)
        if plan.status == "done" and plan.results:
            last = plan.results[-1]
            return {"response": last.get("response", ""), "data": last.get("data") or {},
                    "confidence": last.get("confidence", 0.0), "plan_id": plan.id}
        if plan.status == "needs_check":
            return {"proposed": plan.id, "status": plan.status, "response": plan.error}
        if plan.status in ("failed", "undone", "cancelled"):
            return None
        return {"proposed": plan.id, "status": plan.status,
                "response": f"I've prepared that ({intent.replace('_', ' ')}); it's waiting for your go-ahead."}
