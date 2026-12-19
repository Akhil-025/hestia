"""Test helpers: plug a module's ports (queries, actions, events) into simple stand-ins.

Modules no longer hold each other; they ask through ``queries``, act through
``actions`` and report through ``events``. These stand-ins let a test back
those ports with an old-style fake memory object, so its assertions keep
reading naturally.
"""
from datetime import datetime


class RecordingEvents:
    """Events port that records what was published."""

    def __init__(self, on_publish=None):
        """Initialise the instance.

        Args:
            on_publish: Called with ``(event, payload)`` for each publish. Optional.
        """
        self.published = []
        self._on = on_publish

    def publish(self, event, payload=None, **kwargs):
        """Record a publish.

        Args:
            event: Event name or contracted type.
            payload: Event payload. Optional.
            **kwargs: Extra publish options, recorded too.

        Returns:
            int: A fake envelope id.
        """
        self.published.append((event, payload or {}, kwargs))
        if self._on:
            try:
                self._on(event, payload or {})
            except Exception:
                pass        # a subscriber's failure never reaches the publisher, as on the real bus
        return len(self.published)


class DictQueries:
    """Queries port answering from a dict of ``(module, name) -> callable(params)``."""

    def __init__(self, answers=None):
        """Initialise the instance.

        Args:
            answers: ``(module, name)`` to a callable taking the params dict. Optional.
        """
        self.answers = dict(answers or {})
        self.asked = []

    def ask(self, module, name, params=None, default=None):
        """Answer from the table.

        Args:
            module: The module that owns the data.
            name: Query name.
            params: Query parameters. Optional.
            default: Value to fall back to. Optional.

        Returns:
            The answer, or *default*.
        """
        self.asked.append((module, name, dict(params or {})))
        fn = self.answers.get((module, name))
        if fn is None:
            return default
        try:
            return fn(dict(params or {}))
        except Exception:
            return default


class RecordingActions:
    """Actions port that records requests and answers them with a handler table."""

    def __init__(self, handlers=None):
        """Initialise the instance.

        Args:
            handlers: Intent name to a callable taking the entities dict and returning a response. Optional.
        """
        self.handlers = dict(handlers or {})
        self.requested = []
        self.proposed = []

    def request(self, intent, entities=None, label=""):
        """Record and answer a request.

        Args:
            intent: Registry intent to run.
            entities: Its entities. Optional.
            label: Short description. Defaults to ``''``.

        Returns:
            dict: The handler's response, or a plain acknowledgement.
        """
        self.requested.append((intent, dict(entities or {})))
        fn = self.handlers.get(intent)
        return fn(dict(entities or {})) if fn else {"response": "done", "data": {}}

    def propose(self, title, steps):
        """Record a proposed plan.

        Args:
            title: What the plan is for.
            steps: Plan steps.

        Returns:
            str: A fake plan id.
        """
        self.proposed.append((title, list(steps)))
        return f"plan-{len(self.proposed)}"


def memory_ports(module, memory):
    """Back *module*'s ports with an old-style fake memory object.

    Facts, notes, recall and goals are answered from *memory*; ``set_reminder``
    requests call ``memory.add_reminder(task, due)``; ``fact.observed`` events
    call ``memory.learn(key, value)``.

    Args:
        module: The module under test.
        memory: The fake memory (any of ``get_top_facts_for_context``, ``remember``, ``learn``,
            ``add_reminder``, ``get_preference``, ``db.get_goals``, ``db.get_by_intent``).

    Returns:
        tuple: The queries, actions and events stand-ins.
    """
    def facts(p):
        """Top facts.

        Args:
            p: Query parameters.

        Returns:
            str: The facts.
        """
        return memory.get_top_facts_for_context(limit=p.get("limit", 8))

    def notes(p):
        """Recent notes.

        Args:
            p: Query parameters.

        Returns:
            list: Note texts.
        """
        rows = memory.db.get_by_intent("take_note", p.get("limit", 8)) or []
        out = []
        for r in rows:
            resp = (r.get("response") or "").strip()
            out.append(resp[len("Note saved:"):].strip() if resp.lower().startswith("note saved:")
                       else (r.get("query") or "").strip())
        return [n for n in out if n]

    def goals(p):
        """Active goals.

        Args:
            p: Query parameters.

        Returns:
            list: Goal dicts.
        """
        return [{"name": g.get("text") or g.get("name"), "progress": 0.0, "due_date": None, "priority": None}
                for g in memory.db.get_goals(status="active") or []]

    answers = {("mnemosyne", "context_facts"): facts, ("mnemosyne", "recent_notes"): notes,
               ("mnemosyne", "recall"): lambda p: memory.remember(p.get("query", ""), n=p.get("n", 5)),
               ("mnemosyne", "preference"): lambda p: memory.get_preference(p.get("key")),
               ("artemis", "active_goals"): goals}
    q = DictQueries({k: v for k, v in answers.items() if memory is not None})

    def reminder(e):
        """Store a reminder on the fake memory.

        Args:
            e: The request entities.

        Returns:
            dict: A response.
        """
        memory.add_reminder(e["task"], e["due"])
        return {"response": f"Reminder set: {e['task']}", "data": {"due": e["due"]}}

    a = RecordingActions({"set_reminder": reminder} if memory is not None and hasattr(memory, "add_reminder") else {})
    ev = RecordingEvents(lambda name, p: memory.learn(p["key"], p["value"])
                         if name == "fact.observed" and memory is not None and hasattr(memory, "learn") else None)
    if memory is not None:
        module.queries, module.actions, module.events = q, a, ev
    else:
        module.events = ev
    return q, a, ev


def _unused(now=None):
    """Keep ``datetime`` imported for helpers that build due times.

    Args:
        now: Current time. Optional.

    Returns:
        datetime: *now* or the current time.
    """
    return now or datetime.now()


class _Hub:
    """Routes queries and actions between real engines, as the orchestrator does."""

    def __init__(self, engines):
        """Initialise the instance.

        Args:
            engines: The engines to link, by their ``name``.
        """
        self.engines = {e.name: e for e in engines}

    def ask(self, module, name, params=None, default=None):
        """Answer a query from the owning engine's ``QUERIES``.

        Args:
            module: The module that owns the data.
            name: Query name.
            params: Query parameters. Optional.
            default: Value to fall back to. Optional.

        Returns:
            The answer, or *default*.
        """
        eng = self.engines.get(module)
        method = (getattr(eng, "QUERIES", {}) or {}).get(name) if eng else None
        if not method:
            return default
        try:
            return getattr(eng, method)(dict(params or {}))
        except Exception:
            return default

    def request(self, intent, entities=None, label=""):
        """Run an intent on its owner, as a one-step plan would.

        Args:
            intent: Registry intent to run.
            entities: Its entities. Optional.
            label: Short description. Defaults to ``''``.

        Returns:
            The owner's response, or None when the owner isn't linked or the step failed.
        """
        from modules.hecate.intent_registry import module_for_intent, strip_module_prefix
        owner = self.engines.get(module_for_intent(intent))
        if owner is None:
            return None
        try:
            res = owner.handle(strip_module_prefix(intent), dict(entities or {}), {})
        except Exception:
            return None
        if not isinstance(res, dict) or res.get("error"):
            return None
        return res


class _HubQueries:
    """One engine's queries port on a hub."""

    def __init__(self, hub):
        """Initialise the instance.

        Args:
            hub: The hub.
        """
        self._hub = hub

    def ask(self, module, name, params=None, default=None):
        """Ask through the hub.

        Args:
            module: The module that owns the data.
            name: Query name.
            params: Query parameters. Optional.
            default: Value to fall back to. Optional.

        Returns:
            The answer, or *default*.
        """
        return self._hub.ask(module, name, params, default)


class _HubActions:
    """One engine's actions port on a hub."""

    def __init__(self, hub):
        """Initialise the instance.

        Args:
            hub: The hub.
        """
        self._hub = hub

    def request(self, intent, entities=None, label=""):
        """Request through the hub.

        Args:
            intent: Registry intent to run.
            entities: Its entities. Optional.
            label: Short description. Defaults to ``''``.

        Returns:
            The owner's response, or None.
        """
        return self._hub.request(intent, entities, label)

    def propose(self, title, steps):
        """Record nothing; proposals aren't run in tests.

        Args:
            title: What the plan is for.
            steps: Plan steps.

        Returns:
            str: A fake plan id.
        """
        return "plan-test"


def link(*engines):
    """Connect real engines to each other through queries and actions, as the orchestrator would.

    Args:
        *engines: Engines with a ``name``.

    Returns:
        _Hub: The hub (its ``engines`` maps names to engines).
    """
    hub = _Hub(engines)
    for e in engines:
        e.queries, e.actions = _HubQueries(hub), _HubActions(hub)
    return hub


class _PolishOwner:
    """Stands in for Metis: answers ``polish_text`` with any ``polish_pass``-like object."""

    name = "metis"

    def __init__(self, polisher):
        """Initialise the instance.

        Args:
            polisher: Anything with ``polish_pass(text, kind=...)``.
        """
        self._p = polisher

    def handle(self, intent, entities, context):
        """Polish the text.

        Args:
            intent: Intent name.
            entities: Entities the NLU extracted for this request.
            context: Conversation context.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        r = self._p.polish_pass(entities["text"], kind=entities.get("kind", "prose"))
        if not isinstance(r, dict) or not r.get("ok"):
            return {"response": "", "data": dict(r or {}), "confidence": 0.3}
        return {"response": "polished", "data": dict(r), "confidence": 0.9}


def polish_with(orpheus, polisher):
    """Let *orpheus*'s polish step reach a ``polish_pass``-like object.

    Args:
        orpheus: The Orpheus engine.
        polisher: Anything with ``polish_pass(text, kind=...)``, or one that raises.
    """
    link(orpheus, _PolishOwner(polisher))
