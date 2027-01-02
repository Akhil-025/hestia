"""The abilities that belong to Hestia herself.

Conversation, notes, status, undoing, shortcuts, the inbox, jobs and learning from corrections.
"""

# modules/hestia/core_module.py

import logging
from modules.base import BaseModule
from .platform_intents import PLATFORM_INTENTS, PlatformIntentsMixin
from core.ollama_client import generate, generate_stream
import platform, datetime, re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)


def _safe_int(value, default: int) -> int:
    """Coerce *value* to int, falling back to *default* if that fails.

    Args:
        value: The value.
        default (int): What to give when nothing fits.

    Returns:
        int: The number.
    """
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# This prompt only produces words. Without the reminder the model once "found" a screenshot nobody had searched for.
_CHAT_LIMITS = ("In this reply you can only talk: you have not searched, opened, found, sent, saved or changed anything, "
                "so never say that you did.")


class CoreModule(PlatformIntentsMixin, BaseModule):
    """Core module."""
    SKILLS = "modules.hestia.skills"
    name = "core"

    _INTENTS = {
        # Notes, your name and preferences are Mnemosyne's (modules/mnemosyne/notes.py).
        "get_history",
        "get_system_info", "get_user_info", "chat",
        # Diagnostics. Answered from the injected
        # Diagnostics object (core/observability.py) rather than from any
        # module-specific state, so "are your modules up?" still works
        # when the module being asked about is the broken one.
        "modules_status", "explain_routing", "report_mistake",
        # The slow-burn problems (backups, disk, libraries, overdue tax figures): core/status.py.
        "system_health",
        # What is stored about the user, by module (counts and dates only): core/data_inventory.py.
        "data_inventory",
        # One inbox across modules (core/inbox.py); undo destructive actions (core/undo.py).
        "attention_inbox", "attention_inbox_clear", "undo_last", "undo_list",
        # One number for the day, from the modules that offer daily_score_parts.
        "daily_score",
        # Self-improvement (core/self_improve.py, core/self_check.py)
        "self_check", "learning_report", "forget_learned",
        # /shortcuts (core/shortcuts.py)
        "shortcut_save", "shortcut_list", "shortcut_delete",
        # The step-by-step audit trail of what Hecate checked.
        "audit_routing",
        # The multi-module "conference". The convening itself
        # is done by the orchestrator (which holds the modules); this module
        # only answers when there was nothing to convene.
        "conference",
        # "what if I cancel X / stop Y". Also convened by the
        # orchestrator; this module only answers when it isn't attached.
        "what_if",
        # Confidence-weighted fallback. Hecate assigns this
        # when a recognised intent's own NLU confidence is too low to act
        # on blindly; it is never emitted by the NLU/prompt directly.
        "clarify_intent",
    } | PLATFORM_INTENTS   # plans, autonomy, rules and alert ranking (modules/hestia/platform_intents.py)

    def __init__(self, memory, ollama_cfg: dict, llm=None, timezone_name: str = "UTC",
                 diagnostics=None):
        """Initialise the ``CoreModule``.

        Args:
            memory: Memory engine to use.
            ollama_cfg (dict): Ollama settings (``model``, ``host``, ``port``).
            llm: Language-model client. Optional.
            timezone_name (str): The name of the time zone, such as ``Asia/Kolkata``. Defaults to
                ``'UTC'``.
            diagnostics: Keeps the figures for the status page. Optional.
        """
        self._memory = memory
        self._ollama = ollama_cfg
        self._llm_instance = llm  # HestiaLLM | None — preferred path
        # ChronosEngine and HermesEngine both resolve the user's configured
        # IANA timezone (main.py passes chronos.timezone to both) so "what
        # time is it" / calendar events land on local wall-clock time
        # instead of the server's own clock. CoreModule.get_user_info()
        # and get_system_info() need the same thing: they're the recovery
        # path the NLU falls into when it misclassifies date/time questions
        # (see _get_user_info below), so answering with server-local time
        # instead of the user's local time would silently disagree with
        # what Chronos would have said for the exact same question.
        # Injected by main.Hestia after the orchestrator exists (see
        # core/observability.Diagnostics). Optional: when absent, the three
        # diagnostic intents degrade to an honest "diagnostics aren't
        # wired up" reply instead of raising — CoreModule is constructed
        # in tests without it.
        self._diagnostics = diagnostics
        # Set by main.py after the orchestrator exists (attach_inbox); None means the inbox isn't wired.
        self._inbox_store = None
        self._inbox_providers = None
        self._score_providers = None
        self._rectifier = None          # core.self_improve.Rectifier, attached by main.py
        self._self_check_fn = None      # () -> core.self_check.Report
        try:
            self._tz = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, KeyError):
            logger.warning(
                "Unrecognised timezone %r; falling back to UTC.", timezone_name
            )
            self._tz = ZoneInfo("UTC")

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Send a request to the method that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = entities.get("raw_query", "")

        if intent == "chat":
            return self._chat(raw)

        if intent == "get_system_info":
            return self._sys_info()

        if intent == "save_name":
            return self._save_name(entities)

        if intent == "take_note":
            return self._take_note(entities, raw)

        if intent == "get_notes":
            return self._get_notes(entities)

        if intent == "delete_notes":
            return self._delete_notes(entities)

        if intent == "get_history":
            return self._get_history(entities)

        if intent == "get_user_info":
            return self._get_user_info(entities, raw)

        if intent == "set_preference":
            return self._set_preference(entities)

        if intent == "modules_status":
            return self._modules_status()

        if intent == "system_health":
            return self._system_health()

        if intent == "data_inventory":
            return self._data_inventory()

        if intent in PLATFORM_INTENTS:
            return self._platform(intent, entities, raw)

        if intent == "attention_inbox":
            return self._inbox()

        if intent == "attention_inbox_clear":
            return self._inbox_clear()

        if intent == "undo_last":
            return self._undo_last(entities)

        if intent == "undo_list":
            return self._undo_list()

        if intent == "daily_score":
            return self._daily_score()

        if intent == "self_check":
            return self._self_check()

        if intent in ("shortcut_save", "shortcut_list", "shortcut_delete"):
            return self._shortcuts(intent, entities, raw)

        if intent == "learning_report":
            return self._learning_report()

        if intent == "forget_learned":
            return self._forget_learned(entities, raw)

        if intent == "explain_routing":
            return self._explain_routing()

        if intent == "audit_routing":
            return self._audit_routing()

        if intent == "conference":
            return self._conference_unavailable(entities, raw)

        if intent == "what_if":
            return self._what_if_unavailable(raw)

        if intent == "report_mistake":
            return self._report_mistake(entities, raw)

        if intent == "clarify_intent":
            return self._clarify_intent(entities, raw)

        return {"response": "", "data": {}, "confidence": 0.0}

    def get_context(self) -> dict:
        """Share nothing with other modules in advance; they ask when they need something.

        Returns:
            dict: What other modules may know; empty when there is nothing.
        """
        return {}

    # ───── handlers ─────

    # -- Diagnostics --------------------------------
    # All three read from the injected Diagnostics object and touch no
    # other module. They exist as intents (rather than as CLI flags only)
    # because the moment you actually want them is mid-conversation, when
    # something just went to the wrong place — including in voice mode,
    # where there is no CLI to drop to.

    _NO_DIAGNOSTICS = (
        "Diagnostics aren't wired up in this session, so I can't answer that."
    )

    def _system_health(self) -> dict:
        """Backups, databases, libraries, disk, tax figures, the NLU prompt and module performance, in a few sentences
        (core/status.py). No Ollama probe: if Hestia is answering, it is running, and a probe would only slow the reply.

        Say, for example: "are my backups working" or "how healthy is the system, disk and
        databases".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            from core import status
            checks = status.collect(probe_network=False)
            return {"response": status.spoken_summary(checks), "data": status.public_view(checks), "confidence": 0.95}
        except Exception:
            logger.exception("system_health failed.")
            return {"response": "I couldn't run the health check just now.", "data": {}, "confidence": 0.2}

    def attach_inbox(self, store, providers_fn) -> None:
        """*store*: core.inbox.InboxStore. *providers_fn*: returns {module: inbox_items callable}.

        Args:
            store: Core.inbox.InboxStore. *providers_fn*: returns {module: inbox_items callable}.
            providers_fn: *providers_fn*: returns {module: inbox_items callable}.
        """
        self._inbox_store = store
        self._inbox_providers = providers_fn

    def _inbox(self) -> dict:
        """Everything that wants attention, from every module that offers inbox items, plus alerts
        held during focus mode. What is shown is marked seen.

        Say, for example: "what needs my attention".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._inbox_store is None:
            return {"response": "The inbox isn't set up in this session.", "data": {}, "confidence": 0.3}
        from core import inbox
        errors = inbox.refresh(self._inbox_store, self._inbox_providers() if self._inbox_providers else {})
        items = self._inbox_store.unseen(limit=50)
        text = inbox.format_inbox(items)
        if errors:
            text += f"\n(Couldn't check {', '.join(sorted(errors))} just now.)"
        self._inbox_store.mark_seen(i["id"] for i in items[:12])
        return {"response": text, "data": {"items": items, "errors": errors}, "confidence": 0.95}

    def attach_daily_score(self, providers_fn) -> None:
        """Connect the modules that contribute to the daily score.

        Args:
            providers_fn: Gives the parts from which the score is made.
        """
        self._score_providers = providers_fn

    def _daily_score(self) -> dict:
        """A weighted average of what each module scores about today (habits, water, spending), with
        the parts shown. Only computed when asked; never volunteered.

        Say, for example: "what's my score today".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        providers = self._score_providers() if self._score_providers else {}
        parts: list[dict] = []
        for module, fn in providers.items():
            try:
                for p in fn() or []:
                    score = max(0, min(100, int(p.get("score", 0))))
                    weight = max(0.0, float(p.get("weight", 1)))
                    if weight > 0:
                        parts.append({"module": module, "name": str(p.get("name") or module), "score": score,
                                      "weight": weight, "detail": str(p.get("detail") or "")})
            except Exception:
                logger.warning("daily_score: %s failed", module, exc_info=True)
        if not parts:
            return {"response": "There's nothing to score yet today: no habits, water goal or budgets set up.",
                    "data": {"parts": []}, "confidence": 0.8}
        total = round(sum(p["score"] * p["weight"] for p in parts) / sum(p["weight"] for p in parts))
        bits = [f"{p['name']} {p['score']} ({p['detail']})" if p["detail"] else f"{p['name']} {p['score']}"
                for p in parts]
        return {"response": f"Today's score: {total}/100. " + "; ".join(bits) + ".",
                "data": {"score": total, "parts": parts}, "confidence": 0.95}

    def _shortcuts(self, intent: str, entities: dict, raw: str) -> dict:
        """Save, list or delete shortcuts.

        Say, for example: "delete the /standup shortcut" or "show my shortcuts".

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from core.shortcuts import Shortcuts, parse_save
        store = Shortcuts(getattr(self, "_shortcuts_path", "data/shortcuts.json"))
        if intent == "shortcut_list":
            items = store.all()
            if not items:
                return {"response": "No shortcuts yet. Save one with \"save shortcut /standup: what needs my attention "
                                    "then what's on my calendar today\", then just type or say /standup.",
                        "data": {}, "confidence": 0.9}
            lines = [f"/{n} - {v['command'][:90]}" + (f" (used {v['uses']}×)" if v.get("uses") else "")
                     for n, v in sorted(items.items())]
            return {"response": "Your shortcuts:\n" + "\n".join(lines), "data": {"shortcuts": items}, "confidence": 0.95}
        if intent == "shortcut_delete":
            import re as _re
            m = _re.search(r"/?([a-z][a-z0-9_-]{0,30})\s*(?:shortcut)?\s*$", (entities.get("name") or raw or "").strip(), _re.I)
            name = (entities.get("name") or (m.group(1) if m else "")).lstrip("/")
            if not name or not store.delete(name):
                return {"response": f"I don't have a shortcut called /{name}." if name else "Which shortcut?",
                        "data": {}, "confidence": 0.6}
            return {"response": f"Deleted /{name}.", "data": {"name": name}, "confidence": 0.95}
        parsed = parse_save(raw or "")
        name = (entities.get("name") or (parsed[0] if parsed else "")).lstrip("/")
        command = entities.get("command") or (parsed[1] if parsed else "")
        if not name or not command:
            return {"response": "Say it like: save shortcut /brief: top tech news today then what's on my calendar. "
                                "Use {input} where the words after the name should go.", "data": {"needs_clarification": True},
                    "confidence": 0.5}
        try:
            state = store.save(name, command)
        except ValueError as exc:
            return {"response": f"Can't save that: {exc}.", "data": {}, "confidence": 0.6}
        return {"response": f"Shortcut /{name} {state}: {command}. Type or say \"/{name}\" (or \"run my {name} shortcut\") to run it.",
                "data": {"name": name, "command": command}, "confidence": 0.95}

    def attach_self_improvement(self, rectifier, self_check_fn) -> None:
        """*rectifier*: core.self_improve.Rectifier. *self_check_fn*: () -> core.self_check.Report.

        Args:
            rectifier: Core.self_improve.Rectifier. *self_check_fn*: () -> core.self_check.Report.
            self_check_fn: *self_check_fn*: () -> core.self_check.Report.
        """
        self._rectifier = rectifier
        self._self_check_fn = self_check_fn

    def _self_check(self) -> dict:
        """Check whether Hestia still understands what she learned.

        Say, for example: "run a self check".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._self_check_fn is None:
            return {"response": "Self-checking isn't set up in this session.", "data": {}, "confidence": 0.3}
        try:
            report = self._self_check_fn()
        except Exception:
            logger.exception("self_check failed.")
            return {"response": "The self-check itself failed; the details are in the log.", "data": {}, "confidence": 0.3}
        return {"response": report.summary(), "data": report.to_dict(), "confidence": 0.95}

    def _learning_report(self) -> dict:
        """Say what Hestia learned from your corrections.

        Say, for example: "what have you learned".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._rectifier is None:
            return {"response": "Learning from corrections isn't set up in this session.", "data": {}, "confidence": 0.3}
        s = self._rectifier.summary()
        if not s["corrections"] and not s["shortcuts"]:
            return {"response": "Nothing learned yet. When I get something wrong, say \"that was wrong, I meant ...\" "
                                "and I'll learn the right answer.", "data": s, "confidence": 0.9}
        text = f"I've learned from {s['corrections']} correction{'s' if s['corrections'] != 1 else ''}"
        if s["shortcuts"]:
            items = list(s["shortcuts"].items())
            text += f", and {len(items)} became shortcuts: " + "; ".join(
                f"\"{p}\" -> {i.replace('_', ' ')}" for p, i in items[:6]) + ("; ..." if len(items) > 6 else "")
        text += "."
        if s["doubted"]:
            text += f" {s['doubted']} earlier answer{'s were' if s['doubted'] != 1 else ' was'} marked doubtful " \
                    "because you rephrased."
        return {"response": text, "data": s, "confidence": 0.95}

    def _forget_learned(self, entities: dict, raw: str) -> dict:
        """Answer requests such as "forget the shortcut for gym time".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._rectifier is None:
            return {"response": "Learning from corrections isn't set up in this session.", "data": {}, "confidence": 0.3}
        import re as _re
        phrase = str(entities.get("phrase") or entities.get("text") or "").strip()
        if not phrase:
            m = _re.search(r"(?:shortcut|learned|learnt)\s+(?:for|about)\s+[\"']?(.+?)[\"']?\s*$", raw or "", _re.I)
            phrase = m.group(1) if m else ""
        if not phrase:
            return {"response": "Which shortcut? Say \"forget the shortcut for <phrase>\".", "data": {}, "confidence": 0.5}
        intent = self._rectifier.forget(phrase)
        if intent is None:
            return {"response": f"I don't have a learned shortcut for \"{phrase}\".", "data": {}, "confidence": 0.7}
        return {"response": f"Forgotten: \"{phrase}\" no longer goes straight to {intent.replace('_', ' ')}.",
                "data": {"phrase": phrase, "intent": intent}, "confidence": 0.95}

    def inbox_items(self) -> list[dict]:
        """Problems the last self-check couldn't fix.

        Returns:
            list[dict]: Problems the last self-check couldn't fix.
        """
        try:
            from core.self_check import last_report
            rep = last_report()
        except Exception:
            return []
        if not rep:
            return []
        day = str(rep.get("ran_at", ""))[:10]
        return [{"key": f"selfcheck:{day}:{i}", "kind": "self_check", "title": f["text"][:200],
                 "detail": f"self-check, {f['area']}", "priority": 2 if f["severity"] == "error" else 1}
                for i, f in enumerate(rep.get("findings", [])) if f["severity"] != "info" and not f["fixed"]][:10]

    def _inbox_clear(self) -> dict:
        """Clear the inbox.

        Say, for example: "mark everything in my hestia inbox as seen".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._inbox_store is None:
            return {"response": "The inbox isn't set up in this session.", "data": {}, "confidence": 0.3}
        n = self._inbox_store.mark_all_seen()
        return {"response": f"Cleared {n} item{'s' if n != 1 else ''} from your inbox." if n else
                "Your inbox was already clear.", "data": {"cleared": n}, "confidence": 0.95}

    def _undo_last(self, entities: dict) -> dict:
        """Put back what the most recent destructive action removed (core/undo.py).

        Say, for example: "undo that".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from core.undo import UNDO
        module = str(entities.get("module") or "").strip().lower() or None
        named = re.search(r"\bundo (?:the |my )?last (\w+) change", str(entities.get("raw_query") or ""), re.I)
        if named and any(e.module == named[1].lower() for e in UNDO.available()):
            module = named[1].lower()
        result = UNDO.undo_last(module)
        return {"response": result["text"], "data": result, "confidence": 0.95 if result["ok"] else 0.6}

    def _undo_list(self) -> dict:
        """Answer requests such as "what can i undo".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from core.undo import UNDO
        import time as _time
        entries = [e for e in UNDO.available() if not e.outside]
        if not entries:
            return {"response": "There's nothing to undo right now.", "data": {"entries": []}, "confidence": 0.9}
        now = _time.time()
        parts = [f"{e.summary()} in {e.module}, {max(1, round((now - e.created) / 60))} min ago" for e in entries[:5]]
        return {"response": "You can undo: " + "; ".join(parts) + ". Say \"undo that\" for the most recent.",
                "data": {"entries": [{"module": e.module, "intent": e.intent, "label": e.label} for e in entries]},
                "confidence": 0.95}

    def _data_inventory(self) -> dict:
        """Every database, vector store and file Hestia keeps, grouped by module, as counts and
        dates (never contents). Read-only.

        Say, for example: "what data do you store about me".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            from core import data_inventory
            stores = data_inventory.collect()
            return {"response": data_inventory.spoken_summary(stores), "data": data_inventory.to_json(stores),
                    "confidence": 0.95}
        except Exception:
            logger.exception("data_inventory failed.")
            return {"response": "I couldn't list your stored data just now.", "data": {}, "confidence": 0.2}

    def _modules_status(self) -> dict:
        """One-shot health report across every registered module.

        Say, for example: "module status" or "are all your modules working".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._diagnostics is None:
            return {"response": self._NO_DIAGNOSTICS, "data": {}, "confidence": 0.3}
        try:
            summary = self._diagnostics.status_summary()
            data = self._diagnostics.module_status()
        except Exception:
            logger.exception("modules_status failed.")
            return {
                "response": "I couldn't read the module registry just now.",
                "data": {},
                "confidence": 0.2,
            }
        return {"response": summary, "data": {"modules": data}, "confidence": 0.95}

    def _explain_routing(self) -> dict:
        """Explain where the *previous* query was routed, and why.

        Say, for example: "why did you route that to pluto" or "why did that go to the wrong
        module".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._diagnostics is None:
            return {"response": self._NO_DIAGNOSTICS, "data": {}, "confidence": 0.3}
        try:
            explanation = self._diagnostics.explain_last()
            data = self._diagnostics.last_decision() or {}
        except Exception:
            logger.exception("explain_routing failed.")
            return {
                "response": "I couldn't reconstruct that routing decision.",
                "data": {},
                "confidence": 0.2,
            }
        return {"response": explanation, "data": data, "confidence": 0.95}

    def _audit_routing(self) -> dict:
        """List every check Hecate ran before the previous answer.

        Say, for example: "what did you check before answering that".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._diagnostics is None:
            return {"response": self._NO_DIAGNOSTICS, "data": {}, "confidence": 0.3}
        try:
            text = self._diagnostics.audit_last()
            data = self._diagnostics.last_decision() or {}
        except Exception:
            logger.exception("audit_routing failed.")
            return {
                "response": "I couldn't reconstruct what I checked for that one.",
                "data": {},
                "confidence": 0.2,
            }
        return {
            "response": text,
            "data": {"checked": list(data.get("checked") or []), "decision": data},
            "confidence": 0.95,
        }

    def _conference_unavailable(self, entities: dict, raw: str) -> dict:
        """Reached only when no conference could be convened.

        A real conference never lands here: the orchestrator replaces this
        reply with the merged one. Getting here means Hecate found fewer than
        two modules with a stake in the topic, or the conference layer isn't
        attached. Say so plainly and say what would help.

        Say, for example: "weigh my budget against my sleep and my goals before I take this on" or
        "should I cut my hours to study for GATE, look at it from every angle".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {
            "response": (
                "I couldn't find at least two parts of your data that bear on "
                "that, so there's nothing to weigh against each other. Name "
                "the angles you care about — for example 'weigh my budget "
                "against my sleep and goals' — and I'll set them side by side."
            ),
            "data": {"raw_query": raw, "convened": False},
            "confidence": 0.5,
        }

    def _what_if_unavailable(self, raw: str) -> dict:
        """Reached only if the what-if layer isn't attached; a normal
        run replaces this reply with the projection.

        Say, for example: "what if I cancel my netflix subscription" or "what if I only slept 5
        hours a night".

        Args:
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {
            "response": (
                "I can't run that projection right now. The what-if layer "
                "isn't available in this session."
            ),
            "data": {"raw_query": raw, "projected": False},
            "confidence": 0.3,
        }

    def _clarify_intent(self, entities: dict, raw: str) -> dict:
        """Ask rather than guess when the NLU recognised something concrete
        but wasn't confident about it.

        Deliberately does NOT try to name the guessed intent or module in
        the question — surfacing "did you mean pluto_log_expense?" isn't a
        clarifying question a person can answer, it's implementation
        detail. The useful signal (which intent, which module, the actual
        confidence score) is exactly what explain_routing and the routing
        log already exist to surface for debugging; this handler's only
        job is to give the user an easy way to just say it more plainly.

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {
            "response": (
                "I'm not quite sure I caught that right — could you say it "
                "a bit more plainly, or tell me exactly what you'd like me "
                "to do?"
            ),
            "data": {"raw_query": raw},
            "confidence": 0.5,
        }

    def _report_mistake(self, entities: dict, raw: str) -> dict:
        """Log an explicit correction against the previous turn.

        The note is whatever the user said beyond the trigger phrase, so
        "that was wrong, I meant my sleep log" keeps the useful half. The
        record is a labelled data point for the eval set, not just a
        logged complaint — see scripts/eval_intents.py.

        Say, for example: "that was wrong" or "that was wrong, I meant my sleep log not my workout
        log".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._diagnostics is None:
            return {"response": self._NO_DIAGNOSTICS, "data": {}, "confidence": 0.3}
        note = str(entities.get("note") or entities.get("detail") or raw or "")
        target = None
        if self._rectifier is not None:
            try:
                for rec in reversed(self._diagnostics.recent_decisions(10)):
                    if rec.get("intent") not in ("report_mistake", None):
                        target = rec
                        break
            except Exception:
                logger.debug("report_mistake: no recent decisions to learn from.", exc_info=True)
        try:
            message = self._diagnostics.record_feedback(note)
        except Exception:
            logger.exception("report_mistake failed.")
            return {
                "response": "I couldn't save that feedback, sorry.",
                "data": {},
                "confidence": 0.2,
            }
        data = {"note": note}
        # Rectification: learn what was right, not only that it was wrong.
        if self._rectifier is not None and target is not None:
            try:
                lesson = self._rectifier.learn(target.get("query", ""), target.get("intent", ""), note)
                message = lesson.message
                data.update(learned=lesson.learned, correct_intent=lesson.correct_intent, promoted=lesson.promoted)
            except Exception:
                logger.exception("report_mistake: learning from the correction failed.")
        return {"response": message, "data": data, "confidence": 0.95}


    def _chat_prompt(self, query: str, extra: str = "") -> str:
        """The chat prompt, grounded in what Hestia remembers (Mnemosyne.personal_context): the user's name, facts
        relevant to this question, facts marked important, and the last few exchanges. Without memory it is the
        original one-line prompt.

        Args:
            query (str): The user's query.
            extra (str): Anything else to keep with it. Defaults to ``''``.

        Returns:
            str: The chat prompt, grounded in what Hestia remembers (Mnemosyne.personal_context):
                the user's name, facts relevant to this question, facts marked important, and the
                last few exchanges.
        """
        personal = ""
        mem = getattr(self, "_memory", None)
        from core.request_origin import is_guest, is_shared
        if mem is not None and hasattr(mem, "personal_context") and not is_guest() and not is_shared():
            try:
                personal = mem.personal_context(query)
            except Exception:
                logger.debug("personal_context failed", exc_info=True)
        from modules.hestia.desk_skills import rules_for_chat
        rules = rules_for_chat() if not is_guest() and not is_shared() else ""
        if not personal and not extra and not rules:
            return f"You are Hestia. Answer concisely in 1-2 sentences. {_CHAT_LIMITS}\n\nQuestion: {query}"
        try:
            from datetime import datetime as _dt
            now = _dt.now(getattr(self, "_tz", None)).strftime("%A %d %B %Y, %H:%M")
        except Exception:
            now = ""
        return ("You are Hestia, the user's personal assistant" + (f". It is {now}" if now else "") + ".\n"
                "Use the personal context below only when it is relevant to the question, naturally and without reciting "
                "it. Never invent personal details; if asked about something you don't know about the user, say so.\n"
                + _CHAT_LIMITS + "\n"
                + (f"\nThe user agreed on these rules for your answers:\n{rules}\n" if rules else "")
                + (f"\n{personal}\n" if personal else "")
                + (f"\nRelevant context:\n{extra}\n" if extra else "")
                + f"\nAnswer concisely in 1-3 sentences unless asked for more.\nUser: {query}\nHestia:")

    def _chat(self, query: str) -> dict:
        """Talk with you, when a request is for no special ability.

        Say, for example: "how are you today" or "what is fft".

        Args:
            query (str): The user's query.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        said, facts = self._from_outside(query)
        if said is not None:
            return {"response": said.text, "data": {"model": said.who, "helped": said.helped}, "confidence": 0.75}
        try:
            prompt = self._chat_prompt(query, facts)
            if self._llm_instance is not None:
                text = self._llm_instance.generate(prompt)
            else:
                text = generate(
                    prompt,
                    model=self._ollama.get("model", "mistral"),
                    host=self._ollama.get("host", "127.0.0.1"),
                    port=self._ollama.get("port", 11434),
                )

            # core.ollama_client.generate() never raises — every failure
            # (Ollama unreachable, timed out, bad response, ...) is caught
            # there, logged to the "hestia.llm_latency" logger, and returned
            # as "". Without this check that silently became a normal-
            # looking chat reply: {"response": "", "confidence": 0.7} — an
            # empty message asserted with 70% confidence, with nothing to
            # tell the user (or the orchestrator) anything had gone wrong.
            # This is the exact "chat responses ... have no way to
            # distinguish 'model said nothing' from 'Ollama was
            # unreachable'" gap from review item 4. Matches the empty-
            # response check already used by Apollo/Orpheus/Metis/Artemis's
            # own `_llm()`/`_llm_text()` helpers — core chat was the one
            # call site still missing it.
            if not text or not text.strip():
                logger.warning(
                    "CoreModule._chat(): LLM returned an empty response "
                    "for query=%r (see hestia.llm_latency log for cause).",
                    query[:80],
                )
                return {
                    "response": (
                        "I couldn't reach my language model just now — "
                        "mind trying that again in a moment?"
                    ),
                    "data": {},
                    "confidence": 0.0,
                }

            return {"response": text, "data": {}, "confidence": 0.7}
        except Exception:
            logger.exception("CoreModule._chat() failed for query=%r", query[:80])
            return {"response": "I'm not sure about that.", "data": {}, "confidence": 0.3}

    @staticmethod
    def _from_outside(query: str) -> tuple:
        """A free model's answer to a question about the world, when you switched that on. Hestia prepares the question, lets the model use
        her calculators and searches, and checks the answer (``core/aide.py``). No memory, name or earlier talk goes out; only after an answer
        from there may a short question lean on it. Any doubt, limit or fault gives nothing, and the model on this computer answers as always.

        Args:
            query (str): Your words.

        Returns:
            tuple: The ``Aided`` answer or None, and what was found for the model on this computer when none outside answered.
        """
        from core import aide, cloud_gate, free_models
        from core.request_origin import as_typed, is_guest, is_shared, request_user, turn
        try:
            if not free_models.on():
                return None, ""
            asked, now, who = as_typed(query) or query, turn(), str(request_user() or "")
            follow = aide.follows(asked, now, who) and aide.follows(query, now, who)
            if not follow and (why := cloud_gate.stays(asked) or cloud_gate.stays(query)):
                logger.info("Answered here, because %s.", why)
                return None, ""
            from modules.hestia.desk_skills import rules_for_chat
            rules = "" if is_guest() or is_shared() else rules_for_chat()
            return aide.answer(asked, style="Answer in plain text without tables and without LaTeX, in at most five sentences unless more is asked for, in the language of the question.", rules=rules, most=900, timeout=12.0, follow=follow, turn=now, asker=who), ""
        except Exception as exc:
            logger.info("No free model answered (%s); the one here does.", exc)
            return None, str(getattr(exc, "facts", "") or "")

    def stream_chat(self, query: str, context_block: str = ""):
        """Generator counterpart to _chat(), used by the voice loop's
        streaming path (see HestiaOrchestrator.try_stream_chat and
        Hestia.process_voice_turn in main.py) so TTS can start speaking
        the first sentence of the reply while Ollama is still generating
        the rest, instead of waiting for the whole thing.

        *context_block*, when given, is pre-formatted secondary-module
        context (see HestiaOrchestrator._build_context_block) folded
        straight into the prompt. This lets a chat turn that Hecate
        flagged for synthesis with other modules' context (e.g. "should I
        bring an umbrella" pulling in Ares's weather context) still stream
        as a single LLM generation, instead of streaming a plain chat
        reply and only *then* re-synthesizing it with a second, fully
        blocking LLM call the way dispatch()/_synthesize() does — see
        try_stream_chat's docstring for why that second call is what
        synthesis normally costs streaming. Omitted (the default), the
        prompt is identical to the plain-chat case.

        Not used by process_text()'s normal blocking dispatch() path —
        that one calls _chat() as before, since only the voice loop has
        anywhere to send partial output as it arrives (streaming TTS).
        The web UI, Telegram, and heartbeat callers all just want one
        finished string back, same as always.

        Same never-raise contract as _chat(): any failure mid-stream
        (Ollama unreachable, connection dropped) simply stops yielding
        further text rather than raising — the caller is left with
        whatever was spoken/queued so far, the same way a truncated
        network response would look.

        Args:
            query (str): The user's query.
            context_block (str): *context_block*, when given, is pre-formatted secondary-module context (see
                HestiaOrchestrator._build_context_block) folded straight into the prompt. Defaults to ``''``.

        Yields:
            Each item in turn.
        """
        if not context_block:
            said, context_block = self._from_outside(query)
            if said is not None:
                yield said.text
                return
        mem = getattr(self, "_memory", None)
        if mem is not None and hasattr(mem, "personal_context"):
            prompt = self._chat_prompt(query, context_block)
        else:
            extra = f"Relevant context:\n{context_block}\n\n" if context_block else ""
            prompt = (
                f"You are Hestia. {extra}"
                f"Answer concisely in 1-2 sentences.\n\nQuestion: {query}"
            )
        try:
            if self._llm_instance is not None and hasattr(self._llm_instance, "generate_stream"):
                yield from self._llm_instance.generate_stream(prompt)
            else:
                yield from generate_stream(
                    prompt,
                    model=self._ollama.get("model", "mistral"),
                    host=self._ollama.get("host", "127.0.0.1"),
                    port=self._ollama.get("port", 11434),
                )
        except Exception:
            logger.exception("CoreModule.stream_chat() failed for query=%r", query[:80])
            return

    def _sys_info(self) -> dict:
        """Say which system Hestia runs on.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        return {
            "response": (
                f"Running on {platform.system()} {platform.release()}, "
                f"Python {platform.python_version()}, "
                f"time {datetime.datetime.now(self._tz).strftime('%I:%M %p')}."
            ),
            "data": {},
            "confidence": 1.0,
        }

    def _save_name(self, entities: dict) -> dict:
        """`entities.get("name", "")` only covers a *missing* key; the NLU can also emit the key with an
        explicit null (entities={"name": None}), and "".strip() on None raises AttributeError. `or ""`
        covers both, matching the defensive pattern used throughout modules/hermes.

        Say, for example: "my name is Akhil".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = (entities.get("name") or "").strip().title()
        if not name:
            return {"response": "I didn't catch your name.", "data": {}, "confidence": 0.0}

        self._memory.learn("user_name", name)
        return {"response": f"Got it! I'll remember you as {name}.", "data": {}, "confidence": 0.9}

    def _take_note(self, entities: dict, raw: str) -> dict:
        """Take note. Kept for older callers; Mnemosyne answers ``take_note`` now.

        Say, for example: "ye note kar lo ki milk khatam ho gaya hai" or "take a note: buy milk".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        note = (
            entities.get("content")
            or entities.get("text")
            or entities.get("task")
            or ""
        )

        if not note and raw:
            note = re.sub(
                r'^(take a note|note down|jot down|remember|note)\s*[:\-]?\s*',
                '',
                raw,
                flags=re.IGNORECASE
            ).strip()

        if not note:
            return {"response": "What would you like me to note down?", "data": {}, "confidence": 0.0}

        # Do NOT call self._memory.learn() here.
        # The orchestrator's interaction_logged bus event persists this naturally
        # to interaction_log, which is where _get_notes reads from.
        # The response text below (not just entities["data"]) is what actually
        # ends up in interaction_log.hestia_response, so it has to carry the
        # parsed note content — otherwise _get_notes has nothing but the raw
        # user_text (e.g. "take a note: buy toy", "> take note buy milk") to
        # show, which is why the notes list used to echo back raw commands
        # instead of clean note text.
        return {
            "response": f"Note saved: {note}",
            "data": {"note": note},
            "confidence": 0.95
        }

    # Matches the "Note saved: " prefix _take_note stores in hestia_response.
    _NOTE_PREFIX_RE = re.compile(r'^Note saved:\s*', re.IGNORECASE)
    # Replies of a "take note" that saved nothing; such a turn is in the history but is no note.
    _NOT_A_NOTE_RE = re.compile(r"^(?:Everything is stopped|I'm not changing anything|What would you like me to note)")

    def _get_notes(self, entities: dict | None = None) -> dict:
        """Read your notes, perhaps only those on a subject.

        Say, for example: "show my notes".

        Args:
            entities (dict | None): Entities the NLU extracted for this request. Optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        entities = entities or {}
        # NLU sometimes extracts a "topic" (e.g. "query my notes on machine
        # learning" -> {"topic": "machine learning"}). Previously this was
        # captured by the NLU but never read here, so every phrasing of
        # "what notes do I have" returned the same unfiltered top-10 list
        # regardless of what was actually asked for.
        topic = (entities.get("topic") or entities.get("query") or "").strip().lower()

        # Pull a larger pool when filtering so a topic match isn't limited
        # to whatever happens to be in the most-recent 10 notes.
        pool_size = 200 if topic else 10
        rows = self._memory.db.get_by_intent("take_note", pool_size)
        notes = [{"query": r["query"], "response": r["response"], "intent": r["intent"]} for r in rows
                 if not self._NOT_A_NOTE_RE.match(r["response"] or "")]

        if not notes:
            return {"response": "No notes saved yet.", "data": {}, "confidence": 0.9}

        def _content(n: dict) -> str:
            """The text of a note without its introduction.

            Args:
                n (dict): The note.

            Returns:
                str: The text of a note without its introduction.
            """
            resp = n.get("response") or ""
            if self._NOTE_PREFIX_RE.match(resp):
                return self._NOTE_PREFIX_RE.sub('', resp).strip()
            # Older rows saved before this fix only have the raw query;
            # fall back to that rather than showing nothing.
            return n.get("query", "").strip()

        contents = [_content(n) for n in notes]

        if topic:
            matched = [c for c in contents if topic in c.lower()]
            if not matched:
                return {
                    "response": f"I don't have any notes about '{topic}'.",
                    "data": {"notes": [], "topic": topic},
                    "confidence": 0.85,
                }
            # Most-recent-first, capped like the unfiltered path.
            matched = matched[:10]
            body = f"Your notes about '{topic}':\n" + "\n".join(f"- {c}" for c in matched)
            return {"response": body, "data": {"notes": matched, "topic": topic}, "confidence": 0.9}

        body = "Your notes:\n" + "\n".join(f"- {c}" for c in contents[:10])
        return {"response": body, "data": {"notes": contents[:10]}, "confidence": 0.9}

    def _delete_notes(self, entities: dict) -> dict:
        """Delete every saved note. Kept for older callers; Mnemosyne answers ``delete_notes`` now.

        Gated by the orchestrator's confirmation mechanism (see
        HestiaOrchestrator._resolve_pending): this wipes ALL notes in one
        shot with no undo, so the first call only reports how many notes
        would be deleted and asks for confirmation. Only a confirmed
        second call actually deletes anything.

        Say, for example: "delete all my notes" or "clear my notes".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            note_count = self._memory.db.get_interaction_stats().get("notes", 0)
        except Exception:
            logger.exception("_delete_notes: failed to count notes.")
            return {"response": "I couldn't check your notes right now.", "data": {}, "confidence": 0.0}

        if not note_count:
            return {"response": "You don't have any notes to delete.", "data": {}, "confidence": 0.9}

        if not entities.get("_confirmed"):
            plural = "note" if note_count == 1 else "notes"
            return {
                "response": f"Delete all {note_count} saved {plural}? This can't be undone. Say yes to confirm.",
                "data": {"note_count": note_count},
                "confidence": 0.9,
                "needs_confirmation": True,
                "confirm_intent": "delete_notes",
                "confirm_entities": {},
                "confirm_label": f"delete your {note_count} saved {plural}",
            }

        try:
            deleted = self._memory.db.delete_by_intent("take_note")
        except Exception:
            logger.exception("_delete_notes: DB delete failed.")
            return {"response": "I couldn't delete your notes right now.", "data": {}, "confidence": 0.0}

        if not deleted:
            return {"response": "You don't have any notes to delete.", "data": {}, "confidence": 0.9}

        return {
            "response": f"Deleted {deleted} note(s).",
            "data": {"deleted": deleted},
            "confidence": 0.95,
        }

    def _get_history(self, entities: dict) -> dict:
        """Int() raises on a non-numeric NLU extraction (e.g. "a few"); that would otherwise surface to the
        user as the orchestrator's generic "something went wrong" instead of just falling back to a sane
        default, so coerce defensively rather than trusting the entity.

        Say, for example: "what did we talk about yesterday" or "what did we discuss earlier".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        limit = _safe_int(entities.get("limit"), default=5)

        when = " ".join(str(entities.get(k) or "") for k in ("time", "date", "when", "day")).lower()
        when += " " + str(entities.get("raw_query") or "").lower()
        day_offset = 1 if re.search(r"\byesterday\b|\blast night\b", when) else (
            0 if re.search(r"\btoday\b|\bthis morning\b", when) else None)
        if day_offset is not None:
            tz = datetime.datetime.now().astimezone().tzinfo
            start_local = (datetime.datetime.now(tz).replace(hour=0, minute=0, second=0, microsecond=0)
                           - datetime.timedelta(days=day_offset))
            end_local = start_local + datetime.timedelta(days=1)
            fmt = "%Y-%m-%d %H:%M:%S"
            utc = datetime.timezone.utc
            recent = self._memory.db.get_interactions_in_window(
                start_local.astimezone(utc).strftime(fmt), end_local.astimezone(utc).strftime(fmt),
                ["take_note", "set_reminder"], max(limit, 20))
            label = "yesterday" if day_offset else "today"
            if not recent:
                return {"response": f"I have no conversation logged for {label}.",
                        "data": {}, "confidence": 0.9}
            body = f"Here's what we talked about {label}:\n" + "\n".join(f"- {r['query']}" for r in recent)
            return {"response": body, "data": {"history": recent}, "confidence": 0.9}

        recent = self._memory.db.get_recent_interactions_excluding(
            limit, ["take_note", "set_reminder"]
        )

        if not recent:
            return {"response": "We haven't talked much yet.", "data": {}, "confidence": 0.9}

        if re.search(r"\bjust\b|\ba (?:moment|minute) ago\b", when):
            last = recent[0]
            others = [r["query"] for r in recent[1:4]]
            return {"response": f"Just now you said \"{last['query']}\"." + (f" Before that: {'; '.join(others)}." if others else ""),
                    "data": {"history": recent}, "confidence": 0.9}
        body = "Here's what we talked about:\n" + "\n".join(
            f"- {r['query']}" for r in recent
        )

        return {"response": body, "data": {"history": recent}, "confidence": 0.9}


    # Keys the NLU has been observed to send for date/time questions it
    # misclassifies as get_user_info instead of Chronos's get_time/get_date
    # (e.g. "what is todays date" → {"key": "current_date"}). Answered
    # directly here rather than claiming ignorance, since Hestia obviously
    # knows the date/time regardless of which intent name the NLU picked.
    _DATE_KEYS = frozenset({"current_date", "date", "today", "todays_date"})
    _TIME_KEYS = frozenset({"current_time", "time"})

    # Keys/phrasing the NLU has been observed to send (or fail to send) for
    # "what's my name?" — it often emits get_user_info with entities={}
    # rather than {"key": "user_name"}, even though _save_name() always
    # stores the fact under the fixed key "user_name". Without this alias
    # the fact is unreachable from that phrasing even though it was saved
    # correctly — same class of bug the date/time aliasing above already
    # covers, just for identity instead of date/time.
    _NAME_KEYS = frozenset({"name", "user_name", "my_name", "users_name"})
    _NAME_QUERY_RE = re.compile(r"\b(?:name|naam)\b", re.IGNORECASE)

    def _related_facts(self, key: str) -> str:
        """Facts whose name shares its main word with *key*: "allergy" finds "allergic to peanuts".

        Args:
            key (str): What was asked for.

        Returns:
            str: A short answer, or "" when nothing is related.
        """
        stems = {w[:6] for w in re.findall(r"[a-z]{5,}", key.lower()) if w not in ("favourite", "favorite", "about", "which")}
        if not stems:
            return ""
        try:
            facts = self._memory.db.get_all_facts(limit=200)
            hits = [f for f in facts if any(w.startswith(tuple(stems)) for w in str(f["key"]).lower().split("_"))][:5]
        except Exception:
            logger.debug("_related_facts failed", exc_info=True)
            return ""
        parts = []
        for f in hits:
            name, value = str(f["key"]), str(f["value"])
            if name.startswith("user_is_") and value.lower() == "yes":
                parts.append("you're " + name[len("user_is_"):].replace("_", " "))
            else:
                parts.append(f"{name.replace('_', ' ')}: {value}")
        text = "; ".join(parts)
        return text[:1].upper() + text[1:] + "." if text else ""

    def _get_user_info(self, entities: dict, raw: str = "") -> dict:
        """Say what Hestia knows about you.

        Say, for example: "what do you know about me" or "tell me about myself".

        Args:
            entities (dict): Entities the NLU extracted for this request.
            raw (str): Your own words. Defaults to ``''``.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        key = (entities.get("key") or "").strip().lower()

        if raw and re.search(r"\b(?:what(?:'s|\u2019s| is)|tell me)\s+your\s+name\b|\bwho\s+are\s+you\b", raw, re.I):
            return {"response": "I'm Hestia, your personal assistant.", "data": {"key": "assistant_name"}, "confidence": 0.95}

        if key in self._DATE_KEYS:
            return {
                "response": f"Today's date is {datetime.datetime.now(self._tz).strftime('%A, %B %d, %Y')}.",
                "data": {"key": key},
                "confidence": 0.95,
            }
        if key in self._TIME_KEYS:
            return {
                "response": f"It's {datetime.datetime.now(self._tz).strftime('%I:%M %p')}.",
                "data": {"key": key},
                "confidence": 0.95,
            }

        if key in self._NAME_KEYS:
            key = "user_name"
        elif not key and raw and self._NAME_QUERY_RE.search(raw):
            # Last-resort recovery: NLU sent no key at all, but the raw
            # question is plainly asking about the user's name (e.g.
            # "what's my name?" / "do you know my name").
            key = "user_name"

        if key:
            try:
                value = self._memory.db.get_fact(key)
            except Exception:
                logger.exception("_get_user_info: get_fact(%r) failed.", key)
                value = None
            if value:
                return {"response": value, "data": {"key": key}, "confidence": 0.85}
            related = self._related_facts(key)
            if related:
                return {"response": related, "data": {"key": key}, "confidence": 0.8}
            # A specific key was asked for (or aliased from name/date/time)
            # but nothing is stored under it — don't fall through to the
            # general fact dump below, since that would answer a different
            # question than the one asked.
            return {"response": "I don't have that information yet.", "data": {}, "confidence": 0.3}

        if raw and not re.search(r"\b(?:me|my|mine|myself|i|i'm|i've|i'd|mera|mere|meri|mujhe|main)\b", raw, re.I):
            # "Who is the prime minister" isn't about you: listing what I know about you would answer another question.
            return {"response": f"I don't know that from my memory. Say \"look up {raw.strip().rstrip('?.! ')}\" and I'll search the web.", "data": {}, "confidence": 0.3}

        # No specific key could be resolved at all — this is a broad
        # "what do you know about me?" style question. Previously this
        # always fell straight to "I don't have that information yet.",
        # even when facts like user_name were already stored, because
        # nothing here ever queried get_all_facts(). Aggregate whatever
        # Mnemosyne actually has instead of claiming ignorance.
        try:
            facts = self._memory.db.get_all_facts(limit=60)
        except Exception:
            logger.exception("_get_user_info: get_all_facts() failed.")
            facts = []

        if not facts:
            return {"response": "I don't have that information yet.", "data": {}, "confidence": 0.3}

        # Hide module-generated artefacts (e.g. orpheus_poem_* stores whole
        # poems under fact keys) and cap long values.
        facts = [f for f in facts if not str(f["key"]).startswith(("orpheus_", "metis_", "ares_"))][:10]
        if not facts:
            return {"response": "I don't have that information yet.", "data": {}, "confidence": 0.3}
        from modules.mnemosyne.keys import in_words
        lines = [f"- {line[:160]}{'…' if len(line) > 160 else ''}" for line in (in_words(f["key"], f["value"]) for f in facts)]
        body = "Here's what I know about you:\n" + "\n".join(lines)
        return {"response": body, "data": {"facts": facts}, "confidence": 0.8}

    def _set_preference(self, entities: dict) -> dict:
        """Set preference. Kept for older callers; Mnemosyne answers ``set_preference`` now.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        key = entities.get("key", "")
        value = entities.get("value", "")

        if not value:
            return {"response": "What should I remember?", "data": {}, "confidence": 0.0}

        if not key or key == "preference":
            # No deterministic key was extracted by NLU. Rather than fabricate one
            # from the value's leading words (which produced unpredictable, hard
            # to look up keys), ask the user to be specific.
            return {
                "response": "What should I call this preference? (e.g. 'set my location preference to Mumbai')",
                "data": {},
                "confidence": 0.3,
            }

        self._memory.learn(key, value)

        return {"response": "Got it, I'll remember that.", "data": {}, "confidence": 0.95}