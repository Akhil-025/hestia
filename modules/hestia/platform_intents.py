"""
modules/hestia/platform_intents.py

Your say over how Hestia works on her own: plans waiting for a yes, how much
she may do without asking (and how much trust each action has earned), your
"when this happens, do that" rules, and which alerts are spoken.

All of these are Hestia's own (the orchestrator runs plans and rules; the
attention engine decides what to say), so they are answered by the core
module. ``CoreModule.attach_platform`` connects the pieces.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

PLATFORM_INTENTS = frozenset({
    "plans_pending", "plan_approve", "plan_cancel", "plan_undo", "plan_settle",
    "autonomy_status", "autonomy_grant", "autonomy_reset",
    "rule_add", "rule_list", "rule_delete",
    "attention_mute", "attention_unmute", "attention_top",
})

_OPEN = ("proposed", "awaiting_confirmation", "paused", "ready", "needs_check")


def _ok(text: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a reply.

    Args:
        text (str): The reply.
        data (Optional[dict]): Structured data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict: Response dict.
    """
    return {"response": text, "data": data or {}, "confidence": confidence}


def _number(entities: dict, raw: str, *keys: str) -> Optional[str]:
    """Find an id or number the user gave ("plan 2", "rule 3", "the abc123 plan").

    Args:
        entities (dict): The details that were read out of the request.
        raw (str): The user's words.
        *keys (str): Entity names to try first.

    Returns:
        Optional[str]: The id as text, or None.
    """
    for k in keys:
        v = entities.get(k)
        if v not in (None, ""):
            return str(v).strip()
    m = re.search(r"\b(?:plan|rule|number|#)\s*#?\s*([0-9a-f]{1,12})\b", raw or "", re.I)
    return m.group(1) if m else None


# Words that actually hand over permission, as opposed to asking what Hestia can do.
_GRANT_RE = re.compile(
    r"\bwithout\s+(?:asking|checking|telling|my\s+(?:permission|approval|ok|okay|say))|\bon\s+your\s+own\b|\bby\s+yourself\b|"
    r"\b(?:don'?t|do\s+not|no\s+need\s+to|needn'?t|stop|never)\s+(?:\w+\s+)?(?:ask|asking|check|checking|confirm|confirming)\b|"
    r"\b(?:silently|quietly|automatically|automate)\b|\b(?:permission|allowed?|authori[sz]ed?|trust\s+you|let\s+you|free\s+to)\b",
    re.I)
# Verbs and fillers shared by many intents: matching on one of these alone proves nothing.
_GENERIC_WORDS = frozenset({
    "log", "set", "add", "get", "list", "show", "make", "create", "track", "control", "change", "update", "manage", "run", "start",
    "stop", "check", "find", "the", "and", "for", "with", "your", "you", "can", "may", "any", "some", "new", "one", "all", "that",
    "this", "things", "thing", "smart", "glass", "without", "asking", "please", "into", "from", "when", "need"})


def _names_same_thing(action: str, intent: str) -> bool:
    """Whether an intent the classifier guessed is really what *action* describes: they must share a
    meaningful word ("logging water" and ``apollo_log_water``). A permission must never rest on a guess.

    Args:
        action (str): The user's words for the action.
        intent (str): The guessed intent.

    Returns:
        bool: True if so.
    """
    parts = [p for p in intent.lower().split("_") if len(p) > 2 and p not in _GENERIC_WORDS]
    words = [w for w in re.findall(r"[a-z]+", (action or "").lower()) if len(w) > 2 and w not in _GENERIC_WORDS]
    return any(a == b or (min(len(a), len(b)) >= 4 and (a.startswith(b[:-1]) or b.startswith(a[:-1]))) for a in words for b in parts)



class PlatformIntentsMixin:
    """Plan, autonomy, rule and attention handlers for CoreModule."""

    def attach_platform(self, plans: Optional[Callable[[], Any]] = None, rules: Any = None,
                        attention: Any = None, classify: Optional[Callable[[str], dict]] = None) -> None:
        """Connect the plan runner, the rules, the attention engine and the NLU.

        Args:
            plans (Optional[Callable[[], Any]]): Returns the orchestrator's PlanRunner. Optional.
            rules (Any): core.event_rules.RuleStore. Optional.
            attention (Any): core.attention.AttentionEngine. Optional.
            classify (Optional[Callable[[str], dict]]): Text to NLU result, used to understand a rule's action.
                Optional.
        """
        self._plans_fn = plans
        self._rules = rules
        self._attention = attention
        self._classify = classify

    def _platform(self, intent: str, entities: dict, raw: str) -> dict:
        """Answer one of ``PLATFORM_INTENTS``.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            raw (str): The user's words.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        handler = getattr(self, f"_pf_{intent}")
        return handler(entities, raw)

    # -- plans -------------------------------------------------------------------
    def _runner(self) -> Any:
        """Return the plan runner, or None.

        Returns:
            Any: The plan runner.
        """
        fn = getattr(self, "_plans_fn", None)
        try:
            return fn() if fn else None
        except Exception:
            logger.debug("plan runner unavailable", exc_info=True)
            return None

    def _find_plan(self, entities: dict, raw: str, statuses: tuple = _OPEN) -> Any:
        """Find the plan meant: by id, or the newest one in *statuses*.

        Args:
            entities (dict): The details that were read out of the request.
            raw (str): The user's words.
            statuses (tuple): Statuses to look in when no id is given. Defaults to the open ones.

        Returns:
            Any: The plan, or None.
        """
        runner = self._runner()
        if runner is None:
            return None
        pid = _number(entities, raw, "plan_id", "id")
        plans = [p for st in statuses for p in runner.store.list(st, limit=50)]
        if pid:
            for p in plans or runner.store.list(None, limit=200):
                if p.id.startswith(pid):
                    return p
            got = runner.store.get(pid)
            return got
        plans.sort(key=lambda p: p.updated, reverse=True)
        return plans[0] if plans else None

    def _pf_plans_pending(self, entities: dict, raw: str) -> dict:
        """List plans waiting for you: proposals, and plans paused at a step that needs a yes.

        Args:
            entities (dict): Unused.
            raw (str): Unused.

        Returns:
            dict: Response dict.
        """
        runner = self._runner()
        if runner is None:
            return _ok("Plans aren't set up in this session.", confidence=0.3)
        waiting = [p for st in ("proposed", "awaiting_confirmation", "paused", "needs_check") for p in runner.store.list(st, limit=20)]
        if not waiting:
            return _ok("Nothing is waiting for you: no proposed or paused plans.", {"plans": []})
        waiting.sort(key=lambda p: p.updated, reverse=True)
        lines = []
        for p in waiting[:8]:
            what = {"proposed": "proposed", "awaiting_confirmation": "waiting for a yes", "paused": "paused", "needs_check": "needs you to check a step"}[p.status]
            lines.append(f"- {p.id[:6]}: {p.title} ({what}, {len(p.steps)} step{'s' if len(p.steps) != 1 else ''})")
        return _ok(f"{len(waiting)} plan{'s' if len(waiting) != 1 else ''} waiting:\n" + "\n".join(lines)
                   + "\nSay \"approve plan <id>\", \"show plan <id>\" or \"cancel plan <id>\".",
                   {"plans": [{"id": p.id, "title": p.title, "status": p.status} for p in waiting]})

    def _pf_plan_approve(self, entities: dict, raw: str) -> dict:
        """Approve a plan (the newest waiting one when no id is given) and run it.

        Args:
            entities (dict): ``plan_id``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        runner = self._runner()
        plan = self._find_plan(entities, raw, ("proposed", "awaiting_confirmation", "paused"))
        if runner is None or plan is None:
            return _ok("There's no plan waiting for a yes.", confidence=0.6)
        if re.search(r"\b(?:show|preview|what (?:does|will))\b", raw or "", re.I):
            return _ok(runner.preview(plan.id), {"plan_id": plan.id})
        if plan.status != "paused":
            runner.approve(plan.id)
        done = runner.run(plan.id)
        tail = {"done": "Done.", "awaiting_confirmation": "It stopped at a step that needs your yes as well.",
                "paused": "It paused; say \"approve plan\" again to carry on.",
                "failed": f"It didn't finish: {done.error}", "needs_check": done.error}.get(done.status, f"It is {done.status}.")
        last = next((r.get("response") for r in reversed(done.results or []) if r.get("response")), "")
        return _ok(f"Running \"{done.title}\". {tail}" + (f"\n{last}" if last else ""),
                   {"plan_id": done.id, "status": done.status})

    def _pf_plan_settle(self, entities: dict, raw: str) -> dict:
        """Record whether an unclear step happened.

        Args:
            entities (dict): ``plan_id``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        runner = self._runner()
        plan = self._find_plan(entities, raw, ("needs_check",))
        if runner is None or plan is None:
            return _ok("No plan is waiting for you to check a step.", confidence=0.6)
        happened = not re.search(r"\b(?:not|didn't|never)\b", raw or "", re.I)
        done = runner.settle(plan.id, happened)
        next_ = "It is finished." if done.status == "done" else f"Say \"approve plan {done.id[:6]}\" to carry on."
        return _ok(f"Noted that the step {'happened' if happened else 'did not happen'}. {next_}", {"plan_id": done.id, "status": done.status})

    def _pf_plan_cancel(self, entities: dict, raw: str) -> dict:
        """Cancel a plan that hasn't finished.

        Args:
            entities (dict): ``plan_id``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        runner = self._runner()
        plan = self._find_plan(entities, raw)
        if runner is None or plan is None:
            return _ok("There's no open plan to cancel.", confidence=0.6)
        runner.cancel(plan.id)
        return _ok(f"Cancelled \"{plan.title}\". Steps already done stay done; say \"undo plan {plan.id[:6]}\" "
                   "to reverse them.", {"plan_id": plan.id})

    def _pf_plan_undo(self, entities: dict, raw: str) -> dict:
        """Undo everything a plan wrote, as one action (the newest finished plan when no id is given).

        Args:
            entities (dict): ``plan_id``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        runner = self._runner()
        plan = self._find_plan(entities, raw, ("done", "failed", "cancelled"))
        if runner is None or plan is None:
            return _ok("There's no finished plan to undo.", confidence=0.6)
        res = runner.undo_plan(plan.id)
        if not res.get("steps"):
            return _ok(f"\"{plan.title}\" left nothing I can undo.", {"plan_id": plan.id}, 0.7)
        return _ok(f"Undid \"{plan.title}\". {res.get('text', '')}".strip(), {"plan_id": plan.id, "undo": res})

    # -- autonomy ----------------------------------------------------------------
    def _resolve_intent(self, entities: dict, raw: str) -> Optional[str]:
        """Work out which registry intent the user means ("logging water" -> ``apollo_log_water``).

        Args:
            entities (dict): ``intent`` or ``action``.
            raw (str): The user's words.

        Returns:
            Optional[str]: The intent, or None.
        """
        from modules.hecate.intent_registry import INTENT_MODULE_MAP, canonical_intent
        named = str(entities.get("intent") or "").strip()
        if named:
            named = canonical_intent(named)
            if named in INTENT_MODULE_MAP:
                return named
        action = str(entities.get("action") or "").strip()
        if not action:
            m = re.search(r"(?:to|can|may|let you)\s+(.+?)(?:\s+without asking|\s+on your own|\s+by yourself|$)",
                          raw or "", re.I)
            action = m.group(1) if m else ""
        if action and getattr(self, "_classify", None):
            try:
                got = (self._classify(action) or {}).get("intent")
                if got and got in INTENT_MODULE_MAP and got not in ("chat", "clarify_intent") \
                        and _names_same_thing(action, got):
                    return got
            except Exception:
                logger.debug("autonomy: could not classify %r", action, exc_info=True)
        words = [w.rstrip("s") for w in re.findall(r"[a-z]+", action.lower()) if len(w) > 2]
        best = [i for i in INTENT_MODULE_MAP if words and all(w in i for w in words)]
        return min(best, key=len) if best else None

    def _policy(self) -> Any:
        """Return the autonomy policy, or None.

        Returns:
            Any: The autonomy policy.
        """
        runner = self._runner()
        return getattr(runner, "policy", None) if runner is not None else None

    def _pf_autonomy_status(self, entities: dict, raw: str) -> dict:
        """What Hestia may do without asking, and what trust each action has earned.

        Args:
            entities (dict): ``intent`` or ``action`` to ask about one. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        from core.autonomy import ceiling
        policy = self._policy()
        if policy is None:
            return _ok("Autonomy settings aren't set up in this session.", confidence=0.3)
        one = self._resolve_intent(entities, raw) if (entities.get("intent") or entities.get("action")) else None
        intents = [one] if one else policy.known_intents()
        if not intents:
            return _ok("You haven't changed what I may do on my own, and nothing has a trust record yet. "
                       "Reading things never needs a yes; sending, paying and deleting always do.")
        rows, lines = [], []
        for i in intents[:15]:
            lvl, cap = policy.level_for(i), ceiling(i)
            streak, rate = policy.acceptance_streak(i), policy.acceptance_rate(i)
            up = policy.upgrade_candidate(i)
            rows.append({"intent": i, "level": lvl.label, "ceiling": cap.label, "streak": streak,
                         "acceptance": rate, "can_upgrade_to": up.label if up else None})
            note = f"; {streak} accepted in a row" if streak else ""
            note += f"; earned {up.label}: say \"you can {i.split('_', 1)[-1].replace('_', ' ')} without asking\"" if up else ""
            lines.append(f"- {i.replace('_', ' ')}: {lvl.label} (most it can be: {cap.label}){note}")
        overall = policy.acceptance_rate()
        head = "What I may do on my own" + (f" (you accepted {overall:.0%} of what I did)" if overall is not None else "")
        return _ok(head + ":\n" + "\n".join(lines), {"intents": rows})

    def _pf_autonomy_grant(self, entities: dict, raw: str) -> dict:
        """Let an action run without asking (act and tell), or silently, within its hard ceiling.

        Args:
            entities (dict): ``intent`` or ``action``; ``level`` (``silent`` or ``tell``). Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        from core.autonomy import Level, PolicyError, ceiling
        policy = self._policy()
        if raw and not _GRANT_RE.search(raw):
            # "Can you control my smart lights?" asks about an ability; it gives no permission.
            return _ok("I haven't changed what I may do on my own. To let me do something without asking, name it, "
                       "for example: \"you can log water without asking\".", {"changed": False}, 0.5)
        intent = self._resolve_intent(entities, raw)
        if policy is None or intent is None:
            return _ok("Which action do you mean? For example: \"you can log water without asking\".", confidence=0.4)
        want = Level.SILENT if re.search(r"\b(?:silent|quietly|without telling)\b",
                                         f"{entities.get('level', '')} {raw}", re.I) else Level.ACT_AND_TELL
        try:
            got = policy.grant(intent, want)
        except PolicyError:
            cap = ceiling(intent)
            return _ok(f"{intent.replace('_', ' ').capitalize()} always asks first ({cap.label}): it sends, pays "
                       "or deletes something, and that limit can't be lifted.", {"intent": intent}, 0.9)
        return _ok(f"OK: {intent.replace('_', ' ')} now runs {('silently' if got == Level.SILENT else 'and tells you')} "
                   "without asking. Say \"ask me before " + intent.split('_', 1)[-1].replace('_', ' ')
                   + "\" to undo that.", {"intent": intent, "level": got.label})

    def _pf_autonomy_reset(self, entities: dict, raw: str) -> dict:
        """Put an action back to its default level (asking first, where that is the default).

        Args:
            entities (dict): ``intent`` or ``action``.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        policy = self._policy()
        intent = self._resolve_intent(entities, raw)
        if policy is None or intent is None:
            return _ok("Which action should go back to asking first?", confidence=0.4)
        lvl = policy.reset(intent)
        return _ok(f"{intent.replace('_', ' ').capitalize()} is back to {lvl.label}.", {"intent": intent,
                                                                                         "level": lvl.label})

    # -- rules -------------------------------------------------------------------
    def _pf_rule_add(self, entities: dict, raw: str) -> dict:
        """Make a "when this happens, do that" rule.

        Args:
            entities (dict): ``trigger`` and ``action``, or the whole sentence in the raw query.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        from core.event_rules import TRIGGER_PHRASES, parse_trigger, split_rule
        if getattr(self, "_rules", None) is None:
            return _ok("Rules aren't set up in this session.", confidence=0.3)
        trigger, action = str(entities.get("trigger") or ""), str(entities.get("action") or "")
        if not (trigger and action):
            parts = split_rule(raw)
            if parts:
                trigger, action = parts
        if not (trigger and action):
            return _ok("Say it as \"when <something happens>, <what to do>\", for example \"when I finish a focus "
                       "session, log a glass of water\".", confidence=0.4)
        etype = parse_trigger(trigger)
        if etype is None:
            examples = ", ".join(sorted({p for p in list(TRIGGER_PHRASES)[:8]}))
            return _ok(f"I can't watch for \"{trigger}\" yet. I can watch for things like: {examples}.",
                       confidence=0.5)
        if getattr(self, "_classify", None) is None:
            return _ok("I can't understand the action part right now.", confidence=0.3)
        nlu = self._classify(action) or {}
        intent = nlu.get("intent")
        if not intent or intent in ("chat", "clarify_intent") or intent.startswith("rule_"):
            return _ok(f"I didn't understand \"{action}\" as something I can do.", confidence=0.4)
        args = {k: v for k, v in (nlu.get("entities") or {}).items() if v not in (None, "")}
        args.setdefault("raw_query", action)
        rule = self._rules.add(etype, intent, args, f"when {trigger}, {action}")
        from core.autonomy import Level
        policy = self._policy()
        asks = policy is not None and policy.level_for(intent) <= Level.CONFIRM
        return _ok(f"Rule {rule.id} set: when {trigger}, I'll {action}."
                   + (" That action asks first, so I'll check with you each time." if asks else ""),
                   {"rule": rule.to_dict()})

    def _pf_rule_list(self, entities: dict, raw: str) -> dict:
        """List your rules.

        Args:
            entities (dict): Unused.
            raw (str): Unused.

        Returns:
            dict: Response dict.
        """
        if getattr(self, "_rules", None) is None:
            return _ok("Rules aren't set up in this session.", confidence=0.3)
        rules = self._rules.all()
        if not rules:
            return _ok("You have no rules. Try: \"when I finish a focus session, log a glass of water\".", {"rules": []})
        lines = [f"- {r.id}: {r.text} (fired {r.fired} time{'s' if r.fired != 1 else ''})" for r in rules]
        return _ok("Your rules:\n" + "\n".join(lines), {"rules": [r.to_dict() for r in rules]})

    def _pf_rule_delete(self, entities: dict, raw: str) -> dict:
        """Delete a rule by its number.

        Args:
            entities (dict): ``rule_id``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        if getattr(self, "_rules", None) is None:
            return _ok("Rules aren't set up in this session.", confidence=0.3)
        rid = _number(entities, raw, "rule_id", "id", "number")
        try:
            gone = self._rules.delete(int(rid)) if rid else None
        except ValueError:
            gone = None
        if gone is None:
            return _ok("Which rule? Say \"list my rules\" to see their numbers.", confidence=0.5)
        return _ok(f"Deleted rule {gone.id}: {gone.text}.", {"rule": gone.to_dict()})

    # -- attention ---------------------------------------------------------------
    def _pf_attention_mute(self, entities: dict, raw: str) -> dict:
        """Stop reading out one kind of alert (it still reaches the inbox).

        Args:
            entities (dict): ``kind``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        from core.attention import match_kind
        att = getattr(self, "_attention", None)
        if att is None:
            return _ok("Alert settings aren't set up in this session.", confidence=0.3)
        words = str(entities.get("kind") or re.sub(r"^.*?\b(?:about|mute|silence|stop)\b", "", raw or "", flags=re.I))
        kind = match_kind(words, att.known_kinds())
        if not kind:
            return _ok("Which alerts? For example \"mute price alerts\".", confidence=0.4)
        att.mute(kind)
        return _ok(f"I won't read out {kind.replace('_', ' ')} alerts any more; they'll wait in your inbox.",
                   {"kind": kind, "muted": att.muted()})

    def _pf_attention_unmute(self, entities: dict, raw: str) -> dict:
        """Read out one kind of alert again.

        Args:
            entities (dict): ``kind``. Optional.
            raw (str): The user's words.

        Returns:
            dict: Response dict.
        """
        from core.attention import match_kind
        att = getattr(self, "_attention", None)
        if att is None:
            return _ok("Alert settings aren't set up in this session.", confidence=0.3)
        words = str(entities.get("kind") or re.sub(r"^.*?\b(?:unmute|about|resume)\b", "", raw or "", flags=re.I))
        kind = match_kind(words, att.known_kinds())
        was = att.unmute(kind)
        return _ok((f"I'll read out {kind.replace('_', ' ')} alerts again." if was
                    else f"{kind.replace('_', ' ').capitalize()} alerts weren't muted."), {"kind": kind})

    def _pf_attention_top(self, entities: dict, raw: str) -> dict:
        """What most needs your attention right now, ranked.

        Args:
            entities (dict): Unused.
            raw (str): Unused.

        Returns:
            dict: Response dict.
        """
        att = getattr(self, "_attention", None)
        if att is None:
            return _ok("Alert ranking isn't set up in this session.", confidence=0.3)
        top = att.top(5)
        if not top:
            return _ok("Nothing pressing right now.", {"items": []})
        lines = [f"- {i['text']}" + (f" ({i['why']})" if i.get("why") else "") for i in top]
        return _ok("What most needs your attention:\n" + "\n".join(lines), {"items": top})
