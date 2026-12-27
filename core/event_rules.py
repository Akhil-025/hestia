"""
core/event_rules.py - "when this happens, do that"

Rules you set in plain words: "when I finish a focus session, log a glass of
water", "when a receipt is detected, log it", "when I log a workout, remind
me to stretch in 10 minutes". A rule pairs one contracted event type
(contracts/events/) with one action, which is classified once, when the rule
is made, into an intent and its entities.

When the event happens, the action runs as a one-step plan with origin
``rule`` (core/plans.py), so the autonomy policy decides as it always does:
read-only and trusted steps run, anything that sends, spends or deletes waits
for your yes. A rule's plan runs under a correlation id starting ``rule-``,
and events carrying such an id never fire rules, so two rules cannot set
each other off in a loop.

Rules are kept in ``data/event_rules.json``.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

MAX_RULES = 50

#: Everyday phrases for the events a rule can wait for. Longest phrases are tried first.
TRIGGER_PHRASES: dict[str, str] = {
    "finish a focus session": "focus.ended",
    "focus session ends": "focus.ended",
    "end a focus session": "focus.ended",
    "start a focus session": "focus.started",
    "focus session starts": "focus.started",
    "complete a habit": "habit.completed",
    "finish a habit": "habit.completed",
    "do a habit": "habit.completed",
    "log a workout": "workout.logged",
    "finish a workout": "workout.logged",
    "work out": "workout.logged",
    "log an expense": "expense.logged",
    "spend money": "expense.logged",
    "a receipt is detected": "receipt.detected",
    "a receipt is found": "receipt.detected",
    "photograph a receipt": "receipt.detected",
    "a reminder fires": "reminder.fired",
    "a reminder goes off": "reminder.fired",
    "a document is ingested": "document.ingested",
    "add a document": "document.ingested",
    "a new paper is found": "paper.discovered",
    "a paper is discovered": "paper.discovered",
    "my location changes": "location.changed",
    "i arrive somewhere": "location.changed",
    "a goal is at risk": "goal.at_risk",
    "a goal falls behind": "goal.at_risk",
    "nobody replies": "email.reply_overdue",
    "someone hasn't replied": "email.reply_overdue",
    "a follow-up is overdue": "email.reply_overdue",
    "i make a decision": "decision.made",
    "a decision is logged": "decision.made",
    "a part is detected": "part.detected",
    "i finish a book": "item.finished",
    "i finish something": "item.finished",
    "log words": "words.logged",
    "write words": "words.logged",
}


def parse_trigger(text: str) -> Optional[str]:
    """Map the trigger half of a rule ("when I finish a focus session") to an event type.

    Args:
        text (str): The trigger words; "when", "whenever" and "after" are ignored.

    Returns:
        Optional[str]: The event type, or None when no known event matches.
    """
    t = re.sub(r"^\s*(?:when(?:ever)?|after|each time|every time|if)\s+", "", (text or "").lower()).strip(" ,.")
    t = re.sub(r"\b(?:i've|i have)\b", "i", t)
    for phrase in sorted(TRIGGER_PHRASES, key=len, reverse=True):
        variants = {phrase, phrase.removeprefix("i "), re.sub(r"\ba\b", "my", phrase), re.sub(r"\ba\b", "the", phrase)}
        if any(v in t for v in variants):
            return TRIGGER_PHRASES[phrase]
    if re.fullmatch(r"[a-z]+\.[a-z_]+", t):
        return t
    return None


def split_rule(text: str) -> Optional[tuple[str, str]]:
    """Split "when X, do Y" (or "do Y when X") into its trigger and action.

    Args:
        text (str): The whole rule.

    Returns:
        Optional[tuple[str, str]]: ``(trigger, action)``, or None when it isn't a when-then sentence.
    """
    s = (text or "").strip().rstrip(".")
    s = re.sub(r"^(?:add a rule|make a rule|new rule|create a rule|rule)\s*[:\-]?\s*", "", s, flags=re.I)
    m = re.match(r"^(?:when(?:ever)?|after|each time|every time)\s+(.+?)(?:,|\bthen\b)\s*(.+)$", s, re.I)
    if m:
        return m.group(1).strip(), re.sub(r"^then\s+", "", m.group(2).strip(), flags=re.I)
    m = re.match(r"^(.+?)\s+(?:whenever|when|after|each time|every time)\s+(.+)$", s, re.I)
    if m:
        return m.group(2).strip(), m.group(1).strip()
    return None


@dataclass
class Rule:
    """One "when X, do Y" rule."""

    id: int
    event_type: str
    intent: str
    args: dict = field(default_factory=dict)
    text: str = ""
    enabled: bool = True
    fired: int = 0
    created: float = field(default_factory=time.time)
    last_fired: float = 0.0

    def to_dict(self) -> dict:
        """Return the rule as a plain dict.

        Returns:
            dict: Its fields.
        """
        return asdict(self)


class RuleStore:
    """Rules on disk (JSON), or in memory when no path is given."""

    def __init__(self, path: Optional[str | Path] = None) -> None:
        """Open the store.

        Args:
            path (Optional[str | Path]): JSON file. Optional (in memory).
        """
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._rules: list[Rule] = []
        if self.path and self.path.exists():
            try:
                self._rules = [Rule(**r) for r in json.loads(self.path.read_text(encoding="utf-8"))]
            except (OSError, ValueError, TypeError):
                logger.warning("Ignoring unreadable rules file %s", self.path)

    def _save(self) -> None:
        """Write the rules to disk, when a path is set."""
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps([r.to_dict() for r in self._rules], ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            logger.warning("Could not save rules to %s", self.path, exc_info=True)

    def add(self, event_type: str, intent: str, args: dict, text: str) -> Rule:
        """Add a rule.

        Args:
            event_type (str): Contracted event type to wait for.
            intent (str): Registry intent to run.
            args (dict): Its entities.
            text (str): The rule as you said it.

        Returns:
            Rule: The new rule.

        Raises:
            ValueError: When there are already ``MAX_RULES`` rules.
        """
        with self._lock:
            if len(self._rules) >= MAX_RULES:
                raise ValueError(f"You already have {MAX_RULES} rules; delete one first.")
            rid = max((r.id for r in self._rules), default=0) + 1
            rule = Rule(id=rid, event_type=event_type, intent=intent, args=dict(args), text=text[:300])
            self._rules.append(rule)
            self._save()
        return rule

    def delete(self, rule_id: int) -> Optional[Rule]:
        """Delete a rule.

        Args:
            rule_id (int): Its number.

        Returns:
            Optional[Rule]: The deleted rule, or None when there was none.
        """
        with self._lock:
            for i, r in enumerate(self._rules):
                if r.id == rule_id:
                    gone = self._rules.pop(i)
                    self._save()
                    return gone
        return None

    def all(self) -> list[Rule]:
        """Return every rule, oldest first.

        Returns:
            list[Rule]: The rules.
        """
        with self._lock:
            return list(self._rules)

    def for_type(self, event_type: str) -> list[Rule]:
        """Return the enabled rules waiting for *event_type*.

        Args:
            event_type (str): The name of the event.

        Returns:
            list[Rule]: Matching rules.
        """
        with self._lock:
            return [r for r in self._rules if r.enabled and r.event_type == event_type]

    def mark_fired(self, rule: Rule, when: float) -> None:
        """Count a firing.

        Args:
            rule (Rule): The rule that was used.
            when (float): When it fired.
        """
        with self._lock:
            rule.fired += 1
            rule.last_fired = when
            self._save()


class RuleEngine:
    """Runs a rule's action, through the plan runner, when its event happens."""

    def __init__(self, store: RuleStore, plans: Any, clock: Callable[[], float] = time.time,
                 min_gap_seconds: float = 60.0) -> None:
        """Initialise the engine.

        Args:
            store (RuleStore): The rules.
            plans (Any): The plan runner (``create`` and ``run``), or a callable returning it.
            clock (Callable[[], float]): Time source. Defaults to ``time.time``.
            min_gap_seconds (float): A rule fires at most once in this many seconds. Defaults to ``60.0``.
        """
        self.store = store
        self._plans = plans
        self._clock = clock
        self.min_gap_seconds = min_gap_seconds

    def _runner(self) -> Any:
        """Give the part that runs plans.

        Returns:
            Any: The part that runs plans.
        """
        return self._plans() if callable(self._plans) and not hasattr(self._plans, "create") else self._plans

    def on_event(self, env: dict) -> list[str]:
        """Fire every rule waiting for this event's type.

        Args:
            env (dict): The event envelope.

        Returns:
            list[str]: Ids of the plans started.
        """
        etype = env.get("type") if isinstance(env, dict) else None
        if not etype or str(env.get("correlation_id") or "").startswith("rule-"):
            return []                                  # raised by a rule's own action: no loops
        started = []
        for rule in self.store.for_type(etype):
            now = self._clock()
            if rule.last_fired and now - rule.last_fired < self.min_gap_seconds:
                continue
            self.store.mark_fired(rule, now)
            try:
                runner = self._runner()
                plan = runner.create(f"Rule {rule.id}: {rule.text[:60]}",
                                     [{"intent": rule.intent, "args": dict(rule.args)}], origin="rule")
                plan.correlation_id = f"rule-{rule.id}-{plan.id}"
                runner.store.save(plan)
                runner.run(plan.id)
                started.append(plan.id)
            except Exception:
                logger.exception("rule %s could not run", rule.id)
        return started
