"""
core/attention.py - what deserves your attention, and when to say it

Modules raise things (a bill due, a risk the Oracle sees, a follow-up nobody
answered, a goal falling behind). None of them decides whether to interrupt
you: that is Hestia's job, and this is where it is done.

Every item gets a score from how urgent its module says it is, what kind of
thing it is and how you have reacted to that kind before. Then:

* **urgent** items are spoken at once (focus mode lets them through when
  ``focus.allow_reminders`` is on);
* items scoring at least ``speak_threshold`` are spoken, at most
  ``max_spoken_per_hour`` of them an hour;
* everything else goes to the inbox, and the highest-scoring open items lead
  the morning brief (``top``).

The same text from the same kind is not repeated within ``dedupe_hours``.
Kinds you mute ("stop telling me about price alerts") are kept in the inbox
but never spoken. Muted kinds and your reactions are saved in
``data/attention.json``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: Event types this engine listens to (core/event_contracts.py).
WATCHED_TYPES = ("alert.raised", "risk.raised", "email.reply_overdue", "goal.at_risk", "insight.created")

_URGENCY_SCORE = {"urgent": 100.0, "high": 60.0, "normal": 30.0, "low": 10.0}
_TYPE_BONUS = {"risk.raised": 15.0, "goal.at_risk": 10.0, "email.reply_overdue": 5.0, "insight.created": -10.0}
_INBOX_PRIORITY = {"urgent": 2, "high": 1, "normal": 1, "low": 0}


@dataclass
class AttentionItem:
    """One thing that wants your attention."""

    key: str
    kind: str
    module: str
    text: str
    urgency: str = "normal"
    why: str = ""
    score: float = 0.0
    created: float = field(default_factory=time.time)
    delivered: str = ""          # "spoken", "inbox" or "muted"

    def to_dict(self) -> dict:
        """Write the item as a plain dictionary, so that it can be saved as JSON.

        Returns:
            dict: Its fields.
        """
        return asdict(self)


def item_from_envelope(env: dict) -> Optional[AttentionItem]:
    """Turn a watched event into an item, or None for anything else.

    Args:
        env (dict): A module event envelope (``type``, ``source``, ``payload``).

    Returns:
        Optional[AttentionItem]: The item, or None.
    """
    if not isinstance(env, dict):
        return None
    etype = env.get("type") or ""
    if etype not in WATCHED_TYPES:
        return None
    p = env.get("payload") or {}
    module = str(env.get("source") or "")
    if etype == "alert.raised":
        text, urgency, kind = str(p.get("text") or ""), str(p.get("urgency") or "normal"), str(p.get("kind") or "alert")
        why = str(p.get("why") or "")
    elif etype == "risk.raised":
        level = str(p.get("level") or "normal").lower()
        urgency = {"high": "high", "severe": "urgent", "critical": "urgent", "low": "low"}.get(level, "normal")
        text = str(p.get("text") or f"Risk: {p.get('kind', 'something')} looks {level}.")
        kind, why = f"risk:{p.get('kind') or 'risk'}", "The Oracle combined several modules' data."
    elif etype == "email.reply_overdue":
        about = f" about {p['about']}" if p.get("about") else ""
        text, urgency, kind = f"No reply yet from {p.get('person') or 'them'}{about}.", "normal", "follow_up"
        why = "A follow-up you asked for is due."
    elif etype == "goal.at_risk":
        text = f"Your goal \"{p.get('goal')}\" is at risk: {p.get('reason')}."
        urgency, kind, why = "normal", "goal_at_risk", "Artemis compared progress with the time left."
    else:   # insight.created
        text, urgency, kind = str(p.get("text") or ""), "low", f"insight:{p.get('kind') or 'insight'}"
        why = "Something the Oracle noticed."
    if not text.strip():
        return None
    if urgency not in _URGENCY_SCORE:
        urgency = "normal"
    key = hashlib.sha1(f"{kind}|{text.strip().lower()}".encode()).hexdigest()[:16]
    return AttentionItem(key=key, kind=kind, module=module, text=text.strip()[:500], urgency=urgency, why=why[:200])


class AttentionEngine:
    """Ranks what modules raise and decides between speaking now, the inbox and the brief."""

    def __init__(self, speak: Callable[[dict], None], inbox: Any = None, config: Optional[dict] = None,
                 state_path: Optional[str | Path] = None, clock: Callable[[], float] = time.time) -> None:
        """Initialise the engine.

        Args:
            speak (Callable[[dict], None]): Emits a ``speak`` event (``text``, ``module``, ``priority``).
            inbox (Any): core.inbox.InboxStore for items not spoken. Optional.
            config (Optional[dict]): The ``attention:`` config section. Optional.
            state_path (Optional[str | Path]): JSON file for muted kinds and reactions. Optional (in memory).
            clock (Callable[[], float]): Time source (seconds). Defaults to ``time.time``.
        """
        cfg = config or {}
        self._speak = speak
        self._inbox = inbox
        self._clock = clock
        self.speak_threshold = float(cfg.get("speak_threshold", 60))
        self.max_spoken_per_hour = int(cfg.get("max_spoken_per_hour", 4))
        self.dedupe_hours = float(cfg.get("dedupe_hours", 12))
        self._path = Path(state_path) if state_path else None
        self._lock = threading.Lock()
        self._recent: dict[str, float] = {}         # key -> when last delivered
        self._spoken: list[float] = []
        self._open: dict[str, AttentionItem] = {}
        self._muted: set[str] = set(cfg.get("muted_kinds") or [])
        self._reactions: dict[str, dict[str, int]] = {}
        self._load()

    # -- state -----------------------------------------------------------------
    def _load(self) -> None:
        """Read muted kinds and reactions from disk, when a state file is set."""
        if self._path is None or not self._path.exists():
            return
        try:
            doc = json.loads(self._path.read_text(encoding="utf-8"))
            self._muted |= set(doc.get("muted") or [])
            self._reactions = {k: dict(v) for k, v in (doc.get("reactions") or {}).items()}
        except (OSError, ValueError):
            logger.warning("Ignoring unreadable attention state %s", self._path)

    def _save(self) -> None:
        """Write muted kinds and reactions to disk, when a state file is set."""
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"muted": sorted(self._muted), "reactions": self._reactions}), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            logger.warning("Could not save attention state to %s", self._path, exc_info=True)

    # -- scoring ---------------------------------------------------------------
    def score(self, item: AttentionItem, etype: str = "") -> float:
        """Score an item: urgency, kind of event, and how you reacted to this kind before.

        Args:
            item (AttentionItem): What wants your attention.
            etype (str): Its event type. Defaults to ``''``.

        Returns:
            float: The score (higher is more deserving).
        """
        s = _URGENCY_SCORE.get(item.urgency, 30.0) + _TYPE_BONUS.get(etype, 0.0)
        r = self._reactions.get(item.kind) or {}
        s += 8.0 * min(int(r.get("useful", 0)), 5) - 10.0 * min(int(r.get("dismissed", 0)), 5)
        return s

    # -- intake ----------------------------------------------------------------
    def on_event(self, env: dict) -> Optional[AttentionItem]:
        """Take one module event; watched types are scored and delivered, anything else is ignored.

        Args:
            env (dict): The event envelope.

        Returns:
            Optional[AttentionItem]: The item as delivered, or None when ignored or a repeat.
        """
        item = item_from_envelope(env)
        if item is None:
            return None
        return self.offer(item, str(env.get("type") or ""))

    def offer(self, item: AttentionItem, etype: str = "") -> Optional[AttentionItem]:
        """Score an item and deliver it: speak now, or keep it in the inbox and for the brief.

        Args:
            item (AttentionItem): What wants your attention.
            etype (str): Its event type. Defaults to ``''``.

        Returns:
            Optional[AttentionItem]: The item as delivered, or None when it repeats one delivered recently.
        """
        now = self._clock()
        with self._lock:
            last = self._recent.get(item.key)
            if last is not None and now - last < self.dedupe_hours * 3600:
                return None
            self._recent[item.key] = now
            item.score = self.score(item, etype)
            self._spoken = [t for t in self._spoken if now - t < 3600]
            if item.kind in self._muted:
                item.delivered = "muted"
            elif item.urgency == "urgent":
                item.delivered = "spoken"
            elif item.score >= self.speak_threshold and len(self._spoken) < self.max_spoken_per_hour:
                item.delivered = "spoken"
            else:
                item.delivered = "inbox"
            if item.delivered == "spoken":
                self._spoken.append(now)
            self._open[item.key] = item
        if item.delivered == "spoken":
            try:
                self._speak({"text": item.text, "module": item.module,
                             "priority": "urgent" if item.urgency == "urgent" else "normal"})
            except Exception:
                logger.exception("attention: could not speak an item")
        if self._inbox is not None:
            try:
                self._inbox.add(item.module or "hestia", item.key, item.text, kind=item.kind,
                                detail=item.why, priority=_INBOX_PRIORITY.get(item.urgency, 1))
            except Exception:
                logger.debug("attention: could not add an inbox item", exc_info=True)
        return item

    # -- reading -----------------------------------------------------------------
    def top(self, n: int = 3, max_age_hours: float = 36.0) -> list[dict]:
        """The highest-scoring recent items, newest first among equals (for the morning brief).

        Args:
            n (int): How many. Defaults to ``3``.
            max_age_hours (float): Ignore items older than this. Defaults to ``36.0``.

        Returns:
            list[dict]: Items as dicts, best first.
        """
        now = self._clock()
        with self._lock:
            items = [i for i in self._open.values() if now - i.created < max_age_hours * 3600]
        items.sort(key=lambda i: (i.score - (now - i.created) / 21600.0, i.created), reverse=True)
        return [i.to_dict() for i in items[:max(0, n)]]

    def brief_lines(self, n: int = 3) -> list[str]:
        """Lines for the morning brief: what most needs attention.

        Args:
            n (int): How many. Defaults to ``3``.

        Returns:
            list[str]: One sentence each.
        """
        return [i["text"] for i in self.top(n)]

    # -- your say ----------------------------------------------------------------
    def mute(self, kind: str) -> bool:
        """Stop speaking items of *kind* (they still reach the inbox).

        Args:
            kind (str): An item kind (``price``, ``bill``, ``follow_up``, ``risk:burnout`` ...).

        Returns:
            bool: True when it was not muted before.
        """
        kind = (kind or "").strip().lower()
        if not kind:
            return False
        with self._lock:
            new = kind not in self._muted
            self._muted.add(kind)
        self._save()
        return new

    def unmute(self, kind: str) -> bool:
        """Speak items of *kind* again.

        Args:
            kind (str): An item kind.

        Returns:
            bool: True when it was muted.
        """
        kind = (kind or "").strip().lower()
        with self._lock:
            was = kind in self._muted
            self._muted.discard(kind)
        self._save()
        return was

    def muted(self) -> list[str]:
        """The kinds of message that you switched off.

        Returns:
            list[str]: Sorted kinds.
        """
        with self._lock:
            return sorted(self._muted)

    def react(self, kind: str, useful: bool) -> None:
        """Record that an item of *kind* was useful, or dismissed; later items of that kind score accordingly.

        Args:
            kind (str): The item kind.
            useful (bool): True for useful, False for dismissed.
        """
        with self._lock:
            r = self._reactions.setdefault(kind, {"useful": 0, "dismissed": 0})
            r["useful" if useful else "dismissed"] = int(r.get("useful" if useful else "dismissed", 0)) + 1
        self._save()

    def known_kinds(self) -> list[str]:
        """Kinds seen so far (for matching "mute price alerts" to a kind).

        Returns:
            list[str]: Sorted kinds.
        """
        with self._lock:
            return sorted({i.kind for i in self._open.values()} | set(self._reactions) | self._muted)


def match_kind(words: str, known: list[str]) -> str:
    """Find the kind of message that your words name; "price alerts" gives ``price``.

    Args:
        words (str): What you said.
        known (list[str]): Kinds seen so far.

    Returns:
        str: The kind, or the cleaned phrase when nothing known matches.
    """
    w = (words or "").lower()
    for word in ("alerts", "alert", "notifications", "reminders", "about", "the", "my", "any"):
        w = w.replace(word, " ")
    w = " ".join(w.split()).replace(" ", "_")
    synonyms = {"follow_ups": "follow_up", "followups": "follow_up", "follow_up": "follow_up", "bills": "bill",
                "prices": "price", "stocks": "price", "budgets": "budget", "goals": "goal_at_risk",
                "goal": "goal_at_risk", "insights": "insight", "burnout": "risk:burnout"}
    w = synonyms.get(w, w)
    for k in known:
        if k == w or k.split(":")[-1] == w:
            return k
    return w
