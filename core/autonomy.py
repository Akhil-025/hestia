"""
core/autonomy.py

How much a module may do on its own, per intent.

====  ==============  =================================================
Lvl   Name            Meaning
====  ==============  =================================================
L0    Suggest         Show the idea, do nothing
L1    Confirm         Prepare everything, wait for the user's yes
L2    Act and tell    Do it, then notify with an undo
L3    Silent          Do it, with a log entry only
====  ==============  =================================================

Defaults come from the intent registry's risk classes (READ, WRITE, EXTERNAL,
DESTRUCTIVE). The user can raise or lower a level; a module can only *propose*
a raise. Hard ceilings are written here in code, not config, so no settings
file can lift them:

* Anything DESTRUCTIVE or EXTERNAL (deleting data, sending mail, calling an
  outside service that changes something) never goes above L1.
* Anything that moves money, trades or buys never goes above L1.

The trust ledger records how the user reacted to each autonomous action
(accepted, ignored, undone, rejected). After enough accepted actions in a row an
intent becomes *eligible* for a higher level; it is still only raised when the
user says so.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from enum import IntEnum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class Level(IntEnum):
    """Autonomy levels, from most to least cautious."""

    SUGGEST = 0
    CONFIRM = 1
    ACT_AND_TELL = 2
    SILENT = 3

    @property
    def label(self) -> str:
        """Readable name of the level.

        Returns:
            str: Such as ``"L1 confirm"``.
        """
        return f"L{int(self)} {self.name.lower().replace('_', ' ')}"


class PolicyError(ValueError):
    """Raised when a level above an intent's hard ceiling is requested."""


# Money-moving and trading intents, matched on the intent name.
_MONEY_RE = re.compile(
    r"(^|_)(pay|payment|transfer|send_money|withdraw|deposit|buy|sell|trade|order|purchase|checkout|"
    r"execute_trade|place_order|sip_start|invest_now)(_|$)")
# Outgoing messages, matched on the intent name.
_SEND_RE = re.compile(r"(^|_)(send|reply|forward|post|publish|invite)(_|$)")

TRUST_STREAK_FOR_UPGRADE = 20
OUTCOMES = ("accepted", "ignored", "undone", "rejected")


def risk_of(intent: str) -> Optional[str]:
    """Return the registry risk class of *intent*.

    Args:
        intent (str): Registry intent name.

    Returns:
        Optional[str]: ``READ``, ``WRITE``, ``EXTERNAL`` or ``DESTRUCTIVE``, or None for an unknown intent.
    """
    try:
        from modules.hecate.intent_registry import ALL_INTENTS, risk_for
    except Exception:
        return None
    if intent not in ALL_INTENTS:
        return None
    try:
        return risk_for(intent)
    except Exception:
        return None


def default_level(intent: str) -> Level:
    """Return the level an intent starts at.

    Args:
        intent (str): Registry intent name.

    Returns:
        Level: SILENT for reads, ACT_AND_TELL for local writes, CONFIRM for external or destructive actions,
            SUGGEST for anything unknown. Never above the intent's ceiling.
    """
    risk = risk_of(intent)
    base = {"READ": Level.SILENT, "WRITE": Level.ACT_AND_TELL,
            "EXTERNAL": Level.CONFIRM, "DESTRUCTIVE": Level.CONFIRM}.get(risk or "", Level.SUGGEST)
    return min(base, ceiling(intent))


def ceiling(intent: str) -> Level:
    """Return the highest level *intent* may ever have. This is a hard limit.

    Args:
        intent (str): Registry intent name.

    Returns:
        Level: CONFIRM for destructive, external, money-moving and message-sending intents; SILENT otherwise.
    """
    risk = risk_of(intent)
    if risk in ("DESTRUCTIVE", "EXTERNAL"):
        return Level.CONFIRM
    if _MONEY_RE.search(intent) or (_SEND_RE.search(intent) and risk != "READ"):
        return Level.CONFIRM
    if risk is None:
        return Level.CONFIRM            # unknown intents never act alone
    return Level.SILENT


class AutonomyPolicy:
    """The user's chosen levels plus the trust ledger, persisted as JSON."""

    def __init__(self, path: Optional[Path] = None, clock=time.time) -> None:
        """Load the policy from *path* (in memory only when None).

        Args:
            path (Optional[Path]): JSON file to keep the policy in. Optional.
            clock: Clock function returning the current time. Defaults to ``time.time``.
        """
        self.path = Path(path) if path else None
        self._clock = clock
        self._lock = threading.Lock()
        self._levels: dict[str, int] = {}
        self._ledger: dict[str, list[dict]] = {}
        self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> None:
        """Read the policy file if there is one; a bad file is logged and ignored."""
        if not self.path or not self.path.exists():
            return
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Autonomy policy %s is unreadable; using defaults.", self.path)
            return
        for intent, lvl in (doc.get("levels") or {}).items():
            try:
                self._levels[intent] = int(min(Level(int(lvl)), ceiling(intent)))
            except (ValueError, TypeError):
                continue
        self._ledger = {k: list(v)[-200:] for k, v in (doc.get("ledger") or {}).items() if isinstance(v, list)}

    def _save(self) -> None:
        """Write the policy file atomically (no-op when the policy is in memory only)."""
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"levels": self._levels, "ledger": self._ledger}, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # -- levels ------------------------------------------------------------
    def level_for(self, intent: str) -> Level:
        """Return the level *intent* currently runs at.

        Args:
            intent (str): Registry intent name.

        Returns:
            Level: The user's chosen level, or the default, never above the ceiling.
        """
        with self._lock:
            chosen = self._levels.get(intent)
        lvl = Level(chosen) if chosen is not None else default_level(intent)
        return min(lvl, ceiling(intent))

    def grant(self, intent: str, level: Level) -> Level:
        """Set *intent*'s level. Only the user may call this.

        Args:
            intent (str): Registry intent name.
            level (Level): The level wanted.

        Returns:
            Level: The level now in force.

        Raises:
            PolicyError: If *level* is above the intent's hard ceiling.
        """
        level = Level(int(level))
        top = ceiling(intent)
        if level > top:
            raise PolicyError(f"{intent} can never run above {top.label}; asked for {level.label}.")
        with self._lock:
            self._levels[intent] = int(level)
            self._save()
        return level

    def reset(self, intent: str) -> Level:
        """Forget the user's choice for *intent* and go back to the default.

        Args:
            intent (str): Registry intent name.

        Returns:
            Level: The default level now in force.
        """
        with self._lock:
            self._levels.pop(intent, None)
            self._save()
        return self.level_for(intent)

    def needs_confirmation(self, intent: str) -> bool:
        """Return whether *intent* must wait for the user's yes.

        Args:
            intent (str): Registry intent name.

        Returns:
            bool: True at L0 and L1, otherwise False.
        """
        return self.level_for(intent) <= Level.CONFIRM

    # -- trust ledger ------------------------------------------------------
    def record(self, intent: str, outcome: str, note: str = "") -> None:
        """Record how the user reacted to an action Hestia took or proposed.

        Args:
            intent (str): Registry intent name.
            outcome (str): ``accepted``, ``ignored``, ``undone`` or ``rejected``.
            note (str): Free-text detail. Defaults to ``''``.

        Raises:
            ValueError: If ``outcome not in OUTCOMES``.
        """
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        with self._lock:
            rows = self._ledger.setdefault(intent, [])
            rows.append({"ts": self._clock(), "outcome": outcome, "note": note[:200]})
            del rows[:-200]
            self._save()

    def acceptance_streak(self, intent: str) -> int:
        """Return how many of the latest outcomes for *intent* in a row were accepted.

        Args:
            intent (str): Registry intent name.

        Returns:
            int: The current run of accepted outcomes.
        """
        with self._lock:
            rows = list(self._ledger.get(intent, []))
        n = 0
        for row in reversed(rows):
            if row.get("outcome") != "accepted":
                break
            n += 1
        return n

    def acceptance_rate(self, intent: Optional[str] = None) -> Optional[float]:
        """Return the share of recorded outcomes that were accepted.

        Args:
            intent (Optional[str]): One intent, or every intent when omitted. Optional.

        Returns:
            Optional[float]: Between 0 and 1, or None when nothing is recorded.
        """
        with self._lock:
            rows = self._ledger.get(intent, []) if intent else [r for v in self._ledger.values() for r in v]
            rows = list(rows)
        if not rows:
            return None
        return sum(r.get("outcome") == "accepted" for r in rows) / len(rows)

    def known_intents(self) -> list[str]:
        """Intents you have set a level for or that have a trust record.

        Returns:
            list[str]: Sorted intent names.
        """
        with self._lock:
            return sorted(set(self._levels) | set(self._ledger))

    def chosen_level(self, intent: str) -> Optional[Level]:
        """The level you chose for *intent*, if you chose one.

        Args:
            intent (str): Registry intent name.

        Returns:
            Optional[Level]: The chosen level, or None when it is at its default.
        """
        with self._lock:
            v = self._levels.get(intent)
        return None if v is None else Level(int(v))

    def upgrade_candidate(self, intent: str) -> Optional[Level]:
        """Return the next level *intent* has earned, if any. Nothing is changed.

        Args:
            intent (str): Registry intent name.

        Returns:
            Optional[Level]: One level up, when the acceptance streak is long enough and the ceiling allows it;
                otherwise None.
        """
        current = self.level_for(intent)
        if current >= ceiling(intent) or self.acceptance_streak(intent) < TRUST_STREAK_FOR_UPGRADE:
            return None
        return Level(int(current) + 1)
