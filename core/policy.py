"""
core/policy.py

One place that decides whether a request may be carried out, and the emergency stop.

Rules are read from ``policy:`` in the config, first match wins. A rule looks at who asks (``role``: owner, device, guest,
agent, job), what kind of request it is (``risk``), which intent or module, and at attributes such as the hour. Without a rule
the built-in limits of each module decide, exactly as before.

    policy:
      rules:
        - {role: guest, risk: [WRITE, EXTERNAL, DESTRUCTIVE], do: deny, why: "Guests can only ask."}
        - {role: agent, module: pluto, risk: [EXTERNAL], do: deny}
        - {intent: "tethys_*", hours: "23-6", do: deny, why: "No laptop changes at night."}
"""
from __future__ import annotations

import fnmatch
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)
ROLES = ("owner", "device", "guest", "agent", "job")
RISKS = ("READ", "WRITE", "EXTERNAL", "DESTRUCTIVE")
_KEYS = {"role", "risk", "intent", "module", "hours", "do", "why"}


class Stopped(RuntimeError):
    """The emergency stop is on."""


@dataclass(frozen=True)
class Verdict:
    """Whether something may be done."""

    ok: bool
    why: str = ""


def _in(value: str, wanted: Any) -> bool:
    """Whether a value is among those a rule names.

    Args:
        value (str): The value.
        wanted (Any): A name, a pattern with ``*``, or a list of them; None matches everything.

    Returns:
        bool: True if so.
    """
    if wanted is None:
        return True
    return any(fnmatch.fnmatchcase(value.lower(), str(w).lower()) for w in (wanted if isinstance(wanted, (list, tuple)) else [wanted]))


def _at(hours: Any, hour: int) -> bool:
    """Whether an hour lies in a span such as "23-6".

    Args:
        hours (Any): The span, or None for all day.
        hour (int): The hour, from 0 to 23.

    Returns:
        bool: True if so.
    """
    if hours is None:
        return True
    a, b = (int(x) for x in str(hours).split("-"))
    return a <= hour < b if a <= b else hour >= a or hour < b


def check_rules(rules: Any) -> list[str]:
    """What is wrong with the rules in a config.

    Args:
        rules (Any): The list.

    Returns:
        list[str]: One sentence for each mistake.
    """
    if not isinstance(rules, list):
        return ["policy.rules must be a list"]
    out = []
    for i, r in enumerate(rules, 1):
        if not isinstance(r, dict) or set(r) - _KEYS:
            out.append(f"policy rule {i} has something unknown in it: {', '.join(sorted(set(r) - _KEYS)) if isinstance(r, dict) else r}")
            continue
        if r.get("do") not in ("allow", "deny"):
            out.append(f"policy rule {i} needs do: allow or do: deny")
        for k, known in (("role", ROLES), ("risk", RISKS)):
            v = r.get(k)
            for x in v if isinstance(v, list) else [v] if v else []:
                if str(x).lower() not in {y.lower() for y in known} and "*" not in str(x):
                    out.append(f"policy rule {i}: there is no {k} {x}")
        try:
            _at(r.get("hours"), 0)
        except (ValueError, TypeError):
            out.append(f"policy rule {i}: hours look like 23-6")
    return out


#: What someone with access to the house may ask besides the house itself.
_GUEST = frozenset({"get_time", "get_date", "get_weather", "chronos_convert_time", "chronos_time_convert", "get_holiday", "apollo_first_aid", "apollo_symptoms", "apollo_support"})


def guest_may(intent: str) -> bool:
    """Whether a guest may use an ability.

    Args:
        intent (str): The ability.

    Returns:
        bool: True for the house, the time, the weather and first aid.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    return intent in _GUEST or INTENT_MODULE_MAP.get(intent) == "aeolus"


class Policy:
    """The rules and the stop."""

    def __init__(self, rules: Optional[list] = None, stop_file: str = "data/hecate/stopped.json", clock: Callable[[], datetime] = datetime.now) -> None:
        """Set the rules.

        Args:
            rules (Optional[list]): From the config; wrong ones make everything but reading refused. Optional.
            stop_file (str): Remembers the stop across restarts. Defaults to ``'data/hecate/stopped.json'``.
            clock (Callable[[], datetime]): The time. Defaults to the system's.
        """
        self.rules, self.mistakes = rules or [], check_rules(rules or [])
        self._file, self._clock, self._lock = Path(stop_file), clock, threading.Lock()
        self._stops: list[Callable[[], Any]] = []
        self._stopped = self._file.exists()
        for m in self.mistakes:
            logger.error("%s", m)

    def allows(self, role: str, intent: str, module: str, risk: str) -> Verdict:
        """Decide about a request.

        Args:
            role (str): Who asks.
            intent (str): What for.
            module (str): Whose intent it is.
            risk (str): READ, WRITE, EXTERNAL or DESTRUCTIVE.

        Returns:
            Verdict: Whether it may be done, and why not.
        """
        if self._stopped and risk != "READ" and intent not in ("safety_resume", "safety_stop"):
            return Verdict(False, "Everything is stopped. Say \"resume Hestia\" to let me act again.")
        if self._stopped and role in ("agent", "job"):
            return Verdict(False, "Everything is stopped.")
        if self.mistakes and risk != "READ" and not intent.startswith("safety_"):
            return Verdict(False, f"I'm not changing anything until the rules in the config are right: {self.mistakes[0]}.")
        hour = self._clock().hour
        for r in self.rules:
            if not self.mistakes and _in(role, r.get("role")) and _in(risk, r.get("risk")) and _in(intent, r.get("intent")) and _in(module, r.get("module")) and _at(r.get("hours"), hour):
                return Verdict(r["do"] == "allow", str(r.get("why") or f"Your rules don't allow that ({module}, {risk.lower()}, for {role})."))
        if role == "guest" and module != "aeolus" and not guest_may(intent) and not guest_may(f"{module}_{intent}"):
            return Verdict(False, "That belongs to the owner. I can help you with the house you were given access to, the time, the weather and first aid.")
        return Verdict(True)

    # -- the stop ------------------------------------------------------------------
    @property
    def stopped(self) -> bool:
        """Whether the stop is on.

        Returns:
            bool: True if so.
        """
        return self._stopped

    def on_stop(self, fn: Callable[[], Any]) -> None:
        """Have something halted when the stop is pressed.

        Args:
            fn (Callable[[], Any]): Halts it.
        """
        self._stops.append(fn)

    def stop(self, who: str = "") -> int:
        """Halt every agent and job and refuse every change until ``resume``.

        Args:
            who (str): Who pressed it. Defaults to ``''``.

        Returns:
            int: How many things were halted.
        """
        with self._lock:
            self._stopped = True
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(json.dumps({"at": time.time(), "who": who}), encoding="utf-8")
        n = 0
        for fn in self._stops:
            try:
                n += int(fn() or 0)
            except Exception:
                logger.exception("Something didn't halt.")
        return n

    def resume(self) -> bool:
        """Let Hestia act again. What was halted stays halted.

        Returns:
            bool: Whether it was stopped.
        """
        with self._lock:
            was, self._stopped = self._stopped, False
            self._file.unlink(missing_ok=True)
        return was
