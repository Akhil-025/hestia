"""
modules/hecate/experience.py

What Hecate learns from working with the team: which ability delivers what is needed, and how fast, so that the better one is asked
first and one that never helps is left out; plans of a language model that worked, so that a similar goal needs no planning; and your own
wishes, such as leaving the weather out of trips.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

from core.evidence import numbers, words
from modules.hecate.strengths import Strength, Way

logger = logging.getLogger(__name__)


def _key(goal: str) -> list[str]:
    """What makes a goal this goal: its words that carry meaning, and its figures.

    Args:
        goal (str): The goal.

    Returns:
        list[str]: In a fixed order.
    """
    return sorted(words(goal) | {f"{n:g}" for n in numbers(goal)})


class Experience:
    """How the team did, kept in one file."""

    def __init__(self, path: Optional[str] = None) -> None:
        """Read what is known.

        Args:
            path (Optional[str]): The file; memory only when omitted. Optional.
        """
        self._path, self._lock = Path(path) if path else None, threading.RLock()
        self._d: dict[str, Any] = {"ways": {}, "wishes": {}, "plans": []}
        if self._path and self._path.exists():
            try:
                self._d.update({k: v for k, v in json.loads(self._path.read_text(encoding="utf-8")).items() if k in self._d and isinstance(v, type(self._d[k]))})
            except (OSError, ValueError, AttributeError):
                logger.warning("What Hecate learned is unreadable; she starts again.")

    def _save(self) -> None:
        """Write it down."""
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            part = self._path.with_suffix(".part")
            part.write_text(json.dumps(self._d, ensure_ascii=False), encoding="utf-8")
            part.replace(self._path)
        except OSError:
            logger.warning("Couldn't save what Hecate learned.", exc_info=True)

    # -- which ability ------------------------------------------------------------------------
    def note(self, intent: str, grade: float, seconds: float = 0.0, weight: float = 1.0) -> None:
        """Remember how an ability did.

        Args:
            intent (str): The ability.
            grade (float): 0 to 1.
            seconds (float): How long it took. Defaults to ``0.0``.
            weight (float): How much this counts. Defaults to ``1.0``.
        """
        with self._lock:
            good, bad, secs, n = self._d["ways"].get(intent, [0.0, 0.0, 0.0, 0])
            self._d["ways"][intent] = [round(good * 0.96 + grade * weight, 3), round(bad * 0.96 + (1 - grade) * weight, 3), round((secs * min(n, 9) + seconds) / (min(n, 9) + 1), 2) if seconds else secs, n + 1]
            self._save()

    def trust(self, intent: str) -> float:
        """How likely an ability is to help.

        Args:
            intent (str): The ability.

        Returns:
            float: 0 to 1; about 0.67 for one that was never tried.
        """
        good, bad, _, _ = self._d["ways"].get(intent, [0.0, 0.0, 0.0, 0])
        return (good + 2) / (good + bad + 3)

    def seconds(self, intent: str) -> float:
        """How long an ability usually takes.

        Args:
            intent (str): The ability.

        Returns:
            float: Seconds; 0 when it was never tried.
        """
        return float(self._d["ways"].get(intent, [0, 0, 0.0, 0])[2])

    def order(self, s: Strength) -> list[Way]:
        """The ways to a strength, the most promising first. The usual order counts until experience clearly speaks against it.

        Args:
            s (Strength): What is needed.

        Returns:
            list[Way]: The ways.
        """
        return sorted(s.ways, key=lambda w: -(self.trust(w.intent) - 0.12 * s.ways.index(w) - min(0.1, self.seconds(w.intent) / 600)))

    def hopeless(self, s: Strength) -> bool:
        """Whether nothing useful has come from any way to a strength in several tries.

        Args:
            s (Strength): What is needed.

        Returns:
            bool: True if so; after ten more goals it gets another chance.
        """
        rows = [self._d["ways"].get(w.intent) for w in s.ways]
        if any(r is None or r[3] < 4 or (r[0] + 2) / (r[0] + r[1] + 3) > 0.42 for r in rows):
            return False
        with self._lock:
            left = self._d["ways"].setdefault("rest:" + s.id, [0.0, 0.0, 0.0, 0])
            left[3] += 1
            self._save()
        return left[3] % 10 != 0

    # -- your wishes ---------------------------------------------------------------------------
    def wish(self, kind: str, strength: str, add: bool) -> None:
        """Remember what you want to have in or out.

        Args:
            kind (str): The kind of goal, or ``*`` for all.
            strength (str): How strong the word or wish is.
            add (bool): Whether to include it.
        """
        with self._lock:
            w = self._d["wishes"].setdefault(kind, {})
            w[strength] = bool(add)
            self._save()

    def wishes(self, kind: str) -> dict[str, bool]:
        """What you want to have in or out for a kind of goal.

        Args:
            kind (str): Which kind it is.

        Returns:
            dict[str, bool]: Strength -> whether to include it.
        """
        return {**self._d["wishes"].get("*", {}), **self._d["wishes"].get(kind, {})}

    # -- plans that worked ----------------------------------------------------------------------
    def keep_plan(self, goal: str, steps: list[dict], score: float) -> None:
        """Keep a plan that a language model made, when it worked.

        Args:
            goal (str): The goal.
            steps (list[dict]): The steps, as the model gave them.
            score (float): How well it went, 0 to 1.
        """
        w = _key(goal)
        if score < 0.65 or len(w) < 2 or not steps:
            return
        with self._lock:
            self._d["plans"] = [p for p in self._d["plans"] if p["words"] != w][-79:] + [{"words": w, "steps": steps, "score": round(score, 2), "at": int(time.time())}]
            self._save()

    def plan_for(self, goal: str) -> list[dict]:
        """A plan that worked for the same goal in other words or another order.

        Args:
            goal (str): The goal.

        Returns:
            list[dict]: Its steps; empty when there is none. Another place or amount is another goal.
        """
        w = _key(goal)
        return next(([dict(s) for s in p["steps"]] for p in self._d["plans"] if p["words"] == w), [])

    def forget_plan(self, goal: str) -> None:
        """Throw away the plan for a goal that went badly.

        Args:
            goal (str): The goal.
        """
        w = _key(goal)
        with self._lock:
            self._d["plans"] = [p for p in self._d["plans"] if p["words"] != w]
            self._save()

    def report(self) -> list[dict]:
        """Every ability the team has used.

        Returns:
            list[dict]: ``intent``, ``trust``, ``seconds`` and ``uses``, the most used first.
        """
        rows = [{"intent": k, "trust": round(self.trust(k), 2), "seconds": v[2], "uses": v[3]} for k, v in self._d["ways"].items() if not k.startswith("rest:")]
        return sorted(rows, key=lambda r: -r["uses"])
