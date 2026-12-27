"""
modules/demeter/cook.py

Cooking a dish step by step, hands free. One dish is on the stove at a time; it is kept in Demeter's book, so a restart of
Hestia loses nothing. ``live()`` tells the phrases that only mean something while you cook ("next", "how much salt").
"""
from __future__ import annotations

import re
import time
from typing import Any, Optional

from core import foods
from core.skills import listed, plural
from modules.demeter import recipes

#: After this many hours without a word the dish is taken as done.
_FORGET = 8 * 3600
_now: dict[str, float] = {}                                       # when the running session was last touched


def live() -> bool:
    """Whether something is being cooked.

    Returns:
        bool: True if so.
    """
    return bool(_now) and time.time() - _now["at"] < _FORGET


class Stove:
    """The dish being cooked."""

    def __init__(self, engine: Any) -> None:
        """Pick up where it stopped.

        Args:
            engine (Any): Demeter.
        """
        self.e = engine
        s = self.get()
        _now.clear()
        if s:
            _now["at"] = s["changed"]

    def get(self) -> Optional[dict]:
        """The session.

        Returns:
            Optional[dict]: ``recipe``, ``serves``, ``at`` (the step, from 0), ``tv``, ``started``; or None.
        """
        s = next(iter(self.e.store.all("cooking")), None)
        if s and time.time() - s["changed"] > _FORGET:
            self.clear()
            return None
        return s

    def need(self) -> dict:
        """The session, or a sentence.

        Returns:
            dict: As ``get``.

        Raises:
            ValueError: When nothing is being cooked.
        """
        s = self.get()
        if s is None:
            raise ValueError("Nothing is on the stove. Say \"let's cook dal tadka\"")
        return s

    def start(self, r: dict, serves: float, tv: bool = False) -> dict:
        """Begin a dish.

        Args:
            r (dict): The recipe.
            serves (float): For how many.
            tv (bool): Whether the TV follows along. Defaults to ``False``.

        Returns:
            dict: The session.
        """
        self.clear()
        self.e.store.add("cooking", r["title"], recipe=r, serves=serves, at=-1, tv=tv, started=time.time())
        _now["at"] = time.time()
        return self.need()

    def clear(self) -> None:
        """End it."""
        for s in self.e.store.all("cooking"):
            self.e.store.drop(s["id"])
        _now.clear()

    def go(self, to: int) -> str:
        """Open a step.

        Args:
            to (int): Its place from 0; -1 is the ingredients.

        Returns:
            str: What to say.
        """
        s = self.need()
        steps = s["recipe"]["steps"]
        at = max(-1, min(to, len(steps) - 1))
        self.e.store.change(s["id"], at=at)
        _now["at"] = time.time()
        s["at"] = at
        words = self.words(s) if to < len(steps) else f"That was the last step. {self.words(s)}"
        if s["tv"]:
            self.e.screen(words, s["name"])
        return words

    def words(self, s: dict) -> str:
        """The open step in words.

        Args:
            s (dict): The session.

        Returns:
            str: The step with the amounts it needs.
        """
        r, steps = s["recipe"], s["recipe"]["steps"]
        if s["at"] < 0:
            return f"Get ready: {listed([x['said'] for x in recipes.rows(r, s['serves'])])}. Say \"next\" when you have everything."
        step = steps[s["at"]]
        out = f"Step {s['at'] + 1} of {len(steps)}: {step}"
        use = self.used(s, step)
        if use:
            out += f"\nYou need {listed(use)}."
        t = recipes.times(step)
        if t:
            out += f"\nSay \"start the timer\" for {t[0][0]}."
        if s["at"] == len(steps) - 1:
            out += "\nThis is the last step. Say \"I'm done cooking\" when it's ready."
        return out

    def used(self, s: dict, step: str) -> list[str]:
        """The amounts of what a step mentions.

        Args:
            s (dict): The session.
            step (str): Its text.

        Returns:
            list[str]: Such as "2 tbsp ghee".
        """
        low, out = step.lower(), []
        steps = s["recipe"]["steps"]
        before = " ".join(steps[:steps.index(step)]).lower() if step in steps else ""   # what is in the pot already isn't needed again
        for x in recipes.rows(s["recipe"], s["serves"]):
            f = foods.FOODS.get(x["food"])
            bare = re.sub(r",.*", "", x["name"].lower()).strip()
            names = {bare, *( [f.name, *f.also] if f else [])}
            last = bare.split()[-1] if bare else ""
            words = [n for n in (*names, last if len(last) > 3 and last not in ("powder", "leaves", "seeds", "paste", "water") else "") if n]
            if x["amount"] is not None and any(re.search(rf"\b{re.escape(n)}(?:s|es)?\b", low) for n in words) and not any(re.search(rf"\b{re.escape(n)}(?:s|es)?\b", before) for n in words):
                out.append(x["said"].split(",")[0])
        return out[:8]

    def ask(self, what: str) -> str:
        """How much of something.

        Args:
            what (str): The ingredient.

        Returns:
            str: The amount.

        Raises:
            ValueError: When the dish has none of it.
        """
        s = self.need()
        f, low = foods.food(what), what.lower().strip()
        got = [x["said"] for x in recipes.rows(s["recipe"], s["serves"]) if (f and x["food"] == f.name) or re.search(rf"\b{re.escape(low.rstrip('s'))}", x["name"].lower())]
        if not got:
            raise ValueError(f"{s['name']} has no {what} in it")
        return f"{listed(got)}, for {plural(round(s['serves']), 'person', 'people')}."
