"""
modules/demeter/engine.py

Demeter runs the kitchen: what is in the pantry, what to cook with it, how to cook it step by step with your hands in the
dough, what to buy, what to eat this week, and whether something is still safe to eat.

* Apollo is asked before a dish is suggested, planned or cooked: allergies rule a dish out, conditions and medicines add a
  caution, and nutrients are compared with your own goal. Demeter keeps no health data herself.
* If Apollo can't be asked, she says so instead of calling a dish safe.
* Recipes from the internet and from the language model go through the same check, and say where they come from.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
import re
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from core import foods
from core.book import Book, book
from core.request_origin import is_guest
from core.skills import listed, plural
from core.timers import TimerBoard
from modules.base import BaseModule
from modules.demeter import recipes
from modules.demeter.cook import Stove

logger = logging.getLogger(__name__)
#: What does the job as well as what a recipe names.
_AS_GOOD = {"basmati rice": ("basmati rice", "rice"), "ginger garlic paste": ("ginger garlic paste", "garlic"), "chopped tomatoes": ("chopped tomatoes", "tomato"), "black chana": ("black chana", "chickpeas")}
_AHEAD = 2                                                        # days before something runs out that you hear of it


class DemeterEngine(BaseModule):
    """The kitchen module."""
    SKILLS = "modules.demeter.skills"

    name = "demeter"
    QUERIES = {"pantry_availability": "query_pantry_availability", "dinner_today": "query_dinner_today"}
    _INTENTS: frozenset = frozenset()

    def __init__(self, config: Optional[dict] = None, store: Optional[Book] = None, llm: Any = None, clock: Callable[[], datetime] = datetime.now, arm: bool = True) -> None:
        """Create the module.

        Args:
            config (Optional[dict]): The ``demeter`` settings. Optional.
            store (Optional[Book]): Its records; ``data/demeter/book.db`` when omitted. Optional.
            llm (Any): The local language model, for inventing dishes. Optional.
            clock (Callable[[], datetime]): The time; for tests. Defaults to ``datetime.now``.
            arm (bool): Whether timers ring by themselves. Defaults to ``True``.
        """
        self.config = dict(config or {})
        self.store = store or book("demeter")
        self.llm, self.clock = llm, clock
        self.devices: Any = None                                  # the device hub, set by main
        self.timers = TimerBoard(Path(self.store.path).parent / "timers.json", self._ring, arm=arm)
        self.stove = Stove(self)
        self.lock = threading.RLock()

    def can_handle(self, intent: str) -> bool:
        """Whether this module has an intent besides its skills.

        Args:
            intent (str): The name.

        Returns:
            bool: Always False; everything is a skill.
        """
        return False

    def query_pantry_availability(self, params: dict) -> dict:
        """Which wanted ingredients are in stock and which are missing.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        wanted = [str(x).strip() for x in params.get("ingredients") or [] if str(x).strip()]
        if not wanted:
            return answer(UNKNOWN, "No ingredients were given")
        have = [name for name in wanted if self.have("", name)]
        return answer(in_stock=have, missing=[n for n in wanted if n not in have], amounts_checked=False)

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer an intent that isn't a skill.

        Args:
            intent (str): The name.
            entities (dict): Unused.
            context (dict): Unused.

        Returns:
            dict: A clarification.
        """
        return {"response": "I don't know that about the kitchen yet.", "data": {}, "confidence": 0.2}

    def get_context(self) -> dict:
        """What the language model may know.

        Returns:
            dict: The dish on the stove, and today's plan.
        """
        s = self.stove.get()
        return {**({"cooking": s["name"], "step": s["at"] + 1} if s else {}), **({"dinner_today": d} if (d := self.query_dinner_today({})) else {})}

    # -- time, screens, sound ---------------------------------------------------------------------------------------

    def today(self) -> date:
        """The day.

        Returns:
            date: The day.
        """
        return self.clock().date()

    def _ring(self, text: str) -> None:
        """A timer is over.

        Args:
            text (str): What the timer says.
        """
        self.events.publish("alert.raised", {"text": text, "urgency": "urgent", "kind": "kitchen_timer"})
        self.screen(text, "", "alert")

    def screen(self, text: str, title: str = "", kind: str = "card") -> int:
        """Put something on the TV, if one is on.

        Args:
            text (str): The text.
            title (str): A heading. Defaults to ``''``.
            kind (str): ``card`` or ``alert``. Defaults to ``'card'``.

        Returns:
            int: How many TVs show it.
        """
        if self.devices is None:
            return 0
        try:
            return int(self.devices.show(text, kind=kind, title=title, seconds=90 if kind == "alert" else 3600))
        except Exception:
            logger.warning("The TV couldn't be reached.", exc_info=True)
            return 0

    # -- what you like, and Apollo ----------------------------------------------------------------------------------

    def prefs(self) -> dict:
        """Your way of eating.

        Returns:
            dict: ``diets``, ``dislikes`` and ``people``.
        """
        got = self.store.one("prefs", "mine") or {}
        c = self.config
        diets = got.get("diets", c.get("diets") or [])
        if not got and not diets:                                 # you may have told Hestia, not Demeter
            said = [x for x in self.queries.ask("mnemosyne", "diet", {}, default=None) or [] if not re.search(r"\bnot\b|: ?(?:no|none|false)\b", x, re.I)]
            diets = next(([d] for d, (_, rx) in recipes.DIETS.items() for x in said if re.search(rf"\b(?:{rx})\b", x, re.I)), [])
        return {"diets": list(diets), "dislikes": list(got.get("dislikes", c.get("dislikes") or [])), "people": int(got.get("people", c.get("people") or 2)), "set": bool(got)}

    def apollo(self, r: Optional[dict] = None, serves: Optional[float] = None) -> Optional[dict]:
        """Ask Apollo about a dish, or only what is known about you.

        Args:
            r (Optional[dict]): The recipe. Optional.
            serves (Optional[float]): How many it is cooked for; a serving is the same either way. Optional.

        Returns:
            Optional[dict]: His findings, or None when he can't be asked.
        """
        items = [{k: x[k] for k in ("name", "food", "grams")} for x in recipes.rows(r)] if r else []
        got = self.queries.ask("apollo", "food_check", {"items": items, "serves": r["serves"] if r else 1, "title": r["title"] if r else ""}, default=None)
        return got if isinstance(got, dict) and "blocked" in got else None

    def allowed(self, many: Iterable[dict]) -> tuple[list[tuple[dict, Optional[dict]]], list[str]]:
        """Leave out what you can't or don't eat.

        Args:
            many (Iterable[dict]): Recipes.

        Returns:
            tuple[list[tuple[dict, Optional[dict]]], list[str]]: Each recipe with Apollo's findings, and the allergies that ruled some out.
        """
        p, out, why = self.prefs(), [], []
        for r in many:
            if recipes.against(r, p):
                continue
            a = self.apollo(r)
            if a and a["blocked"]:
                why += a["allergies"]
                continue
            out.append((r, a))
        return out, sorted(set(why))

    def health(self, a: Optional[dict], short: bool = False) -> str:
        """Apollo's findings in words.

        Args:
            a (Optional[dict]): The findings.
            short (bool): Only what warns. Defaults to ``False``.

        Returns:
            str: Lines beginning with "Apollo:", or "".
        """
        if is_guest():                                            # your health is nobody else's business
            return ""
        if a is None:
            return "Apollo can't be asked right now, so I haven't checked your allergies. Read the ingredients."
        out = []
        if a["blocked"]:
            short = True
            out.append(f"Apollo: STOP. It holds {a['blocked']}, and your file says you can't have {listed(a['allergies'])}.")
        s = a["serving"]
        if not short and s["kcal"] >= 5:
            line = f"Apollo: a serving is about {s['kcal']:.0f} kcal with {s['protein']:.0f} g protein, {s['carbs']:.0f} g carbohydrate, {s['fat']:.0f} g fat and {s['fibre']:.0f} g fibre"
            line += f", not counting {listed(a['unknown'][:4])}" if a["unknown"] else ""
            out.append(line + (f". You have about {a['left']} kcal of today's goal left." if a["left"] is not None and a["left"] > 0 else "."))
        out += [f"Apollo: {c}." for c in a["cautions"]]
        if a["cautions"]:
            out.append("That goes by your medical file; your doctor or pharmacist knows your case.")
        return "\n".join(out)

    # -- recipes ----------------------------------------------------------------------------------------------------

    def mine(self) -> list[dict]:
        """Your own recipes.

        Returns:
            list[dict]: With ``id``, ``rating`` and ``note``.
        """
        return [{**r["recipe"], "id": r["id"], "rating": r.get("rating"), "note": r.get("note"), "source": "mine", "from": r["recipe"].get("source", "mine")} for r in self.store.all("recipe")]

    def known(self) -> list[dict]:
        """Every recipe that is there without the internet, yours first.

        Returns:
            list[dict]: The recipes.
        """
        own = self.mine()
        names = {r["title"].lower() for r in own}
        notes = {r["name"].lower(): r for r in self.store.all("verdict")}
        return own + [{**r, "rating": (notes.get(r["title"].lower()) or {}).get("rating"), "note": (notes.get(r["title"].lower()) or {}).get("note")} for r in recipes.basics() if r["title"].lower() not in names]

    def find(self, words: str, online: bool = True) -> dict:
        """The recipe a name means.

        Args:
            words (str): The name.
            online (bool): Whether TheMealDB may be asked. Defaults to ``True``.

        Returns:
            dict: The recipe.

        Raises:
            ValueError: When there is none.
        """
        words = re.sub(r"^(?:the|a|an|some|my|making|make|cook|cooking)\s+|\s+(?:recipe|please|today|tonight)$", "", words.strip(), flags=re.I)
        if m := re.fullmatch(r"(?:number |no\.? ?|#)?(\d{1,2})", words):
            seen = self.store.one("seen", "list")
            titles = (seen or {}).get("titles") or []
            if 0 < int(m[1]) <= len(titles):
                words = titles[int(m[1]) - 1]
        r = recipes.best(words, self.known())
        if r:
            return r
        idea = self.store.one("idea", words)
        if idea:
            return idea["recipe"]
        if online:
            try:
                got = recipes.mealdb(words) or (recipes.mealdb(words.split()[-1]) if len(words.split()) > 1 and len(words.split()[-1]) > 4 else [])
            except ValueError as exc:
                raise ValueError(f"I have no recipe called {words}, and TheMealDB doesn't answer: {exc}") from exc
            r = recipes.best(words, got) or next((x for x in got if words.lower() in x["title"].lower()), None)
            if r:
                return r
            if got:
                raise ValueError(f"I have no {words}. The nearest I found: {listed([x['title'] for x in got[:5]])}")
        raise ValueError(f"I have no recipe for {words}. Give me one with \"save the recipe from\" and its address, or say \"invent a dish with\" and what you have")

    def remember(self, titles: list[str]) -> None:
        """Keep the last list, so that "cook number 2" works.

        Args:
            titles (list[str]): The names in order.
        """
        self.store.put("seen", "list", titles=titles[:30])

    # -- pantry -----------------------------------------------------------------------------------------------------

    def pantry(self) -> list[dict]:
        """What is there.

        Returns:
            list[dict]: ``name``, ``food``, ``amount``, ``unit``, ``grams`` and ``until``, what runs out first on top.
        """
        return sorted(self.store.all("pantry"), key=lambda r: (r.get("until") or "9999", r["name"]))

    def stock(self, line: str, until: Optional[str] = None) -> dict:
        """Put something into the pantry, or more of it.

        Args:
            line (str): Such as "2 kg rice".
            until (Optional[str]): Its date; from what is usual for the food when omitted. Optional.

        Returns:
            dict: The record.
        """
        x = foods.ingredient(line)
        f = foods.FOODS.get(x["food"])
        plain = f is not None and x["name"].lower().rstrip("s") in {n.rstrip("s") for n in (f.name, *f.also)}
        name = (f.name if f and plain else x["name"]).lower()
        guess = until is None and f is not None and f.keeps < 200
        when = until or ((self.today() + timedelta(days=f.keeps)).isoformat() if f and f.keeps < 200 else None)
        old = next((r for r in self.store.all("pantry", name)), None)
        same = old and not until and (old.get("until") or "9999") >= self.today().isoformat() and old.get("unit") == x["unit"] and old.get("amount") is not None and x["amount"] is not None and (not when or when == old.get("until"))
        if same and old:
            g = None if old.get("grams") is None or x["grams"] is None else old["grams"] + x["grams"]
            self.store.change(old["id"], amount=old["amount"] + x["amount"], grams=g)
            return self.store.all("pantry", name)[-1]
        n = self.store.add("pantry", name, food=x["food"], amount=x["amount"], unit=x["unit"], grams=x["grams"], until=when, guess=guess)
        return next(r for r in self.store.all("pantry") if r["id"] == n)

    def have(self, food: str, name: str = "") -> list[dict]:
        """Pantry records of an ingredient.

        Args:
            food (str): Its known name, or "".
            name (str): Its name as written. Defaults to ``''``.

        Returns:
            list[dict]: Those that haven't run out, first to run out first.
        """
        today, low = self.today().isoformat(), name.lower().strip()
        same = _AS_GOOD.get(food, (food,))
        return [r for r in self.pantry() if (food and r.get("food") in same or low and (r["name"] == low or low in r["name"].split())) and (r.get("until") or "9999") >= today]

    def missing(self, r: dict, serves: Optional[float] = None) -> list[dict]:
        """What a dish needs that the pantry hasn't got.

        Args:
            r (dict): The recipe.
            serves (Optional[float]): For how many. Optional.

        Returns:
            list[dict]: Ingredient rows; ``short`` says how many grams are missing when some is there.
        """
        out = []
        for x in recipes.rows(r, serves):
            if x["food"] == "water":
                continue
            got = self.have(x["food"], x["name"])
            if not got:
                out.append(x)
            elif x["grams"] and all(g.get("grams") for g in got) and sum(g["grams"] for g in got) < x["grams"] * 0.9:
                out.append({**x, "short": x["grams"] - sum(g["grams"] for g in got)})
        return out

    def take(self, r: dict, serves: float) -> list[str]:
        """Take the ingredients of a cooked dish out of the pantry.

        Args:
            r (dict): The recipe.
            serves (float): For how many.

        Returns:
            list[str]: What is used up now.
        """
        gone = []
        for x in recipes.rows(r, serves):
            need = x["grams"]
            for g in self.have(x["food"], x["name"]):
                if need is None or g.get("grams") is None:
                    break                                         # "some salt": nobody weighs that
                if g["grams"] <= need * 1.02:
                    need -= g["grams"]
                    self.store.drop(g["id"])
                    gone.append(g["name"])
                else:
                    f = (g["grams"] - need) / g["grams"]
                    self.store.change(g["id"], grams=g["grams"] - need, amount=None if g.get("amount") is None else g["amount"] * f)
                    need = 0
                if need <= 0:
                    break
        return [n for n in dict.fromkeys(gone) if not self.have("", n)]

    def soon(self, days: int = 3) -> list[dict]:
        """What runs out soon.

        Args:
            days (int): How far to look. Defaults to ``3``.

        Returns:
            list[dict]: Pantry records with ``left`` in days; negative when past.
        """
        out = [{**r, "left": (date.fromisoformat(r["until"]) - self.today()).days} for r in self.pantry() if r.get("until")]
        return [r for r in out if r["left"] <= days]

    # -- plan, and what runs in the background ------------------------------------------------------------------------

    def planned(self, day: date) -> list[dict]:
        """The meals planned for a day.

        Args:
            day (date): The day it is about.

        Returns:
            list[dict]: ``slot``, ``dishes`` and ``id``, in the order of the day.
        """
        order = {"breakfast": 0, "lunch": 1, "dinner": 2}
        return sorted((r for r in self.store.all("meal", day.isoformat())), key=lambda r: order.get(r["slot"], 3))

    def query_dinner_today(self, params: dict) -> str:
        """What is planned for dinner today, for other modules.

        Args:
            params (dict): Unused.

        Returns:
            str: The dishes, or "".
        """
        return listed(next((r["dishes"] for r in self.planned(self.today()) if r["slot"] == "dinner"), []))

    def run_background_jobs(self) -> int:
        """Tell you once a day what should be eaten soon.

        Returns:
            int: How many alerts were raised.
        """
        now = self.clock()
        if now.hour < int(self.config.get("remind_hour", 17)) or self.store.one("told", now.date().isoformat()):
            return 0
        self.store.put("told", now.date().isoformat())
        for r in self.store.all("told")[:-7]:
            self.store.drop(r["id"])
        near = [r for r in self.soon(_AHEAD) if r["left"] >= 0]
        if not near:
            return 0
        self.events.publish("alert.raised", {"text": f"Eat soon: {listed([r['name'] + (' today' if r['left'] == 0 else ' tomorrow' if r['left'] == 1 else ' in ' + plural(r['left'], 'day')) for r in near[:6]])}. Ask me what you can cook with it.", "urgency": "low", "kind": "pantry"})
        return 1

    def state(self) -> dict:
        """Everything the kitchen page shows.

        Returns:
            dict: The dish on the stove, timers, shopping, the pantry and today's meals.
        """
        from modules.demeter.pantry_skills import said
        s = self.stove.get()
        out: dict = {"cooking": None, "timers": [{"id": t.id, "label": t.label, "left": round(t.left(time.time())), "paused": t.paused_left is not None} for t in self.timers.list()]}
        if s:
            r = s["recipe"]
            out["cooking"] = {"title": r["title"], "serves": s["serves"], "at": s["at"], "health": self.health(self.apollo(r)),
                              "items": [x["said"] for x in recipes.rows(r, s["serves"])],
                              "steps": [{"text": t, "need": self.stove.used(s, t), "times": [{"said": a, "seconds": b} for a, b in recipes.times(t)]} for t in r["steps"]]}
        out["shopping"] = [{"id": x["id"], "text": x["name"], "shelf": x.get("shelf") or "other"} for x in self.store.all("shopping")]
        out["pantry"] = [{"id": x["id"], "name": x["name"], "said": said(x), "left": None if not x.get("until") else (date.fromisoformat(x["until"]) - self.today()).days} for x in self.pantry()]
        out["today"] = [{"slot": x["slot"], "dishes": x["dishes"]} for x in self.planned(self.today())]
        out["recipes"] = [{"title": r["title"], "minutes": recipes.minutes_of(r), "tags": r["tags"], "mine": r["source"] == "mine"} for r in self.known() if not recipes.against(r, self.prefs())]
        return out
