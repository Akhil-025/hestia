"""
modules/demeter/recipes.py

Recipes: the built-in ones, your own, those of TheMealDB and those on a web page, all in one shape::

    {"title", "serves", "minutes", "tags", "items": ["200 g toor dal", ...], "steps": [...], "source", ...}

``source`` is ``basic``, ``mine``, ``mealdb`` or ``idea`` (made up by the language model and never cooked by anybody).
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Any, Optional

from core import api_hub as hub, foods
from modules.demeter.basics import BASICS

_MEALDB = "https://www.themealdb.com/api/json/v1/1/"
_MEAT = re.compile(r"\b(?:chicken|beef|mutton|lamb|pork|bacon|ham|sausages?|chorizo|turkey|duck|veal|goat|meat|mince|gelatine?|lard|salami|pancetta|prosciutto|liver|steak)\b", re.I)
_SEA = re.compile(r"\b(?:fish|prawns?|shrimps?|squid|crab|lobster|mussels?|clams?|oysters?|anchov\w+|salmon|tuna|cod|mackerel|sardines?|haddock)\b", re.I)
#: How a way of eating is named, what it leaves out (kinds of core/foods.py), and words.
DIETS: dict[str, tuple[str, str]] = {
    "vegan": ("msedh", "vegan|plant[- ]based"), "jain": ("mseorh", "jain"), "eggetarian": ("ms", "eggetarian|ovo[- ]?(?:lacto)?[- ]?vegetarian"), "vegetarian": ("mse", "vegetarian|veg|pure veg"),
    "pescatarian": ("m", "pescatarian|pescetarian"), "gluten-free": ("g", "gluten[- ]free|no gluten"), "no onion and garlic": ("o", "no onion(?:,| and| or)?(?: no)? garlic|satvik|sattvic"), "halal": ("a", "halal"), "dairy-free": ("d", "dairy[- ]free|no dairy"),
}


def _tidy(t: str) -> str:
    """A title for comparing.

    Args:
        t (str): The title.

    Returns:
        str: Lower case, letters only.
    """
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split())


@lru_cache(maxsize=1)
def basics() -> tuple[dict, ...]:
    """The built-in recipes.

    Returns:
        tuple[dict, ...]: They, in the order of the file.
    """
    out = []
    for block in re.split(r"(?m)^# ", BASICS.strip())[1:]:
        head, _, body = block.partition("\n")
        items, _, steps = body.strip().partition("\n\n")
        title, serves, mins, tags = (x.strip() for x in head.split("|"))
        out.append({"title": title, "serves": int(serves), "minutes": int(mins), "tags": tags.split(), "items": items.split("\n"), "steps": [s for s in steps.strip().split("\n") if s], "source": "basic"})
    return tuple(out)


def rows(r: dict, serves: Optional[float] = None) -> list[dict]:
    """The ingredients, read and scaled.

    Args:
        r (dict): The recipe.
        serves (Optional[float]): For how many; as written when omitted. Optional.

    Returns:
        list[dict]: As ``foods.ingredient`` gives them, plus ``said``, the line for this many.
    """
    f = (serves or r["serves"]) / max(0.5, r["serves"])
    out = []
    for line in r["items"]:
        x = foods.ingredient(line)
        if x["amount"] is not None:
            x["amount"] *= f
        if x["grams"] is not None:
            x["grams"] *= f
        name = x["name"] if x["unit"] else foods.counted(x["name"], x["amount"])
        x["said"] = line if x["amount"] is None or abs(f - 1) < 0.01 and not re.match(r"\d+\.\d", line) else f"{foods.shown(x['amount'], x['unit'])} {name}" + (f", {x['note']}" if x["note"] else "")
        out.append(x)
    return out


def from_text(text: str) -> dict:
    """Read a recipe that was pasted.

    Args:
        text (str): A title, ingredients and steps, one a line. Headings such as "Ingredients" and "Method" help but aren't needed.

    Returns:
        dict: The recipe.

    Raises:
        ValueError: When it has no ingredients or no steps.
    """
    lines = [" ".join(x.split()).strip("-*•· ") for x in text.strip().split("\n")]
    lines = [x for x in lines if x]
    if not lines:
        raise ValueError("There is no recipe in that")
    title, items, steps, serves, mins, part = "", [], [], 4, 0, ""
    for x in lines:
        if m := re.match(r"(?:serves|servings?|yield|makes|for)\s*:?\s*(\d+)(?: (?:people|persons?|servings?))?\s*$", x, re.I):
            serves = max(1, int(m[1]))
        elif m := re.match(r"(?:total |cooking |prep )?time\s*:?\s*(?:(\d+)\s*h\w*)?\s*(?:(\d+)\s*m\w*)?\s*$", x, re.I):
            mins += int(m[1] or 0) * 60 + int(m[2] or 0)
        elif re.fullmatch(r"(?:the )?ingredients?\s*:?|(?:you(?:'ll| will)? )?need\s*:?", x, re.I):
            part = "items"
        elif re.fullmatch(r"(?:method|steps?|directions?|instructions?|preparation|how to(?: make it)?)\s*:?", x, re.I):
            part = "steps"
        elif not title and not part:
            title = x.strip("# :")
        else:
            i = foods.ingredient(x)
            numbered = re.match(r"(?:step\s*)?\d{1,2}[.):]\s+", x, re.I)
            if part == "steps" or part != "items" and (numbered or len(x) > 60 or (i["amount"] is None and not i["food"]) or re.search(r"\w\.\s*$", x)):
                steps.append(re.sub(r"^(?:step\s*)?\d{1,2}[.):]\s+", "", x, flags=re.I))
            else:
                items.append(x)
    if not items or not steps:
        raise ValueError("I need a title, the ingredients and the steps, one on each line. Headings \"Ingredients\" and \"Method\" help me")
    return {"title": (title or "My recipe")[:120], "serves": serves, "minutes": mins, "tags": [], "items": items[:80], "steps": steps[:60], "source": "mine"}


def _meal(d: dict) -> dict:
    """A dish of TheMealDB in our shape.

    Args:
        d (dict): Its record.

    Returns:
        dict: The recipe.
    """
    items = [" ".join(f"{d.get(f'strMeasure{i}') or ''} {d.get(f'strIngredient{i}') or ''}".split()) for i in range(1, 21) if (d.get(f"strIngredient{i}") or "").strip()]
    text = re.sub(r"(?im)^\s*(?:step\s*)?\d+[.):]?\s*$", "", (d.get("strInstructions") or "").replace("\r", "\n"))
    steps = [re.sub(r"^(?:step\s*\d+[.:)]?|\d{1,2}[.)]|[▢•*-])\s*", "", s.strip(), flags=re.I) for s in text.split("\n") if len(s.strip()) > 3]
    if len(steps) <= 2:                                         # one block of text: two sentences make a step
        s = re.split(r"(?<=[.!])\s+(?=[A-Z])", " ".join(steps))
        steps = [" ".join(s[i:i + 2]) for i in range(0, len(s), 2)]
    # The service gives no number of servings; its dishes are mostly written for four.
    return {"title": d.get("strMeal") or "", "serves": 4, "minutes": 0, "tags": [(d.get("strCategory") or "").lower(), (d.get("strArea") or d.get("strCountry") or "").lower()], "items": items, "steps": [s for s in steps if s], "source": "mealdb", "url": d.get("strSource") or "", "video": d.get("strYoutube") or "", "guess": True}


def mealdb(words: str) -> list[dict]:
    """Dishes of TheMealDB with a word in their name.

    Args:
        words (str): The words.

    Returns:
        list[dict]: Recipes.
    """
    d = hub.get("mealdb", _MEALDB + "search.php", {"s": words}, ttl=86400) or {}
    return [_meal(x) for x in (d.get("meals") or [])[:12]]


def mealdb_with(ingredient: str) -> list[str]:
    """Names of dishes of TheMealDB with an ingredient.

    Args:
        ingredient (str): One ingredient, in English.

    Returns:
        list[str]: The names.
    """
    d = hub.get("mealdb", _MEALDB + "filter.php", {"i": ingredient.replace(" ", "_")}, ttl=86400) or {}
    return [x["strMeal"] for x in (d.get("meals") or [])[:15]]


def best(words: str, among: Any) -> Optional[dict]:
    """The recipe a name means.

    Args:
        words (str): Such as "dal tadka" or "daal tarka".
        among (Any): Recipes.

    Returns:
        Optional[dict]: The closest, or None.
    """
    w = _tidy(words)
    if not w:
        return None
    among = list(among)
    for r in among:
        if _tidy(r["title"]) == w:
            return r
    ws = set(w.split())
    inside = [r for r in among if ws <= set(_tidy(r["title"]).split())]
    if inside:
        return min(inside, key=lambda r: len(r["title"]))
    near = max(among, key=lambda r: difflib.SequenceMatcher(None, w, _tidy(r["title"])).ratio(), default=None)
    return near if near and difflib.SequenceMatcher(None, w, _tidy(near["title"])).ratio() >= 0.8 else None


def against(r: dict, prefs: dict) -> str:
    """The first ingredient that your way of eating rules out.

    Args:
        r (dict): The recipe.
        prefs (dict): ``diets`` and ``dislikes``.

    Returns:
        str: The ingredient, or "".
    """
    out = {k for d in prefs.get("diets") or [] for k in DIETS.get(d, ("",))[0]}
    halal = "halal" in (prefs.get("diets") or [])
    for line in [*r["items"], r["title"]]:
        low = re.sub(r"\((?:no|without)[^)]*\)|\bvegetarian \w+|\bvegan \w+|\begg ?plants?\b|\bmock \w+", " ", line.lower())
        f = foods.food(low) if line is not r["title"] or r["source"] != "basic" else None
        if halal and re.search(r"\b(?:pork|bacon|ham|lard|wine|beer|rum|brandy|pancetta|prosciutto|chorizo)\b", low):
            return line
        if f and set(f.kinds) & out or "m" in out and _MEAT.search(low) or "s" in out and _SEA.search(low):
            return line
        for d in prefs.get("dislikes") or []:
            known = foods.food(d)
            if known and f is known and line is not r["title"] or re.search(rf"\b{re.escape(d.lower().rstrip('s'))}(?:s|es)?\b", low):
                return line
    return ""


def fits(r: dict, prefs: dict, slot: str = "") -> bool:
    """Whether a recipe suits you and a time of day.

    Args:
        r (dict): The recipe.
        prefs (dict): Your preferences.
        slot (str): ``breakfast``, ``lunch`` or ``dinner``. Defaults to ``''``.

    Returns:
        bool: True if so.
    """
    return (not slot or slot in r["tags"] or not {"breakfast", "lunch", "dinner", "snack", "drink", "side", "bread"} & set(r["tags"]) and slot != "breakfast") and not against(r, prefs)


def main_of(r: dict) -> str:
    """The ingredient that gives a dish its character.

    Args:
        r (dict): The recipe.

    Returns:
        str: The name of its heaviest ingredient that isn't water, onion, tomato or potato.
    """
    got = [x for x in rows(r) if x["food"] and x["food"] not in ("water", "onion", "tomato", "chopped tomatoes", "potato") and x["grams"]]
    return max(got, key=lambda x: x["grams"])["food"] if got else r["title"]


def minutes_of(r: dict) -> int:
    """How long a recipe takes.

    Args:
        r (dict): The recipe.

    Returns:
        int: Minutes; an estimate from the steps when it isn't written.
    """
    return int(r.get("minutes") or 0) or int(max(15, 10 + sum(t[1] for s in r["steps"] for t in times(s)) / 60))


def times(step: str) -> list[tuple[str, float]]:
    """The times named in a step.

    Args:
        step (str): Its text.

    Returns:
        list[tuple[str, float]]: As written, and in seconds.
    """
    out = []
    from fractions import Fraction
    import unicodedata
    glyphs = "¼½¾⅓⅔⅛⅜⅝⅞"
    qty = rf"(?:\d+\s+\d+/\d+|\d+/\d+|\d*\s*[{glyphs}]|\d+(?:\.\d+)?)"
    rx = rf"(?<![\w./-])({qty})(?:\s*(?:-|–|to)\s*{qty})?\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)\b"
    for m in re.finditer(rx, step, re.I):
        token = m[1].strip()
        try:
            if token[-1] in glyphs:
                value = int(token[:-1].strip() or 0) + unicodedata.numeric(token[-1])
            else:
                value = float(sum(Fraction(v) for v in token.split()))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        seconds = value * {"s": 1, "m": 60, "h": 3600}[m[2][0].lower()]
        if 0 < seconds <= 86400:
            out.append((m[0], seconds))
    return out
