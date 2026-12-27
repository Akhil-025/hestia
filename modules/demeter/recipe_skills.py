"""
modules/demeter/recipe_skills.py

Finding, showing, saving and inventing recipes, and what can be cooked with what is there. Every suggestion has been to Apollo.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from core import foods
from core.request_origin import is_guest
from core.skills import Skills, confirm, listed, plural
from modules.demeter import recipes
from modules.demeter.pantry_skills import split

logger = logging.getLogger(__name__)
SKILLS = Skills("demeter")
_FOR = r"(?: for (?P<n>\d+|one|two|three|four|five|six|eight|ten)(?: people| persons?| servings?)?)?"


def people(de: Any, m: dict) -> float:
    """For how many.

    Args:
        de (Any): Demeter.
        m (dict): ``n``. Optional.

    Returns:
        float: The number, between 1 and 60.
    """
    n = foods.number(m["n"]) if m.get("n") else None
    return max(1.0, min(60.0, float(n or de.prefs()["people"])))


def refuse(de: Any, r: dict, a: Optional[dict]) -> None:
    """Stop at a dish that holds something you're allergic to.

    Args:
        de (Any): Demeter.
        r (dict): The recipe.
        a (Optional[dict]): Apollo's findings.

    Raises:
        ValueError: When there is such a thing in it.
    """
    if a and a["blocked"]:
        if is_guest():
            raise ValueError(f"{r['title']} doesn't suit everybody in this home. Choose another dish")
        bare = foods.food(a["blocked"])
        swap = _swap(bare.name if bare else a["blocked"], a["allergies"], de.prefs())
        raise ValueError(f"I won't start {r['title']}: it holds {a['blocked']}, and Apollo's file says you can't have {listed(a['allergies'])}." + (f" Instead of it you could use {swap}; save your own version of the recipe with that" if swap else " Choose another dish"))


def _swap(name: str, avoid: list[str], prefs: dict) -> str:
    """A safe replacement.

    Args:
        name (str): The ingredient.
        avoid (list[str]): Allergies.
        prefs (dict): Your preferences.

    Returns:
        str: The first that fits, or "".
    """
    from modules.demeter.kitchen_skills import swaps
    got = swaps(name, avoid, prefs)
    return got[0] if got else ""


def show(de: Any, r: dict, n: float, a: Optional[dict]) -> str:
    """A whole recipe in words.

    Args:
        de (Any): Demeter.
        r (dict): The recipe.
        n (float): For how many.
        a (Optional[dict]): Apollo's findings.

    Returns:
        str: The text.
    """
    miss = de.missing(r, n) if de.store.all("pantry") else []
    where = {"mealdb": "From TheMealDB, so I haven't tried it.", "idea": "Made up by the language model; nobody has cooked it yet."}.get(r.get("from") or r["source"], "")
    out = [f"{r['title']}, for {plural(round(n), 'person', 'people')}, about {recipes.minutes_of(r)} minutes. {where}".strip()]
    out.append(de.health(a) or "")
    out.append("Ingredients:\n" + "\n".join(f"- {x['said']}" for x in recipes.rows(r, n)))
    out.append("Method:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(r["steps"], 1)))
    if r.get("guess"):
        out.append("The source doesn't say how many it serves; I took four.")
    if miss:
        out.append(f"Not in your pantry: {listed([x['food'] or x['name'] for x in miss][:12])}.")
    if r.get("note"):
        out.append(f"Your note: {r['note']}")
    if r.get("url") or r.get("video"):
        out.append(" ".join(x for x in (r.get("url"), r.get("video")) if x))
    if not (a and a["blocked"]):
        out.append(f"Say \"let's cook {r['title'].lower()}\" and I'll take you through it.")
    return "\n\n".join(x for x in out if x)


def _dish(m: dict) -> bool:
    """Whether a loose question is about a dish that is known here.

    Args:
        m (dict): ``d``.

    Returns:
        bool: True if so.
    """
    return "d" not in m or recipes.best(m["d"], recipes.basics()) is not None


@SKILLS.add("demeter_recipe_show", rf"(?:show |give |read |tell )?(?:me )?(?:the |a |my )?recipe (?:for|of) (?!my |this)(?P<w>.+?){_FOR}", rf"(?:show|open|read)(?: me)? (?:the |my )?(?P<w2>.+?) recipe{_FOR.replace('?P<n>', '?P<n2>')}", rf"how (?:do|can|to|should) (?:i |you |we )?(?:make|cook|prepare) (?:a |an |some |the )?(?P<d>.+?){_FOR.replace('?P<n>', '?P<n3>')}", check=_dish)
def recipe_show(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """A recipe with amounts for your number of people, its nutrients, and what Apollo says.

    Say, for example: "recipe for dal tadka for 4".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dish, ``n`` for how many.

    Returns:
        tuple[str, dict]: A recipe with amounts for your number of people, its nutrients, and what
            Apollo says.

    Raises:
        ValueError: When it can't be found.
    """
    r = de.find(m.get("w") or m.get("w2") or m.get("d") or "")
    n = people(de, {"n": m.get("n") or m.get("n2") or m.get("n3")})
    a = de.apollo(r)
    de.store.put("seen", "last", recipe=r)
    return show(de, r, n, a), {"title": r["title"], "serves": n, "source": r["source"], "serving": (a or {}).get("serving"), "blocked": (a or {}).get("blocked", "")}


@SKILLS.add("demeter_recipe_find", r"(?:find|search|look for|show|give|suggest)(?: me)? (?:some |a few |an? )?(?:(?P<tag>quick|easy|light|healthy|breakfast|lunch|dinner|snack|side|vegan|vegetarian|high[- ]protein|protein|one[- ]pot|indian|italian|chinese|jain|gluten[- ]free) )?recipes?(?: (?:with|using|for|from|of) (?P<w>.+))?", r"(?P<tag2>quick|easy|light|healthy|breakfast|lunch|dinner|snack|vegan|vegetarian|high[- ]protein|one[- ]pot|jain|gluten[- ]free) recipes", r"(?:what|which) (?:dishes|recipes) (?:have|use|are there with|can i make with) (?P<w2>.+)")
def recipe_find(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Recipes with an ingredient or of a kind, without anything you can't eat.

    Say, for example: "find a recipe with spinach".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` ingredients or a dish, ``tag`` the kind.

    Returns:
        tuple[str, dict]: The list.

    Raises:
        ValueError: When nothing fits.
    """
    w, tag = (m.get("w") or m.get("w2") or "").strip(), (m.get("tag") or m.get("tag2") or "").lower().replace("-", " ").replace("one pot", "onepot").replace("high protein", "protein")
    pool = de.known()
    diet = next((d for d, (_, rx) in recipes.DIETS.items() if tag and re.fullmatch(rx, tag)), "")
    if diet:
        pool = [r for r in pool if not recipes.against(r, {"diets": [diet]})]
    elif tag and tag != "indian":
        pool = [r for r in pool if tag in r["tags"] or tag in ("easy", "quick") and recipes.minutes_of(r) <= 25 or tag == "healthy" and "light" in r["tags"]]
    want = [foods.food(t) for t in split(w)]
    known = [f.name for f in want if f]
    hits = [r for r in pool if known and all(any(x["food"] == k for x in recipes.rows(r)) for k in known) or not w or not known and w.lower() in r["title"].lower() or w.lower() in " ".join(r["tags"])]
    ok, why = de.allowed(hits)
    names = [r["title"] for r, _ in ok]
    lines = [f"{r['title']}, {recipes.minutes_of(r)} min" + (f", {a['serving']['kcal']:.0f} kcal, {a['serving']['protein']:.0f} g protein" if a and not is_guest() else "") + (f", you gave it {r['rating']}/5" if r.get("rating") else "") for r, a in ok[:12]]
    names = names[:12]
    if w and len(names) < 6 and not tag:
        try:
            more = recipes.mealdb_with(known[0]) if known else [r["title"] for r in recipes.mealdb(w)]
            more = [t for t in more if t not in names and not recipes.against({"items": [], "title": t, "source": "mealdb"}, de.prefs())][:10 - len(names)]
            names += more
            lines += [f"{t} (TheMealDB; I check what is in it when you open it)" for t in more]
        except ValueError as exc:
            logger.info("TheMealDB: %s", exc)
    if not lines:
        raise ValueError(f"I found nothing with {w or tag} that suits you" + (f" (I leave out {listed(why)})" if why and not is_guest() else ""))
    de.remember(names)
    return "\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1)) + (f"\nLeft out because of your allergies: dishes with {listed(why)}." if why and not is_guest() else "") + "\nSay \"recipe for number 1\" to open one.", {"recipes": names}


@SKILLS.add("demeter_recipe_save", r"(?:save|keep|import|add|get)(?: me)? (?:the |this |a )?recipe (?:from|at|of) (?P<u>\S+\.\S+)", r"(?:save|keep|add) (?:this|the|my|a)(?: new)? recipe\s*:?\s*(?P<t>.+)", r"(?:save|keep) (?:that|this|the last) recipe(?P<last>)", check=lambda m: "t" not in m or "\n" in m["t"])
def recipe_save(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a recipe: from a web page, from pasted text, or the one just shown.

    Say, for example: "save the recipe from https://example.com/butter-chicken".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``u`` an address, ``t`` the text.

    Returns:
        tuple[str, dict]: What was kept.

    Raises:
        ValueError: When there is no recipe in it.
    """
    if m.get("u"):
        got = de.queries.ask("prometheus", "recipe_page", {"url": m["u"].rstrip(".,)")}, default=None)
        if not isinstance(got, dict):
            raise ValueError("Prometheus can't open pages right now. Paste the recipe instead")
        if got.get("problem"):
            raise ValueError(got["problem"])
        r = {**got, "tags": [], "source": "mine"}
    elif re.search(r"(?:that|this|the last) recipe\s*$", text, re.I) and "\n" not in text:
        r = (de.store.one("seen", "last") or {}).get("recipe")
        if not r:
            raise ValueError("Open a recipe first, then say \"save that recipe\"")
    else:
        body = m.get("t") or (re.split(r"recipe\s*:?", text, maxsplit=1, flags=re.I) + [""])[1]
        r = recipes.from_text(body)
    r = {k: v for k, v in r.items() if k not in ("id", "rating", "note")}
    have = de.store.all("recipe", r["title"])
    de.store.put("recipe", r["title"], recipe=r)
    return f"{'Replaced' if have else 'Saved'}: {r['title']}, {plural(len(r['items']), 'ingredient')}, {plural(len(r['steps']), 'step')}, for {r['serves']}.\n{de.health(de.apollo(r))}".strip(), {"title": r["title"]}


@SKILLS.add("demeter_recipe_list", r"(?:(?:show|list|open|what are)(?: me)? )?(?:all )?my(?: saved| own)? recipes", r"(?:what|which) (?:recipes|dishes) (?:do you|can you) (?:know|have|make)(?: offline)?")
def recipe_list(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your recipes and the built-in ones.

    Say, for example: "show my recipes".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The names.
    """
    own, all_ = de.mine(), de.known()
    star = lambda r: f" ({r['rating']}/5)" if r.get("rating") else ""                 # noqa: E731
    out = (f"Yours: {listed([r['title'] + star(r) for r in own])}.\n" if own else "") + f"Always there, without the internet: {listed([r['title'] + star(r) for r in all_ if r['source'] == 'basic'])}."
    return out + "\nI also look in TheMealDB, and I can save a recipe from any page: \"save the recipe from\" and its address.", {"mine": [r["title"] for r in own], "count": len(all_)}


@SKILLS.add("demeter_recipe_rate", r"(?:rate|give) (?:the )?(?:recipe )?(?P<w>.+?) (?P<s>[1-5])(?: out of 5| of 5|/5| stars?)(?:\s*[:,;-]\s*(?P<c>.+))?", r"(?:note|remember) (?:for|about|on) (?:the )?(?:recipe )?(?P<w2>.+?) recipe\s*:?\s*(?P<c2>.+)")
def recipe_rate(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Stars and a note for a recipe; meal plans prefer what you liked.

    Say, for example: "rate dal tadka 5 stars: less salt".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dish, ``s`` stars, ``c`` a note.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    r = de.find(m.get("w") or m["w2"], online=False)
    new = {**({"rating": int(m["s"])} if m.get("s") else {}), **({"note": c} if (c := m.get("c") or m.get("c2")) else {})}
    if r["source"] == "mine" and r.get("id"):
        de.store.change(r["id"], **new)
    else:
        de.store.put("verdict", r["title"], **new)
    return f"Noted for {r['title']}: " + listed([x for x in (f"{m['s']} of 5" if m.get("s") else "", f"\"{new['note']}\"" if "note" in new else "") if x]) + ("." if not m.get("s") or int(m["s"]) > 2 else ". I'll leave it out of meal plans."), {"title": r["title"], **new}


@SKILLS.add("demeter_recipe_delete", r"(?:delete|remove|forget) (?:the |my )?(?P<w>.+?) recipe", r"(?:delete|remove|forget) (?:the |my )?recipe (?:for|of) (?P<w2>.+)")
def recipe_delete(de: Any, text: str, m: dict) -> Any:
    """Delete one of your recipes, after a yes.

    Say, for example: "delete my lemon pasta recipe".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dish.

    Returns:
        Any: A question, then what was deleted.

    Raises:
        ValueError: When you have none of that name.
    """
    r = recipes.best(m.get("w") or m.get("w2") or "", de.mine())
    if r is None:
        raise ValueError(f"You have saved no recipe called {m.get('w') or m.get('w2')}. The built-in ones stay")
    if not m.get("sure"):
        return confirm("demeter_recipe_delete", {"w": r["title"]}, f"That deletes your recipe {r['title']} for good.", f"delete the recipe {r['title']}")
    de.store.drop(r["id"])
    return f"{r['title']} is deleted.", {"title": r["title"]}


@SKILLS.add("demeter_what_to_cook", r"what (?:can|could|should|shall) (?:i|we) (?:cook|make|eat|have)(?: (?:for (?P<slot>breakfast|lunch|dinner|supper)))?(?: (?:tonight|today|now))?(?: (?:with|using|from) (?P<w>.+?))?(?: in (?:under )?(?P<t>\d+) min(?:ute)?s?)?", r"(?:i have|i've got|there(?:'s| is| are)) (?P<w2>.+?)[,.;:]? what (?:can|could|should) i (?:cook|make)(?: with (?:it|that|them))?", r"(?:i'm|i am) hungry[,. ]+what (?:can|should) i (?:cook|make|eat)(?P<h>)", r"suggest (?:something|a dish|a meal) (?:to cook )?(?:with|using|from) (?P<w3>.+)", r"(?:let's )?(?:cook|make)(?: me| us)? (?:something|anything)(?: (?:nice|good|quick|tasty|healthy|light|to eat|else))*(?: (?:with|from|using) (?P<w4>.+))?")
def what_to_cook(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Dishes for what is there, what runs out first on top, checked by Apollo.

    Say, for example: "what can I cook for dinner".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` ingredients, ``slot`` the meal, ``t`` the most minutes.

    Returns:
        tuple[str, dict]: The suggestions.

    Raises:
        ValueError: When nothing fits.
    """
    w = re.sub(r"^(?:only|just) ", "", (m.get("w") or m.get("w2") or m.get("w3") or m.get("w4") or "").strip())
    if re.fullmatch(r"(?:what(?:'s| is| i have)?(?: there)?(?: in)?(?: my| the)? ?(?:pantry|fridge|kitchen|have|got)?(?: at home)?|(?:my |the )?(?:pantry|fridge|kitchen))", w, re.I):
        w = ""
    given = {f.name for t in split(w) if (f := foods.food(t))}
    slot = {"supper": "dinner"}.get((m.get("slot") or "").lower(), (m.get("slot") or "").lower())
    slot = slot or ("" if w else "breakfast" if de.clock().hour < 11 else "lunch" if de.clock().hour < 16 else "dinner")
    hungry = {r["food"] for r in de.soon(3) if r["left"] >= 0 and r.get("food")}
    stock = {r["food"] for r in de.pantry() if r.get("food")}
    basic = {f.name for f in foods.FOODS.values() if f.shelf in ("spices", "oils")} | {"water", "sugar"}
    pool = [r for r in de.known() if recipes.fits(r, de.prefs(), slot) and (not m.get("t") or recipes.minutes_of(r) <= int(m["t"])) and "drink" not in r["tags"] and (r.get("rating") or 3) > 2]
    small = {"garlic", "ginger", "ginger garlic paste", "green chilli", "coriander leaves", "curry leaves", "lemon", "cream"}
    if given:
        pool = [r for r in pool if given & {x["food"] for x in recipes.rows(r)}]
    else:
        pool = [r for r in pool if {"main", "breakfast"} & set(r["tags"]) or not r["tags"]]
    ok, why = de.allowed(pool)
    ranked = []
    for r, a in ok:
        need = {x["food"] or x["name"] for x in recipes.rows(r)} - basic
        miss = sorted(x for x in need - given if not (de.have(x) if x in foods.FOODS else x in stock))
        score = 3 * len(need & given) + 2 * len(need & hungry) - (sum(0.3 if x in small else 1.2 for x in miss) + 3 * (recipes.main_of(r) in miss) if stock or given else 0) - 1.5 * len((a or {}).get("cautions") or []) + ((r.get("rating") or 3) - 3) + ("main" in r["tags"])
        ranked.append((score, r, a, miss, sorted(need & hungry)))
    ranked.sort(key=lambda x: -x[0])
    if not ranked:
        raise ValueError(f"I know nothing that fits {w or slot or 'that'}" + (f" without {listed(why)}" if why and not is_guest() else "") + ". Say \"invent a dish with\" and what you have")
    out = []
    for i, (_, r, a, miss, use) in enumerate(ranked[:5], 1):
        line = f"{i}. {r['title']}, {recipes.minutes_of(r)} min" + (f", {a['serving']['kcal']:.0f} kcal and {a['serving']['protein']:.0f} g protein a serving" if a and not is_guest() else "") + "."
        line += f" Uses up your {listed(use)}." if use else ""
        line += (" You have everything." if not miss else f" Missing: {listed(miss[:6])}{' and more' if len(miss) > 6 else ''}.") if stock or given else ""
        warn = [c for c in (a or {}).get("cautions") or []]
        out.append(line + (f" Apollo: {warn[0]}." if warn and not is_guest() else ""))
    de.remember([r["title"] for _, r, *_ in ranked[:5]])
    if ok and ok[0][1] is None:
        out.append(de.health(None))
    if why and not is_guest():
        out.append(f"I left out dishes with {listed(why)}, because of your allergies.")
    if not stock and not given:
        out.append("Tell me what you have (\"add rice, eggs and spinach to my pantry\") and I'll choose by that.")
    return "\n".join(out) + "\nSay \"cook number 1\".", {"recipes": [r["title"] for _, r, *_ in ranked[:5]]}


_IDEA = """You are a careful home cook. Invent one dish{style} for {n} people. Use mainly: {have}. Basic spices, oil, salt and water are there too.
{rules}Answer only with JSON: {{"title": "...", "minutes": 30, "items": ["200 g rice", "1 tsp salt"], "steps": ["..."]}}
Every item begins with an amount in g, ml, tsp, tbsp, cup or a count. 5 to 9 steps with times. Meat and fish are cooked right through."""


@SKILLS.add("demeter_recipe_invent", r"(?:invent|create|make up|dream up|come up with)(?: me)? (?:a |an |some )?(?:new )?(?P<style>[\w -]*?)\s?(?:dish|recipe|meal)(?: (?:with|using|from|out of) (?P<w>.+))?")
def recipe_invent(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """A new dish from what you have, made up by the local language model and checked before you see it.

    Say, for example: "invent a dish with paneer and spinach".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the ingredients, ``style`` the kind.

    Returns:
        tuple[str, dict]: A new dish from what you have, made up by the local language model and
            checked before you see it.

    Raises:
        ValueError: Without a language model, without ingredients, or when what it makes up doesn't pass.
    """
    if de.llm is None:
        raise ValueError("Inventing needs the local language model, and that isn't running. Start Ollama, or ask \"what can I cook\"")
    have = split(m.get("w") or "") or [r["name"] for r in de.pantry()][:14]
    if not have:
        raise ValueError("Tell me with what: \"invent a dish with paneer, spinach and rice\"")
    p, about = de.prefs(), de.apollo()
    avoid = (about or {}).get("allergies") or []
    rules = "".join(f"{x}\n" for x in (f"Never use, not even a little: {', '.join(avoid)}." if avoid else "", f"It must be {' and '.join(p['diets'])}." if p["diets"] else "", f"Leave out {', '.join(p['dislikes'])}." if p["dislikes"] else "") if x)
    ask = _IDEA.format(style=f" ({m['style'].strip()})" if (m.get("style") or "").strip() else "", n=p["people"], have=", ".join(have), rules=rules)
    problem = "it gave me nothing usable"
    for _ in range(2):
        try:
            raw = str(de.llm.generate(ask, fmt="json", options={"temperature": 0.7, "num_ctx": 4096}) or "")
        except TypeError:                                         # a client without those options
            raw = str(de.llm.generate(ask) or "")
        except Exception as exc:
            logger.info("The language model didn't answer.", exc_info=True)
            raise ValueError("The language model doesn't answer. Is Ollama running?") from exc
        r = _checked(raw, p["people"])
        if r is None:
            continue
        bad = recipes.against(r, p)
        a = de.apollo(r)
        if bad or a and a["blocked"]:
            problem = f"it put {bad or (a or {}).get('blocked')} in, which you don't eat"
            ask += f"\nNot allowed: {bad or (a or {}).get('blocked')}."
            continue
        de.store.put("idea", r["title"], recipe=r)
        de.store.put("seen", "last", recipe=r)
        return show(de, r, p["people"], a) + "\nIf you like it, say \"save that recipe\".", {"title": r["title"], "source": "idea"}
    raise ValueError(f"I had the language model try twice, but {problem}. Ask \"what can I cook with {listed(have[:3])}\" for dishes that are proven")


def _checked(raw: str, n: int) -> Optional[dict]:
    """Read what the language model made up, and refuse what can't be right.

    Args:
        raw (str): Its answer.
        n (int): For how many it was asked.

    Returns:
        Optional[dict]: The recipe, or None.
    """
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m[0]) if m else {}
        items, steps = [str(x).strip() for x in d.get("items") or [] if str(x).strip()], [str(x).strip() for x in d.get("steps") or [] if str(x).strip()]
        title, mins = " ".join(str(d.get("title") or "").split())[:80], int(float(d.get("minutes") or 0))
    except (ValueError, TypeError, AttributeError):
        return None
    if not title or not 3 <= len(items) <= 30 or not 3 <= len(steps) <= 20 or not 0 <= mins <= 600:
        return None
    r = {"title": title, "serves": n, "minutes": mins, "tags": ["main"], "items": items, "steps": [re.sub(r"^\d+[.)]\s*", "", s) for s in steps], "source": "idea"}
    got = recipes.rows(r)
    per = foods.nutrients(got)
    if sum(bool(x["food"]) for x in got) < 0.6 * len(got) or per["sodium"] / n > 3500 or per["kcal"] / n > 2500:
        return None
    names = {x["food"] for x in got}
    kinds = {k for x in names if x for k in foods.FOODS[x].kinds}
    if "m" in kinds or "s" in kinds:
        r["steps"].append(f"Check that the thickest piece is cooked through: {'74' if 'm' in kinds else '63'} °C inside, with no raw spot.")
    if "rajma" in names:
        r["steps"].insert(0, "Raw kidney beans are poisonous: soak them for 8 hours, throw the water away and boil them hard for 10 minutes before anything else.")
    return r
