"""
modules/demeter/plan_skills.py

A week of meals that suits you, the shopping for it, when to begin so that everything is ready together, and what Apollo thinks
of a dish. Also your way of eating: diet, dislikes and for how many you cook.
"""
from __future__ import annotations

import random
import re
from datetime import datetime, timedelta
from typing import Any

from core import foods
from core.request_origin import is_guest
from core.skills import Skills, day as day_of, listed, plural
from modules.demeter import recipes
from modules.demeter.pantry_skills import _want, rows_for, shopping_words, split
from modules.demeter.recipe_skills import _FOR, people, refuse

SKILLS = Skills("demeter")
_DAY = r"today|tonight|tomorrow|(?:on |this |next )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
_SLOT = r"breakfast|lunch|dinner|supper"
_GRAIN = {"rice", "basmati rice", "brown rice", "pasta", "noodles", "bread", "wheat flour", "flattened rice", "semolina", "oats", "rice noodles"}


def _choose(de: Any, slots: list[str], days: int, seed: int) -> tuple[list[list[list[dict]]], list[str]]:
    """Pick dishes for some days.

    Args:
        de (Any): Demeter.
        slots (list[str]): The meals of a day.
        days (int): How many days.
        seed (int): So that the same week gives the same plan.

    Returns:
        tuple[list[list[list[dict]]], list[str]]: For each day and meal its dishes, and the allergies that ruled some out.

    Raises:
        ValueError: When too little fits.
    """
    rnd, p = random.Random(seed), de.prefs()
    ok, why = de.allowed([r for r in de.known() if (r.get("rating") or 3) > 2 and not {"drink", "side", "bread", "snack"} & set(r["tags"]) - ({"side", "snack"} if {"main", "breakfast"} & set(r["tags"]) else set())])
    found = {r["title"]: a for r, a in ok}
    soon = {r["food"] for r in de.soon(4) if r["left"] >= 0 and r.get("food")}
    sides = [r for r, _ in de.allowed([r for r in recipes.basics() if r["title"] in ("Jeera rice", "Roti")])[0]]
    out: list[list[list[dict]]] = []
    used: dict[str, int] = {}
    last: list[str] = []
    for d in range(days):
        row = []
        for slot in slots:
            pool = [r for r, _ in ok if recipes.fits(r, p, slot)]
            if not pool:
                raise ValueError(f"I know no {slot} that suits you" + (f" without {listed(why)}" if why and not is_guest() else "") + ". Save a few recipes and ask again")

            def score(r: dict) -> float:
                """How well a dish goes here.

                Args:
                    r (dict): The recipe.

                Returns:
                    float: More is better.
                """
                a = found.get(r["title"]) or {}
                return (-4 * used.get(r["title"], 0) - 2 * (recipes.main_of(r) in last[-3:]) - 1.5 * len(a.get("cautions") or []) + (2 if d < 3 and soon & {x["food"] for x in recipes.rows(r)} else 0)
                        + ((r.get("rating") or 3) - 3) + 0.02 * min(30, (a.get("serving") or {}).get("protein", 0)) + rnd.random() * 1.5)
            r = max(pool, key=score)
            used[r["title"]] = used.get(r["title"], 0) + 1
            last.append(recipes.main_of(r))
            dishes = [r]
            if slot != "breakfast" and "indian" in r["tags"] and "main" in r["tags"] and sides and not _GRAIN & {x["food"] for x in recipes.rows(r)}:
                dishes.append(sides[(d + slots.index(slot)) % len(sides)])
            row.append(dishes)
        out.append(row)
    return out, why


@SKILLS.add("demeter_meal_plan", rf"(?:make|plan|create|give)(?: me)? (?:a |my |the |our )?(?P<k>[\w-]+ )?(?:meals?|meal plan|menu|food|dinners?|lunches)(?: plan)?(?: for (?:me |us )?)?(?:(?:the |this |next |a )?(?P<span>week|weekend|\d+ days|{_DAY}))?(?: with (?P<b>breakfast))?", r"what should (?:i|we) eat (?:this|next) week")
def meal_plan(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Plan meals for some days: varied, using up what runs out, within what you eat, and checked by Apollo.

    Say, for example: "plan my meals for the week".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``span`` how long, ``b`` with breakfast.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.
    """
    span = (m.get("span") or "week").lower()
    first = de.today() + timedelta(days=1 if de.clock().hour >= 14 else 0)
    days = 7
    if span == "weekend":
        first, days = de.today() + timedelta(days=(5 - de.today().weekday()) % 7), 2
    elif span.endswith("days"):
        days = max(1, min(14, int(span.split()[0])))
    elif span != "week":
        first, days = day_of(span, de.today()) or first, 1
    elif re.search(r"\bnext week\b", text, re.I):
        first = de.today() + timedelta(days=7 - de.today().weekday())
    slots = (["breakfast"] if m.get("b") or re.search(r"breakfast|all meals", text, re.I) else []) + (["lunch"] if not re.search(r"\bdinners?\b", text, re.I) else []) + (["dinner"] if not re.search(r"\blunches\b", text, re.I) else [])
    seeds = de.store.one("seed", "plan") or {}
    n = int(seeds.get("n", 0)) + 1
    de.store.put("seed", "plan", n=n)
    got, why = _choose(de, slots, days, first.toordinal() * 100 + n)
    lines, kcal = [], []
    for i, row in enumerate(got):
        d = first + timedelta(days=i)
        for x in de.planned(d):
            if x["slot"] in slots:
                de.store.drop(x["id"])
        total = 0.0
        for slot, dishes in zip(slots, row):
            de.store.add("meal", d.isoformat(), slot=slot, dishes=[r["title"] for r in dishes])
            total += sum(((de.apollo(r) or {}).get("serving") or {}).get("kcal", 0) for r in dishes)
        kcal.append(total)
        lines.append(f"- {d:%A}: " + "; ".join(f"{s} {' with '.join([r['title'] for r in dishes][:1] + [r['title'].lower() for r in dishes[1:]])}" for s, dishes in zip(slots, row)))
    out = [f"For {plural(de.prefs()['people'], 'person', 'people')}:", *lines]
    a = de.apollo()
    if a is None:
        out.append(de.health(None))
    elif not is_guest():
        mean = sum(kcal) / len(kcal)
        out.append(f"Apollo: these meals come to about {round(mean, -1):.0f} kcal a day for one person" + (f"; your goal for the whole day is {a['goal']:.0f}." if a["goal"] else "."))
        out += [f"Left out: everything with {listed(why)}."] if why else []
    out.append("Say \"swap Thursday's dinner\", or \"make the shopping list for the plan\".")
    return "\n".join(out), {"days": days, "slots": slots, "plan": [[[r["title"] for r in x] for x in row] for row in got]}


@SKILLS.add("demeter_meal_today", rf"what(?:'s| is| are we having| am i having)?(?: planned)? for (?P<s>{_SLOT})(?: (?P<d>{_DAY}))?", r"(?:show|what(?:'s| is))(?: me)? (?:my |the |our )?(?P<all>meal plan|menu)(?: for (?:the |this )?week)?", rf"what (?:do|are) we (?:eat|eating) (?P<d2>{_DAY})")
def meal_today(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is planned for a meal, a day or the week.

    Say, for example: "what's for dinner tomorrow".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``s`` the meal, ``d`` the day, ``all`` for the whole plan.

    Returns:
        tuple[str, dict]: The dishes.
    """
    if m.get("all"):
        lines = []
        for i in range(14):
            d = de.today() + timedelta(days=i)
            if x := de.planned(d):
                lines.append(f"- {d:%A}: " + "; ".join(f"{r['slot']} {' with '.join(r['dishes'])}" for r in x))
        return ("\n".join(lines) if lines else "Nothing is planned. Say \"plan my meals for the week\"."), {"days": len(lines)}
    d = day_of(re.sub(r"^(?:on|this|next) ", "", (m.get("d") or m.get("d2") or "today").lower()), de.today()) or de.today()
    slot = {"supper": "dinner"}.get((m.get("s") or "").lower(), (m.get("s") or "").lower())
    rows = [r for r in de.planned(d) if not slot or r["slot"] == slot]
    when = "today" if d == de.today() else f"{d:%A}"
    if not rows:
        return f"Nothing is planned for {slot or 'that day'}{' ' + when if slot else ''}. Ask \"what can I cook\", or say \"plan my meals for the week\".", {"dishes": []}
    dishes = [x for r in rows for x in r["dishes"]]
    miss = sorted({x["food"] or x["name"] for t in dishes for x in de.missing(de.find(t, online=False), de.prefs()["people"])}) if de.store.all("pantry") else []
    return "; ".join(f"{when.capitalize()}'s {r['slot']}: {' with '.join(r['dishes'])}" for r in rows) + "." + (f" Still missing: {listed(miss[:8])}." if miss else "") + f" Say \"let's cook {dishes[0].lower()}\" to begin.", {"dishes": dishes}


@SKILLS.add("demeter_meal_swap", rf"(?:swap|change|replace) (?P<d>{_DAY})(?:'s|s)? (?P<s>{_SLOT})(?: (?:for|to|with) (?P<w>.+))?", rf"(?:have|plan|put) (?P<w2>.+?) (?:for|on) (?P<d2>{_DAY})(?:'s|s)? (?P<s2>{_SLOT})", rf"(?:have|plan|put) (?P<w3>.+?) for (?P<s3>{_SLOT}) (?P<d3>{_DAY})", check=lambda m: not (w := m.get("w2") or m.get("w3")) or recipes.best(w, recipes.basics()) is not None or foods.food(w) is not None)
def meal_swap(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put another dish into the plan, one you name or another that suits you.

    Say, for example: "swap Thursday's dinner".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``d`` the day, ``s`` the meal, ``w`` the dish.

    Returns:
        tuple[str, dict]: The new meal.

    Raises:
        ValueError: When the day can't be read.
    """
    said = re.sub(r"^(?:on|this|next) ", "", (m.get("d") or m.get("d2") or m.get("d3") or "").lower())
    d = day_of(said, de.today())
    if d is None:
        raise ValueError("Which day? Say, for example, \"swap Thursday's dinner\"")
    slot = (m.get("s") or m.get("s2") or m.get("s3") or "dinner").lower().replace("supper", "dinner")
    old = [r for r in de.planned(d) if r["slot"] == slot]
    if w := m.get("w") or m.get("w2") or m.get("w3"):
        r = de.find(re.sub(r"^something (?:else|different)$", "", w) or w)
        a = de.apollo(r)
        refuse(de, r, a)
        if r["source"] in ("mealdb", "idea"):                     # the plan has to work without the internet
            de.store.put("recipe", r["title"], recipe=r)
        dishes = [r["title"]]
        no = recipes.against(r, de.prefs())
        extra = "\n".join(x for x in (f"It doesn't fit your way of eating, though: {no}." if no else "", de.health(a, short=True)) if x)
    else:
        seeds = de.store.one("seed", "plan") or {}
        n = int(seeds.get("n", 0)) + 1
        de.store.put("seed", "plan", n=n)
        was = {t for x in old for t in x["dishes"]}
        got = next((g for k in range(12) if (g := _choose(de, [slot], 1, d.toordinal() * 100 + n + 1000 * k)[0][0][0]) and g[0]["title"] not in was), None)
        if got is None:
            raise ValueError(f"I know no other {slot} that suits you. Name a dish")
        dishes, extra = [r["title"] for r in got], ""
    for x in old:
        de.store.drop(x["id"])
    de.store.add("meal", d.isoformat(), slot=slot, dishes=dishes)
    return f"{d:%A}'s {slot} is now {' with '.join(dishes)}." + (f"\n{extra}" if extra else ""), {"dishes": dishes}


@SKILLS.add("demeter_plan_shopping", r"(?:make|write|create|give me) (?:a |the |my )?(?:shopping|grocery) list (?:for|from|of) (?:the |my |this |our )?(?P<w>.+)", r"(?:what|which things) do (?:i|we) need (?:to buy )?for (?:the |my )?(?P<p>meal plan|plan|menu|week)")
def plan_shopping(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put what the plan, or some dishes, still need on the shopping list, with amounts added up and the pantry taken off.

    Say, for example: "make the shopping list for the meal plan".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` "plan", "week" or dishes.

    Returns:
        tuple[str, dict]: The list by shelf.

    Raises:
        ValueError: When nothing is planned.
    """
    w, n = (m.get("w") or m.get("p") or "").strip(), float(de.prefs()["people"])
    if re.fullmatch(r"(?:meal ?plan|plan|week|menu|week's (?:meals|food)|meals(?: (?:of|for) the week)?)", w, re.I):
        dishes = [(de.find(t, online=False), n) for i in range(14) for x in de.planned(de.today() + timedelta(days=i)) for t in x["dishes"]]
        if not dishes:
            raise ValueError("Nothing is planned yet. Say \"plan my meals for the week\"")
    else:
        k = re.search(r"\s+for (\d+)(?: people)?$", w)
        n = float(k[1]) if k else n
        dishes = [(de.find(t), n) for t in split(re.sub(r"\s+for \d+(?: people)?$", "", w))]
    lines = rows_for(de, dishes)
    for x in lines:
        _want(de, x)
    rows = de.store.all("shopping")
    return (f"For {plural(len(dishes), 'dish', 'dishes')} for {n:g}, without what you have:\n{shopping_words(rows)}" if lines else "You have everything for that."), {"added": lines}


@SKILLS.add("demeter_ready_at", r"(?:when (?:do|should) i start|what time (?:do|should) i start)(?: cooking)?(?: if)?(?: i (?:want|make|cook))? ?(?:for )?(?P<w>.+?)(?: (?:to be )?(?:ready|done|on the table))? (?:at|by) (?P<t>\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", r"(?:dinner|lunch|breakfast|food|a meal)(?: is)? at (?P<t2>\d{1,2}(?::\d{2})?\s*(?:am|pm)?)(?: with|:|,) (?P<w2>.+?)(?:[,:;.]? when (?:do|should) i start.*)?")
def ready_at(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Count back from the time you want to eat: when each dish begins, and what has to soak before.

    Say, for example: "dinner at 8 pm with dal tadka and jeera rice, when should I start".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dishes, ``t`` the time.

    Returns:
        tuple[str, dict]: The timetable.

    Raises:
        ValueError: When the time can't be read.
    """
    t = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", (m.get("t") or m.get("t2") or "").strip(), re.I)
    if not t or int(t[1]) > 23 or int(t[2] or 0) > 59:
        raise ValueError("At what time do you want to eat? Say, for example, \"dinner at 8 pm with dal tadka and jeera rice\"")
    h = int(t[1]) % 12 + (12 if (t[3] or "").lower() == "pm" else 0) if t[3] else int(t[1])
    if not t[3] and h < 12 and (re.search(r"\bdinner\b", text, re.I) or re.search(r"\blunch\b", text, re.I) and h < 5):
        h += 12
    now = de.clock().replace(second=0, microsecond=0)
    eat = datetime.combine(now.date(), datetime.min.time(), tzinfo=now.tzinfo).replace(hour=h, minute=int(t[2] or 0))
    eat = eat if eat > now else eat + timedelta(days=1)
    rows, notes = [], []
    for name in split(m.get("w") or m.get("w2") or ""):
        r = de.find(name)
        refuse(de, r, de.apollo(r))
        mins = recipes.minutes_of(r)
        rows.append([r["title"], mins])
        if s := next((x for x in [*r["items"], *r["steps"]] if re.search(r"overnight|\bsoak\w*[^.]*\bhours?", x, re.I)), ""):
            k = re.search(r"(\d+) hours?", s)
            soak = eat - timedelta(minutes=mins, hours=int(k[1]) if k else 8)
            notes.append(f"{r['title']}: begin to soak by {soak:%A %H:%M}." + (" That has passed, so choose another dish or use tinned ones." if soak < now else ""))
    rows.sort(key=lambda x: -x[1])
    lines, free = [], eat - timedelta(minutes=5)                   # five minutes to set the table
    plan = []
    for title, mins in rows:
        start = free - timedelta(minutes=mins + 5 * (len(rows) - 1))  # with several pots every one takes a little longer
        plan.append((start, title, mins))
    for start, title, mins in sorted(plan):
        lines.append(f"- {start:%H:%M} {title} ({mins} min)")
    first = min(plan)[0]
    late = f"\nThat is {plural(round((now - first).total_seconds() / 60), 'minute')} ago already; eat later, or leave out the longest one." if first < now else ""
    return f"To eat at {eat:%H:%M}, begin at {first:%H:%M}:\n" + "\n".join([*lines, *notes]) + late + ("" if late else f"\nSay \"remind me at {first:%H:%M} to start cooking\" if you want a nudge."), {"start": first.isoformat(), "eat": eat.isoformat()}


@SKILLS.add("demeter_food_prefs", r"(?:set |change |update )?my (?:food|cooking|kitchen|eating) preferences(?: (?:to|are)|:) (?P<w>.+)", r"(?:show|what are)(?: me)? my (?:food|cooking|kitchen|eating) preferences(?P<show>)", r"(?:always )?cook for (?P<n>\d+)(?: people| persons?)?(?: from now on| by default)?", r"(?:never|don't) (?:cook|suggest|use|give me)(?: me)?(?: (?:anything|dishes|recipes|food) with)? (?P<no>.+)", r"i(?:'m| am) (?:a |an )?(?P<diet>vegan|vegetarian|eggetarian|jain|pescatarian) (?:in|for) (?:the |my )?(?:kitchen|recipes|cooking|food|meals|meal plans?)", check=lambda m: "no" not in m or foods.food(m["no"]) is not None)
def food_prefs(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your diet, what you don't like, and for how many you cook. Allergies belong in Apollo's medical file.

    Say, for example: "my food preferences: vegetarian, no mushrooms, 3 people".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` a list such as "vegetarian, no mushrooms, 3 people".

    Returns:
        tuple[str, dict]: The preferences.

    Raises:
        ValueError: When nothing in it is understood.
    """
    p = de.prefs()
    diets, no, n, note = list(p["diets"]), list(p["dislikes"]), p["people"], ""
    w = m.get("w") or ""
    changed = False
    if m.get("n") or (k := re.search(r"\b(?:for )?(\d{1,2}) (?:people|persons?|of us)\b", w, re.I)):
        n, changed = max(1, min(60, int(m.get("n") or k[1]))), True                       # type: ignore[index]
    if m.get("diet") or w:
        new = [d for d, (_, rx) in recipes.DIETS.items() if re.search(rf"\b(?:{rx})\b", m.get("diet") or w, re.I)]
        if "vegan" in new or "eggetarian" in new or "jain" in new:
            new = [d for d in new if d != "vegetarian"]
        if new:
            diets, changed = new, True
        elif re.search(r"\b(?:everything|no diet|non[- ]?veg|omnivore)\b", w, re.I):
            diets, changed = [], True
    for x in [*re.findall(r"\b(?:no|without|not|never|hate|dislike) ([a-z][a-z ]*?)(?=,|;|\.|$| and |\d)", re.sub(r"no (?:onion[^,;]*garlic|gluten|dairy|diet)", "", w, flags=re.I), re.I), *(split(m["no"]) if m.get("no") else [])]:
        x = foods.food(x).name if foods.food(x) else x.strip().lower()                     # type: ignore[union-attr]
        if x and x not in no:
            no.append(x)
        changed = True
    for x in re.findall(r"\b(?:i (?:do )?(?:eat|like)|allow|again) ([a-z ]+?)(?: again)?(?=,|;|$)", w, re.I):
        f = foods.food(x)
        no, changed = [y for y in no if y != (f.name if f else x.strip().lower())], True
    if re.search(r"allerg", w, re.I):
        note = " An allergy belongs in your medical file, where Apollo watches over it: say \"add allergy to peanuts\"."
    if changed:
        de.store.put("prefs", "mine", diets=diets, dislikes=no, people=n)
    elif w:
        raise ValueError("I understand a diet (vegetarian, vegan, eggetarian, jain, gluten-free, halal, no onion and garlic), \"no mushrooms\" and \"4 people\"." + note)
    a = de.apollo()
    al = (a or {}).get("allergies") or []
    return f"I cook for {n}, {listed(diets) if diets else 'with everything'}" + (f", without {listed(no)}" if no else "") + "." + (f" From Apollo I know: no {listed(al)}." if al and not is_guest() else "") + note, {"diets": diets, "dislikes": no, "people": n}


@SKILLS.add("demeter_good_for_me", rf"(?:is|are) (?P<w>.+?) (?:good|healthy|ok(?:ay)?|safe|fine|bad) for me(?: to eat)?{_FOR}", r"(?:can|should|may) i eat (?P<w2>.+)", r"(?:nutrition|nutrients|calories|protein) (?:of|in) (?:a serving of |a portion of )?(?P<d>.+)", check=lambda m: recipes.best(m.get("d") or m.get("w") or m.get("w2") or "", recipes.basics()) is not None or "d" not in m and foods.food(m.get("w") or m.get("w2") or "") is not None)
def good_for_me(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """What Apollo says about a dish or an ingredient, for you.

    Say, for example: "is palak paneer good for me".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the dish or ingredient.

    Returns:
        tuple[str, dict]: His findings.

    Raises:
        ValueError: When Apollo can't be asked.
    """
    w = re.sub(r"^(?:the|a|an|some) ", "", m.get("w") or m.get("w2") or m.get("d") or "")
    r = recipes.best(w, de.known())
    f = foods.food(w)
    if r is None and f is None:
        r = de.find(w)
    if r is None or f and f.name == w.lower():
        g = f.each if f and f.each >= 25 else {"spices": 3, "oils": 14, "baking": 20}.get(f.shelf if f else "", 100)
        r = {"title": w, "serves": 1, "minutes": 0, "tags": [], "items": [f"{g:g} g {f.name if f else w}"], "steps": [], "source": "mine"}
    a = de.apollo(r)
    if a is None:
        raise ValueError(de.health(None))
    if is_guest():
        return "Ask the owner of this home; I only look at their health file for them.", {}
    out = [f"{r['title'][:1].upper() + r['title'][1:]}" + (f" ({r['items'][0]})" if not r["steps"] else ""), de.health(a)]
    if not a["blocked"] and not a["cautions"]:
        out.append("I have no rule from your medical file against it. How much of it, and how often, matters more than the dish itself.")
    if (p := recipes.against(r, de.prefs())) and not a["blocked"]:
        out.append(f"It doesn't fit your way of eating, though: {p}.")
    return "\n".join(x for x in out if x), {"blocked": a["blocked"], "cautions": a["cautions"], "serving": a["serving"]}

