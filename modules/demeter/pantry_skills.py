"""
modules/demeter/pantry_skills.py

What is in the kitchen and what has to be bought: the pantry with dates, leftovers, and the shopping list by shelf.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Optional

from core import foods
from core.skills import Skills, confirm, day as day_of, listed, plural
from modules.demeter import recipes
from modules.demeter.kitchen_skills import live_dish

SKILLS = Skills("demeter")
_PLACE = r"(?:pantry|fridge|kitchen|freezer|larder|store ?cupboard|food stock)"
_LIST = r"(?:shopping|grocery|groceries|market|sabzi) list"
_SHELVES = ("vegetables", "fruit", "dairy", "meat and fish", "bakery", "staples", "pulses", "spices", "oils", "tins", "sauces", "dry goods", "baking", "drinks", "other")


def split(text: str) -> list[str]:
    """The things in a sentence.

    Args:
        text (str): Such as "2 kg rice, 12 eggs and milk".

    Returns:
        list[str]: One each.
    """
    parts = re.split(r"\s*(?:,|;|\n|\s&\s|\band\b)\s*", re.sub(r"\bsalt and pepper\b", "salt, black pepper", text.strip(" ."), flags=re.I))
    return [p for p in (re.sub(r"^(?:some|a few|the|more|also)\s+", "", p.strip(), flags=re.I) for p in parts) if p]


def _edible(m: dict) -> bool:
    """Whether what was bought is food, so that "I bought a car" stays with the others.

    Args:
        m (dict): ``w``.

    Returns:
        bool: True when every part names a known food.
    """
    got = split(m.get("w") or "")
    return bool(got) and all(foods.ingredient(re.sub(r"\s+(?:for|at) (?:rs\.?|₹|\d).*", "", x, flags=re.I))["food"] for x in got) and not re.search(r"\b(?:shares?|stocks?|₹|rs\.?|rupees)\b", m["w"], re.I)


def said(r: dict) -> str:
    """A pantry record in words.

    Args:
        r (dict): The record.

    Returns:
        str: "2 kg rice".
    """
    f = foods.FOODS.get(r.get("food") or "")
    n = r.get("amount") if r.get("amount") is not None and not r.get("unit") else 2 if f and 10 <= f.each < 400 and f.name != "bread" else None
    return f"{foods.shown(r.get('amount'), r.get('unit') or '')} {foods.counted(r['name'], n)}".strip()


@SKILLS.add("demeter_pantry_add", rf"(?:add|put) (?P<any>.+?) (?:to|in|into|in to) (?:my |the |our )?(?P<pl>{_PLACE})(?:,? (?:it )?(?:expires|best before|good until|use by) (?:on )?(?P<d>.+))?", r"(?:i|we)(?:'ve| have)? (?:just )?(?:bought|got|picked up) (?P<w>.+?)(?:,? (?:it )?(?:expires|best before|good until|use by) (?:on )?(?P<d2>.+))?", rf"(?:add|put) (?:the )?barcode (?P<b>\d{{8,14}}) (?:to|in|into) (?:my |the )?{_PLACE}",
            check=lambda m: "b" in m or _edible({"w": m.get("w") or m.get("any") or ""}) or "any" in m and m.get("pl", "").lower() not in ("kitchen", "freezer", "fridge"))
def pantry_add(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put food into the pantry, with the date it should be eaten by.

    Say, for example: "add 2 kg rice, 12 eggs and 1 litre milk to my pantry".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``any`` or ``w`` the things, ``d`` a date, ``b`` a barcode.

    Returns:
        tuple[str, dict]: What was noted.

    Raises:
        ValueError: When the date or the barcode can't be read.
    """
    if m.get("b") or (b := re.search(r"\bbarcode (\d{8,14})\b", text)) and not m.update({"b": b[1]}):
        from core import api_hub as hub
        d = (hub.get("openfoodfacts", f"https://world.openfoodfacts.org/api/v2/product/{m['b']}.json", {"fields": "product_name,quantity"}, ttl=86400) or {}).get("product") or {}
        if not d.get("product_name"):
            raise ValueError(f"Nobody has entered the barcode {m['b']} yet. Tell me what it is instead")
        q = re.match(r"\s*(\d+(?:\.\d+)?)\s*(kg|g|ml|l)\b", str(d.get("quantity") or ""), re.I)
        things = [f"{q[1]} {q[2].lower()} {d['product_name']}" if q else d["product_name"]]
    else:
        things = split(m.get("any") or m.get("w") or "")
    if not things:
        raise ValueError("What shall I put in the pantry? Say, for example, \"add 2 kg rice and 12 eggs to my pantry\"")
    until = None
    if when := m.get("d") or m.get("d2"):
        got = day_of(when, de.today())
        if got is None:
            raise ValueError(f"I can't read the date {when}. Write it like 20 January")
        until = got.isoformat()
    rows = [de.stock(t, until) for t in things]
    listed_ = {r["name"] for r in rows}
    for s in de.store.all("shopping"):
        if (foods.ingredient(s["name"])["food"] or s["name"].lower()) in {*listed_, *(r["food"] for r in rows)}:
            de.store.drop(s["id"])
    near = [f"{r['name']} by {date.fromisoformat(r['until']).day} {date.fromisoformat(r['until']):%B}" for r in rows if r.get("until") and (until or (date.fromisoformat(r["until"]) - de.today()).days <= 10)]
    return f"In the pantry: {listed([said(r) for r in rows])}." + (f" Eat {listed(near)}{'; that is my estimate' if until is None else ''}." if near else ""), {"added": [r["name"] for r in rows]}


@SKILLS.add("demeter_pantry_show", rf"what(?:'s| is| do (?:i|we) have)(?: there)? in(?: my| the| our)? (?:whole )?{_PLACE}", r"(?:show|open|list|check)(?: me)?(?: my| the| our)? (?:pantry|food stock|larder)(?: list| stock)?", r"(?:do (?:i|we)|have (?:i|we)) (?:have |got )?(?:any |some )?(?P<q>.+?)(?: left)?(?: at home| in the (?:kitchen|fridge|pantry))", rf"how much (?P<q2>.+?) (?:do i have|is left|is there)(?: in the {_PLACE})?", check=lambda m: not (q := m.get("q") or m.get("q2")) or foods.food(q) is not None)
def pantry_show(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is in the pantry, or whether something is there.

    Say, for example: "what's in my pantry".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``q`` one food. Optional.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = de.pantry()
    if q := m.get("q") or m.get("q2"):
        f = foods.food(q)
        got = de.have(f.name if f else "", q)
        return (f"Yes: {listed([said(r) for r in got])}." if got else f"No {q} in the pantry, as far as I've been told."), {"have": [r["name"] for r in got]}
    if not rows:
        return "The pantry is empty, as far as I know. Tell me what's there: \"add 2 kg rice, 12 eggs and 1 litre milk to my pantry\".", {"pantry": []}
    by: dict[str, list[str]] = {}
    for r in rows:
        shelf = foods.FOODS[r["food"]].shelf if r.get("food") in foods.FOODS else "other"
        left = (date.fromisoformat(r["until"]) - de.today()).days if r.get("until") else None
        by.setdefault(shelf, []).append(said(r) + ("" if left is None or left > 3 else " (past its date)" if left < 0 else " (eat today)" if left == 0 else f" ({plural(left, 'day')} left)"))
    return "\n".join(f"- {s.capitalize()}: {'; '.join(by[s])}" for s in _SHELVES if s in by), {"pantry": [r["name"] for r in rows]}


@SKILLS.add("demeter_pantry_use", r"(?:i(?:'ve| have)?|we(?:'ve| have)?) (?:just )?(?:used up|finished|ran out of|run out of) (?:all )?(?:the |my |our )?(?P<w>.+)", r"(?:i'm|we're|i am|we are) out of (?P<w2>.+)", rf"(?:remove|take|delete) (?P<any>.+?) (?:from|out of) (?:my |the |our )?{_PLACE}", r"(?:i|we) used (?P<part>\d.*)", rf"(?P<all>empty|clear) (?:my |the |our )?{_PLACE}", check=lambda m: not (w := m.get("w") or m.get("w2") or m.get("part")) or _edible({"w": w}))
def pantry_use(de: Any, text: str, m: dict) -> Any:
    """Take food out of the pantry; what is used up can go on the shopping list.

    Say, for example: "we're out of milk".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): The things, ``part`` when only some was used, ``all`` to empty it.

    Returns:
        Any: What changed, or a question.

    Raises:
        ValueError: When none of it is there.
    """
    if m.get("all"):
        n = len(de.store.all("pantry"))
        if not m.get("sure"):
            return confirm("demeter_pantry_use", {"all": "1"}, f"That forgets all {plural(n, 'thing')} in the pantry.", "empty the pantry")
        for r in de.store.all("pantry"):
            de.store.drop(r["id"])
        return "The pantry list is empty.", {}
    if m.get("part"):
        out = []
        for t in split(m["part"]):
            x = foods.ingredient(t)
            if not de.have(x["food"], x["name"]):
                raise ValueError(f"There is no {x['name']} in the pantry")
            de.take({"title": "", "serves": 1, "items": [t], "steps": []}, 1)
            left = de.have(x["food"], x["name"])
            out.append(f"{listed([said(r) for r in left])} left" if left else f"the {x['name']} is used up")
        return listed(out)[:1].upper() + listed(out)[1:] + ".", {}
    gone, lost = [], []
    for t in split(m.get("w") or m.get("w2") or m.get("any") or ""):
        x = foods.ingredient(t)
        got = [r for r in de.pantry() if x["food"] and r.get("food") == x["food"] or r["name"] == x["name"].lower()]
        for r in got:
            de.store.drop(r["id"])
        (gone if got else lost).append(x["food"] or x["name"])
    names = [*gone, *lost]
    if m.get("any"):
        if not gone:
            raise ValueError(f"There is no {listed(lost)} in the pantry")
        return f"Taken out: {listed(gone)}.", {"gone": gone}
    new = [n for n in names if not any(s["name"].lower() == n for s in de.store.all("shopping"))]
    for n in new:
        _want(de, n)
    return f"{listed(names).capitalize()} {'is' if len(names) == 1 else 'are'} used up" + (", and on your shopping list now." if new else "."), {"gone": names}


@SKILLS.add("demeter_expiring", r"what(?:'s| is)? (?:about to expire|expiring|going off|going bad)(?: soon| this week)?", r"what (?:should|do|must) (?:i|we) (?:use up|eat first|eat soon|finish)(?: first| soon)?", r"(?:is )?anything (?:expiring|going off|going bad|about to expire)(?: soon)?")
def expiring(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """What should be eaten first, and what is past its date.

    Say, for example: "what should I use up first".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = de.soon(5)
    past, near = [r for r in rows if r["left"] < 0], [r for r in rows if r["left"] >= 0]
    if not rows:
        return "Nothing in the pantry runs out in the next five days.", {"soon": []}
    out = [f"Eat soon: {listed([r['name'] + (' today' if r['left'] == 0 else f' within ' + plural(r['left'], 'day')) for r in near])}."] if near else []
    if past:
        out.append(f"Past the date: {listed([r['name'] for r in past])}." + (" Some of these dates are my estimates." if any(r.get("guess") for r in past) else "") + " Throw out meat, fish, cooked rice and leftovers that are past it, even if they smell fine.")
    if near:
        out.append("Ask \"what can I cook\" and I'll begin with these.")
    return " ".join(out), {"soon": [r["name"] for r in near], "past": [r["name"] for r in past]}


@SKILLS.add("demeter_leftovers", r"(?:i|we) have (?:(?P<n>\d+|a|one|two|three|four|some)(?: (?:portions?|servings?|bowls?|boxes|box|plates?) of)? )?(?P<w>.+?) left(?: ?over)?(?: from (?:today|dinner|lunch|yesterday))?", r"(?:keep|save|note|store) (?:the )?leftover (?P<w2>.+)", r"(?:what can i (?:do|make|cook) with|ideas for|use up) (?:the |my )?leftover (?P<q>.+)", r"(?:show|what are) (?:me )?my (?P<l>leftovers)", check=lambda m: not (w := m.get("w")) or live_dish({"d": w}))
def leftovers(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep cooked leftovers with a date, or turn them into something else.

    Say, for example: "I have 2 portions of dal left over".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` what is left, ``n`` how many portions, ``q`` to ask for ideas.

    Returns:
        tuple[str, dict]: What was noted, or the ideas.
    """
    if m.get("l"):
        rows = [r for r in de.pantry() if r.get("cooked")]
        return ("Left over: " + listed([f"{r['name']} (until {date.fromisoformat(r['until']):%A})" for r in rows]) + "." if rows else "No leftovers are noted."), {"leftovers": [r["name"] for r in rows]}
    if q := m.get("q"):
        for rx, say in _IDEAS:
            if re.search(rx, q, re.I):
                return f"{say} Heat leftovers until steaming all through (74 °C), and only once.", {}
        return f"Leftover {q}: fill a wrap or a paratha with it, stir it into fried rice, or thin it with water into a soup. Heat it until steaming all through, and only once.", {}
    w = re.sub(r"^(?:leftover|cooked|the|some)\s+", "", (m.get("w") or m.get("w2") or "").lower())
    days = 1 if re.search(r"\brice\b|biryani|pulao|fish|prawn|seafood", w) else 3
    n = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "some": None}.get(m.get("n") or "some", int(m["n"]) if (m.get("n") or "").isdigit() else None)
    until = de.today() + timedelta(days=days)
    de.store.add("pantry", f"leftover {w}", food="", amount=n, unit="", grams=None, until=until.isoformat(), cooked=True)
    return f"Noted. Put the {w} in the fridge within two hours of cooking and eat it by {until:%A}" + (": cooked rice keeps badly, because its germs survive boiling." if days == 1 and re.search("rice|biryani|pulao", w) else ". Heat it until steaming, and only once."), {"until": until.isoformat()}


_IDEAS = (
    (r"rice", "Fried rice, lemon rice or curd rice. Use rice that went into the fridge soon after cooking and is at most a day old."),
    (r"\bda+l\b|sambar", "Knead it into atta for dal parathas, or thin it with stock and spinach into a soup."),
    (r"roti|chapati", "Tear them into kothu roti with onion, tomato and an egg or paneer; or fry strips until crisp and use them as chips."),
    (r"bread", "French toast, bread upma, croutons, or dry it and crush it to breadcrumbs."),
    (r"chicken|meat|keema", "Shred it into a wrap, fried rice or pasta sauce."),
    (r"paneer|palak", "Fill a paratha or a toasted sandwich with it."),
    (r"idli|dosa", "Fry idli cubes with mustard seeds, curry leaves and gunpowder masala."),
    (r"potato|aloo|sabzi|curry|vegetable", "Mash it into parathas, cutlets or pav bhaji."), (r"pasta|noodle", "Bake it with an egg and cheese, or fry it crisp in a pan."),
)


def _want(de: Any, line: str) -> Optional[int]:
    """Put something on the shopping list, unless it is there.

    Args:
        de (Any): Demeter.
        line (str): Such as "2 l milk".

    Returns:
        Optional[int]: Its number, or None when it was there.
    """
    x = foods.ingredient(line)
    f = foods.FOODS.get(x["food"])
    for s in de.store.all("shopping"):
        y = foods.ingredient(s["name"])
        if (x["food"] and y["food"] == x["food"]) or y["name"].lower() == x["name"].lower():
            if x["amount"] is not None and y["unit"] == x["unit"] and y["amount"] is not None:
                de.store.change(s["id"], name=f"{foods.shown(x['amount'] + y['amount'], x['unit'])} {y['name']}")
                return s["id"]
            if x["grams"] and y["grams"]:
                de.store.change(s["id"], name=f"{foods.shown(x['grams'] + y['grams'], 'g')} {y['food'] or y['name']}")
                return s["id"]
            if x["amount"] is not None and y["amount"] is None:
                de.store.change(s["id"], name=line.strip())
            return None
    return int(de.store.add("shopping", line.strip(), shelf=f.shelf if f else "other"))


@SKILLS.add("demeter_shopping_add", rf"(?:add|put|write) (?P<w>.+?) (?:to|on|onto) (?:my |the |our )?{_LIST}", r"(?:i|we) need to buy (?P<f>.+)", check=lambda m: "f" not in m or _edible({"w": m["f"]}))
def shopping_add(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Put things on the shopping list.

    Say, for example: "add bread and curd to my shopping list".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` or ``f`` the things, or "what I need for" a dish.

    Returns:
        tuple[str, dict]: What is new on it.

    Raises:
        ValueError: When nothing is named.
    """
    w = m.get("w") or m.get("f") or ""
    dish = re.fullmatch(r"(?:the |all )?(?:ingredients|things|everything|what i need)(?: i need)? (?:for|of) (?P<d>.+?)(?: for (?P<n>\d+)(?: people)?)?", w, re.I)
    if dish:
        r = de.find(dish["d"])
        n = float(dish["n"] or de.prefs()["people"])
        lines = rows_for(de, [(r, n)])
        for x in lines:
            _want(de, x)
        return (f"For {r['title']} for {n:g} you need {listed(lines)}. It's on the list." if lines else f"You have everything for {r['title']}."), {"added": lines}
    things = split(w)
    if not things:
        raise ValueError("What shall I put on the shopping list?")
    new = [t for t in things if _want(de, t) is not None]
    have = [f.name for t in things if (f := foods.food(t)) and de.have(f.name)]
    return (f"On your shopping list: {listed(new)}." if new else "That was on your list already.") + (f" You still have {listed(have)} at home." if have else ""), {"added": new}


def shopping_words(rows: list[dict]) -> str:
    """The list by shelf.

    Args:
        rows (list[dict]): Its records.

    Returns:
        str: One line a shelf.
    """
    by: dict[str, list[str]] = {}
    for r in rows:
        by.setdefault(r.get("shelf") or "other", []).append(r["name"])
    return "\n".join(f"- {s.capitalize()}: {', '.join(by[s])}" for s in _SHELVES if s in by)


@SKILLS.add("demeter_shopping_show", rf"(?:show|read|open|what(?:'s| is) on)(?: me)?(?: my| the| our)? {_LIST}", rf"(?:my |the ){_LIST}", r"what do (?:i|we) (?:need|have) to buy")
def shopping_show(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """The shopping list, ordered by shelf.

    Say, for example: "show my shopping list".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The list.
    """
    rows = de.store.all("shopping")
    return (shopping_words(rows) if rows else "Your shopping list is empty."), {"shopping": [r["name"] for r in rows]}


@SKILLS.add("demeter_shopping_done", rf"(?:i |we )?(?:(?:have )?(?:bought|got)|tick off|check off|cross off) (?P<all>everything|all of it|it all|all)(?: (?:on|from|off) (?:my |the |our )?{_LIST})?", rf"(?:tick|check|cross|take|remove|delete) (?:off )?(?P<w>.+?) (?:off|from) (?:my |the |our )?{_LIST}", rf"(?P<clear>clear|empty|delete) (?:my |the |our )?{_LIST}")
def shopping_done(de: Any, text: str, m: dict) -> Any:
    """Tick things off: what was bought goes into the pantry.

    Say, for example: "tick milk off my shopping list".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``all``, ``w`` or ``clear``.

    Returns:
        Any: What changed, or a question.

    Raises:
        ValueError: When it isn't on the list.
    """
    rows = de.store.all("shopping")
    if not rows:
        raise ValueError("Your shopping list is empty")
    if m.get("clear"):
        if not m.get("sure"):
            return confirm("demeter_shopping_done", {"clear": "1"}, f"That deletes {plural(len(rows), 'thing')} from the list without putting them in the pantry.", "clear the shopping list")
        for r in rows:
            de.store.drop(r["id"])
        return "The shopping list is empty.", {}
    if m.get("all"):
        got = rows
    else:
        want = [foods.food(t).name if foods.food(t) else t.lower() for t in split(m.get("w") or "")]           # type: ignore[union-attr]
        got = [r for r in rows if (foods.ingredient(r["name"])["food"] or "-") in want or any(w in r["name"].lower() for w in want)]
        if not got:
            raise ValueError(f"{listed(want)} isn't on your shopping list")
    buy(de, got) if m.get("all") or re.search(r"\b(?:tick|check|cross)\b", text, re.I) else [de.store.drop(r["id"]) for r in got]
    left = len(rows) - len(got)
    into = m.get("all") or re.search(r"\b(?:tick|check|cross)\b", text, re.I)
    return f"{listed([r['name'] for r in got]) if len(got) < 9 else plural(len(got), 'thing')}: {'in the pantry now' if into else 'off the list'}. " + (f"{plural(left, 'thing')} still to buy." if left else "The list is done."), {"left": left}


def buy(de: Any, rows: list[dict]) -> None:
    """Move things from the list into the pantry.

    Args:
        de (Any): Demeter.
        rows (list[dict]): Records of the list.
    """
    for r in rows:
        de.stock(r["name"])
        de.store.drop(r["id"])


def rows_for(de: Any, dishes: list[tuple[dict, float]]) -> list[str]:
    """What has to be bought for several dishes together.

    Args:
        de (Any): Demeter.
        dishes (list[tuple[dict, float]]): Recipes, each with for how many.

    Returns:
        list[str]: Lines for the list, with what is at home taken off.
    """
    need: dict[str, dict] = {}
    for r, n in dishes:
        for x in recipes.rows(r, n):
            if x["food"] == "water":
                continue
            k = x["food"] or x["name"].lower()
            old = need.setdefault(k, {"name": x["food"] or x["name"], "grams": 0.0, "food": x["food"], "loose": False, "said": x["said"]})
            if x["grams"] is None:
                old["loose"] = True
            else:
                old["grams"] += x["grams"]
    out = []
    for x in need.values():
        got = de.have(x["food"], x["name"])
        f = foods.FOODS.get(x["food"])
        if got and (not x["grams"] or any(g.get("grams") is None for g in got) or f and f.shelf == "spices"):
            continue
        g = x["grams"] - sum(y.get("grams") or 0 for y in got)
        if x["grams"] and g <= x["grams"] * 0.05:
            continue
        if f and f.each >= 10 and f.cup and g > 0 and f.name not in ("bread", "ginger"):
            out.append(f"{(n := max(1, -(-g // f.each))):g} {foods.counted(f.name, n)}")
        elif g > 0 and not (f and f.shelf == "spices"):
            out.append(f"{foods.shown(-(-g // 10) * 10, 'g')} {x['name']}")
        else:
            out.append(x["name"])
    return out
