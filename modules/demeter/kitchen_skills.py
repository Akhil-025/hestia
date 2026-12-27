"""
modules/demeter/kitchen_skills.py

What a cook knows by heart: what to use instead, how much a cup weighs, how long it cooks, how long it keeps, whether it is
still safe, and how to save a dish that went wrong.

Temperatures and storage times follow the USDA (Safe Minimum Internal Temperature Chart, FoodKeeper); rice follows the UK Food
Standards Agency, which is stricter.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from core import foods
from core.food_safety import contains
from core.skills import Skills, listed, plural
from modules.demeter import recipes

SKILLS = Skills("demeter")

#: ingredient | instead
_SWAPS: dict[str, tuple[str, ...]] = {
    "egg": ("1 tbsp ground flaxseed with 3 tbsp water for each egg, left for 10 minutes (binds)", "60 g curd for each egg (moist cakes)", "half a mashed banana for each egg (sweet cakes)", "3 tbsp chickpea water, whipped, for each egg (airy)", "3 tbsp gram flour with 3 tbsp water for each egg (omelettes, coating)"),
    "buttermilk": ("milk with 1 tbsp lemon juice in each cup, left for 10 minutes", "curd thinned with a third of water", "soy milk with 1 tbsp vinegar in each cup"), "milk": ("the same amount of oat milk", "the same amount of soy milk", "coconut milk with half water", "4 tbsp milk powder in a cup of water"),
    "curd": ("buttermilk, a little less", "coconut milk with lemon juice", "for tenderising: lemon juice with a pinch of salt"), "cream": ("milk with a third of melted butter, not for whipping", "cashew paste with water", "thick coconut milk", "hung curd, stirred in off the heat"),
    "butter": ("ghee, a fifth less", "oil, a quarter less", "unsweetened apple sauce for half of it in cakes"), "ghee": ("butter, a quarter more", "neutral oil, the same amount"), "paneer": ("firm tofu, pressed", "halloumi, unsalted dish", "boiled potato cubes"), "cheese": ("grated paneer with a pinch of salt", "nutritional yeast, 2 tbsp for each 50 g"),
    "plain flour": ("wheat flour sieved, with 2 tbsp more liquid for each cup", "oat flour, a third more by volume", "for gluten-free baking: 2 parts rice flour, 1 part cornflour"), "wheat flour": ("plain flour with a little less water", "jowar or ragi flour with hot water for rotis"), "cornflour": ("rice flour, double the amount", "arrowroot, the same amount", "plain flour, double the amount"), "gram flour": ("rice flour with a little cornflour, for coating", "moong dal, soaked and ground"),
    "baking powder": ("a quarter tsp baking soda with half a tsp lemon juice, for each tsp",), "baking soda": ("baking powder, three times the amount",), "yeast": ("baking powder, 1 tsp for each cup of flour (no rising time, a different bread)", "eno fruit salt for quick batters"), "breadcrumbs": ("crushed cornflakes", "semolina", "ground oats"), "semolina": ("broken wheat", "coarse rice flour", "polenta"),
    "sugar": ("jaggery, the same weight", "honey, a quarter less, with less liquid", "date paste, the same weight"), "jaggery": ("brown sugar, the same weight", "sugar with a little molasses"), "honey": ("sugar syrup", "maple syrup", "jaggery, melted"),
    "onion": ("a pinch of asafoetida in hot oil", "leek or the green of spring onions", "grated cabbage, for body in a gravy"), "garlic": ("a pinch of asafoetida in hot oil", "ginger, a little more"), "ginger": ("a quarter of the amount of dry ginger powder",), "tomato": ("curd with a little paprika", "tamarind water with pumpkin", "red pepper paste with lemon juice"), "lemon": ("half the amount of vinegar", "dried mango powder, half a tsp for each lemon", "tamarind water"), "tamarind": ("lemon juice with a pinch of jaggery", "dried mango powder"),
    "coriander leaves": ("mint leaves, half the amount", "parsley"), "curry leaves": ("a bay leaf with a little lime zest",), "asafoetida": ("a little garlic or onion powder",), "garam masala": ("cumin powder and coriander powder with a pinch each of cinnamon, clove and black pepper",), "red chilli powder": ("paprika with a pinch of black pepper", "fresh green chillies"), "turmeric": ("a pinch of saffron or annatto for colour",), "kasuri methi": ("a pinch of ground fenugreek seeds with celery leaves",),
    "soy sauce": ("tamari", "coconut aminos", "salt with a little tamarind and jaggery"), "peanuts": ("roasted chana", "sunflower seeds", "cashews"), "cashews": ("melon seeds", "sunflower seeds", "almonds"), "almonds": ("sunflower seeds", "cashews"), "coconut milk": ("cashew paste with water", "cream with water"), "coconut": ("ground cashews", "ground sesame seeds"),
    "chicken": ("soya chunks", "paneer", "firm tofu", "mushrooms"), "mutton": ("soya chunks", "raw jackfruit", "mushrooms"), "minced meat": ("soya granules", "crumbled paneer", "cooked lentils"), "fish": ("paneer", "raw banana", "firm tofu"), "wine": ("stock with a spoon of vinegar", "grape juice with lemon"), "rice": ("quinoa", "broken wheat", "cauliflower, grated and fried for 4 minutes"), "pasta": ("rice noodles", "broken wheat"), "basmati rice": ("sona masoori rice, with a little less water",), "toor dal": ("masoor dal, a shorter time", "moong dal, a shorter time"), "tofu": ("paneer",), "stock": ("water with a little more salt and a fried onion",), "mayonnaise": ("hung curd with mustard", "cashew cream"), "cocoa powder": ("dark chocolate, three times the weight, with less fat",),
}
_TEMPS = ((r"chicken|poultry|turkey|duck|murgh", 74, "all poultry"), (r"mince|keema|ground|burger|sausage", 71, "minced meat"), (r"egg|omelette", 71, "dishes with egg, or until white and yolk are firm"), (r"fish|salmon|prawn|shrimp|seafood", 63, "fish and seafood, or until it flakes and isn't glassy"), (r"mutton|lamb|goat|beef|pork|steak|roast|meat", 63, "whole pieces of meat, then 3 minutes' rest; curries go on longer until it's tender"), (r"leftover|reheat|rice|casserole", 74, "anything that is heated again"))
#: food | days in the fridge | months in the freezer (0: don't) | hint
_KEEPS = (
    (r"(?:cooked|boiled|fried|leftover) rice|biryani|pulao|khichdi", "1 day", "1 month", "Cool it within an hour: its germs survive cooking and their poison survives heating."), (r"raw chicken|chicken(?! curry)|poultry", "1 to 2 days raw, 3 to 4 cooked", "9 months", ""), (r"mince|keema", "1 to 2 days raw, 3 to 4 cooked", "3 to 4 months", ""), (r"fish|salmon|prawn|shrimp|seafood", "1 to 2 days raw, 3 cooked", "3 to 6 months", ""),
    (r"mutton|lamb|goat|beef|pork|meat", "3 to 5 days raw, 3 to 4 cooked", "4 to 12 months", ""), (r"boiled eggs?|hard[- ]boiled", "1 week", "", ""), (r"eggs?\b", "3 to 5 weeks in the shell", "", "Not sure? Put it in water: one that floats is old."), (r"curry|gravy|sabzi|\bda+l\b|sambar|rajma|chole|soup|stew|leftovers?|cooked (?:food|vegetables|beans)", "3 to 4 days", "2 to 3 months", "Things with coconut spoil a day or two sooner."),
    (r"breast ?milk", "up to 4 days", "6 months best, 12 at most", "That is the CDC's advice for healthy, full-term babies."), (r"\bbatter\b", "4 to 5 days", "1 month", "It goes on souring."), (r"chutney", "3 days; with coconut 1 to 2", "1 month", ""), (r"paneer", "3 to 5 days opened, in water you change daily", "2 months", "Frozen paneer crumbles; use it in bhurji."), (r"tofu", "3 to 5 days opened, in fresh water", "3 months", ""),
    (r"curd|yog|dahi", "5 to 7 days opened", "", "A sour smell is normal; pink or fuzzy spots are not."), (r"buttermilk|cream", "3 to 5 days opened", "", ""), (r"milk", "2 to 3 days for packet milk, 5 to 7 for opened long-life milk", "3 months", ""), (r"butter", "1 to 2 months", "6 to 9 months", ""), (r"cheese", "3 to 4 weeks for hard cheese, 1 week for soft", "6 months", "Mould on hard cheese: cut off 2.5 cm around it. On soft cheese: throw it away."), (r"dough|atta", "1 day for roti dough, 3 for yeast dough", "3 months", ""),
    (r"cut fruit|fruit salad|salad|watermelon", "3 days, covered", "", ""), (r"spinach|palak|coriander|mint|methi|leaves|lettuce", "3 to 5 days, dry and wrapped in paper", "8 months, blanched", ""), (r"mushrooms?", "5 days in a paper bag", "10 months, fried first", ""), (r"tomato", "a week at room temperature, longer in the fridge once ripe", "3 months, for sauce", ""), (r"bread|roti|chapati", "3 to 5 days at room temperature", "3 months", "The fridge makes bread stale faster. Mould on bread: throw all of it away."), (r"ghee", "3 months in the cupboard, a year in the fridge", "", ""), (r"garlic", "weeks, dry and dark", "", "Garlic in oil only in the fridge, and at most 4 days: botulism grows in it at room temperature."),
)
_SAFE_OUT = re.compile(r"\b(?:bread|roti|chapati|biscuits?|cookies?|raw (?:rice|dal)|flour|atta|sugar|honey|salt|spices?|nuts?|almonds|cashews|peanuts|oil|ghee|onions?|potato(?:es)?|garlic|bananas?|apples?|oranges?|mango(?:es)?|lemons?|pickle|achar|jam|butter|namkeen|chips|whole fruit)\b", re.I)
#: food | whistles | minutes on medium heat | soak | water for one part | hint
_WHISTLES = (
    (r"brown rice", "5 to 6", 20, "30 minutes", "2.5", ""), (r"basmati", "1", 6, "15 minutes", "1.5", "Turn it off after one whistle and leave it closed for 10 minutes."), (r"rice|chawal", "2 to 3", 8, "15 minutes", "2", ""), (r"moong|mung", "3", 8, "none", "3", ""), (r"masoor|red lentil", "2 to 3", 7, "none", "3", ""), (r"chana dal|split chickpea", "5", 14, "30 minutes", "3", ""), (r"urad|dal makhani", "8", 25, "8 hours when whole", "3.5", ""),
    (r"rajma|kidney bean", "7", 20, "8 hours", "3", "Boil them hard for 10 minutes before you close the lid: raw kidney beans are poisonous."), (r"kala chana|black chana", "8", 22, "8 hours", "3", ""), (r"chole|chana|chickpea", "6", 20, "8 hours", "3", "A pinch of baking soda in the soaking water makes them softer."), (r"toor|arhar|\bdal\b|lentil", "4", 12, "none, or 20 minutes", "3", ""), (r"potato|aloo", "3", 10, "none", "enough to cover half", ""), (r"beet", "4", 12, "none", "enough to cover half", ""), (r"corn|bhutta", "4", 12, "none", "enough to cover", ""),
    (r"mutton|lamb|goat", "7 to 8", 25, "none", "1 cup in all", "Check that it falls off the bone."), (r"chicken", "2 to 3", 10, "none", "half a cup in all", "74 °C inside."), (r"khichdi", "4", 12, "none", "4", ""), (r"sprouts?", "1", 4, "none", "1", ""),
)
_RESCUE = (
    (r"salt", "Too salty", "Make more of it: add unsalted water, tomato, dal, coconut milk or curd and cook it for five minutes. A squeeze of lemon or a pinch of sugar covers a little. A potato soaks up liquid, not salt in particular, so it helps only by adding bulk."), (r"spic|hot\b|chil", "Too hot", "Stir in curd, cream, coconut milk or cashew paste off the heat; fat takes up the sting. Sugar and lemon help a little. Water spreads it. Serve it with raita and rice."), (r"sour|tangy|acid", "Too sour", "A pinch of jaggery or sugar balances it; a very small pinch of baking soda takes acid away (it foams). Cream or coconut milk softens it."), (r"sweet", "Too sweet", "Lemon, tamarind or vinegar, then a little salt or chilli."), (r"bitter", "Too bitter", "Find out why first: burnt spices or garlic can't be saved. Otherwise salt, then jaggery, then cream."),
    (r"burn|stuck|smok", "Burnt", "Take it off the heat and don't stir or scrape. Move the top part into a clean pot. Taste it: if it's smoky, a peeled raw potato won't save it; milk or curd hides a faint taste only."), (r"thin|watery|runny", "Too thin", "Simmer it without a lid. Faster: mash some of the potatoes or dal in it, or stir in cornflour mixed with cold water, 1 tsp for each cup, and boil it for a minute."), (r"thick|dry", "Too thick", "Hot water or stock, a little at a time; cold water dulls the taste."), (r"oily|greasy|oil", "Too oily", "Let it stand and spoon the oil off, or lay a slice of bread on top for a few seconds. Ice cubes in a ladle, drawn over the top, catch it too."), (r"curdl|split|broke", "Curdled", "Take it off the heat and whisk in a spoon of cream or cornflour paste, or blend it. Next time: whisk the curd with a tsp of gram flour and add it on low heat."), (r"mush|overcook|soft|sticky", "Overcooked", "Rice: spread it on a tray to dry, then fry it, or make curd rice of it. Vegetables: blend them into a soup or a gravy. Pasta: bake it."), (r"raw|undercook|hard", "Not done", "Rice: sprinkle hot water over it, cover it and steam it on low heat for five minutes. Beans: more water and more time; salt and acid go in only when they're soft. Meat: back on the heat; never leave it half done to finish later."), (r"bland|taste(?:s|less)?", "Bland", "In this order: salt, then something sour (lemon, tamarind), then a fresh tadka of cumin and garlic in hot ghee. Often only the sour part is missing."), (r"rubbery|tough|chewy", "Tough", "Paneer: 10 minutes in hot salted water. Meat: lower heat, a lid and more time. Prawns and squid can't be brought back; shorter next time."), (r"lump", "Lumpy", "Whisk it hard off the heat, then press it through a sieve or blend it. Next time stir flour into cold liquid first."),
)
_SEASON = {1: "peas, carrots, cauliflower, spinach, methi, mustard greens, radish, beetroot, oranges, guavas, strawberries", 2: "peas, carrots, cauliflower, spinach, methi, broccoli, oranges, grapes, strawberries", 3: "spinach, capsicum, beans, cucumber, grapes, watermelon, papaya", 4: "okra, bottle gourd, cucumber, bitter gourd, raw mango, watermelon, muskmelon", 5: "okra, bottle gourd, bitter gourd, cucumber, mangoes, litchis, watermelon, jackfruit", 6: "okra, gourds, aubergine, mangoes, jamun, litchis, plums, cherries",
           7: "gourds, okra, corn, colocasia, aubergine, jamun, plums, pears, peaches", 8: "corn, gourds, okra, beans, colocasia, pears, apples, custard apples", 9: "corn, gourds, beans, pumpkin, apples, custard apples, pomegranates", 10: "pumpkin, beans, aubergine, capsicum, sweet potato, apples, pomegranates, guavas", 11: "cauliflower, peas, methi, spinach, carrots, radish, sweet potato, oranges, guavas, amla", 12: "peas, cauliflower, carrots, spinach, methi, mustard greens, beetroot, oranges, guavas, strawberries"}


def swaps(name: str, avoid: Iterable[str], prefs: dict) -> list[str]:
    """What can stand in for an ingredient.

    Args:
        name (str): The ingredient.
        avoid (Iterable[str]): Allergies.
        prefs (dict): Your way of eating.

    Returns:
        list[str]: Those that suit you, best first.
    """
    f = foods.food(name)
    avoid = list(avoid)
    return [s for s in _SWAPS.get(f.name if f else name.lower(), ()) if not contains(re.sub(r"\(.*?\)", "", s), avoid) and not recipes.against({"items": [re.sub(r"\(.*?\)| for each egg", "", s)], "title": "", "source": "basic"}, prefs)]


@SKILLS.add("demeter_substitute", r"(?:what(?:'s| is| are)? )?(?:a |the best |an? good )?(?:substitutes?|replacements?|alternatives?|swaps?) for (?P<w>.+?)(?: in (?:a |an |the |my )?(?P<i>.+))?", r"what can i use instead of (?P<w2>.+?)(?: in (?:a |an |the |my )?(?P<i2>.+))?", r"(?:can i |what can i )?(?:replace|substitute|swap) (?P<w3>.+?)(?: with (?:what|something))?(?: in (?:a |an |the |my )?(?P<i3>.+))?", r"(?:i have no|i don't have(?: any)?|there(?:'s| is) no) (?P<w4>.+?)(?: for (?:the |my )?(?P<i4>.+))?",
            check=lambda m: foods.food(w := next(m[k] for k in ("w", "w2", "w3", "w4") if m.get(k))) is not None and not re.search(r"\b(?:\w+day|tonight|tomorrow)(?:'?s)?\b|\b(?:breakfast|lunch|dinner)\b", w, re.I))
def substitute(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """What to use instead of an ingredient, without what you can't eat.

    Say, for example: "substitute for eggs in a cake".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the ingredient.

    Returns:
        tuple[str, dict]: The choices with amounts.

    Raises:
        ValueError: When nothing is known.
    """
    w = next((m[k] for k in ("w", "w2", "w3", "w4") if m.get(k)), text)
    f = foods.food(w)
    a = de.apollo()
    all_ = _SWAPS.get(f.name if f else "", ())
    got = swaps(w, (a or {}).get("allergies") or [], de.prefs())
    if not all_:
        raise ValueError(f"I know no good stand-in for {f.name if f else w}. Leave it out if it's only for flavour")
    if not got:
        raise ValueError(f"I know {plural(len(all_), 'stand-in')} for {f.name if f else w}, but none that you can eat")
    home = [s for s in got if (x := foods.food(re.sub(r"\(.*?\)", "", s).split(",")[0])) and de.have(x.name)]
    return f"Instead of {f.name if f else w}:\n" + "\n".join(f"- {s}{' - you have that' if s in home else ''}" for s in got) + (f"\n{de.health(None)}" if a is None else ""), {"instead": got}


@SKILLS.add("demeter_convert", r"(?:how (?:many|much)(?: (?P<to>grams?|g|cups?|tablespoons?|tbsp|teaspoons?|tsp|ml|ounces|oz))?|what|weight of)(?: does| is| are| do)? ?(?:(?:there )?in )?(?P<a>(?:\d[\d./ ]*|½|¼|¾|an?|half a|one|two|three|four)\s?(?:cups?|tbsp|tablespoons?|tsp|teaspoons?|g|grams?|kg|oz|ounces?|ml|katoris?|glass(?:es)?)(?: of)? .+?)(?: weigh| (?:in|to) (?P<to2>grams?|cups?|tablespoons?|tbsp|teaspoons?|tsp|ml|ounces|oz))?",
            r"(?:convert )?(?P<a2>(?:\d[\d./ ]*|½|¼|¾|an?|half a)\s?(?:cups?|tbsp|tablespoons?|tsp|teaspoons?|g|grams?|kg|oz|ounces?|ml)(?: of)? .+?) (?:in|to|into) (?P<to3>grams?|g|cups?|tablespoons?|tbsp|teaspoons?|tsp|ml|ounces|oz)", r"(?:what is |convert )?(?:(?P<t>\d{2,3}) ?(?:°|degrees?)? ?(?P<tu>c|f|celsius|fahrenheit)?(?: oven)?|gas mark (?P<gm>\d{1,2}))(?: (?:in|for|to) (?:a |an |the )?)(?P<oven>air ?fryer|fan oven|convection(?: oven)?|gas mark|oven)", r"(?:how do i |can i )?(?:change|scale|convert|adjust)(?: a| the| my)? (?:cake|recipe|cake recipe|batter)(?: from| for)?(?: an?| the)? (?P<d1>\d+(?:\.\d+)?) ?(?P<du>cm|inch|in|\")(?: round)?(?: tin| pan)? (?:to|into|for) (?:an? )?(?P<d2>\d+(?:\.\d+)?) ?(?:cm|inch|in|\")(?: round)?(?: tin| pan)?",
            check=lambda m: any(m.get(k) for k in ("oven", "d1")) or foods.ingredient(m.get("a") or m.get("a2") or "")["food"] != "")
def convert(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Cups to grams for one ingredient, oven temperatures for a fan oven or air fryer, and cake tins of another size.

    Say, for example: "how many grams is 2 cups of flour".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): The parts of it.

    Returns:
        tuple[str, dict]: The figure.

    Raises:
        ValueError: When the ingredient has no known weight.
    """
    if m.get("d1"):
        f = (float(m["d2"]) / float(m["d1"])) ** 2
        return f"Take {f:.2g} times the ingredients: a round tin of {m['d2']} {m['du']} holds that much more or less at the same height ({m['d2']}² ÷ {m['d1']}²). " + ("The cake gets wider, so begin checking at the usual time and expect a little longer." if f > 1 else "It bakes faster; check it 5 to 10 minutes early."), {"factor": round(f, 3)}
    if m.get("oven"):
        t, unit = float(m.get("t") or 0), (m.get("tu") or "").lower()[:1]
        if m.get("gm"):
            t, unit = 121 + 14 * int(m["gm"]) if int(m["gm"]) else 121, "c"
            t = 10 * round(t / 10)
        c = (t - 32) * 5 / 9 if unit == "f" or not unit and t > 290 else t
        if not 60 <= c <= 320:
            raise ValueError("That is no oven temperature")
        r10 = lambda x: int(round(x / 5) * 5)                    # noqa: E731
        if re.match("gas", m["oven"]):
            return f"{r10(c)} °C is about gas mark {max(1, round((c - 121) / 14))}.", {"gas": max(1, round((c - 121) / 14))}
        if re.match("oven", m["oven"]):
            return f"That is about {r10(c)} °C, or {r10(c * 9 / 5 + 32)} °F.", {"celsius": r10(c)}
        fan = re.match("air", m["oven"], re.I) is None
        return f"{r10(c)} °C with top and bottom heat is about {r10(c - 20)} °C in {'a fan oven' if fan else 'an air fryer, for about a fifth less time. Shake or turn it halfway, and keep it to one layer'}.", {"celsius": r10(c - 20)}
    x = foods.ingredient(re.sub(r"\s+weigh$", "", m.get("a") or m.get("a2") or ""))
    f = foods.FOODS.get(x["food"])
    if f is None or x["grams"] is None:
        raise ValueError(f"I have no weight for {x['name']}")
    to = (m.get("to") or m.get("to2") or m.get("to3") or ("cups" if x["unit"] in ("g", "kg", "oz") else "grams")).lower()
    u = "g" if to.startswith("g") else "oz" if to.startswith("o") else "ml" if to == "ml" else "cup" if to.startswith("cup") else "tbsp" if to.startswith("ta") or to == "tbsp" else "tsp"
    v = x["grams"] / foods.GRAMS[u] if u in foods.GRAMS else x["grams"] / f.cup * 240 / foods.ML[u]
    return f"{foods.shown(x['amount'], x['unit'])} {x['name']} is about {foods.shown(v, u)}{' in weight' if u in ('g', 'oz') else ''}. (A cup of 240 ml holds {f.cup:g} g of {f.name}, filled loosely and levelled.)", {"value": round(v, 2), "unit": u}


@SKILLS.add("demeter_food_safety", r"(?:is|are) (?P<w>.+?) (?:left|kept|sitting|standing|that was)(?: out| outside| at room temperature| on the counter)*(?: for)? (?P<h>\d+|an?|one|two|three|four|five|six|eight|ten|twelve) hours?(?: at room temperature| outside| out)?(?: still)?(?: (?:safe|ok(?:ay)?|good|fine|bad))?(?: to eat)?", r"i left (?P<w2>.+?) out(?: (?:for (?P<h2>\d+|an?|one|two|three|four|five|six|eight|ten|twelve) hours?|(?P<on>overnight|all night|all day)))?(?:[,.;]? (?:is it|can i|should i).*)?", r"how long (?:does|do|can|will) (?P<k>.+?) (?:keep|last|stay good|be kept|be stored|stay fresh)(?: (?:in|at|outside).*)?", r"how long can i (?:keep|store|freeze) (?P<k2>.+?)(?: (?:in|at|outside).*)?", r"(?:what(?:'s| is) )?(?:the )?(?:safe |core |internal |right )+temperature (?:of|for|in) (?P<t>.+)", r"(?:when|how do i know (?:when|if|that)) (?:is )?(?P<t2>chicken|fish|mutton|meat|egg|eggs|prawns?|mince|keema) (?:is )?(?:done|cooked(?: through)?|safe)", r"can i (?:re)?(?:heat|eat|freeze) (?P<r>.+?) (?:again|twice|the next day)",
            check=lambda m: "t2" in m or live_dish({"d": w}) or any(re.search(rx, w, re.I) for rx, *_ in (*_KEEPS, *_TEMPS)) if (w := next((m[k] for k in ("w", "w2", "k", "k2", "t", "r", "t2") if m.get(k)), "")) else False)
def food_safety(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether food is still safe, how long it keeps, and how hot it must get inside.

    Say, for example: "is chicken left out for 3 hours safe".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): The parts of it.

    Returns:
        tuple[str, dict]: The answer with its reason.

    Raises:
        ValueError: When the food isn't in the tables.
    """
    if t := m.get("t") or m.get("t2"):
        for rx, c, what in _TEMPS:
            if re.search(rx, t, re.I):
                return f"{c} °C ({round(c * 1.8 + 32)} °F) in the middle of the thickest piece: {what}. Colour is no proof; a kitchen thermometer is.", {"celsius": c}
        raise ValueError(f"I have no temperature for {t}. Poultry and leftovers need 74 °C, minced meat 71, whole meat and fish 63")
    if m.get("w") or m.get("w2"):
        w = re.sub(r"^(?:the|my|some) ", "", m.get("w") or m["w2"], flags=re.I)
        h = 9.0 if m.get("on") else foods.number(m.get("h") or m.get("h2") or "") or 0.0
        cooked = re.search(r"\b(?:cooked|boiled|fried|curry|sabzi|leftover)\b", w, re.I)
        if _SAFE_OUT.search(w) and not cooked and not re.search(r"\b(?:cut|sliced|peeled|cream|cake|sandwich)\b", w, re.I):
            return f"Yes, {w} can stand at room temperature. Keep it dry and covered.", {"safe": True}
        if not h:
            return f"Up to 2 hours at room temperature is fine for {w}, and only 1 hour when it's above 32 °C. How long was it out?", {"safe": None}
        if h <= 1:
            return f"Yes. Put the {w} in the fridge or eat it within the hour; on a hot day (above 32 °C) that hour is already the limit.", {"safe": True}
        if h <= 2:
            return f"Just about: 2 hours is the limit at room temperature, and only 1 hour above 32 °C. On a hot day throw the {w} away; otherwise into the fridge now.", {"safe": None}
        return f"No, throw the {w} away. After 2 hours at room temperature germs have multiplied, and some leave poisons that heating doesn't destroy. Smell and taste don't show it.", {"safe": False}
    k = m.get("k") or m.get("k2") or m.get("r") or ""
    for rx, fridge, freezer, hint in _KEEPS:
        if re.search(rx, k, re.I):
            again = " Heat it once only, until it steams all through (74 °C)." if m.get("r") else ""
            return f"{k[:1].upper() + k[1:]}: {fridge}{'' if 'temperature' in fridge or 'cupboard' in fridge or 'dark' in fridge else ' in the fridge (4 °C)'}" + (f", {freezer} in the freezer" if freezer else ", and better not frozen") + f".{again}{' ' + hint if hint else ''}", {"fridge": fridge, "freezer": freezer}
    f = foods.food(k)
    if f and f.keeps >= 60:
        return f"{f.name.capitalize()} keeps about {plural(round(f.keeps / 30), 'month')} in a dry, closed container.", {"days": f.keeps}
    if f:
        return f"{f.name.capitalize()} keeps about {plural(f.keeps, 'day')} in the fridge or a cool place.", {"days": f.keeps}
    raise ValueError(f"I don't know how long {k} keeps. Cooked food in general: 3 to 4 days in the fridge")


@SKILLS.add("demeter_cooking_time", r"how many whistles (?:for|does|do) (?P<w>.+?)(?: need| take)?(?: in (?:a|the) (?:pressure )?cooker)?", r"how long (?:do(?:es)? (?:it take to |i )?|to |should i |for )(?:boil|cook|pressure cook|steam|soak)? ?(?P<w2>.+?)(?: (?:take|need)(?: to (?:cook|boil))?)?(?: in (?:a|the) (?:pressure )?cooker)?", r"(?P<egg>soft|hard|medium|jammy)[- ]boiled eggs?(?: time)?", r"how much water (?:for|do i need for) (?P<w3>.+)",
            check=lambda m: "egg" in m or any(re.search(rx, m.get("w") or m.get("w2") or m.get("w3") or "", re.I) for rx, *_ in _WHISTLES) or bool(re.fullmatch(r"(?:an? |the |\d+ )?(?:soft |hard )?(?:boiled )?eggs?|pasta", m.get("w2") or "", re.I)))
def cooking_time(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whistles, minutes, soaking and water for rice, pulses, vegetables and meat, and minutes for eggs.

    Say, for example: "how many whistles for rajma".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``w`` the food or ``egg``.

    Returns:
        tuple[str, dict]: The figures.

    Raises:
        ValueError: When the food isn't in the table.
    """
    w = m.get("w") or m.get("w2") or m.get("w3") or text
    if m.get("egg") or re.search(r"\beggs?\b", w, re.I):
        return "From the moment you lower them into boiling water: soft 6 minutes, medium 8, hard 10 to 11. Then into cold water. Eggs straight from the fridge need a minute more. For small children, older people and in pregnancy: hard only.", {"soft": 6, "medium": 8, "hard": 10}
    if re.search(r"\bpasta\b", w, re.I):
        return "8 to 11 minutes in plenty of boiling, salted water; the packet knows best. Taste it 2 minutes before.", {"minutes": 9}
    for rx, whistles, mins, soak, water, hint in _WHISTLES:
        if re.search(rx, w, re.I):
            cups = f"{water} cups of water for each cup" if re.fullmatch(r"[\d.]+", water) else f"Water: {water}"
            return f"{w[:1].upper() + w[1:]} in a pressure cooker: {whistles} {'whistle' if whistles == '1' else 'whistles'}, or about {mins} minutes on medium heat after the first steam. Soak: {soak}. {cups}. Let the pressure fall by itself. {hint}".strip() + " Cookers differ, so note what yours needs.", {"whistles": whistles, "minutes": mins, "soak": soak}
    raise ValueError(f"I have no time for {w}")


@SKILLS.add("demeter_rescue", r"(?:my |the |this )?(?P<d>[\w ]+?) (?:is|came out|turned out|got|has|tastes?) (?:way |much |a bit |a little )?(?:too )?(?P<p>salty|spicy|hot|sour|tangy|sweet|bitter|burnt|burned|thin|watery|runny|thick|dry|oily|greasy|curdled|split|mushy|overcooked|sticky|undercooked|raw|hard|bland|tasteless|rubbery|tough|chewy|lumpy)(?:[,.;:]? (?:how (?:do|can) i (?:fix|save|rescue) it|what (?:do|can|should) i do|help|fix it))?", r"(?:how (?:do|can) i )?(?:fix|save|rescue) (?:a |an |my |the )?(?:too )?(?P<p2>salty|spicy|sour|sweet|bitter|burnt|watery|thin|thick|oily|curdled|mushy|undercooked|bland|lumpy|tough|rubbery) (?P<d2>.+)", r"i (?:added|put)(?: in)? too much (?P<p3>salt|chilli|chili|sugar|water|lemon|oil|vinegar|tamarind)(?: (?:to|in|into) .+)?",
            check=lambda m: live_dish(m))
def rescue(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """How to save a dish that is too salty, too hot, burnt, thin, curdled and so on.

    Say, for example: "my curry is too salty".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``p`` what is wrong.

    Returns:
        tuple[str, dict]: What to do.

    Raises:
        ValueError: When the trouble isn't known.
    """
    p = {"sugar": "sweet", "water": "watery", "lemon": "sour", "vinegar": "sour", "tamarind": "sour", "chilli": "spicy", "chili": "spicy"}.get((m.get("p3") or "").lower(), m.get("p") or m.get("p2") or m.get("p3") or text)
    for rx, what, say in _RESCUE:
        if re.search(rx, p, re.I):
            out = f"{what}: {say}"
            a = de.apollo()
            if a and "milk" in a["allergies"]:
                out += " You can't have milk, so take coconut milk where it says curd or cream."
            if a and "nut" in a["allergies"]:
                out += " And no cashew paste for you."
            return out, {"trouble": what.lower()}
    raise ValueError("What is wrong with it: too salty, too hot, sour, burnt, thin, curdled, overcooked or bland?")


def live_dish(m: dict) -> bool:
    """Whether a complaint is about food, so that "my laptop is hot" stays with Tethys.

    Args:
        m (dict): ``d`` the subject.

    Returns:
        bool: True if so.
    """
    d = m.get("d") or m.get("d2") or ""
    f = foods.food(d)
    return not d or f is not None and f.shelf not in ("drinks", "tap") and f.name != "milk" or bool(re.search(r"\b(?:food|dish|curry|gravy|soup|sauce|dal|daal|sabzi|sambar|rasam|biryani|pulao|chutney|batter|dough|cake|roti|stew|masala|dosa|idli|khichdi|kheer|paratha|rajma|chole|upma|poha)\b", d, re.I))


_DOUGHS = {"pizza": (65, 2.8, 0.4, 3, 250), "bread": (68, 2, 1, 0, 800), "roti": (62, 1, 0, 2, 40), "chapati": (62, 1, 0, 2, 40), "naan": (60, 2, 1, 5, 110), "paratha": (58, 1, 0, 4, 80), "focaccia": (78, 2.2, 1, 6, 900), "puri": (48, 1, 0, 4, 25)}


@SKILLS.add("demeter_dough", r"(?:make |give me |calculate |i need )?(?:a |the )?(?:(?P<k>pizza|bread|roti|chapati|naan|paratha|focaccia|puri) )?dough (?:for|recipe for) (?P<n>\d+)(?: (?P<k2>pizzas?|loaf|loaves|breads?|rotis?|chapatis?|naans?|parathas?|focaccias?|puris?|people))?(?: (?:at|with) (?P<h>\d{2,3}) ?(?:%|percent)(?: hydration| water)?)?")
def dough(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Flour, water, salt, yeast and oil for a number of pizzas, loaves or rotis, by baker's percentages.

    Say, for example: "dough for 4 pizzas at 65% hydration".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``k`` the kind, ``n`` how many, ``h`` the water in percent of the flour.

    Returns:
        tuple[str, dict]: The weights.

    Raises:
        ValueError: When the kind isn't known or the water is out of range.
    """
    k = (m.get("k") or m.get("k2") or "").lower().rstrip("s").replace("loave", "bread").replace("loaf", "bread")
    if k not in _DOUGHS:
        raise ValueError("Which dough: pizza, bread, focaccia, naan, roti, paratha or puri? For example \"dough for 4 pizzas\"")
    hydr, salt, yeast, oil, each = _DOUGHS[k]
    hydr = float(m.get("h") or hydr)
    if not 40 <= hydr <= 100:
        raise ValueError("Water between 40 and 100 percent of the flour makes a dough")
    n = max(1, min(200, int(m["n"]))) * (3 if (m.get("k2") or "") == "people" and each < 100 else 1)
    flour = n * each / (1 + (hydr + salt + yeast + oil) / 100)
    g = lambda p: flour * p / 100                                # noqa: E731
    parts = [f"{flour:.0f} g flour ({'wheat flour (atta)' if k in ('roti', 'chapati', 'paratha', 'puri') else 'strong white flour'})", f"{g(hydr):.0f} g water", f"{g(salt):.0f} g salt"] + ([f"{g(yeast):.1f} g dry yeast"] if yeast else []) + ([f"{g(oil):.0f} g oil or ghee"] if oil else [])
    rest = {"pizza": "Knead for 8 minutes and let it rise for 24 hours in the fridge, or 2 hours in the warm with twice the yeast. Bake as hot as your oven goes.", "bread": "Knead for 10 minutes, let it rise for 1.5 hours, shape it, 45 minutes more, then 35 minutes at 230 °C, until 95 °C inside.", "focaccia": "Fold it four times in 2 hours, spread it in an oiled tin, 1 hour more, then 25 minutes at 220 °C.", "naan": "Let it rise for 1.5 hours, roll it out and cook it in a very hot pan with a lid."}.get(k, "Knead for 8 minutes and let it rest, covered, for 20 minutes.")
    return f"For {n} x {each} g of {k} dough at {hydr:g}% water: {listed(parts)}. {rest}", {"flour": round(flour), "water": round(g(hydr)), "salt": round(g(salt), 1), "yeast": round(g(yeast), 1)}


@SKILLS.add("demeter_in_season", r"(?:what|which) (?:vegetables|fruits?|fruits? and vegetables|vegetables and fruits?|produce|food)?\s?(?:are|is) in season(?: (?:now|today|this month|in (?P<mo>[a-z]+)))?", r"what(?:'s| is) in season(?: in (?P<mo2>[a-z]+))?")
def in_season(de: Any, text: str, m: dict) -> tuple[str, dict]:
    """Fruit and vegetables that are fresh and cheap in India in a month.

    Say, for example: "what vegetables are in season".

    Args:
        de (Any): Demeter.
        text (str): The request.
        m (dict): ``mo`` the month. Optional.

    Returns:
        tuple[str, dict]: The list.
    """
    names = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
    w = (m.get("mo") or m.get("mo2") or "").lower()
    n = next((i for i, x in enumerate(names, 1) if len(w) > 2 and x.startswith(w[:3])), de.today().month)
    return f"In season in most of India in {names[n - 1].capitalize()}: {_SEASON[n]}. It varies by a few weeks between north and south.", {"month": n, "produce": _SEASON[n].split(", ")}

