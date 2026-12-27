"""
core/food_safety.py

Keeps food you're allergic to out of what Hestia suggests.

You tell Hestia about an allergy in passing ("I'm allergic to peanuts") or add it to your medical file. Dishes come
from a public recipe list or a language model, neither of which knows. So every food suggestion is checked against the
words here before you see it. A dish's name doesn't list everything in it: this removes what is certain, and the reply
still tells you to check the rest.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

_FAMILIES = {
    "peanut": ("peanut", "peanuts", "moongphali", "groundnut", "groundnuts", "satay", "kung pao", "pad thai", "chikki", "gado"),
    "nut": ("nut", "nuts", "kaju", "badam", "akhrot", "almond", "almonds", "cashew", "cashews", "walnut", "walnuts", "pistachio", "pistachios", "hazelnut", "hazelnuts", "pecan", "pecans", "praline",
            "marzipan", "baklava", "korma", "pesto", "frangipane", "bakewell"),
    "milk": ("milk", "cheese", "butter", "cream", "creamy", "paneer", "ghee", "curd", "dahi", "malai", "khoya", "mawa", "makhan", "buttermilk", "chaas", "chaach", "yogurt", "yoghurt", "lassi", "kheer", "custard", "alfredo", "carbonara", "raita", "cheesecake", "makhani"),
    "egg": ("egg", "eggs", "mayo", "anda", "omelette", "omelet", "frittata", "quiche", "mayonnaise", "meringue", "shakshuka", "custard", "carbonara"),
    "fish": ("fish", "salmon", "tuna", "cod", "anchovy", "anchovies", "mackerel", "sardine", "sardines", "haddock", "sushi", "pomfret", "surmai", "kedgeree"),
    "shellfish": ("shellfish", "prawn", "prawns", "shrimp", "crab", "lobster", "mussel", "mussels", "oyster", "oysters", "clam", "clams", "scallop", "scallops", "squid", "calamari", "paella", "laksa"),
    "gluten": ("wheat", "flour", "atta", "maida", "suji", "sooji", "rava", "semolina", "barley", "rye", "seviyan", "vermicelli", "breadcrumbs", "soy sauce", "soya sauce", "bread", "pasta", "noodle", "noodles", "naan", "roti", "chapati", "chapatis", "paratha", "cake", "cakes", "pie", "pizza", "burger", "seitan", "pastry", "dumplings", "pancakes", "lasagne", "spaghetti", "couscous"),
    "soy": ("soy", "soya", "tofu", "tempeh", "edamame", "miso", "teriyaki"),
    "sesame": ("sesame", "gingelly", "tahini", "hummus", "halva", "til"),
}
_SAME = {"peanuts": "peanut", "groundnut": "peanut", "groundnuts": "peanut", "nuts": "nut", "tree nuts": "nut", "tree nut": "nut", "dairy": "milk", "lactose": "milk", "cheese": "milk", "eggs": "egg",
         "seafood": "shellfish", "prawns": "shellfish", "shrimp": "shellfish", "crab": "shellfish", "wheat": "gluten", "soya": "soy", "soybean": "soy", "til": "sesame"}
_SAID = re.compile(r"\b(?:allergic to|allergy to|allerg(?:y|ies|ic)[:\s-]+(?:to\s+)?|intolerant to|intolerance to)\s*(?P<w>[a-z][a-z ,&/]*)", re.I)
_BEFORE = re.compile(r"\b(?P<w>[a-z]+(?: [a-z]+)?) (?:allergy|intolerance)\b", re.I)


#: Names that hold a word of a family without being of it.
_NOT = {"milk": r"\b(?:coconut|almond|soya?|oat|rice|cashew) (?:milk|cream|yog?h?urt)\b|\b(?:peanut|almond|cocoa|cashew|nut) butter\b|\bcream of tartar\b|\bcream crackers?\b|\bbutter ?(?:beans?|nut squash)\b",
        "gluten": r"\b(?:rice|gram|besan|chickpea|corn|ragi|millet|jowar|bajra|almond|coconut|potato|tapioca|gluten[- ]free) (?:flour|noodles?|vermicelli|roti|pasta|bread|atta)\b|\bcornflour\b", "egg": r"\begg ?plants?\b"}


def allergens(statements: Iterable[str]) -> set[str]:
    """What you are allergic to, from what you told Hestia.

    Args:
        statements (Iterable[str]): Facts and notes, one each, such as ``"user_is_allergic_to_peanuts: yes"``.

    Returns:
        set[str]: Family names such as ``"peanut"``, or the word itself for anything without a family.
    """
    out: set[str] = set()
    for s in statements:
        t = re.sub(r"[_\s]+", " ", str(s or "")).lower()
        if re.search(r"\b(?:not|no longer) allergic\b|: ?(?:no|none|false)\b", t):
            continue
        for m in [*_SAID.finditer(t), *_BEFORE.finditer(t)]:
            for w in re.split(r",|&|/|\band\b", re.sub(r"\b(?:yes|true|is|are|the|a|an|user|my|i|have|has|severe|mild|food)\b", " ", m["w"])):
                w = " ".join(w.split())
                if len(w) > 2:
                    out.add(_SAME.get(w, w[:-1] if w.endswith("s") and w[:-1] in _FAMILIES else w))
    return out


def contains(text: str, avoid: Iterable[str]) -> str:
    """The first word in a dish or description that names something to avoid.

    Args:
        text (str): The dish.
        avoid (Iterable[str]): From ``allergens``.

    Returns:
        str: The word, or "" when none is there.
    """
    whole = f" {re.sub(r'[^a-z]+', ' ', str(text or '').lower())} "
    for a in avoid:
        low = re.sub(_NOT[a], " ", whole) if a in _NOT else whole
        for w in _FAMILIES.get(a, (a, a + "s")):
            if f" {w} " in low:
                return w
        if a == "nut" and re.search(r" (?!coco|dough|butter|chest)\w*nuts? ", low):
            return "nut"
    return ""


def yours(queries: Any) -> set[str]:
    """Your allergies, asked of memory and of the medical file.

    Args:
        queries (Any): A module's query port.

    Returns:
        set[str]: From ``allergens``; empty when nothing is known.
    """
    said: list[str] = []
    for module, name in (("mnemosyne", "allergies"), ("apollo", "allergies")):
        got = queries.ask(module, name, {}, default=[])
        said += [str(x) for x in got] if isinstance(got, (list, tuple)) else []
    return allergens(said)
