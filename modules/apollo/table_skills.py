"""
modules/apollo/table_skills.py

What your health says about food. Demeter asks here before she suggests, plans or cooks anything: your allergies, what your
medical file and medicines mean for a dish, its nutrients, and what is left of your calorie goal today.

It warns and explains; it does not treat. Nothing here changes a goal, and it never tells you to eat less than your own goal.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from core import foods
from core.food_safety import allergens, contains, yours
from core.skills import Skills, listed

logger = logging.getLogger(__name__)
SKILLS = Skills("apollo")

_AGED = ("cheese", "soy sauce", "wine", "fish sauce")
#: words in your file | what to look at in a dish: a nutrient over a limit in one serving, or ingredients | what to say
_CONDITIONS: tuple[tuple[str, dict, str], ...] = (
    (r"diabet|blood sugar|hba1c|insulin resist", {"sweet": 10}, "It has {amount} g of sugar, honey or jaggery in a serving, which raises blood sugar quickly"),
    (r"diabet|blood sugar|hba1c|insulin resist", {"carbs": 60}, "It has {amount} g of carbohydrate in a serving; a smaller portion with more vegetables or protein raises blood sugar less"),
    (r"hypertens|high blood pressure|high bp|heart failure|kidney|renal", {"sodium": 600}, "It has {amount} mg of sodium in a serving, about {share}% of the 2,000 mg a day the WHO advises; use less salt"),
    (r"kidney (?:disease|failure)|chronic kidney|renal|\bckd\b|high potassium|hyperkal", {"kind": "p"}, "There is much potassium in {foods}"),
    (r"cholesterol|heart disease|coronary|heart attack|angina|triglycer", {"rich": 12}, "It has {amount} g of ghee, butter, cream or cheese fat in a serving; use oil and less of it"),
    (r"pregnan", {"food": ("wine",)}, "No amount of alcohol is known to be safe in pregnancy"),
    (r"pregnan", {"kind": "mse"}, "Cook {foods} right through; in pregnancy half-cooked meat, fish and eggs are a risk"),
    (r"\bgout\b|uric acid", {"food": ("mutton", "beef", "pork", "minced meat", "prawns", "fish", "tuna", "salmon", "wine")}, "Uric acid can rise with {foods}"),
    (r"lactose", {"food": ("milk", "cream", "condensed milk", "buttermilk", "curd", "paneer")}, "There is lactose in {foods}"),
    (r"kidney stone|oxalate", {"food": ("spinach", "beetroot", "almonds", "cashews", "peanuts")}, "There is much oxalate in {foods}, which matters for the commonest kind of kidney stones"),
    (r"fatty liver|cirrhosis|hepatitis|liver disease", {"food": ("wine",)}, "Alcohol harms a liver that is already ill"),
)
_MEDICINES: tuple[tuple[str, dict, str], ...] = (
    (r"warfarin|acenocoumarol|acitrom|coumadin", {"kind": "l"}, "There is much vitamin K in {foods}, which works against {medicine}; keep the amount about the same from week to week"),
    (r"simvastatin|atorvastatin|lovastatin|felodipine|nifedipine|tacrolimus|ciclosporin|cyclosporin", {"food": ("grapefruit",)}, "Grapefruit can make {medicine} much stronger; leave it out"),
    (r"metronidazole|tinidazole|disulfiram", {"food": ("wine",)}, "Don't combine alcohol with {medicine}"),
    (r"phenelzine|tranylcypromine|isocarboxazid|linezolid", {"food": _AGED}, "With {medicine}, blood pressure can rise dangerously from {foods}"),
    (r"levothyroxine|thyronorm|eltroxin|thyrox", {"food": ("soya chunks", "tofu", "milk", "coffee")}, "Leave the time your doctor told you between {medicine} and {foods}, which can weaken it"),
    (r"ciprofloxacin|doxycycline|tetracycline|minocycline|levofloxacin", {"food": ("milk", "curd", "paneer", "cheese", "buttermilk")}, "Leave a few hours between {medicine} and {foods}, which binds it"),
    (r"spironolactone|eplerenone|\w+pril\b|\w+sartan\b", {"kind": "p"}, "There is much potassium in {foods}, which {medicine} can keep in the body; normal portions are usually fine, salt substitutes are not"),
)
_SWEET = ("sugar", "jaggery", "honey", "condensed milk", "dates")
_RICH = ("ghee", "butter", "cream", "cheese", "coconut")
#: Allergies that are no matter of food.
_DRUG = re.compile(r"cillin|sulfa|sulpha|cef|ceph|mycin|floxacin|cycline|aspirin|ibuprofen|diclofenac|paracetamol|nsaid|codeine|morphine|iodine|contrast|latex|an(?:a)?esthe|insulin|vaccine|dust|pollen|mites?|pet|cat|dog|bee|wasp|nickel|perfume", re.I)
_ASK = "I go by your medical file; your doctor or pharmacist knows your case."


def _file() -> tuple[list[str], list[str]]:
    """What the medical file says that matters for food.

    Returns:
        tuple[list[str], list[str]]: Conditions, and the medicines you take now.
    """
    from modules.apollo.care_skills import file_
    f = file_()
    ill = [r["name"] for r in f.all("record") if r.get("sort") in ("diagnosis", "condition", "note") and not re.search(r"\b(?:no|not|former|family|father|mother|ruled out|past|cured)\b", r["name"], re.I)]
    return ill, [r["name"] for r in f.all("medicine") if r.get("on", True)]


def _hit(rule: dict, rows: list[dict], serves: float, per: dict) -> Optional[dict]:
    """Whether a dish touches a rule.

    Args:
        rule (dict): What to look at.
        rows (list[dict]): Ingredients with ``food`` and ``grams``.
        serves (float): How many it serves.
        per (dict): Nutrients of one serving.

    Returns:
        Optional[dict]: Words for the sentence, or None.
    """
    def sum_of(names: tuple, share: Optional[int] = None) -> float:
        """Grams of some ingredients in a serving, or of one of their nutrients.

        Args:
            names (tuple): The ingredients.
            share (Optional[int]): The place of a nutrient. Optional.

        Returns:
            float: Grams.
        """
        return sum(float(r["grams"]) * (foods.FOODS[r["food"]].per100[share] / 100 if share is not None else 1) for r in rows if r.get("food") in names and r.get("grams")) / serves
    if "sweet" in rule or "rich" in rule:
        n = sum_of(_SWEET, 6) if "sweet" in rule else sum_of(_RICH, 3)
        return {"amount": f"{n:.0f}"} if n > rule.get("sweet", rule.get("rich", 0)) else None
    for k in ("carbs", "sodium"):
        if k in rule:
            return {"amount": f"{per[k]:.0f}", "share": f"{per[k] / 20:.0f}"} if per[k] > rule[k] else None
    if "food" in rule:
        got = [r["food"] for r in rows if r.get("food") in rule["food"]]
    else:                                                       # a garnish doesn't count
        got = [r["food"] for r in rows if (f := foods.FOODS.get(r.get("food") or "")) and set(rule["kind"]) & set(f.kinds) and (float(r.get("grams") or 0) / serves >= 30 or rule["kind"] == "mse")]
    return {"foods": listed(list(dict.fromkeys(got)))} if got else None


def judge(ap: Any, params: dict) -> dict:
    """Look at a dish, or only at what is known about you.

    Args:
        ap (Any): Apollo.
        params (dict): ``items``: ingredient lines or rows with ``name``, ``food`` and ``grams``; ``serves``; ``title``. All optional.

    Returns:
        dict: ``allergies`` you have, ``blocked`` (the ingredient you must not have, or ""), ``cautions``, ``serving`` (nutrients),
        ``unknown`` ingredients, and ``goal``, ``eaten`` and ``left`` in kcal (None without a goal).
    """
    rows = [foods.ingredient(i) if isinstance(i, str) else dict(i) for i in params.get("items") or []]
    serves = max(0.5, float(params.get("serves") or 1))
    all_ = foods.nutrients(rows)
    per = {k: all_[k] / serves for k in foods.NUTRIENTS}
    avoid = yours(ap.queries) | allergens(ap.query_allergies({}))
    ill, take = _file()
    if any(re.search(r"c(?:o)?eliac", x, re.I) for x in ill):
        avoid = avoid | {"gluten"}
    blocked = ""
    for r in [*rows, {"name": params.get("title") or ""}]:
        # "besan" says nothing about soy; the known name and its kinds do.
        f = foods.FOODS.get(r.get("food") or "")
        blocked = contains(f"{r.get('name', '')} {f.name if f and f.name not in ('oil', 'stock') else ''}", avoid)
        if not blocked and f:
            blocked = next((f.name for a in avoid if {"gluten": "g", "milk": "d", "egg": "e", "nut": "n"}.get(a, "-") in f.kinds and not (a == "milk" and f.name in ("tofu", "dark chocolate"))), "")
            blocked = blocked or next((f.name for a in avoid if foods.food(a) is f), "")
        if blocked:
            blocked = str(r.get("name") or blocked)
            break
    cautions: list[str] = []
    for table, mine in ((_CONDITIONS, ill), (_MEDICINES, take)):
        for rx, rule, say in table:
            who = next((x for x in mine if re.search(rx, x, re.I)), None)
            if who and rows and (h := _hit(rule, rows, serves, per)):
                cautions.append(say.format(**{"medicine": who, "amount": "", "share": "", "foods": "", **h}))
    goal = eaten = None
    try:
        g = ap.db.get_goal("calories_kcal")
        goal = float(g["target_value"]) if g else None
        eaten = float(sum(x.get("kcal") or 0 for x in ap._meals_on(ap._now(None).date())))
    except Exception:
        logger.warning("Today's meals couldn't be read.", exc_info=True)
    return {"allergies": sorted(avoid), "blocked": blocked, "cautions": list(dict.fromkeys(cautions)), "serving": {k: round(v, 1) for k, v in per.items()}, "unknown": all_["unknown"],
            "goal": goal, "eaten": eaten, "left": None if goal is None or eaten is None else round(goal - eaten)}


@SKILLS.add("apollo_eating_advice", r"what (?:should|must|do) i (?:avoid|watch out for|be careful with)(?: when)?(?: eating| cooking| in (?:my )?food| with food| to eat)", r"(?:what|which) foods? (?:should|must|do) i avoid", r"what does (?:apollo|my health|my medical file) say about (?:my )?(?:food|eating|diet)", r"does (?:any of )?my (?:medicine|medication|medicines) (?:affect|matter for|go with) (?:what i eat|food|my food)")
def eating_advice(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What your allergies, conditions and medicines mean for what you eat.

    Say, for example: "what should I avoid eating".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The points, each with the reason.
    """
    got = judge(ap, {})
    ill, take = _file()
    eaten = [a for a in got["allergies"] if not _DRUG.search(a)]
    drugs = [a for a in got["allergies"] if _DRUG.search(a)]
    out = [f"- Never: {listed(eaten)} (allergy or intolerance)."] if eaten else []
    general = {"sweet": "Sugar, honey and jaggery raise blood sugar quickly", "carbs": "Large portions of rice, bread or pasta raise blood sugar; go for smaller ones with vegetables and protein", "sodium": "Salt: the WHO advises under 2,000 mg of sodium a day, about a teaspoon of salt with everything in it", "rich": "Ghee, butter, cream and cheese: use oil, and less of it"}
    for table, mine in ((_CONDITIONS, ill), (_MEDICINES, take)):
        for rx, rule, say in table:
            who = next((x for x in mine if re.search(rx, x, re.I)), None)
            if who:
                kinds = [f.name for f in foods.FOODS.values() if rule.get("kind") in ("l", "p") and rule["kind"] in f.kinds]
                names = listed(list(rule.get("food") or kinds)[:6]) or "meat, fish and eggs"
                words = next((general[k] for k in general if k in rule), "") or say.format(medicine=who, foods=names, amount="", share="")
                out.append(f"- {words} (because of: {who}).")
    if drugs and out:
        out.append(f"- Your allergy to {listed(drugs)} is about medicines, not food. Tell every doctor and pharmacist.")
    if not out:
        return "Your medical file names no allergy, condition or medicine that I have a food rule for. Add one with, for example, \"add allergy to peanuts\" or \"add condition high blood pressure\".", got
    return "For your food:\n" + "\n".join(dict.fromkeys(out)) + f"\n{_ASK} Demeter asks me about this before she suggests a dish.", got

