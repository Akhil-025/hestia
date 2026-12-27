"""Tests for Demeter: ingredients, what Apollo lets through, pantry, recipes, cooking, plans, kitchen knowledge and the page."""
from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import book as books, food_safety, foods  # noqa: E402
from core.book import Book  # noqa: E402
from modules.apollo import care_skills, table_skills  # noqa: E402
from modules.demeter import DemeterEngine, cook, recipes  # noqa: E402
from modules.demeter.skills import SKILLS  # noqa: E402

NOW = datetime(2026, 12, 27, 10, 0)                               # a Sunday


# -- ingredients -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("line, food, grams", [
    ("1 1/2 cups rice, washed", "rice", 292.5), ("½ tsp haldi", "turmeric", 1.35), ("200 g paneer (cubed)", "paneer", 200), ("1 tin (400 g) chopped tomatoes", "chopped tomatoes", 400),
    ("3 cloves garlic", "garlic", 12), ("half a dozen eggs", "egg", 300), ("2-3 green chillies", "green chilli", 10), ("milk 2 litres", "milk", 2041.7), ("a pinch of hing", "asafoetida", 0.4),
    ("1 cup coconut milk", "coconut milk", 240), ("rice noodles 100 g", "rice noodles", 100), ("4 whole cloves", "cloves", 0.4), ("salt to taste", "salt", None), ("1 litre oat milk", "", None), ("a spanner", "", None)])
def test_a_line_of_a_recipe_is_read(line, food, grams):
    """Amounts, units and names, in English and Hindi.

    Args:
        line: The line.
        food: The ingredient behind it.
        grams: Its weight.
    """
    x = foods.ingredient(line)
    assert x["food"] == food and (x["grams"] is None if grams is None else x["grams"] == pytest.approx(grams, rel=0.01))


def test_every_ingredient_is_plausible_and_finds_itself():
    """The energy of each agrees with its protein, carbohydrate, fat (and fibre, alcohol) within reason."""
    for f in foods.FOODS.values():
        assert foods.food(f.name) is f, f.name
        kcal, protein, carbs, fat, fibre, sodium, sugar = f.per100
        assert protein + fat + carbs <= 103 and sugar <= carbs + 1 and min(f.per100) >= 0, f.name
        if f.name in ("wine", "vanilla", "baking powder", "cocoa powder"):        # alcohol, and starch that is mostly minerals
            continue
        assert kcal <= 4 * protein + 4 * carbs + 9 * fat + 25 and kcal >= 4 * protein + 4 * (carbs - fibre) + 9 * fat - max(45, 0.22 * kcal) - 0.01, (f.name, kcal)


def test_amounts_are_shown_as_a_cook_writes_them():
    """Fractions, plurals and round weights."""
    assert [foods.shown(1.5, "cup"), foods.shown(0.25, "tsp"), foods.shown(1350, "g"), foods.shown(187.5, "g"), foods.shown(None, "")] == ["1½ cups", "¼ tsp", "1.35 kg", "190 g", ""]
    assert foods.counted("green chilli, slit", 2) == "green chillies, slit" and foods.counted("onions", 1) == "onion" and foods.counted("spanner", 2) == "spanner"


@pytest.mark.parametrize("words, avoid, bad", [("coconut milk", "milk", False), ("peanut butter", "milk", False), ("buttermilk", "milk", True), ("rice flour", "gluten", False), ("maida", "gluten", True), ("eggplant", "egg", False), ("moongphali chutney", "peanut", True), ("badam", "nut", True), ("coconut", "nut", False), ("dahi", "milk", True), ("soy sauce", "gluten", True)])
def test_allergens_by_their_kitchen_names(words, avoid, bad):
    """Hindi names count; things that only sound like it don't.

    Args:
        words: An ingredient.
        avoid: The allergy.
        bad: Whether it must be left out.
    """
    assert bool(food_safety.contains(words, {avoid})) is bad


def test_the_built_in_recipes_are_sound():
    """Every ingredient is known, every one is used, raw beans are boiled, and nothing is over a sensible size."""
    all_ = recipes.basics()
    assert len(all_) >= 29 and len({r["title"] for r in all_}) == len(all_)
    for r in all_:
        rows = recipes.rows(r)
        per = foods.nutrients(rows)
        assert not per["unknown"], (r["title"], per["unknown"])
        assert 40 <= per["kcal"] / r["serves"] <= 700 and per["sodium"] / r["serves"] <= 1300 and len(r["steps"]) >= 2 and r["minutes"] >= 5, r["title"]
        text = " ".join(r["steps"]).lower()
        for x in rows:
            f = foods.FOODS[x["food"]]
            words = {w for n in (x["name"].split(",")[0].lower(), f.name, *f.also) for w in (n, n.split()[-1], n.split()[0])}
            assert x["food"] in ("water", "salt") or any(w.rstrip("s") in text for w in words) or re.search(r"spice|vegetable|lentil|bean|dal\b|chunks|flour|batter", text), (r["title"], x["name"])
        if "vegan" in r["tags"]:
            assert r["title"] == "Roti" or not recipes.against(r, {"diets": ["vegan"]}), r["title"]
    rajma = next(r for r in all_ if r["title"] == "Rajma masala")
    assert "boil them hard for 10 minutes" in " ".join(rajma["steps"])


# -- the kitchen, with a real Apollo behind it ---------------------------------------------------------------------------

@pytest.fixture
def kitchen(tmp_path, monkeypatch):
    """Demeter with a real medical file, no internet and a pretended language model.

    Args:
        tmp_path: A folder.
        monkeypatch: Pytest's monkeypatch.

    Yields:
        DemeterEngine: The module; ``alerts``, ``asked`` and ``goal`` are what a test looks at.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(books, "_open", {})
    from core import api_hub

    def offline(*a, **k):
        """Refuse.

        Args:
            *a: Unused.
            **k: Unused.

        Raises:
            ValueError: Always.
        """
        raise ValueError("I can't reach it")
    monkeypatch.setattr(api_hub, "get", offline)
    goal, eaten = {}, []
    db = SimpleNamespace(get_goal=lambda k: {"target_value": goal["kcal"]} if goal else None)
    ap = SimpleNamespace(db=db, queries=SimpleNamespace(ask=lambda *a, **k: []), query_allergies=lambda p: [f"allergy: {r['name']}" for r in care_skills.file_().all("record") if r["sort"] == "allergy"], _meals_on=lambda d: eaten, _now=lambda n: NOW)
    d = DemeterEngine({}, Book(str(tmp_path / "demeter" / "book.db")), clock=lambda: NOW, arm=False)
    d.alerts, d.asked, d.goal, d.eaten, d.apollo_on, d.page = [], [], goal, eaten, [True], {}

    def ask(module, name, params=None, default=None):
        """Answer for the other modules.

        Args:
            module: Which.
            name: The question.
            params: Its details.
            default: Without an answer.

        Returns:
            Any: The answer.
        """
        if name == "food_check":
            return table_skills.judge(ap, params) if d.apollo_on[0] else default
        return d.page or default if name == "recipe_page" else default
    d.queries = SimpleNamespace(ask=ask)
    d.events = SimpleNamespace(publish=lambda e, p=None, **k: d.alerts.append(p))
    d.actions = SimpleNamespace(request=lambda i, e=None, label="": d.asked.append((i, e)) or {"response": "Logged."})
    yield d
    cook._now.clear()


def tell(d, text, **more):
    """Say something to Demeter.

    Args:
        d: The module.
        text: The words.
        **more: More parts.

    Returns:
        dict: The reply.
    """
    hit = SKILLS.match(text)
    assert hit, f"nobody understands {text!r}"
    return d.handle(hit[0].intent, {"raw_query": text, **more}, {})


def yes(d, r):
    """Say yes.

    Args:
        d: The module.
        r: The question.

    Returns:
        dict: What came of it.
    """
    assert r.get("needs_confirmation"), r
    return d.handle(r["confirm_intent"], {"raw_query": "yes", **r["confirm_entities"]}, {})


def test_an_allergy_rules_a_dish_out_everywhere(kitchen):
    """Suggesting, searching, planning, cooking, swapping and inventing all ask Apollo first.

    Args:
        kitchen: The module.
    """
    assert "Lemon rice" in tell(kitchen, "find a recipe with peanuts")["response"]
    care_skills.file_().add("record", "peanuts", sort="allergy")
    r = tell(kitchen, "let's cook lemon rice")
    assert r["data"]["status"] == "cannot" and "holds peanuts" in r["response"] and "roasted chana" in r["response"] and kitchen.stove.get() is None
    assert "STOP" in tell(kitchen, "recipe for kanda poha")["response"]
    assert "Lemon rice" not in json.dumps(tell(kitchen, "find quick recipes")["data"])
    assert not {"Lemon rice", "Kanda poha"} & set(sum(sum(tell(kitchen, "plan meals for 14 days with breakfast")["data"]["plan"], []), []))
    assert tell(kitchen, "swap friday's dinner for lemon rice")["data"]["status"] == "cannot"
    kitchen.llm = SimpleNamespace(generate=lambda p, **k: json.dumps({"title": "Nutty paneer", "minutes": 20, "items": ["200 g paneer", "100 g rice", "1 tsp salt", "30 g peanuts"], "steps": ["Cook the rice.", "Fry the paneer.", "Mix."]}))
    r = tell(kitchen, "invent a dish with paneer and rice")
    assert r["data"]["status"] == "cannot" and "peanuts" in r["response"]
    assert all("peanut" not in s.lower() for s in tell(kitchen, "substitute for cashews")["data"]["instead"])


def test_without_apollo_she_says_she_hasnt_checked(kitchen):
    """An unanswered question is never taken for "no allergies".

    Args:
        kitchen: The module.
    """
    kitchen.apollo_on[0] = False
    for t in ("recipe for dal tadka", "let's cook dal tadka", "what can I cook for dinner", "plan my meals for the week"):
        assert "haven't checked your allergies" in tell(kitchen, t)["response"], t


def test_conditions_and_medicines_add_a_caution(kitchen):
    """Salt with high blood pressure, carbohydrate and sugar with diabetes, greens with warfarin, grapefruit with a statin.

    Args:
        kitchen: The module.
    """
    f = care_skills.file_()
    assert tell(kitchen, "is palak paneer good for me")["data"]["cautions"] == []
    f.add("record", "high blood pressure", sort="condition")
    f.add("record", "type 2 diabetes", sort="diagnosis")
    f.add("medicine", "Warfarin", on=True)
    f.add("medicine", "Atorvastatin", on=True)
    said = " ".join(tell(kitchen, "is palak paneer good for me")["data"]["cautions"])
    assert "sodium" in said and "vitamin K in spinach" in said and "Warfarin" in said
    assert "Atorvastatin" in tell(kitchen, "can I eat grapefruit")["response"]
    assert "blood sugar" in tell(kitchen, "is sugar good for me")["response"]
    assert "doctor or pharmacist" in tell(kitchen, "recipe for palak paneer")["response"]
    f.change(f.one("medicine", "Warfarin")["id"], on=False)
    assert "Warfarin" not in tell(kitchen, "is palak paneer good for me")["response"]
    f.add("record", "father had gout", sort="note")
    assert "uric" not in tell(kitchen, "is chicken good for me")["response"].lower()


def test_apollo_explains_what_to_avoid(kitchen):
    """His own ability lists each point with its reason, and says when there is none.

    Args:
        kitchen: The module, for the folder.
    """
    ap = SimpleNamespace(db=SimpleNamespace(get_goal=lambda k: None), queries=SimpleNamespace(ask=lambda *a, **k: []), query_allergies=lambda p: ["allergy: prawns"], _meals_on=lambda d: [], _now=lambda n: NOW)
    care_skills.file_().add("record", "coeliac disease", sort="diagnosis")
    care_skills.file_().add("record", "kidney stones", sort="condition")
    words, data = table_skills.eating_advice(ap, "what should I avoid eating", {})
    assert set(data["allergies"]) == {"gluten", "shellfish"} and "oxalate" in words and "kidney stones" in words
    assert table_skills.judge(ap, {"items": ["200 g semolina"]})["blocked"] and not table_skills.judge(ap, {"items": ["200 g rice", "100 g gram flour"]})["blocked"]


def test_nutrients_and_the_goal(kitchen):
    """Known figures: 100 g rice and 100 g toor dal for two; the goal is only ever compared, never set.

    Args:
        kitchen: The module.
    """
    kitchen.goal["kcal"] = 2000
    kitchen.eaten.append({"kcal": 500})
    a = kitchen.apollo({"title": "x", "serves": 2, "items": ["100 g rice", "100 g toor dal", "a spanner"], "steps": []})
    assert a["serving"]["kcal"] == pytest.approx(351.5) and a["serving"]["protein"] == pytest.approx(14.5) and a["left"] == 1500 and a["unknown"] == ["spanner"]
    assert "1500 kcal of today's goal left" in tell(kitchen, "recipe for upma")["response"]
    kitchen.eaten.append({"kcal": 1700})
    assert "goal left" not in tell(kitchen, "recipe for upma")["response"]


def test_a_guest_learns_nothing_about_your_health(kitchen, monkeypatch):
    """The dish is still refused, without the reason.

    Args:
        kitchen: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    from modules.demeter import engine, plan_skills, recipe_skills
    care_skills.file_().add("record", "peanuts", sort="allergy")
    care_skills.file_().add("record", "high blood pressure", sort="condition")
    for m in (engine, plan_skills, recipe_skills):
        monkeypatch.setattr(m, "is_guest", lambda: True)
    for t in ("let's cook lemon rice", "recipe for palak paneer", "what can I cook for dinner", "plan my meals for the week", "is upma good for me", "show my food preferences", "find quick recipes"):
        words = tell(kitchen, t)["response"].lower()
        assert not re.search(r"allerg|peanut|sodium|apollo|kcal", words), (t, words)
    assert kitchen.stove.get() is None


def test_the_pantry(kitchen):
    """Adding, dates, using, running out, and only food.

    Args:
        kitchen: The module.
    """
    r = tell(kitchen, "add 2 kg rice, 12 eggs and 500 g spinach to my pantry")
    assert "spinach by 30 December" in r["response"] and "my estimate" in r["response"]
    tell(kitchen, "I bought 1 kg rice")
    assert "3 kg rice" in tell(kitchen, "how much rice do I have")["response"]
    assert "8 eggs left" in tell(kitchen, "I used 4 eggs")["response"]
    tell(kitchen, "add 1 litre milk to my fridge, best before 28 December")
    assert "milk" in tell(kitchen, "what's expiring soon")["data"]["soon"]
    assert "shopping list" in tell(kitchen, "we're out of milk")["response"] and [s["name"] for s in kitchen.store.all("shopping")] == ["milk"]
    tell(kitchen, "I bought 2 litres milk")
    assert not kitchen.store.all("shopping")
    for t in ("I bought a car", "I bought 5 shares of rice exporters", "I have 3 hours left", "add a lamp to the kitchen", "how much time do I have", "I bought 30 tablets of metformin"):
        assert SKILLS.match(t) is None, t
    q = tell(kitchen, "empty my pantry")
    assert kitchen.pantry() and yes(kitchen, q) and not kitchen.pantry()


def test_old_food_is_named_once_a_day(kitchen):
    """The evening alert comes once, and not for what keeps.

    Args:
        kitchen: The module.
    """
    kitchen.stock("500 g paneer", "2026-12-28")
    kitchen.stock("2 kg rice")
    assert kitchen.run_background_jobs() == 0
    kitchen.clock = lambda: NOW.replace(hour=18)
    assert kitchen.run_background_jobs() == 1 and kitchen.run_background_jobs() == 0
    assert "paneer tomorrow" in kitchen.alerts[0]["text"] and "rice" not in kitchen.alerts[0]["text"] and kitchen.alerts[0]["urgency"] == "low"


def test_leftover_rice_keeps_one_day(kitchen):
    """Cooked rice until tomorrow, a curry for three days.

    Args:
        kitchen: The module.
    """
    assert tell(kitchen, "I have 2 bowls of rice left over")["data"]["until"] == "2026-12-28"
    assert tell(kitchen, "I have 3 portions of dal left")["data"]["until"] == "2026-12-30"
    assert "leftover rice" in tell(kitchen, "show my leftovers")["data"]["leftovers"]
    assert "Fried rice" in tell(kitchen, "what can I make with leftover rice")["response"]


def test_the_shopping_list(kitchen):
    """Amounts of the same thing add up, bought things land in the pantry, clearing asks.

    Args:
        kitchen: The module.
    """
    tell(kitchen, "add 1 litre milk, bread and 6 eggs to my shopping list")
    tell(kitchen, "add 500 ml milk to the shopping list")
    assert any(s["name"].startswith("1.55 kg") or "1.5" in s["name"] for s in kitchen.store.all("shopping") if "milk" in s["name"])
    assert "Bakery: bread" in tell(kitchen, "show my shopping list")["response"]
    tell(kitchen, "tick eggs off my shopping list")
    assert kitchen.have("egg") and len(kitchen.store.all("shopping")) == 2
    tell(kitchen, "I bought everything on my shopping list")
    assert kitchen.have("milk") and kitchen.have("bread") and not kitchen.store.all("shopping")
    r = tell(kitchen, "add the ingredients for chole for 4 to my shopping list")
    assert "250 g chickpeas" in r["response"]
    q = tell(kitchen, "clear my shopping list")
    assert kitchen.store.all("shopping") and yes(kitchen, q) and not kitchen.store.all("shopping")


def test_what_can_i_cook(kitchen):
    """What is there and what runs out first decide; a number opens the dish.

    Args:
        kitchen: The module.
    """
    tell(kitchen, "add 500 g spinach, 250 g paneer, onions, tomatoes, garlic and green chillies to my pantry")
    r = tell(kitchen, "what can I cook for dinner")
    assert r["data"]["recipes"][0] == "Palak paneer" and "Uses up your" in r["response"]
    assert tell(kitchen, "cook number 1")["data"]["title"] == "Palak paneer"
    assert tell(kitchen, "what can I cook with eggs in 15 minutes")["data"]["recipes"] == ["Masala omelette"]
    assert tell(kitchen, "what can I cook with saffron milk cake")["data"]["status"] in ("cannot", "ok")


def test_cooking_step_by_step(kitchen):
    """Start, steps, amounts, timer, the end with the pantry and Apollo's log after a yes.

    Args:
        kitchen: The module.
    """
    assert SKILLS.match("next") is None and SKILLS.match("how much salt") is None
    tell(kitchen, "add 1 kg toor dal, 6 onions to my pantry")
    r = tell(kitchen, "let's cook dal tadka for 8 people")
    assert "400 g toor dal" in r["response"] and "/kitchen" in r["response"]
    assert "You need 400 g toor dal, 6 cups water, 1 tsp turmeric and 2 tsp salt" in tell(kitchen, "next")["response"]
    assert "Step 2 of 7" in tell(kitchen, "next step")["response"]
    assert kitchen.timers.list() == [] and "12 minutes" in tell(kitchen, "start the timer")["response"] and kitchen.timers.list()[0].seconds == 720
    assert "2 tsp salt" in tell(kitchen, "how much salt do I need")["response"] and "no saffron" not in tell(kitchen, "how much garlic")["response"]
    assert SKILLS.match("how many calories are in a banana") is None
    assert "Step 1 of 7" in tell(kitchen, "back")["response"] and "Step 1 of 7" in tell(kitchen, "repeat")["response"]
    again = DemeterEngine({}, kitchen.store, clock=lambda: NOW, arm=False)              # a restart loses nothing
    assert again.stove.get()["at"] == 0 and cook.live()
    assert "last step" in tell(kitchen, "step 40")["response"]
    q = tell(kitchen, "I'm done cooking")
    assert kitchen.asked == [] and not cook.live() and not kitchen.timers.list() and kitchen.have("toor dal")[0]["grams"] == pytest.approx(600)
    assert "Logged" in yes(kitchen, q)["response"] and kitchen.asked == [("apollo_log_meal", {"food": "Dal tadka", "kcal": 264, "protein": 12})]
    assert SKILLS.match("next") is None
    forged = kitchen.handle("cook_finish", {"raw_query": "yes", "log": "Cake", "kcal": 9, "protein": 9, "sure": "x"}, {})
    assert "Nothing" in forged["response"] and len(kitchen.asked) == 1


def test_a_timer_calls_you_and_the_tv(kitchen):
    """The alert is urgent, and a TV that is on shows it.

    Args:
        kitchen: The module.
    """
    shown = []
    kitchen.devices = SimpleNamespace(show=lambda text, **k: shown.append((k["kind"], text)) or 1)
    tell(kitchen, "let's cook upma on the tv")
    tell(kitchen, "next")
    assert shown[-1][0] == "card" and "Roast the semolina" in shown[-1][1]
    t = kitchen.timers.start(0.0, "upma")
    kitchen.timers._ring(t.id)
    assert kitchen.alerts[-1]["urgency"] == "urgent" and "upma" in kitchen.alerts[-1]["text"] and shown[-1][0] == "alert"


def test_recipes_are_kept_rated_and_deleted(kitchen):
    """From text, from a page, with stars and a note, and gone after a yes.

    Args:
        kitchen: The module.
    """
    r = tell(kitchen, "save this recipe:\nLemon pasta\nServes 2\nIngredients\n200 g pasta\n1 lemon\n30 g butter\nMethod\n1. Boil the pasta for 9 minutes.\n2. Mix it with lemon juice and butter.")
    assert r["data"]["title"] == "Lemon pasta" and "3 ingredients, 2 steps, for 2" in r["response"]
    assert "400 g pasta" in tell(kitchen, "recipe for lemon pasta for 4")["response"]
    kitchen.page = {"title": "Butter chicken", "serves": 4, "minutes": 60, "items": ["800 g chicken", "50 g butter"], "steps": ["Fry the chicken.", "Simmer for 30 minutes."], "url": "https://example.com/bc"}
    assert "Butter chicken" in tell(kitchen, "save the recipe from https://example.com/bc")["response"]
    kitchen.page = {"problem": "example.com has no recipe there that I can read"}
    assert tell(kitchen, "save the recipe from https://example.com/none")["data"]["status"] == "cannot"
    assert set(tell(kitchen, "show my recipes")["data"]["mine"]) == {"Lemon pasta", "Butter chicken"}
    tell(kitchen, "rate dal tadka 5 stars: less salt")
    assert "Your note: less salt" in tell(kitchen, "recipe for dal tadka")["response"]
    q = tell(kitchen, "delete my lemon pasta recipe")
    assert len(kitchen.mine()) == 2 and yes(kitchen, q) and len(kitchen.mine()) == 1
    assert tell(kitchen, "delete my dal tadka recipe")["data"]["status"] == "cannot"


def test_dishes_of_themealdb(kitchen, monkeypatch):
    """Its records become recipes with steps, and say where they come from.

    Args:
        kitchen: The module.
        monkeypatch: Pytest's monkeypatch.
    """
    from core import api_hub
    meal = {"strMeal": "Spicy Arrabiata Penne", "strCategory": "Vegetarian", "strArea": "Italian", "strInstructions": "STEP 1\r\nBoil the penne.\r\nSTEP 2\r\nMake the sauce.\r\n3. Mix them.", "strIngredient1": "penne rigate", "strMeasure1": "1 pound", "strIngredient2": "olive oil", "strMeasure2": "1/4 cup", "strIngredient3": "", "strMeasure3": " ", "strYoutube": "https://www.youtube.com/watch?v=1", "strSource": None}
    monkeypatch.setattr(api_hub, "get", lambda name, url, params, **k: {"meals": [meal]} if "search" in url and "arrabiata" in params["s"].lower() else {"meals": None})
    r = tell(kitchen, "recipe for spicy arrabiata penne")
    assert "TheMealDB" in r["response"] and "1. Boil the penne." in r["response"] and "3. Mix them." in r["response"] and "- 0.5 lb penne rigate" in r["response"]
    assert "I have no recipe for unicorn stew" in tell(kitchen, "recipe for unicorn stew")["response"]


def test_an_invented_dish_is_checked(kitchen):
    """Nonsense is refused; meat and kidney beans get their safety step; a good one can be saved.

    Args:
        kitchen: The module.
    """
    assert "Ollama" in tell(kitchen, "invent a dish with rice")["response"]
    for raw in ("hello", "{}", '{"title": "x", "items": ["1 kg salt", "1 g rice", "1 g oil"], "steps": ["a", "b", "c"]}', '{"title": "x", "items": [1], "steps": "no"}', '{"title": "Moon", "items": ["2 moonstones", "3 stars", "1 comet"], "steps": ["a", "b", "c"]}'):
        kitchen.llm = SimpleNamespace(generate=lambda p, raw=raw, **k: raw)
        assert tell(kitchen, "invent a dish with rice")["data"]["status"] == "cannot", raw
    good = {"title": "Bean and chicken pot", "minutes": 40, "items": ["200 g chicken", "150 g rajma", "1 tsp salt", "2 tomatoes"], "steps": ["Fry the chicken.", "Add the rest.", "Simmer for 30 minutes."]}
    kitchen.llm = SimpleNamespace(generate=lambda p, **k: json.dumps(good))
    r = tell(kitchen, "invent a new dish with chicken and rajma")
    assert "nobody has cooked it" in r["response"] and "74 °C" in r["response"] and "boil them hard for 10 minutes" in r["response"]
    assert "Saved" in tell(kitchen, "save that recipe")["response"] and kitchen.mine()


def test_your_way_of_eating(kitchen):
    """Diet, dislikes and people hold for suggestions and plans; an allergy is sent to Apollo's file.

    Args:
        kitchen: The module.
    """
    r = tell(kitchen, "my food preferences: vegetarian, no mushrooms, 3 people, allergic to nuts")
    assert r["data"]["diets"] == ["vegetarian"] and r["data"]["dislikes"] == ["mushroom"] and r["data"]["people"] == 3 and "medical file" in r["response"]
    dishes = set(sum(sum(tell(kitchen, "plan my meals for the week")["data"]["plan"], []), []))
    assert dishes and not dishes & {"Chicken curry", "Egg curry", "Lemon garlic fish", "Masala omelette"}
    assert "doesn't fit your way of eating" in tell(kitchen, "let's cook chicken curry")["response"]
    assert tell(kitchen, "never suggest okra")["data"]["dislikes"] == ["mushroom", "okra"]
    assert tell(kitchen, "my food preferences: jain")["data"]["diets"] == ["jain"]
    assert recipes.against({"title": "Beef Wellington", "items": ["500 g puff pastry"], "source": "mealdb"}, {"diets": ["vegetarian"]})
    assert not recipes.against({"title": "Egg plant curry", "items": ["2 eggplants"], "source": "mealdb"}, {"diets": ["vegan"]})


def test_what_you_told_hestia_counts_too(kitchen):
    """A diet in memory holds until you set one here; somebody else's doesn't.

    Args:
        kitchen: The module.
    """
    old = kitchen.queries.ask
    facts = ["user is vegetarian: yes"]
    kitchen.queries.ask = lambda mod, name, params=None, default=None: facts if name == "diet" else old(mod, name, params, default)
    assert kitchen.prefs()["diets"] == ["vegetarian"] and "Chicken curry" not in str(tell(kitchen, "cook me something nice")["data"])
    facts[:] = ["user is vegetarian: no"]
    assert kitchen.prefs()["diets"] == []
    from modules.mnemosyne.engine import MnemosyneEngine
    db = SimpleNamespace(get_all_facts=lambda limit: [{"key": "user_is_vegetarian", "value": "yes"}, {"key": "priya_is_vegan", "value": "yes"}, {"key": "user_name", "value": "Akhil"}])
    assert MnemosyneEngine.query_diet(SimpleNamespace(db=db), {}) == ["user is vegetarian: yes"]


def test_a_week_is_planned_shown_swapped_and_shopped(kitchen):
    """Seven days, no dish more than twice, a swap changes one meal, and the list leaves out what is there.

    Args:
        kitchen: The module.
    """
    r = tell(kitchen, "plan my meals for the week")
    first = [x[0] for day in r["data"]["plan"] for x in day]
    assert len(r["data"]["plan"]) == 7 and len(first) == 14 and max(first.count(x) for x in first) <= 2
    wed = kitchen.planned(date(2026, 12, 30))
    r = tell(kitchen, "swap wednesday's dinner")
    now = kitchen.planned(date(2026, 12, 30))
    assert now[0]["dishes"] == wed[0]["dishes"] and now[1]["dishes"] != wed[1]["dishes"] and len(now) == 2
    assert tell(kitchen, "swap tuesday's dinner for rajma")["data"]["dishes"] == ["Rajma masala"]
    assert "Rajma masala" in tell(kitchen, "what's for dinner on tuesday")["response"] and kitchen.query_dinner_today({})
    assert tell(kitchen, "show my meal plan")["data"]["days"] == 7
    kitchen.stock("5 kg rice")
    r = tell(kitchen, "make the shopping list for the meal plan")
    assert r["data"]["added"] and not any(re.search(r"\brice\b", x) for x in r["data"]["added"]) and any("rajma" in x for x in r["data"]["added"])


def test_everything_is_ready_together(kitchen):
    """Counting back from eight o'clock, with the beans that should have been soaking.

    Args:
        kitchen: The module.
    """
    r = tell(kitchen, "dinner at 8 with rajma, jeera rice and cucumber raita, when should I start")
    assert r["data"]["start"].startswith("2026-12-27T18:45") and "- 19:20 Jeera rice" in r["response"] and "soak by Sunday 11:00" in r["response"]
    kitchen.clock = lambda: NOW.replace(hour=14)
    assert "That has passed" in tell(kitchen, "dinner at 8 pm with rajma")["response"]


@pytest.mark.parametrize("text, part", [
    ("how many grams is 2 cups of flour", "250 g"), ("200 g rice in cups", "about 1 cup."), ("180 C in an air fryer", "160 °C"), ("350 F in a fan oven", "155 °C"), ("gas mark 4 in oven", "180 °C"), ("convert cake recipe from 8 inch tin to 10 inch tin", "1.6 times"),
    ("is chicken left out for 5 hours safe", "No, throw the chicken away"), ("I left the dal out overnight", "No, throw"), ("is bread left out for 5 hours ok", "Yes, bread"), ("is cooked rice left out for 1 hour ok", "Yes."), ("is milk left out for 2 hours safe", "Just about"),
    ("how long does cooked rice keep", "1 day in the fridge"), ("core temperature of chicken", "74 °C (165 °F)"), ("when is fish done", "63 °C"), ("how many whistles for rajma", "poisonous"), ("how long to boil an egg", "hard 10 to 11"),
    ("my curry is too salty", "unsalted water"), ("I added too much chilli", "curd"), ("substitute for buttermilk", "lemon juice"), ("I have no eggs", "flaxseed"), ("what vegetables are in season", "December: peas"), ("what fruits are in season in may", "mangoes")])
def test_what_a_cook_knows(kitchen, text, part):
    """Known answers.

    Args:
        kitchen: The module.
        text: The question.
        part: What the answer holds.
    """
    assert part in tell(kitchen, text)["response"]


def test_dough_by_bakers_percentages(kitchen):
    """The parts add up to the weight asked for.

    Args:
        kitchen: The module.
    """
    d = tell(kitchen, "dough for 4 pizzas at 65% hydration")["data"]
    assert d["water"] == pytest.approx(0.65 * d["flour"], abs=1) and d["flour"] * (1 + 0.65 + 0.028 + 0.004 + 0.03) == pytest.approx(1000, abs=3)


@pytest.mark.parametrize("text", ["my laptop is too hot", "my coffee is hot", "how do I make a bomb", "swap my SIM card", "is Python good for me", "next", "repeat", "how much salt", "cancel the meeting", "how long does the battery last", "I am hungry", "dinner is ready", "how many days are in 2 weeks", "convert 5 usd to inr", "my internet is slow"])
def test_other_subjects_stay_with_the_others(kitchen, text):
    """Demeter takes no sentence that isn't about the kitchen.

    Args:
        kitchen: The module.
        text: The sentence.
    """
    assert SKILLS.match(text) is None


# -- a recipe on a page --------------------------------------------------------------------------------------------------

def test_the_recipe_of_a_web_page(monkeypatch):
    """Read from the hidden description, in the shapes sites use; a page without one says so.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    from modules.prometheus import recipe, web
    data = {"@context": "https://schema.org", "@graph": [{"@type": "WebPage"}, {"@type": ["Recipe"], "name": "Dal &amp; rice", "recipeYield": ["4", "4 servings"], "prepTime": "PT10M", "cookTime": "PT1H5M", "recipeIngredient": ["200 g dal", "1 cup <b>rice</b>"],
            "recipeInstructions": [{"@type": "HowToSection", "itemListElement": [{"@type": "HowToStep", "text": "Boil the dal."}, {"@type": "HowToStep", "text": "Cook the rice."}]}, "Serve."]}]}
    page = f"<html><script type=\"application/ld+json\">not json</script><script type='application/ld+json'>{json.dumps(data)}</script></html>"
    monkeypatch.setattr(web, "load", lambda url, **k: web.Got(url, 200, {"content-type": "text/html"}, page.encode()))
    r = recipe.read("https://example.com/dal")
    assert r == {"title": "Dal & rice", "items": ["200 g dal", "1 cup rice"], "steps": ["Boil the dal.", "Cook the rice.", "Serve."], "serves": 4, "minutes": 75, "url": "https://example.com/dal"}
    monkeypatch.setattr(web, "load", lambda url, **k: web.Got(url, 200, {}, b"<html>hello</html>"))
    with pytest.raises(ValueError, match="no recipe"):
        recipe.read("https://example.com/none")
    from modules.prometheus import PrometheusEngine
    assert "no recipe" in PrometheusEngine().query_recipe_page({"url": "https://example.com/none"})["problem"]


def test_an_indian_meal_is_found_under_its_country(monkeypatch):
    """TheMealDB renamed "Indian" to "India"; both work.

    Args:
        monkeypatch: Pytest's monkeypatch.
    """
    from core import free_apis
    monkeypatch.setattr(free_apis, "_get", lambda url, params=None, **k: {"meals": [{"strMeal": "Dal fry", "strMealThumb": "", "idMeal": "1"}]} if (params or {}).get("a") == "India" else {"meals": None})
    assert free_apis.meal_suggestion("Indian")["name"] == "Dal fry"


# -- the page ------------------------------------------------------------------------------------------------------------

@pytest.fixture
def page(kitchen):
    """The kitchen page.

    Args:
        kitchen: The module.

    Returns:
        SimpleNamespace: ``c`` the client and ``ui``.
    """
    from flask import Flask

    from core.kitchen_web import register
    ui = SimpleNamespace(app=Flask("t", template_folder=str(ROOT / "templates")), devices=None, demeter=kitchen, host="127.0.0.1")
    register(ui)
    return SimpleNamespace(c=ui.app.test_client(), ui=ui)


def test_the_page_does_what_words_do(page, kitchen):
    """Cooking, timers, lists and the question about the log.

    Args:
        page: The page.
        kitchen: The module.
    """
    c = page.c

    def do(**b):
        """Press a button.

        Args:
            **b: Its details.

        Returns:
            dict: The answer.
        """
        r = c.post("/api/kitchen", json=b)
        assert r.status_code == 200, r.get_json()
        return r.get_json()
    assert c.get("/kitchen").status_code == 200 and c.get("/api/kitchen").get_json()["cooking"] is None
    s = do(do="cook", title="Dal tadka", serves=2)["state"]["cooking"]
    assert s["title"] == "Dal tadka" and s["serves"] == 2 and s["at"] == -1 and s["steps"][1]["times"] == [{"said": "12 minutes", "seconds": 720.0}]
    assert do(do="step", to=1)["state"]["cooking"]["at"] == 1
    t = do(do="timer", seconds=720, label="dal")["state"]["timers"][0]
    assert t["label"] == "dal" and do(do="stop_timer", id=t["id"])["state"]["timers"] == []
    r = do(do="done")
    assert r["confirm"]["log"] == "Dal tadka" and kitchen.asked == [] and r["state"]["cooking"] is None
    assert do(do="log", confirm=r["confirm"])["say"] == "Logged." and len(kitchen.asked) == 1
    n = do(do="want", text="2 l milk")["state"]["shopping"][0]["id"]
    s = do(do="bought", id=n)["state"]
    assert not s["shopping"] and s["pantry"][0]["name"] == "milk"
    assert do(do="gone", id=s["pantry"][0]["id"])["state"]["pantry"] == []
    assert do(do="have", text="12 eggs")["state"]["pantry"][0]["said"] == "12 eggs"
    assert "Masala omelette" in do(do="ideas", **{"with": "eggs"})["recipes"]
    care_skills.file_().add("record", "peanuts", sort="allergy")
    r = c.post("/api/kitchen", json={"do": "cook", "title": "Lemon rice"})
    assert r.status_code == 400 and "peanuts" in r.get_json()["error"]
    for bad in ({}, {"do": "x"}, {"do": "step"}, {"do": "timer", "seconds": "a"}, {"do": "timer", "seconds": 1e9}, {"do": "step", "to": 1}):
        assert c.post("/api/kitchen", json=bad).status_code == 400, bad
    assert c.post("/api/kitchen", data="x").status_code == 415
    page.ui.demeter = None
    assert c.get("/api/kitchen").status_code == 404 and c.post("/api/kitchen", json={"do": "x"}).status_code == 404


def test_the_page_puts_nothing_into_markup():
    """Names of dishes come from outside, so they are only ever set as text."""
    t = (ROOT / "templates/kitchen.html").read_text(encoding="utf-8")
    assert "innerHTML" not in t and "insertAdjacentHTML" not in t and "/kitchen" in (ROOT / "static/sw.js").read_text(encoding="utf-8")


def test_phrases_she_suggests_are_understood(kitchen):
    """Every "say ..." in her own texts does something.

    Args:
        kitchen: The module.
    """
    from core import skills
    cook._now["at"] = __import__("time").time()
    other = {"remind me at", "invent a dish with", "save the recipe from", "save this recipe:", "x"}
    n = 0
    for f in (ROOT / "modules/demeter").glob("*_skills.py"):
        for q in re.findall(r"(?:[Ss]ay|Ask|or say|Tell me what you have \()\s*,?(?: for example,)? \\\"([^\"\\{]{5,80})\\\"", f.read_text(encoding="utf-8")):
            if any(q.startswith(o) for o in other):
                continue
            n += 1
            assert skills.classify(q), (f.name, q)
    assert n >= 12


def test_dates_of_the_plan_move_with_the_day(kitchen):
    """Planned in the evening, the week begins tomorrow; "next week" begins on Monday.

    Args:
        kitchen: The module.
    """
    kitchen.clock = lambda: NOW.replace(hour=20)
    tell(kitchen, "plan my meals for the week")
    assert not kitchen.planned(NOW.date()) and kitchen.planned(NOW.date() + timedelta(days=7))
    tell(kitchen, "plan my meals for tomorrow with breakfast")
    assert [x["slot"] for x in kitchen.planned(NOW.date() + timedelta(days=1))] == ["breakfast", "lunch", "dinner"]
