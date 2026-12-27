"""
modules/apollo/api_skills.py

Food and medicine in public databases: measured nutrients, what is behind a barcode, and what the official label of a medicine says.
Only the food or the medicine is sent, never your diary.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from core import api_hub as hub
from core import food_safety
from core.skills import Skills

SKILLS = Skills("apollo")
_WANTED = {"Energy": "kcal", "Protein": "protein", "Total lipid (fat)": "fat", "Carbohydrate, by difference": "carbs", "Fiber, total dietary": "fibre", "Total Sugars": "sugar", "Sugars, total including NLEA": "sugar", "Calcium, Ca": "calcium", "Iron, Fe": "iron", "Sodium, Na": "sodium"}


@SKILLS.add("apollo_food_database", r"(?:look up|find|check|search(?: for)?) (?P<f>.+?) in the (?:food|nutrition|usda) database", r"(?:measured|official|exact) (?:nutrition|nutrients|calories|protein) (?:of|in|for) (?P<f2>.+)")
def food_database(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Measured nutrients of a plain food per 100 g.

    Say, for example: "look up paneer in the food database".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``f`` is the food.

    Returns:
        tuple[str, dict]: Its nutrients.

    Raises:
        ValueError: When it isn't there.
    """
    want = m.get("f") or m.get("f2") or ""
    if not want:
        raise ValueError("Which food? For example \"look up paneer in the food database\"")
    d = hub.get("fdc", "https://api.nal.usda.gov/fdc/v1/foods/search", {"query": want, "pageSize": 5, "dataType": "Foundation,SR Legacy,Survey (FNDDS)"}, ttl=86400 * 7) or {}
    rows = d.get("foods") or []
    if not rows:
        raise ValueError(f"The American food database has no {want}. Indian dishes are often missing; \"nutrition of ...\" uses my own table")
    f = rows[0]
    got: dict[str, float] = {}
    for n in f.get("foodNutrients") or []:
        k = _WANTED.get(n.get("nutrientName", ""))
        if k and n.get("value") is not None and not (k == "kcal" and str(n.get("unitName", "")).upper() != "KCAL"):
            got.setdefault(k, float(n["value"]))
    if not got:
        raise ValueError(f"There are no values for {f['description']}")
    parts = [f"{got['kcal']:.0f} kcal"] if "kcal" in got else []
    parts += [f"{k} {got[k]:.1f} g" for k in ("protein", "fat", "carbs", "fibre", "sugar") if k in got] + [f"{k} {got[k]:.0f} mg" for k in ("calcium", "iron", "sodium") if k in got]
    return f"{f['description']}, per 100 g: {', '.join(parts)}." + (f" Also there: {'; '.join(r['description'] for r in rows[1:4])}." if rows[1:] else ""), {"food": f["description"], "per_100g": got}


@SKILLS.add("apollo_barcode", r"(?:what(?:'s| is)(?: in)?|look up|scan|check) (?:the )?(?:barcode|ean) (?P<b>\d{8,14})")
def barcode(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is behind the barcode of packaged food, checked against your allergies.

    Say, for example: "what is in barcode 8901058851298".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``b`` is the barcode.

    Returns:
        tuple[str, dict]: The product.

    Raises:
        ValueError: When it isn't known.
    """
    code = m.get("b") or (re.search(r"\d{8,14}", text) or [""])[0]
    if not code:
        raise ValueError("Type the digits under the barcode")
    d = hub.get("openfoodfacts", f"https://world.openfoodfacts.org/api/v2/product/{code}.json", {"fields": "product_name,brands,quantity,nutriments,nutriscore_grade,nova_group,allergens_tags,traces_tags,ingredients_text_en,ingredients_text"}, ttl=86400) or {}
    p = d.get("product") or {}
    if not p.get("product_name"):
        raise ValueError(f"Open Food Facts doesn't know {code}. Its volunteers haven't scanned it yet")
    n = p.get("nutriments") or {}
    tidy = lambda tags: [t.split(":")[-1].replace("-", " ") for t in tags or []]                   # noqa: E731
    has, may = tidy(p.get("allergens_tags")), tidy(p.get("traces_tags"))
    parts = [f"{n['energy-kcal_100g']:.0f} kcal"] if n.get("energy-kcal_100g") is not None else []
    parts += [f"{w} {float(n[k]):.1f} g" for w, k in (("protein", "proteins_100g"), ("fat", "fat_100g"), ("sugar", "sugars_100g"), ("salt", "salt_100g")) if n.get(k) is not None]
    lines = [f"{p['product_name']}" + (f" by {p['brands'].split(',')[0]}" if p.get("brands") else "") + (f", {p['quantity']}" if p.get("quantity") else "") + "." + (f" Per 100 g: {', '.join(parts)}." if parts else "")]
    if str(p.get("nutriscore_grade")) in "abcde":
        lines.append(f"Nutri-Score {p['nutriscore_grade'].upper()}.")
    if p.get("nova_group") == 4:
        lines.append("It is highly processed.")
    lines.append(f"Contains {', '.join(has)}." if has else "No allergen is listed, which doesn't mean there is none.")
    queries = getattr(ap, "queries", None)
    avoid = food_safety.yours(queries) if queries is not None else set()
    danger = food_safety.contains(" ".join([p["product_name"], *has, *may, str(p.get("ingredients_text_en") or p.get("ingredients_text") or "")]), avoid) if avoid else ""
    if danger:
        lines.insert(0, f"Careful, you are allergic: this names {danger}.")
    if may:
        lines.append(f"May contain traces of {', '.join(may)}.")
    lines.append("Volunteers typed this in; with an allergy, only the packet counts.")
    return " ".join(lines), {"barcode": code, "name": p["product_name"], "allergens": has, "traces": may}


_PARTS = (("indications_and_usage", "purpose", "What for"), ("warnings", "warnings_and_cautions", "Warnings"), ("do_not_use", "contraindications", "Don't use it"), ("ask_doctor_or_pharmacist", "drug_interactions", "With other medicines"), ("stop_use", "adverse_reactions", "Side effects and when to stop"))


@SKILLS.add("apollo_medicine_label", r"what does the (?:medicine )?label (?:of|on|for) (?P<d>[\w -]+?) say", r"(?:read|show|look up)(?: me)? the (?:medicine |drug )?label (?:of|on|for) (?P<d2>[\w -]+)", r"what is the medicine (?P<d3>[\w -]+?) (?:for|used for)")
def medicine_label(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the American label of a medicine says, in its own order. No doses and no advice.

    Say, for example: "what does the label of ibuprofen say".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``d`` is the medicine.

    Returns:
        tuple[str, dict]: The main parts of the label.

    Raises:
        ValueError: When there is no label.
    """
    said = (m.get("d") or m.get("d2") or m.get("d3") or "").strip().lower()
    if not said:
        raise ValueError("Which medicine? Give the name of the substance, such as ibuprofen")
    # The rest of the world's names for what Americans call otherwise.
    name = {"paracetamol": "acetaminophen", "crocin": "acetaminophen", "dolo": "acetaminophen", "dolo 650": "acetaminophen", "salbutamol": "albuterol", "adrenaline": "epinephrine", "brufen": "ibuprofen", "combiflam": "ibuprofen"}.get(said, said)
    clean = re.sub(r"[^\w -]", "", name)
    got: Optional[dict] = None
    for field in ("openfda.generic_name", "openfda.brand_name", "openfda.substance_name"):
        rows = (hub.get("openfda", "https://api.fda.gov/drug/label.json", {"search": f'{field}:"{clean}"', "limit": 5}, ttl=86400) or {}).get("results") or []
        # A medicine with one substance says more about it than a mixture does.
        rows.sort(key=lambda r: len((r.get("openfda") or {}).get("substance_name") or [1, 2, 3]))
        if rows:
            got = rows[0]
            break
    if not got:
        raise ValueError(f"The American register has no label for {said}. Indian brand names aren't in it; try the name of the substance on the packet")
    lines = [f"{said.capitalize()}" + (f" (called {name} in America)" if name != said else "") + ", from the American label:"]
    for a, b, title in _PARTS:
        body = " ".join((got.get(a) or got.get(b) or [""])[0].split())
        if body:
            lines.append(f"- {title}: {body[:420].rsplit(' ', 1)[0] + ' ...' if len(body) > 420 else body}")
    lines.append("This is shortened and from America. Your own packet, pharmacist or doctor decides, above all with other medicines, in pregnancy and for children.")
    return "\n".join(lines), {"medicine": name}
