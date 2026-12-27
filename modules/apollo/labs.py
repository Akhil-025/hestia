"""
modules/apollo/labs.py

What laboratory values are: their names on reports, usual ranges for adults, and what high and low commonly point to. The range
printed on your own report always goes first, because laboratories differ.

Ranges follow common adult reference values (ABIM, ADA, NCEP, WHO for haemoglobin).
"""
from __future__ import annotations

import re
from typing import Optional

#: key | names on reports | title | unit | low m | high m | low f | high f | what it is | high can mean | low can mean
_TABLE = """
hba1c|hba1c|a1c|glycated h(?:a)?emoglobin|glycosylated h(?:a)?emoglobin#HbA1c|%|4|5.6|4|5.6|your average blood sugar of the last 2 to 3 months|5.7 to 6.4 is the prediabetes range, 6.5 and more the diabetes range when a second test confirms it|low iron, blood loss or a shorter life of red cells can make it falsely low or high
glucose|fasting (?:blood )?(?:glucose|sugar)|fbs|glucose fasting|glucose,? fasting|plasma glucose f#Fasting glucose|mg/dL|70|99|70|99|sugar in the blood after 8 hours without food|100 to 125 is prediabetes, from 126 diabetes when confirmed|too long without food, or diabetes medicines
ppbs|ppbs|glucose after a meal|post[- ]?prandial(?: glucose| blood sugar)?|glucose pp#Glucose after a meal|mg/dL|70|139|70|139|sugar two hours after eating|140 to 199 is above normal, from 200 the diabetes range|diabetes medicines, or a sugar dip after eating
hb|h(?:a)?emoglobin|\\bhb\\b|hgb#Haemoglobin|g/dL|13|17|12|15|the red pigment that carries oxygen|too little fluid, smoking, height, or rarer illnesses of the marrow|anaemia: too little iron, B12 or folate, or loss of blood
rbc|rbc(?: count)?|red (?:blood )?cell count#Red cells|million/uL|4.5|5.9|4|5.2|how many red cells there are|as for haemoglobin|anaemia
hct|h(?:a)?ematocrit|pcv|packed cell volume|\\bhct\\b#Haematocrit|%|40|52|36|47|the share of red cells in the blood|too little fluid, smoking|anaemia
mcv|\\bmcv\\b|mean corpuscular volume#MCV|fL|80|100|80|100|the size of the red cells|too little B12 or folate, alcohol, thyroid or liver|too little iron, or thalassaemia trait, which is common in India
rdw|rdw(?:-cv)?#RDW|%|11.5|14.5|11.5|14.5|how different in size the red cells are|early lack of iron, B12 or folate|nothing of importance
wbc|wbc(?: count)?|tlc|total leu[ck]ocyte count|white (?:blood )?cell count|leu[ck]ocytes#White cells|/uL|4000|11000|4000|11000|the cells that fight infections|infection, inflammation, stress, steroids, smoking|viral infections such as dengue, some medicines, lack of B12
platelets|platelets?(?: count)?|\\bplt\\b|thrombocytes#Platelets|/uL|150000|410000|150000|410000|the cells that close wounds|inflammation, lack of iron|viral infections (dengue above all), medicines, liver or marrow; under 50,000 or with bleeding it's urgent
esr|\\besr\\b|sedimentation rate#ESR|mm/h|0|15|0|20|an unspecific sign of inflammation|infection, inflammation, anaemia, age, pregnancy|nothing of importance
crp|\\b(?:hs-?)?crp\\b|c[- ]reactive protein#CRP|mg/L|0|5|0|5|a fast sign of inflammation|infection, injury, inflammation; over 100 mostly bacteria|that is good
ferritin|ferritin#Ferritin|ng/mL|30|300|15|200|your iron store|inflammation, liver, overweight, too much iron|an empty iron store, even while haemoglobin is still normal
iron|(?:serum )?iron#Iron|ug/dL|65|175|50|170|iron in the blood just now|iron tablets, liver|too little iron; it swings during the day, so ferritin says more
b12|(?:vitamin )?b ?-?12|cobalamin#Vitamin B12|pg/mL|200|900|200|900|needed for blood and nerves; found only in animal food|supplements, liver|vegetarian food, metformin, acid blockers, stomach; tingling hands or feet and tiredness go with it
folate|folate|folic acid#Folate|ng/mL|4|20|4|20|needed to build cells|supplements|few greens and pulses, alcohol, some medicines
vitd|(?:25[- ]?(?:oh|hydroxy)[- ]?)?(?:vitamin d3?|vit\\.? d3?)|25-oh#Vitamin D|ng/mL|30|100|30|100|needed for bones and muscles|over 100: too many supplements|under 20 is a deficiency, 20 to 30 is on the low side; very common in India in spite of the sun
tsh|\\btsh\\b|thyroid stimulating hormone#TSH|mIU/L|0.4|4.5|0.4|4.5|how hard your brain has to push the thyroid|an underactive thyroid; between 4.5 and 10 it's often repeated first|an overactive thyroid, or too much thyroid medicine
ft4|free t4|\\bft4\\b|free thyroxine#Free T4|ng/dL|0.8|1.8|0.8|1.8|the thyroid hormone itself|overactive thyroid|underactive thyroid
chol|total cholesterol|cholesterol,? total|(?:serum )?cholesterol#Total cholesterol|mg/dL|0|199|0|199|all the cholesterol together|food, genes, thyroid, liver|rarely of importance
ldl|\\bldl(?:[- ]c(?:holesterol)?)?\\b#LDL cholesterol|mg/dL|0|99|0|99|the kind that clogs arteries; with heart disease or diabetes the goal is far lower (under 70 or 55)|saturated fat, genes, thyroid; the higher and the longer, the greater the risk|that is good
hdl|\\bhdl(?:[- ]c(?:holesterol)?)?\\b#HDL cholesterol|mg/dL|40|90|50|90|the kind that is carried away|very high isn't better still|little movement, smoking, overweight, much sugar and starch
trig|triglycerides?|\\btg\\b#Triglycerides|mg/dL|0|149|0|149|fat in the blood, high after eating|sugar and starch, alcohol, overweight, diabetes; over 500 the pancreas is in danger|that is good
creat|(?:serum )?creatinine|s\\.? creatinine#Creatinine|mg/dL|0.7|1.3|0.6|1.1|a waste product of muscle that the kidneys remove|kidneys that filter less, too little fluid, much muscle or meat, creatine powder|little muscle
egfr|\\be?gfr\\b#eGFR|mL/min|90|140|90|140|how much your kidneys filter|usually nothing|60 to 89 is mostly fine without other signs; under 60 for three months is chronic kidney disease
urea|(?:blood )?urea|\\bbun\\b#Urea|mg/dL|15|43|15|43|a waste product of protein|too little fluid, much protein, kidneys|little protein, liver
uric|uric acid#Uric acid|mg/dL|3.5|7.2|2.6|6|what is left of purines; it can crystallise as gout|meat, alcohol, sweet drinks, kidneys, water tablets|rarely of importance
alt|\\balt\\b|sgpt|alanine (?:amino)?transaminase#ALT (SGPT)|U/L|7|45|7|35|a liver enzyme|fatty liver, alcohol, hepatitis, medicines, hard training|nothing of importance
ast|\\bast\\b|sgot|aspartate (?:amino)?transaminase#AST (SGOT)|U/L|8|40|8|35|an enzyme of liver and muscle|liver, alcohol, muscle after hard training|nothing of importance
alp|\\balp\\b|alkaline phosphatase#Alkaline phosphatase|U/L|44|147|44|147|an enzyme of bile ducts and bone|bile ducts, lack of vitamin D, growth, pregnancy|lack of zinc, thyroid
ggt|\\bggt\\b|gamma[- ]gt#GGT|U/L|0|60|0|40|an enzyme of the bile ducts|alcohol, bile ducts, fatty liver, medicines|nothing of importance
bili|(?:total )?bilirubin|bilirubin,? total#Bilirubin|mg/dL|0.1|1.2|0.1|1.2|the yellow of old red cells|liver, bile ducts, or Gilbert's, which is harmless and rises when you fast|nothing of importance
albumin|(?:serum )?albumin#Albumin|g/dL|3.5|5.2|3.5|5.2|the main protein of the blood|too little fluid|liver, kidneys, inflammation, poor food
sodium|(?:serum )?sodium|\\bna\\+?#Sodium|mmol/L|135|145|135|145|the salt that keeps water in balance|too little water|too much water, water tablets, some antidepressants; under 125 it's urgent
potassium|(?:serum )?potassium|\\bk\\+#Potassium|mmol/L|3.5|5.1|3.5|5.1|needed by the heart|kidneys, blood pressure tablets (ACE, ARB, spironolactone), or a blood sample that stood; from 6 it's urgent|water tablets, diarrhoea, vomiting; under 3 it's urgent
calcium|(?:serum |total )?calcium#Calcium|mg/dL|8.6|10.3|8.6|10.3|needed by bones, muscles and heart|parathyroid glands, too much vitamin D|lack of vitamin D, low albumin
magnesium|(?:serum )?magnesium#Magnesium|mg/dL|1.7|2.4|1.7|2.4|needed by muscles and heart|kidneys, supplements|acid blockers, water tablets, alcohol
insulin|(?:fasting )?insulin#Fasting insulin|uIU/mL|2|20|2|20|the hormone that moves sugar into cells|insulin resistance|little is left, or a long fast
psa|\\bpsa\\b#PSA|ng/mL|0|4|0|4|a protein of the prostate|a large or inflamed prostate, cycling, or cancer; it needs a doctor to weigh it|that is good
testosterone|(?:total )?testosterone#Testosterone|ng/dL|264|916|15|70|a sex hormone, highest in the morning|supplements, in women often PCOS|poor sleep, overweight, illness, age; repeat it in the morning before you believe it
"""


class Test:
    """One laboratory value."""

    def __init__(self, line: str) -> None:
        """Read a line of the table.

        Args:
            line (str): Names, then "#", then the fields.
        """
        names, rest = line.split("#")
        self.key, _, pattern = names.partition("|")
        self.title, self.unit, a, b, c, d, self.what, self.high, self.low = rest.split("|")
        self.names = re.compile(rf"(?:{pattern}|{re.escape(self.title.split(' (')[0])})", re.I)
        self.range = {"m": (float(a), float(b)), "f": (float(c), float(d))}


TESTS: dict[str, Test] = {t.key: t for t in (Test(x) for x in _TABLE.strip().replace("\\\\", "\\").splitlines())}
#: Units that mean the same amount times a factor: (key, unit as printed) -> factor to the unit of the table.
_FACTORS: tuple[tuple[str, str, float], ...] = (
    ("hb", r"g/l", 0.1), ("glucose", r"mmol/l", 18.016), ("ppbs", r"mmol/l", 18.016), ("chol", r"mmol/l", 38.67), ("ldl", r"mmol/l", 38.67), ("hdl", r"mmol/l", 38.67), ("trig", r"mmol/l", 88.57), ("creat", r"[uµμ]mol/l", 1 / 88.42), ("vitd", r"nmol/l", 0.4006), ("b12", r"pmol/l", 1.355), ("crp", r"mg/dl", 10.0),
    ("wbc", r"(?:x ?)?10\^?[39³⁹]/?[µuμ]?l?|thou.*|k/.*", 1000), ("platelets", r"(?:x ?)?10\^?[39³⁹]/?[µuμ]?l?|thou.*|k/.*", 1000), ("platelets", r"lakhs?.*", 100000), ("urea", r"mmol/l", 6.006), ("uric", r"[uµμ]mol/l", 1 / 59.48), ("bili", r"[uµμ]mol/l", 1 / 17.1), ("calcium", r"mmol/l", 4.008), ("hba1c", r"mmol/mol", 0.0),
)


def find(name: str, whole: bool = False) -> Optional[Test]:
    """The value a name on a report means.

    Args:
        name (str): Such as "S. Creatinine" or "sugar fasting".
        whole (bool): Whether the words must be the name and nothing more, as in a question. Defaults to ``False``.

    Returns:
        Optional[Test]: It, or None.
    """
    t = " ".join(name.lower().replace(",", " ").split())
    if whole:
        t = " ".join(re.sub(r"\b(?:levels?|values?|blood|serum|my|test|count|high|low|raised|the|a)\b", " ", t).split()) or t
    for x in TESTS.values():
        if x.names.fullmatch(t):
            return x
    if whole:
        return next((x for x in TESTS.values() if x.names.fullmatch(name.lower().strip())), None)
    hits = [(len(m[0]), x) for x in TESTS.values() if (m := x.names.search(t))]
    return max(hits, key=lambda h: h[0])[1] if hits else None


def same_unit(t: Test, value: float, unit: str) -> Optional[float]:
    """A value in the unit of the table.

    Args:
        t (Test): The test.
        value (float): As printed.
        unit (str): As printed.

    Returns:
        Optional[float]: The value, or None when the unit is unknown.
    """
    u = unit.lower().replace(" ", "").replace("μ", "u").replace("µ", "u").strip(".")
    if t.key == "hba1c" and "mmol" in u:
        return round(value * 0.09148 + 2.152, 1)
    for key, rx, f in _FACTORS:
        if key == t.key and re.fullmatch(rx.replace(" ?", ""), u, re.I):
            return value * f
    mine = t.unit.lower().replace(" ", "")
    alike = {"/ul": ("/ul", "/cumm", "/cmm", "cells/ul", "cells/cumm", "/mm3", "cu.mm", "percumm"), "miu/l": ("miu/l", "uiu/ml", "uu/ml", "mu/l"), "mmol/l": ("mmol/l", "meq/l"), "u/l": ("u/l", "iu/l"), "ng/ml": ("ng/ml", "ug/l"), "g/dl": ("g/dl", "gm/dl", "g%", "gms/dl", "gm%"), "mg/dl": ("mg/dl", "mg%"), "million/ul": ("million/ul", "mill/cumm", "million/cumm", "10^6/ul", "x10^6/ul", "mil/ul"), "mm/h": ("mm/h", "mm/hr", "mm/1sthr", "mm/1sthour"), "ml/min": ("ml/min", "ml/min/1.73m2", "ml/min/1.73m²"), "uiu/ml": ("uiu/ml", "miu/l", "uu/ml")}
    if not u or u == mine or u in alike.get(mine, ()):
        # "Platelets 2.4" without a unit is lakhs, as Indian reports print it.
        return value * 100000 if t.key == "platelets" and value < 20 else value * 1000 if t.key in ("wbc", "platelets") and value < 1000 else value
    return None


_NUM = r"[<>]?\s*(\d[\d,]*(?:\.\d+)?)"
_LINE = re.compile(rf"^\s*(?P<n>(?:25[- ])?[A-Za-z][A-Za-z0-9 .,()/%&+\-']{{1,48}}?)\s*[:=\-]?\s+{_NUM.replace('(', '(?P<v>', 1)}\s*(?P<f>\*|\b(?:H|L|High|Low)\b)?\s*(?P<u>[%A-Za-zµμ/^0-9³⁹.²]*(?:/[A-Za-z0-9.²]+)?)?\s*(?:\(?\s*(?P<lo>\d[\d,]*(?:\.\d+)?)\s*(?:-|–|to)\s*(?P<hi>\d[\d,]*(?:\.\d+)?)|\(?\s*(?P<c>[<>]|up ?to|less than)\s*=?\s*(?P<b>\d[\d,]*(?:\.\d+)?))?", re.I)


def read_report(text: str) -> list[dict]:
    """The values in the text of a laboratory report.

    Args:
        text (str): Its text, one value a line; columns may also stand on lines of their own.

    Returns:
        list[dict]: ``key``, ``name``, ``value``, ``unit``, ``lo`` and ``hi`` for each known value, once.
    """
    out: dict[str, dict] = {}
    lines = [" ".join(x.split()) for x in text.replace("\u2013", "-").splitlines() if x.strip()]
    joined = []
    for i, x in enumerate(lines):                                 # PDF tables often come out as one cell a line
        joined.append(x)
        if re.search(r"[A-Za-z]{2}", x) and not re.search(r"\d", re.sub(r"\b(?:b ?12|d3?|t[34]|a1c|25)\b", "", x, flags=re.I)):
            joined.append(" ".join(lines[i:i + 4]))
    for x in joined:
        m = _LINE.match(x)
        t = find(re.sub(r"\((?:[^)]*)\)", " ", m["n"])) if m else None
        if t is None or m is None or t.key in out:
            continue
        f = lambda s: float(s.replace(",", "")) if s else None     # noqa: E731
        lo, hi = f(m["lo"]), f(m["hi"])
        if m["b"]:
            lo, hi = (0.0, f(m["b"])) if m["c"] != ">" else (f(m["b"]), None)
        value, unit = f(m["v"]) or 0.0, (m["u"] or "").strip(" .")
        got = same_unit(t, value, unit)
        a, b = t.range["m"]
        if got is None or not a * 0.02 <= got <= max(b, 1) * 40:  # an age, a date or a page number
            continue
        out[t.key] = {"key": t.key, "name": t.title, "value": value, "unit": unit or t.unit, "lo": lo, "hi": hi}
    return list(out.values())
