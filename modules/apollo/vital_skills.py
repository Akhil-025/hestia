"""
modules/apollo/vital_skills.py

Vital signs for you and your family, your body in figures, heart zones, and whether your body is fighting something.
"""
from __future__ import annotations

import re
import statistics
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.skills import Skills, listed, plural
from modules.apollo import body
from modules.apollo.body import ME, VITALS, WHOSE, owner, whose
from modules.apollo.care_skills import file_

SKILLS = Skills("apollo")
_ANY = "|".join(v.words for v in VITALS.values())
_WHEN = r"(?:,? ?\(?(?P<t>fasting|(?:on an |with an )?empty stomach|before (?:breakfast|food|eating|lunch|dinner|a meal)|(?:\d+ hours? )?after (?:breakfast|food|eating|lunch|dinner|a meal|meals?)|post[- ]?prandial|pp|random|at bedtime|before bed|this morning|yesterday)\)?)?"
_UNIT = r"(?: ?(?P<u>mm ?hg|mg/?dl|mmol(?:/l)?|bpm|%|percent|degrees?(?: (?:c|f|celsius|fahrenheit))?|°? ?[cf]|celsius|fahrenheit|cm|inch(?:es)?|in|ms|kg|l/min))?"


def key_of(words: str) -> str:
    """The vital sign some words name.

    Args:
        words (str): Such as "bp" or "resting pulse".

    Returns:
        str: Its key, or "".
    """
    return next((k for k, v in VITALS.items() if re.fullmatch(v.words, words.strip(), re.I)), "")


@SKILLS.add("apollo_vital_log",
            rf"(?:(?:log|note|save|add|record) (?:that )?)?{WHOSE}(?P<k>{_ANY})(?: (?:is|was|reads?|at|of)|:|=)? ?(?P<v>\d+(?:\.\d+)?)(?: ?(?:/|over|by|on) ?(?P<v2>\d+(?:\.\d+)?))?{_UNIT}{_WHEN}(?:,? (?:and |with )?(?:a )?(?:pulse|heart rate)(?: of| is)? (?P<p>\d+))?{_WHEN.replace('?P<t>', '?P<t2>')}",
            rf"i have (?:a )?fever of (?P<f>\d+(?:\.\d+)?){_UNIT.replace('?P<u>', '?P<fu>')}", check=lambda m: "f" in m or m["k"].lower() not in ("temperature", "temp", "oxygen", "saturation", "neck", "grip", "respiration") or bool(m.get("who")) or 34 <= float(m["v"]) <= 43 and not m.get("u", "").endswith(("%",)) or 85 <= float(m["v"]) <= 110)
def vital_log(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a vital sign, yours or a relative's, and say at once when it is far from normal.

    Say, for example: "my blood pressure is 128 over 82".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``k`` the sign, ``v`` and ``v2`` the figures, ``u`` a unit, ``t`` when it was measured, ``who`` whose.

    Returns:
        tuple[str, dict]: What was kept, and what it means.

    Raises:
        ValueError: When the figure can't be right.
    """
    key, who = "temp" if m.get("f") else key_of(m.get("k") or ""), owner(m)
    if not key:
        raise ValueError("Which figure? For example \"my blood pressure is 128 over 82\"")
    d, v, u = VITALS[key], float(m.get("f") or m["v"]), (m.get("u") or m.get("fu") or "").lower().replace(" ", "")
    low = float(m["v2"]) if m.get("v2") else None
    if key == "bp" and low is None:
        raise ValueError("Blood pressure has two figures. Say, for example, \"my blood pressure is 128 over 82\"")
    if key == "bp" and low is not None and low > v:
        v, low = low, v
    if key != "bp" and low is not None:
        raise ValueError(f"I expected one figure for {d.title}")
    if key == "temp" and (u.endswith(("f", "fahrenheit")) or v > 45):
        v = round((v - 32) / 1.8, 1)
    if key == "sugar" and (u.startswith("mmol") or not u and v < 25):
        v = round(v * 18.016)
    if key in ("waist", "hip", "neck") and u.startswith("in"):
        v = round(v * 2.54, 1)
    if not d.low <= v <= d.high or low is not None and not 20 <= low <= 200:
        raise ValueError(f"{m.get('f') or m['v']} can't be right for {d.title}. Measure again, or give the unit")
    said = (m.get("t") or m.get("t2") or "").lower()
    when = "fasting" if re.search(r"fast|empty|before (?:break|food|eat)", said) else "after a meal" if re.search(r"after|prandial|\bpp\b", said) else "bedtime" if "bed" in said else ""
    now = datetime.now() - (timedelta(days=1) if said == "yesterday" else timedelta())
    before = body.readings(key, who, 60)
    body.keep(key, v, who, low=low, at=now, when=when)
    if m.get("p") and 25 <= float(m["p"]) <= 240:
        body.keep("pulse", float(m["p"]), who, at=now)
    level, words = body.judge(key, {"value": v, "low": low, "when": when})
    shown = f"{v:g}" + (f" over {low:g}" if low is not None else "") + (f"{d.unit}" if d.unit in ("%",) else f" {d.unit}")
    out = f"{'WAIT. ' if level == 3 else ''}{whose(who, d.title)}: {shown}{f' ({when})' if when else ''}. {words}".strip()
    if level < 3 and len(before) >= 3:
        mean = statistics.fmean(r["value"] for r in before)
        if abs(v - mean) >= max(0.08 * mean, 0.6 if key == "temp" else 0):
            out += f" The average of the last {plural(len(before), 'time')} was {mean:.{1 if key == 'temp' else 0}f}."
    return out + (" It's in the medical file." if level < 3 else ""), {"key": key, "value": v, "low": low, "who": who, "level": level}


def summary(key: str, who: str = ME, days: int = 30) -> Optional[dict]:
    """The mean of a vital sign now and before.

    Args:
        key (str): Of ``VITALS``.
        who (str): Whose. Defaults to yours.
        days (int): The stretch. Defaults to ``30``.

    Returns:
        Optional[dict]: ``n``, ``mean``, ``low``, ``before`` and ``rows``; None without values.
    """
    rows = body.readings(key, who, days)
    if not rows:
        return None
    first = (date.today() - timedelta(days=days)).isoformat()
    old = [r for r in body.readings(key, who, 2 * days) if r["day"] < first]
    lows = [r["low"] for r in rows if r.get("low") is not None]
    return {"n": len(rows), "mean": statistics.fmean(r["value"] for r in rows), "low": statistics.fmean(lows) if lows else None, "before": statistics.fmean(r["value"] for r in old) if old else None, "rows": rows}


@SKILLS.add("apollo_vital_trend", rf"(?:show|how(?:'s| is| has| was)|what(?:'s| is| was)|list|read)(?: me)? {WHOSE}(?:latest |last |average )?(?P<k>{_ANY})(?: (?:been|readings?|history|trend|doing|developing|over time|lately|now))*(?: (?:in|for|over) (?:the )?(?:last |past )?(?P<n>\d+)? ?(?P<span>days?|weeks?|months?))?", rf"(?:show|list)(?: me)? {WHOSE.replace('?P<who>', '?P<who2>')}(?P<all>vitals|vital signs)", check=lambda m: bool(m.get("all")) or not re.fullmatch(r"temperature|temp|oxygen|saturation", m.get("k") or "", re.I) or bool(body.readings(key_of(m["k"]), owner(m), 60)))
def vital_trend(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How a vital sign has been: average, range, share within the limits, morning against evening.

    Say, for example: "show my blood pressure".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``k`` the sign or ``all``, ``who`` whose, ``n`` and ``span`` how far back.

    Returns:
        tuple[str, dict]: The course.

    Raises:
        ValueError: When nothing was measured.
    """
    who = owner(m)
    if m.get("all"):
        out = []
        for k, v in VITALS.items():
            if rows := body.readings(k, who, 365):
                r = rows[-1]
                out.append(f"- {v.title.capitalize()}: {r['value']:g}{'/' + format(r['low'], 'g') if r.get('low') is not None else ''} {v.unit} ({r['day']})")
        if not out:
            raise ValueError("Nothing is measured yet. Say, for example, \"my blood pressure is 128 over 82\"")
        return "\n".join(out), {"who": who}
    key = key_of(m["k"])
    days = max(1, int(m.get("n") or 1) * {"d": 1, "w": 7, "m": 30}[(m.get("span") or "days")[0].lower()]) if m.get("span") else 30
    s = summary(key, who, days)
    if s is None:
        old = body.readings(key, who, 3650)
        raise ValueError(f"{whose(who, VITALS[key].title)} wasn't measured in the last {plural(days, 'day')}" + (f"; the last was {old[-1]['value']:g} on {old[-1]['day']}" if old else f". Say \"my {VITALS[key].title} is ...\" to begin"))
    d, rows, vals = VITALS[key], s["rows"], [r["value"] for r in s["rows"]]
    f = lambda x: f"{x:.1f}" if key == "temp" else f"{x:.0f}"      # noqa: E731
    last = rows[-1]
    out = [f"{whose(who, d.title)}: last {f(last['value'])}{'/' + f(last['low']) if last.get('low') is not None else ''} {d.unit} on {last['day']}."]
    if len(rows) > 1:
        out.append(f"{plural(len(rows), 'reading')} in {plural(days, 'day')}: {f(s['mean'])}{'/' + f(s['low']) if s['low'] is not None else ''} on average, from {f(min(vals))} to {f(max(vals))}.")
    if s["before"] is not None and abs(s["mean"] - s["before"]) >= 0.03 * s["before"]:
        out.append(f"That is {'higher' if s['mean'] > s['before'] else 'lower'} than in the {plural(days, 'day')} before ({f(s['before'])}).")
    if key == "sugar" and len(rows) >= 5:
        inside = sum(70 <= v <= 180 for v in vals) / len(vals)
        out.append(f"{inside:.0%} lay between 70 and 180.")
        by = {w: [r["value"] for r in rows if r["when"] == w] for w in ("fasting", "after a meal")}
        out += [f"{w.capitalize()}: {statistics.fmean(v):.0f} on average." for w, v in by.items() if len(v) >= 2]
    if key == "bp" and len(rows) >= 4:
        am, pm = [r["value"] for r in rows if r["clock"] < "12:00"], [r["value"] for r in rows if r["clock"] >= "17:00"]
        if len(am) >= 2 and len(pm) >= 2 and abs(statistics.fmean(am) - statistics.fmean(pm)) >= 8:
            out.append(f"Mornings {statistics.fmean(am):.0f}, evenings {statistics.fmean(pm):.0f}: tell your doctor, it can matter for the time of a medicine.")
    mean = {"value": s["mean"], "low": s["low"], "when": "fasting" if rows and all(r["when"] == "fasting" for r in rows) else ""}
    level, words = body.judge(key, mean if len(rows) > 1 else last)
    if key == "bp" and len(rows) >= 6:
        words = {0: "The average is fine.", 1: "The average is outside the ideal, though not in the Indian range of high blood pressure (140 over 90)."}.get(level, "The average is in the range of high blood pressure. Show a doctor these readings.")
    elif key == "sugar" and len(rows) > 1 and not mean["when"]:
        words = ""
    return " ".join(x for x in (*out, words) if x), {"key": key, "who": who, "mean": round(s["mean"], 1), "n": len(rows), "level": level}


# -- profile and body figures --------------------------------------------------------------------------------------------

_SAY = r"(?P<w>.*(?:\d|male|female|blood|smok).*)"


@SKILLS.add("apollo_health_profile", rf"(?:set |change |update )?(?:my |(?P<who>{body._FAMILY})'s )(?:health|medical) profile(?: (?:to|is)|:) {_SAY}", rf"(?:show|what(?:'s| is))(?: me)?(?: in)? (?:my |(?P<who2>{body._FAMILY})'s )(?:health|medical) profile(?P<show>)", r"my blood (?:group|type) is (?P<b>(?:a|b|ab|o) ?(?:\+|-|positive|negative|\+ve|-ve))", r"i(?:'m| am) (?P<h>\d{3}(?:\.\d)?) ?cm(?: tall)?|my height is (?P<h2>\d{3}(?:\.\d)?) ?cm")
def health_profile(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Age, sex, height, blood group and what risks depend on. Calculations and check-ups use it.

    Say, for example: "my health profile: 24 years, male, 175 cm, O+, non-smoker".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` a list such as "24 years, male, 175 cm, O+, non-smoker"; or single facts.

    Returns:
        tuple[str, dict]: The text to say, and the data behind it.

    Raises:
        ValueError: When nothing in it is understood.
    """
    who, new = owner(m), {}
    w = " ".join(str(m.get(k) or "") for k in ("w", "b")) + (f" {m.get('h') or m.get('h2')} cm" if m.get("h") or m.get("h2") else "")
    if x := re.search(r"\bborn (?:on )?(\d{1,2}[ ./-](?:\d{1,2}|[a-z]+)[ ./-]\d{4}|\d{4}-\d{2}-\d{2})", w, re.I):
        from dateutil import parser
        try:
            new["born"] = parser.parse(x[1], dayfirst=not re.match(r"\d{4}-", x[1])).date().isoformat()
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"I can't read the date {x[1]}. Write it like 5 March 2002") from exc
    elif x := re.search(r"\b(\d{1,3}) ?(?:years?|yrs?|y/?o)\b", w, re.I):
        new["born"] = (date.today() - timedelta(days=round(int(x[1]) * 365.25 + 182))).isoformat()
    if x := re.search(r"\b(\d{2,3}(?:\.\d)?) ?cm\b", w, re.I):
        new["height"] = float(x[1])
    elif x := re.search(r"\b(\d) ?(?:'|ft|feet|foot) ?(\d{1,2})?", w, re.I):
        new["height"] = round(int(x[1]) * 30.48 + int(x[2] or 0) * 2.54, 1)
    if new.get("height") and not 50 <= new["height"] <= 250:
        raise ValueError("That height can't be right")
    if x := re.search(r"\b(female|woman|male|man)\b", w, re.I):
        new["sex"] = "f" if x[1].lower() in ("female", "woman") else "m"
    if x := re.search(r"(?<![a-z])(ab|a|b|o) ?(\+|-|positive|negative)(?:ve)?(?![a-z])", w, re.I):
        new["blood"] = x[1].upper() + ("+" if x[2][0] in "+pP" else "-")
    if re.search(r"smok", w, re.I):
        new["smokes"] = not re.search(r"\b(?:no|non|never|not|don't|quit|ex)\b|non-?smok", w, re.I)
    if re.search(r"\b(?:sedentary|desk job|no exercise|inactive)\b", w, re.I):
        new["active"] = 0
    elif re.search(r"\bvery active\b|active job", w, re.I):
        new["active"] = 2
    elif re.search(r"\b(?:active|exercise|sporty)\b", w, re.I):
        new["active"] = 1
    if x := re.search(r"\b(no|one|both|mother|father) ?(?:parents?)?(?: (?:has|have|with|had))? diabetes\b", w, re.I):
        new["parents"] = {"no": 0, "both": 2}.get(x[1].lower(), 1)
    if new:
        file_().put("profile", who, **new)
    elif not m.get("show") and w.strip():
        raise ValueError("I understand age, sex, height, blood group, smoker, how active, and parents with diabetes. For example \"my health profile: 24 years, male, 175 cm, O+, non-smoker\"")
    p = body.profile(who)
    bits = [f"{body.age(p)} years" if p.get("born") else "", {"m": "male", "f": "female"}.get(p.get("sex", ""), ""), f"{p['height']:g} cm" if p.get("height") else "", f"blood group {p['blood']}" if p.get("blood") else "", ("smoker" if p["smokes"] else "non-smoker") if "smokes" in p else "",
            ("not very active", "active", "very active")[p["active"]] if "active" in p else "", f"{('no parent', 'one parent', 'both parents')[p['parents']]} with diabetes" if "parents" in p else ""]
    known = [b for b in bits if b]
    if not known:
        raise ValueError("Your health profile is empty. Say, for example, \"my health profile: 24 years, male, 175 cm, blood group O+, non-smoker\"")
    return f"{whose(who, 'health profile')}: {listed(known)}.", {"profile": {k: p[k] for k in ("born", "sex", "height", "blood", "smokes", "active", "parents") if k in p}}


def weight_of(ap: Any) -> Optional[float]:
    """Your latest weight.

    Args:
        ap (Any): Apollo.

    Returns:
        Optional[float]: kg.
    """
    r = ap.db.latest_weight()
    return float(r["weight_kg"]) if r else None


@SKILLS.add("apollo_body_numbers", r"(?:what(?:'s| is| are)|calculate|show|work out)(?: me)? my (?:bmi|body mass index|bmr|tdee|maintenance calories|body fat(?: percentage)?|body composition|body numbers|ideal weight|healthy weight|calorie needs?|protein needs?|energy needs?)", r"how (?:many calories|much protein|much energy|much water) (?:do|should) i (?:need|burn|eat|drink)(?: (?:a|per) day| daily)?", r"am i (?:overweight|underweight|a healthy weight)")
def body_numbers(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """BMI by the Indian limits, waist to height, body fat, resting energy, daily energy, protein and water.

    Say, for example: "what is my BMI".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The figures.

    Raises:
        ValueError: When the weight or the height is missing.
    """
    p, kg = body.profile(), weight_of(ap)
    body.need(p, "height")
    if kg is None:
        raise ValueError("I need your weight for that. Say, for example, \"I weigh 72.5 kg today\"")
    cm, years, sex = float(p["height"]), body.age(p), p.get("sex")
    if years is not None and years < 18:
        raise ValueError("These limits are for adults. For children and teenagers a doctor uses growth charts")
    bmi = kg / (cm / 100) ** 2
    lo, hi = 18.5 * (cm / 100) ** 2, 22.9 * (cm / 100) ** 2
    out = [f"BMI {bmi:.1f}: {body.bmi_band(bmi)}. For {cm:g} cm, {lo:.0f} to {hi:.0f} kg is the normal range. Muscle counts as weight, so for trained people the waist says more."]
    data: dict = {"bmi": round(bmi, 1)}
    waist, neck, hip = (body.readings(k, days=365) for k in ("waist", "neck", "hip"))
    if waist:
        w = waist[-1]["value"]
        data["waist_to_height"] = round(w / cm, 2)
        out.append(f"Waist to height {w / cm:.2f}: " + ("fine; keep it under half your height." if w / cm < 0.5 else "over half your height, which raises the risk for heart and diabetes."))
    if waist and neck and sex and (sex == "m" or hip) and waist[-1]["value"] + (hip[-1]["value"] if hip and sex == "f" else 0) > neck[-1]["value"]:
        fat = body.body_fat(waist[-1]["value"], neck[-1]["value"], cm, sex, hip[-1]["value"] if hip else 0)
        if 3 <= fat <= 60:
            data["fat"] = round(fat, 1)
            out.append(f"Body fat about {fat:.0f}% by the measuring tape (3 to 4 points either way), so about {kg * (1 - fat / 100):.0f} kg without fat.")
    if years is not None and sex:
        rest = body.bmr(kg, cm, years, sex)
        steps = [float(r["steps"]) for r in ap.db.get_steps(28)]
        mins = sum(float(r.get("duration") or 0) for r in ap.db.get_workouts(28)) / 28
        factor = min(1.9, 1.2 + (min(15000, sum(steps) / len(steps)) / 15000 * 0.45 if len(steps) >= 7 else (0.0, 0.18, 0.35)[int(p.get("active", 1))]) + mins / 60 * 0.18)
        data |= {"bmr": round(rest), "tdee": round(rest * factor)}
        out.append(f"At rest you burn about {rest:.0f} kcal a day, in all about {round(rest * factor, -1):.0f}" + (f", judging by your {sum(steps) / len(steps):,.0f} steps a day" if len(steps) >= 7 else ", judging by how active you said you are") + ". Formulas miss by about 10%; what your weight does over a month decides.")
    g = (0.83, 1.6) if bmi < 25 else (0.83, 1.4)
    data["protein"] = [round(g[0] * kg), round(g[1] * kg)]
    out.append(f"Protein: at least {g[0] * kg:.0f} g a day (ICMR), up to {g[1] * kg:.0f} g if you train for strength; with a kidney illness ask your doctor first. Water: about {30 * kg / 1000:.1f} to {35 * kg / 1000:.1f} litres with what is in food, more in heat and sport.")
    if bmi < 18.5:
        out.append("You are under the normal range. If you didn't mean to lose weight, or eating is hard, please talk to a doctor.")
    return "\n".join(out), data


@SKILLS.add("apollo_heart_zones", r"(?:what are|show|calculate)(?: me)? my (?:heart ?rate|heart|training|cardio) zones", r"(?:what|which) (?:heart ?rate|pulse) should i (?:train|run|exercise|cycle|walk) (?:at|with|in)", r"(?:what(?:'s| is)|calculate) my (?:max(?:imum)? heart ?rate|vo2 ?max|fitness age|cardio fitness)", r"i (?:ran|covered|walked) (?P<c>\d{3,4}) ?(?:m|metres|meters) in (?:12|twelve) minutes")
def heart_zones(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Five training zones from your age and resting pulse, and an estimate of your fitness (VO2max).

    Say, for example: "what are my heart rate zones".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``c`` the metres of a 12-minute run. Optional.

    Returns:
        tuple[str, dict]: Five training zones from your age and resting pulse, and an estimate of
            your fitness (VO2max).
    """
    p = body.profile()
    body.need(p, "born")
    years = body.age(p) or 0
    top = 208 - 0.7 * years
    rows = body.readings("rest", days=30)
    rest = statistics.median(r["value"] for r in rows) if rows else 65.0
    names = ("very easy: warm-up and recovery", "easy: you can talk; builds endurance, most of your training", "steady: talking gets short", "hard: a few words; raises your threshold", "very hard: minutes at most")
    zones = [(round(rest + (top - rest) * a), round(rest + (top - rest) * (a + 0.1))) for a in (0.5, 0.6, 0.7, 0.8, 0.9)]
    assumed = "" if rows else ", which I assumed; say \"my resting heart rate is 60\""
    out = [f"Highest heart rate about {top:.0f} (it can differ by 10 or more), resting {rest:.0f}{assumed}:"]
    out += [f"- Zone {i}: {a} to {b}, {n}" for i, ((a, b), n) in enumerate(zip(zones, names), 1)]
    data: dict = {"max": round(top), "zones": zones}
    vo2 = (float(m["c"]) - 504.9) / 44.73 if m.get("c") else 15.3 * top / rest if rows else None
    if vo2 and 10 < vo2 < 90:
        data["vo2max"] = round(vo2, 1)
        usual = (48 if p.get("sex") != "f" else 39) - 0.4 * max(0, years - 25)          # medians of the FRIEND registry, rounded
        out.append(f"VO2max about {vo2:.0f} ml/kg/min ({'from your 12-minute run' if m.get('c') else 'a rough guess from your resting pulse; a 12-minute run says more'}). " + (f"Around {usual:.0f} is the middle for your age." if p.get("sex") else ""))
    meds = [r["name"] for r in file_().all("medicine") if r.get("on", True) and re.search(r"olol\b|diltiazem|verapamil|ivabradine", r["name"], re.I)]
    if meds:
        out.append(f"{meds[0]} slows the heart, so these zones don't fit you. Go by breath: easy means you can talk.")
    out.append("With a heart illness, chest pain on effort, or after a long break, ask a doctor before hard training.")
    return "\n".join(out), data


# -- is something coming? -----------------------------------------------------------------------------------------------

def signals(ap: Any, today: Optional[date] = None) -> list[dict]:
    """Figures of the last two days that lie outside your own usual range.

    Args:
        ap (Any): Apollo.
        today (Optional[date]): The day it is. Optional.

    Returns:
        list[dict]: ``what``, ``now``, ``usual`` and ``bad`` (whether it points to strain).
    """
    from modules.apollo.routine import daily_series
    today = today or date.today()
    out, series = [], daily_series(ap.db, 42)
    got = {"resting heart rate": ([(date.fromisoformat(r["day"]), r["value"]) for r in body.readings("rest", days=42, today=today)], 1, 4.0), "heart rate variability": ([(date.fromisoformat(r["day"]), r["value"]) for r in body.readings("hrv", days=42, today=today)], -1, 5.0),
           "oxygen saturation": ([(date.fromisoformat(r["day"]), r["value"]) for r in body.readings("oxygen", days=42, today=today)], -1, 1.5), "breathing rate": ([(date.fromisoformat(r["day"]), r["value"]) for r in body.readings("breath", days=42, today=today)], 1, 1.5),
           "sleep": (series.get("sleep") or [], 0, 1.0), "steps": ([x for x in series.get("steps") or [] if x[0] < today], -1, 1500.0)}
    for what, (rows, way, least) in got.items():
        new = [v for d, v in rows if 0 <= (today - d).days <= 1]
        old = [v for d, v in rows if (today - d).days > 1]
        if not new or len(old) < 7:
            continue
        mid = statistics.median(old)
        spread = max(least, 1.5 * 1.4826 * statistics.median(abs(x - mid) for x in old))
        gap = statistics.fmean(new) - mid
        if abs(gap) >= spread:
            out.append({"what": what, "now": round(statistics.fmean(new), 1), "usual": round(mid, 1), "bad": way == 0 or gap * way > 0})
    for r in body.readings("temp", days=1, today=today):
        if r["value"] >= 37.5:
            out.append({"what": "body temperature", "now": r["value"], "usual": 36.7, "bad": True})
    return out


@SKILLS.add("apollo_body_signals", r"am i (?:getting|falling|becoming|coming down with something|about to get) ?(?:sick|ill)?(?: with something)?", r"(?:is my body|am i) (?:fighting|hatching) (?:something|an infection|off something)", r"(?:any|show) (?:warning signs|unusual signs|early signs)(?: (?:in|from|of) my body)?")
def body_signals(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Compare the last two days with your own six weeks: pulse, variability, oxygen, breathing, sleep, steps, temperature.

    Say, for example: "am I getting sick".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What stands out.
    """
    got = signals(ap)
    bad = [s for s in got if s["bad"]]
    days = len({r["day"] for r in body.readings("rest", days=42)})
    if not got:
        return "Nothing stands out against your usual figures." + (f" I have only {plural(days, 'day')} of resting pulse, though; a watch or band that shares it (through Health Connect) makes this much better." if days < 8 else ""), {"signals": []}
    out = "\n".join(f"- {s['what'].capitalize()}: {s['now']:g}, usually {s['usual']:g}" for s in got)
    strong = sum(s["what"] in ("resting heart rate", "heart rate variability", "breathing rate", "body temperature", "oxygen saturation") for s in bad)
    end = "Two or more of these together often come a day or two before you feel an infection. Alcohol, a late meal, hard training, heat and stress do the same. Take it easy today, sleep early, drink enough, and measure your temperature." if strong >= 2 else "One figure alone means little. See whether it's still there tomorrow."
    return f"In the last two days this is different from your usual:\n{out}\n{end}", {"signals": got, "strong": strong}


def watch(ap: Any, today: date) -> list[str]:
    """What is worth saying unasked, once a day: figures that together point to an illness, and once a month what is due.

    Args:
        ap (Any): Apollo.
        today (date): The day.

    Returns:
        list[str]: Sentences.
    """
    out = []
    strong = [s for s in signals(ap, today) if s["bad"] and s["what"] in ("resting heart rate", "heart rate variability", "breathing rate", "body temperature", "oxygen saturation")]
    if len(strong) >= 2:
        out.append(f"Your {listed([s['what'] for s in strong])} are away from your usual. That can come a day or two before an infection, or after alcohol, heat or hard training. Take it easy today.")
    month = f"{today:%Y-%m}"
    if today.day >= 3 and body.profile().get("born") and ap.db.get_state("checkups_told") != month:
        from modules.apollo.drug_skills import due
        ap.db.set_state("checkups_told", month)
        rows = due(today)[0]
        if rows:
            out.append(f"{plural(len(rows), 'check-up')} without a recent note, such as {rows[0]['title'].lower()}. Ask \"which checkups are due\".")
    return out
