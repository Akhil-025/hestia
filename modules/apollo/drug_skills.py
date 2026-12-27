"""
modules/apollo/drug_skills.py

Whether medicines go together and with you, which vaccinations and check-ups are due, and what a health subject means.
"""
from __future__ import annotations

import html
import logging
import re
from datetime import date, timedelta
from itertools import combinations
from typing import Any, Optional

from core import api_hub as hub
from core.skills import Skills, listed, plural
from modules.apollo import body, drugs
from modules.apollo.care_skills import file_

logger = logging.getLogger(__name__)
SKILLS = Skills("apollo")
_END = "This is no complete check. That I know no problem never means there is none: show your pharmacist or doctor everything you take, remedies and supplements too. Don't stop a prescribed medicine by yourself."


def _known(name: str) -> bool:
    """Whether some words name a medicine.

    Args:
        name (str): The words.

    Returns:
        bool: True if so.
    """
    return bool(drugs.inside(name))


def _pair(a: str, b: str) -> bool:
    """Whether a question about two things is one about medicines although one name is new to me.

    Args:
        a (str): The first.
        b (str): The second.

    Returns:
        bool: True when one is a real medicine and the other could be one.
    """
    real = lambda t: any(set(drugs.inside(n)) - {"caffeine", "alcohol", "creatine", "iron", "calcium"} for n in _names(t))      # noqa: E731
    return (real(a) or real(b)) and all(len(n.split()) <= 3 for n in (*_names(a), *_names(b)))


def _names(text: str) -> list[str]:
    """Medicines in a phrase.

    Args:
        text (str): Such as "ibuprofen, dolo and warfarin".

    Returns:
        list[str]: One each.
    """
    return [p for p in (re.sub(r"^(?:my|a|an|the|some|taking|take) ", "", x.strip(" .?"), flags=re.I) for x in re.split(r",|&|\+|\band\b|\bwith\b|\bor\b", text)) if p]


def label_says(a: str, b: str) -> Optional[str]:
    """What the American label of one medicine says about another.

    Args:
        a (str): A substance.
        b (str): The other.

    Returns:
        Optional[str]: The sentence, "" when the label doesn't name it, None when the label can't be read.
    """
    us = {"paracetamol": "acetaminophen", "salbutamol": "albuterol"}
    x, y = us.get(a, a), us.get(b, b)
    try:
        rows = (hub.get("openfda", "https://api.fda.gov/drug/label.json", {"search": f'openfda.generic_name:"{x}" AND drug_interactions:"{y}"', "limit": 3}, ttl=86400, missing={}) or {}).get("results") or []
    except ValueError as exc:
        logger.info("openFDA: %s", exc)
        return None
    for r in rows:
        words = " ".join((r.get("drug_interactions") or [""])[0].split())
        for s in re.split(r"(?<=[.!])\s+", words):
            if re.search(rf"\b{re.escape(y)}\b", s, re.I):
                return s[:300] + ("..." if len(s) > 300 else "")
    return ""


@SKILLS.add("apollo_medicine_mix", r"(?:can|may|should) i (?:take|have|drink|use|mix|combine) (?P<a>.+?) (?:with|and|together with|while (?:taking|on|using)|when (?:taking|on)) (?P<b>.+?)(?: together)?", r"(?:do|does|will) (?P<a2>.+?) (?:and|interact with|go with|mix with) (?P<b2>.+?)(?: (?:go together|interact|mix|get along))?", r"(?:is|are) (?P<a3>.+?) (?:safe|ok(?:ay)?|dangerous|compatible) (?:with|and) (?P<b3>.+)", r"(?:check|review|look at) (?:my|all my) (?P<all>medicines?|medication|tablets|drugs|pills)(?: (?:for (?:interactions|problems)|together))?", r"do my (?P<all2>medicines|tablets|drugs) (?:go together|interact)", r"(?:can|may|should) i take (?P<one>[\w .\-]+?)(?: (?:now|today|for (?:a |my )?.+))?", r"is (?P<one2>[\w .\-]+?) (?:safe|ok(?:ay)?|dangerous) for me",
            check=lambda m: any(m.get(k) for k in ("all", "all2")) or any(_known(m[k]) for k in ("one", "one2") if m.get(k)) or any(_pair(m[x], m[y]) or any(_known(n) for n in _names(m[x])) and (any(_known(n) for n in _names(m[y])) or bool(re.fullmatch(r"my (?:medicines?|tablets?|medication|drugs|pills)|\w*(?:asthma|diabetes|pregnan\w*|pressure|kidney|ulcer|dengue).*", m[y], re.I))) for x, y in (("a", "b"), ("a2", "b2"), ("a3", "b3")) if m.get(x)))
def medicine_mix(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Check medicines against each other, against yours, your illnesses and your allergies; Indian brand names count.

    Say, for example: "can I take ibuprofen with warfarin".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): The medicines, or ``all`` for those in your file.

    Returns:
        tuple[str, dict]: What is known, the worst first, and what isn't.

    Raises:
        ValueError: When there is nothing to check.
    """
    f = file_()
    mine = [r["name"] for r in f.all("medicine") if r.get("on", True)]
    ills = [r["name"] for r in f.all("record") if r.get("sort") in ("condition", "diagnosis")]
    allergies = [r["name"] for r in f.all("record") if r.get("sort") == "allergy"]
    if m.get("all") or m.get("all2"):
        new, rest = [], mine
        if not mine:
            raise ValueError("No medicine is saved. Say \"I take metformin 500 mg at 8:00 and 20:00\", or ask \"can I take ibuprofen with warfarin\"")
    else:
        said = " , ".join(str(m[k]) for k in ("a", "b", "a2", "b2", "a3", "b3", "one", "one2") if m.get(k))
        extra = [x for x in re.findall(r"asthma|diabetes|pregnan\w*|high blood pressure|blood pressure|kidney disease|ulcer|dengue", said, re.I)]
        ills = [*ills, *("high blood pressure" if x.lower() == "blood pressure" else x for x in extra)]
        new = [n for n in _names(said) if not re.match(r"my\b|medicines?$|tablets?$|medication$|together$", n, re.I) and n not in extra]
        new = [n for n in new if _known(n) or not any(x.lower() in n.lower() for x in extra)]
        rest = [x for x in mine if x.lower() not in {n.lower() for n in new}]
    what = {n: drugs.inside(n) for n in [*new, *rest]}
    found, seen = [], set()
    pairs = [*combinations(new, 2), *((a, b) for a in new for b in rest)] if new else list(combinations(rest, 2))
    for a, b in pairs:
        for r in drugs.between(what[a], what[b]):
            if r["why"] not in seen:
                seen.add(r["why"])
                found.append((r["level"], f"{a} with {b}: {r['why']}"))
    for n in new or rest:
        if al := drugs.allergic(what[n], allergies):
            found.append((4, f"{n}: your file says you are allergic to {al}"))
        found += [(r["level"], f"{n} with {r['ill']}: {r['why']}") for r in drugs.with_illness(what[n], ills)]
        for i, x in enumerate(what[n]):
            for y in what[n][i + 1:]:
                found += [(r["level"], f"{n} itself holds {x} and {y}: {r['why']}") for r in drugs.between([x], [y]) if r["level"] >= 3]
    found.sort(key=lambda r: -r[0])
    unknown = [n for n, x in what.items() if not x]
    mark = {4: "NO", 3: "NO", 2: "Only with your doctor", 1: "Mind the timing"}
    out = [f"- {mark[level]}. {why}." for level, why in found[:10]]
    brand = [f"{n} is {' with '.join(x)}" for n, x in what.items() if x and drugs.clean(n) not in x]
    if len(new) == 2 and not found and all(what[n] for n in new):
        got = [label_says(what[new[0]][0], what[new[1]][0]), label_says(what[new[1]][0], what[new[0]][0])]
        hit = next((g for g in got if g), "")
        if hit:
            out.append(f"- The American label says: \"{hit}\"")
        elif None not in got:
            out.append("- The American labels of the two don't name each other.")
    head = f"({'; '.join(brand[:4])}.)\n" if brand else ""
    if not out:
        out = [f"- I know no serious problem {'among your medicines' if not new else 'with ' + listed([x for x in new]) + (' and what is in your file' if mine or ills or allergies else '')}."] if len(unknown) < len(what) else []
    if unknown:
        out.append(f"- I don't know {listed(unknown)}, so nothing I say covers it. The substance printed small on the packet helps me.")
    return head + "\n".join(out) + f"\n{_END}", {"worst": found[0][0] if found else 0, "found": len(found), "unknown": unknown}


# -- check-ups and vaccinations ------------------------------------------------------------------------------------------

#: id | title | words for "I had my ..." | every how many months | from age | to age | sex | why
_CHECKS = (
    ("bp", "Blood pressure", r"blood pressure|bp", 12, 18, 120, "", "high pressure isn't felt"),
    ("sugar", "Blood sugar (HbA1c or fasting)", r"sugar|diabetes|hba1c|glucose", 36, 30, 120, "", "India's programme tests everyone from 30; earlier with overweight or parents with diabetes"),
    ("lipid", "Cholesterol", r"cholesterol|lipid", 60, 20, 120, "", "every year or two with risks"),
    ("dentist", "Dentist", r"dent(?:ist|al)|teeth", 12, 1, 120, "", "small holes don't hurt"),
    ("eye", "Eyes", r"eyes?|vision|optician", 24, 5, 120, "", "yearly with diabetes, and from 40 with the pressure in the eye"),
    ("skin", "Look over your skin yourself", r"skin", 12, 18, 120, "", "a mole that changes shape, colour or size, or a sore that doesn't heal"),
    ("mouth", "Mouth check", r"mouth|oral cancer", 60, 30, 120, "", "yearly when you use tobacco or betel; mouth cancer is common in India"),
    ("cervix", "Cervical screening (HPV test or smear)", r"cervi\w+|pap|smear|hpv test", 60, 30, 65, "f", "it finds what can still be cured"),
    ("breast", "Breast examination", r"breast|mammogra\w+", 12, 30, 74, "f", "by a trained person from 30, mammography from 40 to 50 as your doctor advises"),
    ("bowel", "Bowel cancer test (stool test or colonoscopy)", r"colonoscopy|bowel|stool test|colon", 24, 45, 75, "", "earlier when a parent, brother or sister had it"),
    ("bone", "Bone density", r"bone density|dexa", 60, 65, 120, "f", "earlier after a fracture from a small fall"),
    ("aorta", "Ultrasound of the belly artery, once, if you ever smoked", r"aorta|aneurysm", 1200, 65, 75, "m", "a widening isn't felt until it tears"),
)
_SHOTS = (
    ("tetanus", "Tetanus and diphtheria (Td, once as Tdap)", r"tetanus|\btd\b|tdap|diphtheria", 120, 16, 120, "", "every 10 years; after a dirty wound sooner"),
    ("flu", "Influenza", r"flu\b|influenza", 12, 18, 120, "", "yearly, before the monsoon or winter; most important from 65, with asthma, diabetes, heart or lung illness, and in pregnancy"),
    ("hepb", "Hepatitis B (3 doses)", r"hepatitis b|hep b", 1200, 18, 120, "", "if you never had the series"),
    ("hpv", "HPV", r"hpv vacc\w*|\bhpv\b|gardasil|cervavac", 1200, 9, 45, "", "best before 15; until 26 worthwhile, until 45 after talking to a doctor"),
    ("mmr", "Measles, mumps, rubella", r"mmr|measles|rubella", 1200, 18, 60, "", "2 doses in a lifetime; important before a pregnancy, never during one"),
    ("typhoid", "Typhoid conjugate vaccine", r"typhoid", 1200, 18, 65, "", "once; worthwhile in India if you often eat out or travel"),
    ("hepa", "Hepatitis A", r"hepatitis a\b|hep a", 1200, 18, 60, "", "2 doses, if you aren't immune already"),
    ("pneumo", "Pneumococcus", r"pneumo\w*", 1200, 60, 120, "", "earlier with chronic illness or smoking"),
    ("zoster", "Shingles (2 doses)", r"shingles|zoster|shingrix", 1200, 50, 120, "", "shingles pain can stay for years"),
    ("covid", "COVID-19", r"covid|corona", 12, 60, 120, "", "a booster if your doctor advises it"),
)


def due(today: Optional[date] = None, who: str = body.ME) -> tuple[list[dict], list[dict]]:
    """Check-ups and vaccinations that fit age and sex and weren't noted in time.

    Args:
        today (Optional[date]): The day it is. Optional.
        who (str): Whose. Defaults to yours.

    Returns:
        tuple[list[dict], list[dict]]: Check-ups and vaccinations, each with ``id``, ``title``, ``why`` and ``last``.

    Raises:
        ValueError: Without an age.
    """
    today = today or date.today()
    p = body.profile(who)
    body.need(p, "born")
    years, f = body.age(p, today) or 0, file_()
    notes = f.all("checkup", who=who)
    shots = [r for r in f.all("record") if r.get("sort") == "vaccination"] if who == body.ME else []
    got = []
    for table in (_CHECKS, _SHOTS):
        rows = []
        for key, title, rx, months, a, b, sex, why in table:
            if not a <= years <= b or sex and p.get("sex") != sex:
                continue
            days = [r["day"] for r in notes if r["name"] == key] + [r["day"] for r in shots if re.search(rx, r["name"], re.I)]
            if key == "bp":
                days += [r["day"] for r in body.readings("bp", who, 400, today)]
            if key in ("sugar", "lipid"):
                days += [r["day"] for r in f.all("lab") if who == body.ME and re.search(r"hba1c|glucose|sugar" if key == "sugar" else r"ldl|cholesterol", r["name"], re.I)]
            last = max(days, default=None)
            if last is None or date.fromisoformat(last) + timedelta(days=round(months * 30.44)) <= today:
                rows.append({"id": key, "title": title, "why": why, "last": last})
        got.append(rows)
    return got[0], got[1]


def _which(words: str) -> Optional[tuple]:
    """The check-up or vaccination some words name.

    Args:
        words (str): Such as "dental checkup".

    Returns:
        Optional[tuple]: Its row.
    """
    rows = (*_SHOTS, *_CHECKS) if re.search(r"vaccin|shot|jab|booster|dose", words, re.I) else (*_CHECKS, *_SHOTS)
    return next((r for r in rows if re.search(r[2], words, re.I)), None)


@SKILLS.add("apollo_checkups", r"(?:which|what) (?:health )?(?:check-?ups?|screenings?|vaccinations?|vaccines?|shots|tests)(?: and (?:vaccinations?|check-?ups?))? (?:am i|are|do i|is|should i)(?: \w+)? ?(?:due|missing|need|have|get|take|overdue)?(?: for me)?", r"(?:am i|is anything) (?:up to date|due|overdue)(?: (?:with|on|for) (?:my )?(?:vaccinations?|vaccines?|check-?ups?|health))", r"i (?:had|got|did|went for|went to) (?:my |a |the |an )?(?P<w>[\w ()\-]+?)(?: (?:check-?up|vaccin\w*|shot|jab|booster|screening|test|check|examination))(?: (?P<d>today|yesterday|(?:on |in )?.+))?", r"i (?:was|went) (?:at|to) the (?P<w2>dentist|eye doctor|optician)(?: (?P<d2>today|yesterday|(?:on |in )?.+))?", check=lambda m: not (m.get("w") or m.get("w2")) or _which(f"{m.get('w') or m.get('w2')}") is not None)
def checkups(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What is due by age and sex, and a note when you had it.

    Say, for example: "which checkups are due".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` what you had, ``d`` when.

    Returns:
        tuple[str, dict]: The list, or a confirmation.

    Raises:
        ValueError: When the check-up isn't one of the list.
    """
    if w := m.get("w") or m.get("w2"):
        row = _which(text) or _which(w)
        from core.dates import resolve_day
        d = resolve_day(re.sub(r"^(?:on|in) ", "", m.get("d") or m.get("d2") or "today"), date.today()) or date.today()
        d = d.replace(year=d.year - 1) if d > date.today() else d
        if row is None:
            raise ValueError("Which check-up or vaccination was it?")
        file_().add("checkup", row[0], who=body.ME, day=d.isoformat())
        again = d + timedelta(days=round(row[3] * 30.44))
        return f"Noted: {row[1]} on {d.day} {d:%B %Y}." + (f" The next one is due around {again:%B %Y}." if row[3] < 600 else ""), {"id": row[0], "day": d.isoformat()}
    a, b = due()
    say = lambda r: f"- {r['title']}: " + (f"last noted {r['last']}; " if r["last"] else "") + r["why"]                       # noqa: E731
    out = ["Check-ups that I have no recent note of:", *map(say, a)] if a else ["Your check-ups are up to date, as far as they are noted."]
    out += ["Vaccinations to look up in your vaccination card:", *map(say, b)] if b else []
    ill = " ".join(r["name"] for r in file_().all("record") if r.get("sort") in ("condition", "diagnosis"))
    if re.search("diabet", ill, re.I):
        out.append("With diabetes also, every year: eyes (retina), kidneys (urine albumin and creatinine), feet; HbA1c every 3 to 6 months.")
    return "\n".join(out) + "\nSay \"I had my dental checkup in May\" to note one. Your doctor knows what else fits you.", {"checkups": [r["id"] for r in a], "vaccinations": [r["id"] for r in b]}


# -- what is it? ---------------------------------------------------------------------------------------------------------

def _plain(x: str) -> str:
    """Text without markup.

    Args:
        x (str): Markup.

    Returns:
        str: Paragraphs, list items with a dash.
    """
    x = html.unescape(html.unescape(x))
    x = re.sub(r"<li[^>]*>", "\n- ", x)
    x = re.sub(r"</?(?:p|ul|ol|h\d|br)[^>]*>", "\n", x)
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", "", x))).strip()


@SKILLS.add("apollo_health_topic", r"(?:look up|explain|tell me about|what is) (?:the )?(?:disease|illness|condition|syndrome|health topic|medical condition) (?P<w>.+)", r"(?:look up|find|search(?: for)?) (?P<w2>.+?) (?:in|on) (?:medline ?plus|the health library)", r"(?:what (?:causes|are the (?:causes|symptoms|signs) of)|symptoms of|causes of|how is|treatment (?:for|of)) (?P<w3>.+?)(?: treated| diagnosed)?", check=lambda m: "w3" not in m or bool(re.search(r"\b(?:\w+(?:itis|osis|emia|aemia|oma|pathy|algia|rrhea|rrhoea|uria|plegia|ectomy)|diabetes|cancer|dengue|malaria|typhoid|jaundice|tuberculosis|\btb\b|asthma|migraine|stroke|gout|pcos|pcod|thyroid|hypothyroidism|hyperthyroidism|hypertension|high blood pressure|pneumonia|flu|influenza|covid|epilepsy|ulcers?|hernia|piles|haemorrhoids|hemorrhoids|kidney stones?|gallstones?|heart (?:attack|disease|failure)|depression|adhd|autism|eczema|acne|chickenpox|measles|rabies|hiv|aids|sciatica|vertigo|insomnia|sleep apnoea|sleep apnea|ibs|gerd|vitamin \w+ deficiency|iron deficiency|fatty liver|chikungunya)\b", m["w3"], re.I)))
def health_topic(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What an illness is, its signs and treatment, from MedlinePlus of the American National Library of Medicine.

    Say, for example: "what are the symptoms of dengue".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` the subject.

    Returns:
        tuple[str, dict]: The text, shortened, with its address.

    Raises:
        ValueError: When there is no page.
    """
    w = re.sub(r"[^\w '\-]", "", m.get("w") or m.get("w2") or m.get("w3") or "").strip()
    asked = re.sub(r"\b(?:piles)\b", "hemorrhoids", w, flags=re.I)
    x = hub.get("medlineplus", "https://wsearch.nlm.nih.gov/ws/query", {"db": "healthTopics", "term": asked, "retmax": 1}, ttl=7 * 86400, kind="text")
    doc = re.search(r"<document[^>]*url=\"([^\"]+)\"[^>]*>(.*?)</document>", x or "", re.S)
    if not doc:
        raise ValueError(f"MedlinePlus has no page about {w}. Try the English medical name")
    part = {a: b for a, b in re.findall(r"<content name=\"(\w+)\">(.*?)</content>", doc[2], re.S)}
    title, words = _plain(part.get("title", w)), _plain(part.get("FullSummary", ""))
    short = words if len(words) <= 1500 else words[:1500].rsplit("\n", 1)[0] + "\n..."
    return f"{title}, from MedlinePlus (US National Library of Medicine):\n{short}\nAll of it: {doc[1]}\nWhether you have it is for a doctor to find out.", {"title": title, "url": doc[1]}


@SKILLS.add("apollo_evidence", r"(?:what does (?:the )?(?:science|research|evidence) say (?:about|on)|is there (?:any )?(?:evidence|proof) (?:for|that)|does (?:the )?science support|studies (?:on|about)|does research support) (?P<w>.+)", r"does (?P<w2>(?!this\b|that\b|it\b|he\b|she\b)[\w ]+?) (?:really |actually )(?:work|help)(?: (?:for|against|with) (?P<x>.+))?")
def evidence(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Summaries of many studies (systematic reviews, meta-analyses) on a health question, newest and most cited, from Europe PMC.

    Say, for example: "what does research say about creatine".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` the question.

    Returns:
        tuple[str, dict]: The conclusions with links.

    Raises:
        ValueError: When none is found.
    """
    w = " ".join(re.sub(r"[^\w \-]", " ", f"{m.get('w') or m.get('w2')} {m.get('x') or ''}").split())
    core = " AND ".join(f"(TITLE:{t} OR ABSTRACT:{t})" for t in re.findall(r"[\w\-]{3,}", w) if t.lower() not in ("the", "for", "and", "with", "that", "does", "helps", "help", "improve", "improves", "good", "bad", "your", "you", "are", "against", "about"))
    if not core:
        raise ValueError("On what? For example \"what does research say about creatine and strength\"")
    d = hub.get("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/search", {"query": f"{core} AND (PUB_TYPE:\"systematic review\" OR PUB_TYPE:\"meta-analysis\") AND PUB_YEAR:[{date.today().year - 10} TO {date.today().year}] sort_cited:y", "format": "json", "resultType": "core", "pageSize": 8}, ttl=86400) or {}
    rows = ((d.get("resultList") or {}).get("result")) or []
    out = []
    for r in rows:
        ab = _plain(r.get("abstractText") or "")
        c = re.search(r"(?:conclusions?|interpretation|authors' conclusions)\W+(.+)$", ab, re.I | re.S)
        said = " ".join((c[1] if c else " ".join(re.split(r"(?<=[.])\s+", ab)[-2:])).split())
        if len(said) < 40:
            continue
        link = f"https://doi.org/{r['doi']}" if r.get("doi") else f"https://europepmc.org/article/{r.get('source')}/{r.get('id')}"
        out.append(f"- {r.get('title', '').rstrip('.')} ({r.get('journalInfo', {}).get('yearOfPublication') or r.get('pubYear')}, cited {r.get('citedByCount', 0)} times): {said[:380]}{'...' if len(said) > 380 else ''} {link}")
        if len(out) == 4:
            break
    if not out:
        raise ValueError(f"I found no summary of studies on {w} in the last ten years. That isn't proof against it, only that there is little to go by")
    return f"Reviews that pool many studies on {w}:\n" + "\n".join(out) + "\nReviews differ in quality, and an average effect may not be yours. " + body.ASK, {"count": len(out), "found": plural(int(d.get("hitCount") or 0), "review")}
