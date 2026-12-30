"""
modules/apollo/lab_skills.py

Laboratory reports: read from a PDF or a photo, explained in plain words, and turned into the figures doctors calculate from
them (kidney filtration, insulin resistance, liver score, heart and diabetes risk).
"""
from __future__ import annotations

import logging
import math
import re
from datetime import date
from pathlib import Path
from typing import Any

from core.local_files import need as need_file, pick
from core.skills import Skills, confirm, listed, plural
from modules.apollo import body, labs
from modules.apollo.care_skills import file_
from modules.apollo.vital_skills import summary, weight_of

logger = logging.getLogger(__name__)
SKILLS = Skills("apollo")
_PICTURES = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff", ".bmp")


def latest() -> dict[str, dict]:
    """The newest value of each known test in your file.

    Returns:
        dict[str, dict]: Key of ``labs.TESTS`` to the record, with ``same`` (the value in the unit of the table, or None).
    """
    out: dict[str, dict] = {}
    for r in sorted(file_().all("lab"), key=lambda r: r["day"]):
        t = labs.find(r["name"])
        if t:
            out[t.key] = {**r, "same": labs.same_unit(t, float(r["value"]), r.get("unit") or "")}
    return out


def reading(t: labs.Test, r: dict, sex: str = "m") -> tuple[int, str]:
    """How a value lies.

    Args:
        t (labs.Test): The test.
        r (dict): ``value``, ``lo``, ``hi`` and ``same``.
        sex (str): ``m`` or ``f``. Defaults to ``'m'``.

    Returns:
        tuple[int, str]: -1 low, 0 within, 1 high; and words with the range used.
    """
    if r.get("lo") is not None or r.get("hi") is not None:
        v, lo, hi, src = float(r["value"]), r.get("lo"), r.get("hi"), "the range on your report"
    elif r.get("same") is not None:
        v, (lo, hi), src = float(r["same"]), t.range[sex if sex in ("m", "f") else "m"], "the usual range"
    else:
        return 0, "I don't know the unit, so I can't place it"
    side = -1 if lo is not None and v < lo else 1 if hi is not None and v > hi else 0
    span = f"{lo:g} to {hi:g}" if lo and hi is not None else f"up to {hi:g}" if hi is not None else f"from {lo:g}"
    return side, f"{('below', 'within', 'above')[side + 1]} {src} ({span})"


@SKILLS.add("apollo_lab_explain", r"(?:explain|interpret|go through|what do) my (?:lab|blood|test) (?:results?|values?|tests?|reports?|work)(?: mean)?(?P<all>)", r"what does (?:a |an |my )?(?:high |low |raised |elevated )?(?P<n>[\w ().\-]{2,40}?)(?: of (?P<v>\d[\d.,]*) ?(?P<u>[%\w/µ]*))? (?:mean|tell me|say)(?: (?:on|in) (?:a|my) (?:blood|lab) (?:test|report))?", r"what is (?:a |the )?normal (?P<n2>[\w ().\-]{2,40}?)(?: level| value| range)?", r"is (?:a |an |my )?(?P<n3>[a-z][\w ().\-]{1,40}?) (?:of |level of )?(?P<v3>\d[\d.,]*) ?(?P<u3>[%\w/µ]*) (?:normal|ok(?:ay)?|good|bad|high|low|too high|too low|dangerous)",
            check=lambda m: "all" in m or not any(m.get(k) for k in ("n", "n2", "n3")) or labs.find(next(m[k] for k in ("n", "n2", "n3") if m.get(k)), whole=True) is not None)
def lab_explain(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a laboratory value measures, where yours lies, and what high or low commonly points to.

    Say, for example: "explain my lab results".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n`` one test and maybe ``v`` its value; every saved value without it.

    Returns:
        tuple[str, dict]: The explanation.

    Raises:
        ValueError: When nothing is saved.
    """
    sex, name = body.profile().get("sex") or "m", m.get("n") or m.get("n2") or m.get("n3")
    have = latest()
    if name:
        t = labs.find(name)
        if t is None:
            raise ValueError(f"I don't know the test {name}. Ask your doctor or the laboratory")
        v = m.get("v") or m.get("v3")
        a, b = t.range[sex]
        out = [f"{t.title}: {t.what}. Usual for adults ({'men' if sex == 'm' else 'women'}): {f'{a:g} to {b:g}' if a else f'up to {b:g}'} {t.unit}; your laboratory's own range counts first."]
        r = {"value": float(v.replace(",", "")), "lo": None, "hi": None, "same": labs.same_unit(t, float(v.replace(",", "")), m.get("u") or m.get("u3") or "")} if v else have.get(t.key)
        if r:
            side, words = reading(t, r, sex)
            out.append(f"{'Yours' if not v else 'That value'}, {r['value']:g}{'' if v else ' ' + r['unit'] + ' on ' + r['day']}, is {words}.")
            out.append((f"High commonly points to: {t.high}." if side > 0 else f"Low commonly points to: {t.low}.") if side else "")
        else:
            out += [f"High: {t.high}.", f"Low: {t.low}."]
        return " ".join(x for x in out if x) + f" {body.ASK}", {"test": t.key}
    if not have:
        raise ValueError("No laboratory value is saved. Say \"read my lab report report.pdf\", or \"add lab result HbA1c 5.6 %\"")
    odd, fine = [], []
    for k, r in have.items():
        t = labs.TESTS[k]
        side, words = reading(t, r, sex)
        if side:
            odd.append(f"- {t.title} {r['value']:g} {r['unit']} ({r['day']}): {words}. {t.title.split(' (')[0]} is {t.what}. {'High' if side > 0 else 'Low'} commonly points to: {t.high if side > 0 else t.low}.")
        else:
            fine.append(t.title)
    links = []
    low = {k for k, r in have.items() if reading(labs.TESTS[k], r, sex)[0] < 0}
    high = {k for k, r in have.items() if reading(labs.TESTS[k], r, sex)[0] > 0}
    if "hb" in low and ("ferritin" in low or "mcv" in low):
        links.append("Low haemoglobin with low ferritin or small cells fits a lack of iron. Ask why it is missing, not only for tablets.")
    if "b12" in low and ("mcv" in high or "hb" in low):
        links.append("Low B12 with large cells or low haemoglobin fits a lack of B12.")
    if {"trig", "glucose"} <= high or {"trig", "hba1c"} <= high or ("trig" in high and "hdl" in low):
        links.append("High triglycerides with raised sugar or low HDL often go together with belly fat and insulin resistance; movement and less sugar and starch act on all of them.")
    if {"alt"} & high and ({"trig"} & high or {"hba1c", "glucose"} & high):
        links.append("Raised ALT together with these often comes from a fatty liver, which can go away again.")
    if "tsh" in high and "chol" in high | ({"chol"} if "ldl" in high else set()):
        links.append("An underactive thyroid raises cholesterol; it's worth treating first.")
    out = (["Outside the range:"] + odd if odd else ["All saved values lie within their range."]) + (["Together:"] + [f"- {x}" for x in links] if links else []) + ([f"Within the range: {listed(fine)}."] if odd and fine else [])
    return "\n".join(out) + f"\n{body.ASK}", {"outside": len(odd), "within": len(fine)}


def _text_of(path: Path) -> str:
    """The text of a report.

    Args:
        path (Path): A PDF, text file or picture.

    Returns:
        str: The text of a report.

    Raises:
        ValueError: When none can be read.
    """
    if path.suffix.lower() == ".pdf":
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        with fitz.open(str(path)) as doc:
            rows = []
            for page in list(doc)[:12]:
                by: dict[int, list] = {}
                for w in page.get_text("words"):                  # words on one height are one line of the table
                    by.setdefault(round((w[1] + w[3]) / 2 / 4), []).append(w)
                rows += [" ".join(x[4] for x in sorted(by[y])) for y in sorted(by)]
        if sum(len(r) for r in rows) > 60:
            return "\n".join(rows)
        raise ValueError(f"{path.name} holds only a picture of the report. Take a photo or a screenshot of the page and give me that")
    if path.suffix.lower() in _PICTURES:
        try:
            from core.tesseract import reader
            pytesseract = reader()
            from PIL import Image, ImageOps
            im = ImageOps.autocontrast(ImageOps.exif_transpose(Image.open(path)).convert("L"))
            if im.width < 1600:
                im = im.resize((1600, round(im.height * 1600 / im.width)))
            return str(pytesseract.image_to_string(im, config="--psm 6"))
        except ImportError as exc:
            raise ValueError("Reading a photo needs Tesseract. Install it as in docs/OPERATIONS.md, or give me the PDF from the laboratory") from exc
        except Exception as exc:
            logger.info("A photo of a report couldn't be read.", exc_info=True)
            raise ValueError("I can't read that photo. Is Tesseract installed (docs/OPERATIONS.md)? The laboratory's PDF works best") from exc
    return path.read_text(encoding="utf-8", errors="replace")


@SKILLS.add("apollo_lab_import", r"(?:read|import|scan|load|take in) (?:my |the |this )?(?:lab|blood|medical|test|pathology)[ -]?(?:test )?(?:report|results?|work)s?(?: (?:from|in|of|called))?(?: (?P<f>.+))?")
def lab_import(ap: Any, text: str, m: dict) -> Any:
    """Read the values of a laboratory report (PDF, photo or text) and keep them after you have checked them.

    Say, for example: "read my lab report thyrocare.pdf".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``f`` the file; ``rows`` and ``sure`` after your yes.

    Returns:
        Any: The values with a question, then a confirmation.

    Raises:
        ValueError: When no value is found.
    """
    f = file_()
    if m.get("sure"):
        draft = f.one("draft", "lab report")
        if not draft:
            raise ValueError("Read the report again; I no longer have its values")
        for r in draft["rows"]:
            if not any(x["day"] == draft["day"] and x["value"] == r["value"] for x in f.all("lab", r["name"])):
                f.add("lab", r["name"], value=r["value"], unit=r["unit"], lo=r["lo"], hi=r["hi"], day=draft["day"])
        f.drop(draft["id"])
        return f"{plural(len(draft['rows']), 'value is', 'values are')} in your medical file. Say \"explain my lab results\".", {"saved": len(draft["rows"])}
    ends = (".pdf", ".txt", ".csv", *_PICTURES)
    said = m.get("f") or ""
    path = pick(text, ends) if said and "." not in said else need_file(text if said else "latest report.pdf", ends, "report")
    if path is None:
        raise ValueError("Which file? Say, for example, \"read my lab report thyrocare.pdf\". It can lie in Downloads, Documents or on the desktop")
    words = _text_of(path)
    rows = labs.read_report(words)
    if not rows:
        raise ValueError(f"I found no laboratory value in {path.name} that I know. Add them by hand: \"add lab result HbA1c 5.6 %\"")
    day = date.today().isoformat()
    if x := re.search(r"(?:collect|sampl|report|regist|date)\w*[^\d\n]{0,25}(\d{1,2}[ ./-](?:\d{1,2}|[A-Za-z]{3,9})[ ./,-]+\d{2,4}|\d{4}-\d{2}-\d{2})", words, re.I):
        from dateutil import parser
        try:
            got = parser.parse(x[1], dayfirst=not re.match(r"\d{4}-", x[1])).date()
            day = got.isoformat() if date(1990, 1, 1) < got <= date.today() else day
        except (ValueError, OverflowError):
            logger.debug("the date of the report can't be read", exc_info=True)
    for old in f.all("draft"):
        f.drop(old["id"])
    f.add("draft", "lab report", rows=rows, day=day)
    show = "\n".join(f"- {r['name']}: {r['value']:g} {r['unit']}" + (f" (range {r['lo'] or 0:g} to {r['hi']:g})" if r["hi"] is not None else "") for r in rows)
    return confirm("apollo_lab_import", {"f": path.name}, f"From {path.name}, dated {day}, I read:\n{show}\nPlease compare them with the report; a misread comma changes everything. Save them?", "save the laboratory values")


# -- calculations and risks -----------------------------------------------------------------------------------------------

@SKILLS.add("apollo_risk_check", r"(?:what(?:'s| is)|calculate|check|show|how high is)(?: me)? my (?P<k>heart|diabetes|stroke|cardiac|kidney|liver|health)(?: (?:attack|disease|function|health))?(?: risks?| score)?s?", r"am i at risk (?:of|for) (?:a )?(?P<k2>heart|diabetes|stroke|kidney|liver).*", r"(?:check|show)(?: me)? my (?P<k3>health risks)")
def risk_check(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your risk of heart disease (Framingham) and diabetes (Indian score), kidney filtration, insulin resistance and liver score, from what is in your file.

    Say, for example: "what is my diabetes risk".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``k``, one of them; all without it.

    Returns:
        tuple[str, dict]: The figures, and what is still missing.
    """
    k = (m.get("k") or m.get("k2") or "health").lower().replace("cardiac", "heart").replace("stroke", "heart")
    p, kg, lab = body.profile(), weight_of(ap), latest()
    years, sex = body.age(p), p.get("sex")
    ill = " ".join(r["name"] for r in file_().all("record") if r.get("sort") in ("condition", "diagnosis")).lower()
    v = lambda key: lab[key]["same"] if key in lab and lab[key]["same"] is not None else None                              # noqa: E731
    out, data, lack = [], {}, set()
    bp, waist = summary("bp", days=180), body.readings("waist", days=365)
    if k in ("heart", "health"):
        lack |= {x for x, ok in (("your age and sex", years is not None and sex), ("your height and weight", kg and p.get("height")), ("your blood pressure", bp)) if not ok}
        if years is not None and sex and kg and p.get("height") and bp:
            if re.search(r"heart attack|stroke|coronary|angina|stent|bypass", ill):
                out.append("- Heart: with what is in your file you already belong to the high-risk group, so scores don't apply. Your doctor sets the goals.")
            elif 30 <= years <= 74:
                treated = any(re.search(r"\w+(?:pril|sartan|olol|dipine)\b|thiazide|chlorthalidone|indapamide", r["name"], re.I) for r in file_().all("medicine") if r.get("on", True))
                x = body.heart_risk(years, sex, kg / (p["height"] / 100) ** 2, bp["mean"], treated, bool(p.get("smokes")), bool(re.search("diabet", ill)))
                best = body.heart_risk(years, sex, 22.5, min(bp["mean"], 118), False, False, bool(re.search("diabet", ill)))
                data["heart"] = round(x, 1)
                out.append(f"- Heart attack or stroke within ten years: about {x:.0f}% ({'low' if x < 10 else 'medium' if x < 20 else 'high'}). With an ideal weight, 118 mmHg and no smoking it would be {best:.0f}%. The score comes from Americans; for South Asians the true risk is often higher.")
            else:
                out.append(f"- Heart: the ten-year scores begin at 30 and end at 74. {'At your age what counts is what you carry into later: no smoking, pressure under 120 over 80, a waist under half your height, movement.' if years < 30 else 'Talk to your doctor about your goals.'}")
    if k in ("diabetes", "health"):
        lack |= {x for x, ok in (("your age and sex", years is not None and sex), ("your waist", waist), ("how active you are and whether your parents have diabetes (in your health profile)", "active" in p and "parents" in p)) if not ok}
        if v("hba1c") is not None:
            a = v("hba1c")
            data["hba1c"] = a
            out.append(f"- Sugar: your last HbA1c was {a:g}%, " + ("in the diabetes range." if a >= 6.5 else "in the prediabetes range. 150 minutes of movement a week and, if you're over the normal weight, 5 to 7% less of it halve the step to diabetes." if a >= 5.7 else "normal."))
        if years is not None and sex and waist and "active" in p and "parents" in p and "diabet" not in ill:
            x = body.diabetes_risk(years, sex, waist[-1]["value"], int(p["active"]), int(p["parents"]))
            data["idrs"] = x
            out.append(f"- Indian Diabetes Risk Score: {x} of 100, {'high' if x >= 60 else 'medium' if x >= 30 else 'low'}." + (" From 60, have your sugar tested in a laboratory." if x >= 60 else ""))
        if v("glucose") and v("insulin"):
            x = v("glucose") * v("insulin") / 405                  # type: ignore[operator]
            data["homa"] = round(x, 1)
            out.append(f"- Insulin resistance (HOMA-IR) {x:.1f}: " + ("raised; under about 2 to 2.5 is usual." if x > 2.5 else "usual."))
    if k in ("kidney", "health"):
        if v("creat") and years is not None and sex:
            x = body.egfr(v("creat"), years, sex)                  # type: ignore[arg-type]
            data["egfr"] = round(x)
            out.append(f"- Kidneys filter about {x:.0f} ml/min (eGFR): " + ("normal." if x >= 90 else "slightly less than ideal, mostly harmless without protein in the urine." if x >= 60 else "reduced. If it stays there for three months it is chronic kidney disease; see a doctor, and don't take ibuprofen or diclofenac on your own."))
        elif k == "kidney":
            lack.add("a creatinine value, and your age and sex")
    if k in ("liver", "health"):
        if v("ast") and v("alt") and v("platelets") and years is not None:
            x = years * v("ast") / (v("platelets") / 1000 * math.sqrt(v("alt")))                                            # type: ignore[operator,arg-type]
            data["fib4"] = round(x, 2)
            out.append(f"- Liver scarring score (FIB-4) {x:.2f}: " + ("low." if x < 1.3 else "in between; a doctor may add an elastography." if x < 2.67 else "high; see a doctor.") + (" Under 35 the score is unreliable." if years < 35 else ""))
        elif k == "liver":
            lack.add("AST, ALT and platelets")
    head = "" if out else "I can't calculate that yet.\n"
    more = f"\nI could say more with: {listed(sorted(lack))}." if lack else ""
    return (head + "\n".join(out) + more).strip() + f"\n{body.ASK}", {**data, "missing": sorted(lack)}


@SKILLS.add("apollo_medical_calc", r"(?:calculate |what is )?(?:the )?(?P<k>egfr|kidney function) (?:for|of|with) (?:a )?creatinine (?:of )?(?P<c>[\d.]+)(?: mg/dl)?,? (?P<y>\d{1,3})(?: years?(?: old)?)?,? (?P<s>male|female|man|woman)", r"(?:calculate |what is )?(?:the |my )?ldl (?:for|from|with) (?:a )?(?:total )?cholesterol (?:of )?(?P<tc>[\d.]+),? hdl (?:of )?(?P<h>[\d.]+),?(?: and)? triglycerides (?:of )?(?P<tg>[\d.]+)", r"(?:when is my due date|calculate (?:my |the )?due date|due date)(?: if)?(?: (?:my )?last period (?:was |began |started )?(?:on )?| (?:for|from) )(?P<d>.+)", r"(?P<a1>[\d.]+) ?% hba1c in (?:average (?:sugar|glucose)|mg/?dl)", r"convert (?P<mm>[\d.]+) mmol(?:/l)? (?:of )?(?:sugar|glucose)(?: (?:to|into) mg/?dl)?")
def medical_calc(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Single formulas: eGFR, LDL, due date, average sugar from HbA1c, sugar units.

    Say, for example: "egfr for creatinine 1.2, 50 years, male".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): The figures.

    Returns:
        tuple[str, dict]: Single formulas: eGFR, LDL, due date, average sugar from HbA1c, sugar
            units.

    Raises:
        ValueError: When a figure can't be used.
    """
    if m.get("c"):
        c, y = float(m["c"]), int(m["y"])
        said = ""
        if 20 <= c <= 2000:                                               # laboratories outside India and the US give µmol/l
            said, c = f"I read {c:g} as µmol/l, which is {c / 88.42:.2f} mg/dl. ", c / 88.42
        if not 0.2 <= c <= 20:
            raise ValueError(f"A creatinine of {m['c']} mg/dl can't be right. Most people have 0.5 to 1.3. Check the report and give the unit")
        if not 18 <= y <= 110:
            raise ValueError("This formula holds for adults from 18. For a child ask the doctor who ordered the test")
        x = body.egfr(c, y, "m" if m["s"].lower() in ("male", "man") else "f")
        return said + f"eGFR about {x:.0f} ml/min/1.73 m² (CKD-EPI 2021). From 90 normal, 60 to 89 slightly reduced, under 60 for three months chronic kidney disease.", {"egfr": round(x, 1)}
    if m.get("tc"):
        tc, hdl, tg = float(m["tc"]), float(m["h"]), float(m["tg"])
        if tg >= 400:
            raise ValueError("With triglycerides of 400 and more the formula fails; the laboratory has to measure LDL directly")
        x = tc - hdl - tg / 5
        return f"LDL about {x:.0f} mg/dL (Friedewald), non-HDL {tc - hdl:.0f}.", {"ldl": round(x)}
    if m.get("d"):
        from datetime import timedelta

        from core.dates import resolve_day
        d = resolve_day(m["d"], date.today())
        d = d.replace(year=d.year - 1) if d and d > date.today() else d
        if d is None or (date.today() - d).days > 300:
            raise ValueError("I can't use that date. Write the first day of the last period like 3 October")
        due, days = d + timedelta(days=280), (date.today() - d).days
        return f"The due date is about {due.day} {due:%B %Y}, two weeks either way; today is week {days // 7} and day {days % 7}. The first ultrasound is more exact.", {"due": due.isoformat()}
    if m.get("a1"):
        x = 28.7 * float(m["a1"]) - 46.7
        return f"An HbA1c of {m['a1']}% is an average sugar of about {x:.0f} mg/dL ({x / 18.016:.1f} mmol/L).", {"average": round(x)}
    x = float(m["mm"]) * 18.016
    return f"{m['mm']} mmol/L is {x:.0f} mg/dL.", {"mgdl": round(x)}

