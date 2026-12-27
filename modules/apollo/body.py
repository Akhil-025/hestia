"""
modules/apollo/body.py

What the newer health abilities share: who a figure belongs to, the health profile, vital signs with their limits, and the
formulas. Everything is kept in the medical file (``care_skills.file_``), encrypted when encryption at rest is on.

Limits are those of adults. Sources stand beside each table; nothing here is a diagnosis.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Optional

from modules.apollo.care_skills import file_

ME = "me"
ASK = "I order and compare figures; I don't diagnose. What it means for you is a question for your doctor."
_FAMILY = r"(?:mom|mum|mother|mummy|amma|aai|dad|father|papa|baba|appa|wife|husband|partner|brother|sister|son|daughter|grandma|grandmother|grandpa|grandfather|dadi|dada|nani|nana|uncle|aunt)"
#: Whose figure it is: "my", nothing, "mom's" or "Priya's".
WHOSE = rf"(?:my |the |(?:my )?(?P<who>{_FAMILY}|(?-i:[A-Z][a-z]{{2,}}))(?:'s|s') )?"


def owner(m: dict) -> str:
    """Whose figure a sentence is about.

    Args:
        m (dict): ``who``. Optional.

    Returns:
        str: ``me`` or the name in lower case.
    """
    return (m.get("who") or m.get("who2") or m.get("who3") or ME).strip().lower()


def whose(who: str, thing: str) -> str:
    """A thing with its owner.

    Args:
        who (str): From ``owner``.
        thing (str): Such as "blood pressure".

    Returns:
        str: "Your blood pressure" or "Mom's blood pressure".
    """
    return f"Your {thing}" if who == ME else f"{who.capitalize()}'s {thing}"


@dataclass(frozen=True)
class Vital:
    """One vital sign."""

    key: str
    words: str                                                  # how it is named, as a pattern
    title: str
    unit: str
    low: float                                                  # what can be entered at all
    high: float


VITALS: dict[str, Vital] = {v.key: v for v in (
    Vital("bp", r"(?:blood pressure|bp|b\.p\.)", "blood pressure", "mmHg", 40, 280),
    Vital("sugar", r"(?:blood sugar|sugar(?: levels?)?|glucose|blood glucose)", "blood sugar", "mg/dL", 20, 700),
    Vital("rest", r"(?:resting (?:heart ?rate|pulse|hr)|rhr)", "resting heart rate", "bpm", 25, 200),
    Vital("pulse", r"(?:pulse(?: rate)?|heart ?rate|heart ?beat)", "pulse", "bpm", 25, 240),
    Vital("oxygen", r"(?:spo2|sp02|oxygen(?: levels?| saturation)?|blood oxygen|saturation)", "oxygen saturation", "%", 50, 100),
    Vital("temp", r"(?:body temperature|temperature|temp|fever)", "body temperature", "°C", 30, 44),
    Vital("waist", r"waist(?: size| circumference)?", "waist", "cm", 40, 220),
    Vital("hip", r"hips?(?: size| circumference)?", "hips", "cm", 50, 220),
    Vital("neck", r"neck(?: size| circumference)?", "neck", "cm", 20, 70),
    Vital("breath", r"(?:breathing rate|respiratory rate|respiration)", "breathing rate", "a minute", 4, 70),
    Vital("hrv", r"(?:hrv|heart ?rate variability)", "heart rate variability", "ms", 1, 300),
    Vital("peakflow", r"peak ?flow", "peak flow", "L/min", 50, 900),
    Vital("grip", r"grip(?: strength)?", "grip strength", "kg", 3, 120),
)}


def keep(key: str, value: float, who: str = ME, *, low: Optional[float] = None, at: Optional[datetime] = None, when: str = "", source: str = "") -> int:
    """Store a vital sign.

    Args:
        key (str): Of ``VITALS``.
        value (float): In its unit; the upper value for blood pressure.
        who (str): Whose. Defaults to yours.
        low (Optional[float]): The lower value for blood pressure. Optional.
        at (Optional[datetime]): When; now when omitted. Optional.
        when (str): ``fasting``, ``after a meal`` or ``bedtime`` for sugar. Defaults to ``''``.
        source (str): The device it came from. Defaults to ``''``.

    Returns:
        int: Its number.
    """
    at = at or datetime.now()
    f = file_()
    if source:                                                    # a watch corrects its own figure of the day
        for r in f.all("vital", key, who=who, source=source, day=at.date().isoformat()):
            f.change(r["id"], value=value, low=low)
            return int(r["id"])
    return f.add("vital", key, who=who, value=value, low=low, day=at.date().isoformat(), clock=f"{at:%H:%M}", when=when, source=source)


def readings(key: str, who: str = ME, days: int = 90, today: Optional[date] = None) -> list[dict]:
    """Stored values of a vital sign, oldest first.

    Args:
        key (str): Of ``VITALS``.
        who (str): Whose. Defaults to yours.
        days (int): How far back. Defaults to ``90``.
        today (Optional[date]): The day it is. Optional.

    Returns:
        list[dict]: With ``value``, ``low``, ``day``, ``clock`` and ``when``.
    """
    since = ((today or date.today()) - timedelta(days=days)).isoformat()
    return sorted((r for r in file_().all("vital", key, who=who) if r["day"] >= since), key=lambda r: (r["day"], r["clock"]))


#: Level of a finding: 0 fine, 1 worth watching, 2 see a doctor soon, 3 act now.
def judge(key: str, r: dict) -> tuple[int, str]:
    """What a single value means for an adult at rest.

    Blood pressure: 2025 AHA/ACC and the Indian guidelines (140/90); sugar: ADA Standards of Care; oxygen: WHO; fever: usual clinical limits.

    Args:
        key (str): Of ``VITALS``.
        r (dict): ``value``, and ``low`` and ``when`` where they apply.

    Returns:
        tuple[int, str]: The level, and a sentence.
    """
    v, lo, when = float(r["value"]), r.get("low"), r.get("when") or ""
    if key == "bp" and lo is not None:
        if v >= 180 or lo >= 120:
            return 3, "That is dangerously high. Sit still for a few minutes and measure again. With chest pain, trouble breathing, weakness, numbness, back pain, or trouble seeing or speaking, call 112 now. If it stays that high without any of these, speak to a doctor today."
        if v < 90 or lo < 60:
            return 1, "That is low. If you feel dizzy or faint, lie down and raise your legs, drink something, and see a doctor if it goes on. Some healthy people always measure this low."
        if v >= 140 or lo >= 90:
            return 2, "That is in the range of high blood pressure. One reading proves nothing: measure twice in the morning and twice in the evening for a week and show a doctor the average."
        if v >= 130 or lo >= 80:
            return 1, "That is above the ideal of under 120 over 80. American guidelines already call it high; Indian ones begin at 140 over 90. Less salt, more movement and sleep bring it down."
        return (0, "That is elevated, though not high: under 120 over 80 is ideal.") if v >= 120 else (0, "That is ideal.")
    if key == "sugar":
        if v < 54:
            return 3, "That is dangerously low. If you are awake and can swallow: take 15 g of fast sugar now (3 teaspoons of sugar in water, or half a glass of juice), measure again in 15 minutes and repeat if it's still under 70. If someone is drowsy or unconscious, give nothing by mouth and call 112."
        if v < 70:
            return 2, "That is low. Take 15 g of fast sugar (3 teaspoons of sugar in water, or half a glass of juice), measure again after 15 minutes, then eat something. If it happens again, tell your doctor."
        if v >= 300:
            return 3, "That is very high. Drink water, and speak to a doctor today. With vomiting, belly pain, deep fast breathing, fruity breath or drowsiness, go to a hospital now."
        if when == "fasting":
            return (2, "Fasting values from 126 are in the range of diabetes. A home meter can't settle that; ask a doctor for a laboratory test.") if v >= 126 else (1, "Fasting values of 100 to 125 are above normal (prediabetes range). A laboratory HbA1c tells more.") if v >= 100 else (0, "That is normal for fasting.")
        if when == "after a meal":
            return (2, "Two hours after eating, 200 and more is in the range of diabetes. Ask a doctor for a laboratory test.") if v >= 200 else (1, "Two hours after eating, 140 to 199 is above normal.") if v >= 140 else (0, "That is normal after a meal.")
        return (2, "A value of 200 or more at any time of day is a reason for a laboratory test soon.") if v >= 200 else (1, "Without knowing when you ate, that says little. Under 140 is usual. Tell me \"fasting\" or \"after lunch\" next time.") if v >= 140 else (0, "That is in the usual range.")
    if key == "oxygen":
        if v <= 90:
            return 3, "That is too low. Warm the finger, take off nail polish, sit still and measure again. If it stays at 90 or below, or you are short of breath, call 112. With a chronic lung illness, your doctor's own limit counts."
        return (2, "That is lower than normal (95 and more). Measure again with a warm finger; if it stays there, speak to a doctor today.") if v < 95 else (0, "That is normal.")
    if key == "temp":
        if v >= 40:
            return 3, "That is a very high fever. Cool the person with lukewarm cloths, give fluids, and get medical help now, above all with confusion, a stiff neck, a rash or trouble breathing."
        if v < 35:
            return 3, "That is hypothermia, if the measurement is right. Measure again; if it's true, warm the person slowly and call 112."
        if v >= 38:
            return 2 if v >= 39 else 1, "That is a fever. Rest and drink plenty. See a doctor if it lasts over 3 days, passes 39.5, or comes with a stiff neck, rash, bleeding, breathlessness or confusion. In India think of dengue and malaria: until dengue is ruled out, don't take ibuprofen or aspirin."
        return (0, "That is slightly raised, but no fever.") if v >= 37.5 else (0, "That is normal.")
    if key in ("rest", "pulse"):
        if v >= 130 or v < 40:
            return 2, "At rest that is far from usual (60 to 100). Measure again after 5 minutes of sitting. With chest pain, breathlessness, dizziness or fainting, call 112; otherwise see a doctor soon. After sport a high pulse is normal, and trained people can be below 50."
        return (1, "At rest that is above the usual 60 to 100. Coffee, stress, fever, too little water and too little sleep raise it.") if v > 100 else (0, "At rest that is within the usual range." if v >= 60 else "That is low, which is normal for trained people. If you feel dizzy, see a doctor.")
    if key == "breath":
        return (3, "More than 30 breaths a minute at rest is an alarm sign in an adult. Get medical help now.") if v >= 30 else (2, "At rest 12 to 20 is usual. Count again for a full minute; if it stays there, speak to a doctor.") if v > 20 or v < 10 else (0, "That is normal at rest.")
    return 0, ""


# -- the profile -------------------------------------------------------------------------------------------------------

def profile(who: str = ME) -> dict:
    """What is known about a body.

    Args:
        who (str): Whose. Defaults to yours.

    Returns:
        dict: Any of ``born`` (YYYY-MM-DD), ``sex`` (m or f), ``height`` (cm), ``blood``, ``smokes``, ``active``, ``parents`` and ``contacts``.
    """
    return {k: v for k, v in (file_().one("profile", who) or {}).items() if v is not None}


def age(p: dict, today: Optional[date] = None) -> Optional[int]:
    """Years of age.

    Args:
        p (dict): The profile.
        today (Optional[date]): The day it is. Optional.

    Returns:
        Optional[int]: The age, or None.
    """
    if not p.get("born"):
        return None
    b, t = date.fromisoformat(p["born"]), today or date.today()
    return t.year - b.year - ((t.month, t.day) < (b.month, b.day))


def need(p: dict, *what: str) -> None:
    """Say what is missing for a calculation.

    Args:
        p (dict): The profile.
        *what (str): Of ``born``, ``sex`` and ``height``.

    Raises:
        ValueError: When one is missing.
    """
    lack = [{"born": "your age", "sex": "your sex", "height": "your height"}[w] for w in what if not p.get(w)]
    if lack:
        raise ValueError(f"For that I need {' and '.join(lack)}. Say, for example, \"my health profile: 24 years, male, 175 cm, blood group O+\"")


# -- formulas ----------------------------------------------------------------------------------------------------------

def bmi_band(bmi: float) -> str:
    """The Indian bands, which lie lower than the WHO's.

    Args:
        bmi (float): Weight by height squared.

    Returns:
        str: The Indian bands, which lie lower than the WHO's.
    """
    return "underweight" if bmi < 18.5 else "normal" if bmi < 23 else "overweight by the limits for Indians (23 to 24.9)" if bmi < 25 else "in the range of obesity by the limits for Indians (from 25)"


def bmr(kg: float, cm: float, years: int, sex: str) -> float:
    """Energy the body burns at rest (Mifflin-St Jeor).

    Args:
        kg (float): Weight.
        cm (float): Height.
        years (int): Age.
        sex (str): ``m`` or ``f``.

    Returns:
        float: kcal a day.
    """
    return 10 * kg + 6.25 * cm - 5 * years + (5 if sex == "m" else -161)


def body_fat(waist: float, neck: float, cm: float, sex: str, hip: float = 0) -> float:
    """Body fat from a measuring tape (US Navy, metric form).

    Args:
        waist (float): cm.
        neck (float): cm.
        cm (float): Height.
        sex (str): ``m`` or ``f``.
        hip (float): cm, for women. Defaults to ``0``.

    Returns:
        float: Percent.
    """
    if sex == "m":
        return 495 / (1.0324 - 0.19077 * math.log10(waist - neck) + 0.15456 * math.log10(cm)) - 450
    return 495 / (1.29579 - 0.35004 * math.log10(waist + hip - neck) + 0.221 * math.log10(cm)) - 450


def egfr(creatinine: float, years: int, sex: str) -> float:
    """Kidney filtration (CKD-EPI 2021, without race).

    Args:
        creatinine (float): mg/dL.
        years (int): Age.
        sex (str): ``m`` or ``f``.

    Returns:
        float: mL/min/1.73 m².
    """
    k, a = (0.9, -0.302) if sex == "m" else (0.7, -0.241)
    return 142 * min(creatinine / k, 1) ** a * max(creatinine / k, 1) ** -1.2 * 0.9938 ** years * (1 if sex == "m" else 1.012)


def heart_risk(years: int, sex: str, bmi: float, systolic: float, treated: bool, smokes: bool, diabetes: bool) -> float:
    """The chance of a heart attack, stroke or similar in ten years (Framingham 2008, the version without laboratory values).

    Args:
        years (int): Age, 30 to 74.
        sex (str): ``m`` or ``f``.
        bmi (float): Weight by height squared.
        systolic (float): Upper blood pressure.
        treated (bool): Whether it is under treatment.
        smokes (bool): Whether you smoke.
        diabetes (bool): Whether you have diabetes.

    Returns:
        float: Percent.
    """
    if sex == "m":
        s = 3.11296 * math.log(years) + 0.79277 * math.log(bmi) + (1.92672 if treated else 1.85508) * math.log(systolic) + 0.70953 * smokes + 0.5316 * diabetes
        return 100 * (1 - 0.88431 ** math.exp(s - 23.9388))
    s = 2.72107 * math.log(years) + 0.51125 * math.log(bmi) + (2.88267 if treated else 2.81291) * math.log(systolic) + 0.61868 * smokes + 0.77763 * diabetes
    return 100 * (1 - 0.94833 ** math.exp(s - 26.0145))


def diabetes_risk(years: int, sex: str, waist: float, active: int, parents: int) -> int:
    """The Indian Diabetes Risk Score (Madras Diabetes Research Foundation).

    Args:
        years (int): Age.
        sex (str): ``m`` or ``f``.
        waist (float): cm.
        active (int): 2 regular exercise and an active job, 1 one of them, 0 neither.
        parents (int): How many parents have diabetes.

    Returns:
        int: 0 to 100; 60 and more is high.
    """
    cut = 90 if sex == "m" else 80
    return (0 if years < 35 else 20 if years < 50 else 30) + (0 if waist < cut else 10 if waist < cut + 10 else 20) + (0 if active >= 2 else 20 if active == 1 else 30) + 10 * min(2, parents)


def number(t: Any) -> float:
    """A figure as typed.

    Args:
        t (Any): Such as "72.5".

    Returns:
        float: A figure as typed.
    """
    return float(re.sub(r"[^\d.]", "", str(t)))
