"""
modules/apollo/life_skills.py

Your days: caffeine and bedtime, what comes before a headache, the cycle, what your food lacks, how your whole body is doing, and
a report a doctor can read in two minutes.
"""
from __future__ import annotations

import html
import re
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.skills import Skills, listed, plural
from modules.apollo import body
from modules.apollo.body import ME, VITALS
from modules.apollo.care_skills import file_

SKILLS = Skills("apollo")
#: mg of caffeine in one (EFSA, USDA; Indian cups are smaller)
_CAFFEINE = (("energy drink", r"energy drinks?|red bull|monster|sting\b", 80), ("espresso", r"espressos?|double shot", 65), ("filter coffee", r"filter coffees?|south indian coffee", 90), ("cold coffee", r"cold (?:coffee|brew)s?|iced coffees?", 100), ("instant coffee", r"instant coffees?|nescafe", 60), ("coffee", r"coffees?|cappuccinos?|lattes?|americanos?|mochas?", 90), ("green tea", r"green teas?|matcha", 30), ("tea", r"teas?|chais?|cutting chais?", 40), ("cola", r"colas?|cokes?|pepsis?|diet cokes?|thums ?up", 35), ("dark chocolate", r"dark chocolates?", 25), ("pre-workout", r"pre[- ]?workouts?", 200), ("caffeine tablet", r"caffeine (?:tablets?|pills?)", 200))
_CUPS = "|".join(rx for _, rx, _ in _CAFFEINE)
_HALF_LIFE = 5.0                                                  # hours in a healthy adult; 3 to 7


def caffeine_left(now: datetime, days: int = 2) -> tuple[float, float]:
    """Caffeine still in the blood, and what was drunk today.

    Args:
        now (datetime): The time.
        days (int): How far back to count. Defaults to ``2``.

    Returns:
        tuple[float, float]: mg left, mg today.
    """
    left = today = 0.0
    for r in file_().all("caffeine"):
        at = datetime.fromisoformat(r["at"])
        h = (now - at).total_seconds() / 3600
        if 0 <= h <= 24 * days:
            left += r["mg"] * 0.5 ** (h / _HALF_LIFE)
        today += r["mg"] if at.date() == now.date() and h >= 0 else 0
    return left, today


@SKILLS.add("apollo_caffeine", rf"i (?:had|drank|just had|just drank|'ve had) (?P<n>\d+|an?|one|two|three|four|five|another)?(?: (?:cups?|glass(?:es)?|cans?|mugs?|shots?) of)? ?(?P<w>{_CUPS})(?: (?:at|around) (?P<t>\d{{1,2}}(?::\d{{2}})? ?(?:am|pm)?))?(?: today| now)?", r"how much caffeine (?:is (?:still )?in (?:me|my (?:blood|body))|have i had|do i have in me)(?: (?:today|now|at (?P<q>\d{1,2}(?::\d{2})? ?(?:am|pm)?)))?", rf"(?:can|may|should) i (?:still )?(?:have|drink) (?:a |an |another |some )?(?P<ask>{_CUPS})(?: now| today)?", rf"how much caffeine (?:is|does) (?:there )?(?:in |a )?(?:a |an )?(?P<i>{_CUPS})(?: have)?")
def caffeine(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep what you drink, and work out how much caffeine is left at bedtime.

    Say, for example: "I had 2 coffees at 4 pm".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` a drink, ``n`` how many, ``t`` when; ``q`` a time to ask for; ``ask`` whether you still may; ``i`` what is in one.

    Returns:
        tuple[str, dict]: The figures.
    """
    now, f = datetime.now(), file_()
    which = lambda w: next((n, mg) for n, rx, mg in _CAFFEINE if re.fullmatch(rx, w.strip(), re.I))                        # noqa: E731
    at = lambda t: _clock(t, now)                                 # noqa: E731
    if m.get("i"):
        n, mg = which(m["i"])
        return f"A {n} has about {mg} mg of caffeine; it varies by half. Up to 400 mg a day is fine for healthy adults, 200 mg at a time and in pregnancy.", {"mg": mg}
    bed = _bedtime(ap) or now.replace(hour=23, minute=0)
    bed = bed if bed > now else bed + timedelta(days=1)
    if m.get("w"):
        n, mg = which(m["w"])
        k = {"a": 1, "an": 1, "one": 1, "another": 1, "two": 2, "three": 3, "four": 4, "five": 5}.get((m.get("n") or "a").lower()) or min(20, int(m["n"]))
        t = at(m["t"]) if m.get("t") else now
        t = t if t <= now else t - timedelta(hours=12) if t - timedelta(hours=12) <= now else t - timedelta(days=1)
        f.add("caffeine", n, mg=mg * k, at=t.isoformat(timespec="minutes"))
        left, today = caffeine_left(now)
        late, _ = caffeine_left(bed)
        limit = 200 if any(re.search("pregnan", r["name"], re.I) for r in f.all("record")) else 400
        out = f"Noted: {k} x {n}, about {mg * k} mg. Today {today:.0f} mg." + (f" That is over the {limit} mg that are fine in a day." if today > limit else "")
        return out + f" At {bed:%H:%M} about {late:.0f} mg will still be in you" + (", as much as a cup of tea; it can cost you deep sleep." if late >= 40 else "."), {"today": today, "at_bed": round(late)}
    if m.get("ask"):
        n, mg = which(m["ask"])
        _, today = caffeine_left(now)
        late = caffeine_left(bed)[0] + mg * 0.5 ** ((bed - now).total_seconds() / 3600 / _HALF_LIFE)
        ok = today + mg <= 400 and late < 50
        return (f"Yes. A {n} now leaves about {late:.0f} mg at {bed:%H:%M}." if ok else f"Better not: " + (f"that makes {today + mg:.0f} mg today, over 400" if today + mg > 400 else f"about {late:.0f} mg would still be in you at {bed:%H:%M}") + ". Decaf, water or a walk instead."), {"ok": ok}
    t = at(m["q"]) if m.get("q") else now
    t = t if t >= now else t + timedelta(days=1)
    left, today = caffeine_left(t)[0], caffeine_left(now)[1]
    return f"{'At ' + format(t, '%H:%M') if m.get('q') else 'Now'} about {left:.0f} mg {'will be' if m.get('q') else 'are'} in you; {today:.0f} mg today. Half of it goes every 5 hours or so (3 to 7, slower with the pill and in pregnancy).", {"left": round(left), "today": today}


def _clock(t: str, now: datetime) -> datetime:
    """A time of day.

    Args:
        t (str): "4 pm" or "16:30".
        now (datetime): For the day.

    Returns:
        datetime: Today at that time.

    Raises:
        ValueError: When it isn't a time.
    """
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))? ?(am|pm)?", t.strip(), re.I)
    if not m or int(m[1]) > 23 or int(m[2] or 0) > 59:
        raise ValueError("I can't read that time. Write it like 16:30 or 4 pm")
    h = int(m[1]) % 12 + (12 if (m[3] or "").lower() == "pm" else 0) if m[3] else int(m[1])
    return now.replace(hour=h, minute=int(m[2] or 0), second=0, microsecond=0)


def _bedtime(ap: Any) -> Optional[datetime]:
    """When you want to be in bed, if you said so.

    Args:
        ap (Any): Apollo.

    Returns:
        Optional[datetime]: Today at that time.
    """
    t = ap.db.get_state("bedtime")
    return _clock(t, datetime.now()) if t else None


@SKILLS.add("apollo_bedtime", r"(?:when|what time) should i (?:go to (?:bed|sleep)|sleep)(?: (?:to|if i (?:want|need|have) to) (?:wake up|get up|be up) (?:at|by) (?P<t>\d{1,2}(?::\d{2})? ?(?:am|pm)?))?(?: tonight| today)?", r"i (?:want|need|have) to (?:wake up|get up) at (?P<t2>\d{1,2}(?::\d{2})? ?(?:am|pm)?)[,.;]? when should i (?:sleep|go to bed)", r"(?:help me |how do i |please )?(?:shift|move|fix|change) my sleep(?: (?:schedule|time|rhythm))?(?: to (?P<s>\d{1,2}(?::\d{2})? ?(?:am|pm)?))?", r"should i (?:take a )?(?P<nap>nap)(?: now| today)?|how long should i (?P<nap2>nap)")
def bedtime(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """When to go to bed for the morning you need, how to shift your rhythm, and whether a nap helps.

    Say, for example: "when should I go to bed to wake up at 6:30".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``t`` when to wake, ``s`` the bedtime you want, ``nap``.

    Returns:
        tuple[str, dict]: The times.
    """
    now = datetime.now()
    nights = [float(r["hours"]) for r in ap.db.get_sleep(14) if r.get("hours")]
    goal = float((ap.db.get_goal("sleep") or {}).get("target_value") or 7.5)
    if m.get("nap") or m.get("nap2"):
        if 12 <= now.hour < 16:
            return "Yes, now is the time for it. 10 to 20 minutes, with an alarm; longer and you wake up groggy. If you slept badly and don't have to do anything soon, 90 minutes is a whole round.", {}
        return ("It's early for a nap; the best time is between 13:00 and 16:00." if now.hour < 12 else "Rather not: a nap after 16:00 takes sleep from your night. Go to bed earlier instead.") + " If you are about to drive and feel sleepy, stop and sleep 15 minutes in any case.", {}
    if re.search(r"\b(?:shift|move|fix|change)\b", text, re.I):
        old = _bedtime(ap)
        want = _clock(m["s"], now) if m.get("s") else None
        out = "Your inner clock moves by about 15 to 30 minutes a day, earlier harder than later."
        if want:
            ap.db.set_state("bedtime", f"{want:%H:%M}")
            if old:
                gap = (old.hour * 60 + old.minute - want.hour * 60 - want.minute + 720) % 1440 - 720
                out += f" From {old:%H:%M} to {want:%H:%M} takes about {plural(max(1, round(abs(gap) / 20)), 'day')}: go to bed and get up 20 minutes {'earlier' if gap > 0 else 'later'} each day."
        return out + " What moves it: bright daylight within an hour after getting up, the same time to get up at weekends too, no coffee for 8 hours before bed, dim light and no big meal for 2 to 3 hours before. If you lie awake for 20 minutes, get up and read something dull until you are sleepy.", {"bedtime": f"{want:%H:%M}" if want else None}
    t = m.get("t") or m.get("t2")
    up = _clock(t, now) if t else now.replace(hour=7, minute=0, second=0, microsecond=0)
    up = up if up > now else up + timedelta(days=1)
    debt = sum(max(0.0, goal - h) for h in nights[:7])
    more = min(1.0, debt / 7) if debt > 3 else 0.0
    asleep = up - timedelta(hours=goal + more)
    bed = asleep - timedelta(minutes=15)
    ap.db.set_state("bedtime", f"{bed:%H:%M}")
    out = f"To get up at {up:%H:%M} be in bed by {bed:%H:%M}: {goal:g} hours of sleep" + (f", {round(more * 60 / 5) * 5} minutes more because you are {debt:.0f} hours short this week" if more else "") + " and a quarter of an hour to fall asleep."
    left = caffeine_left(bed)[0]
    out += f" About {left:.0f} mg of caffeine will still be in you then." if left >= 40 else ""
    if bed < now:
        out += " That is already past, so go now."
    return out + f" Last coffee: {(bed - timedelta(hours=8)):%H:%M}. Screens and bright light away from {(bed - timedelta(hours=1)):%H:%M}.", {"bed": bed.isoformat(timespec="minutes"), "up": up.isoformat(timespec="minutes")}


# -- what comes before it ------------------------------------------------------------------------------------------------

@SKILLS.add("apollo_triggers", r"what (?:triggers|causes|sets off|brings on) my (?P<w>.+?)", r"(?:find|show) (?:the )?triggers (?:of|for) my (?P<w2>.+)", r"why do i (?:always |often |keep )?(?:get(?:ting)?|have|having) (?:so many )?(?P<w3>headaches?|migraines?|back pain|knee pain|stomach (?:ache|pain)s?)", check=lambda m: bool(re.search(r"head|migraine|pain|ache|stomach|cramp|knee|back|neck|joint|shoulder|allerg|acidity", m.get("w") or m.get("w2") or m.get("w3") or "", re.I)))
def triggers(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Compare the days of a pain, and the days before, with your other days: sleep, water, steps, caffeine, weekday.

    Say, for example: "what triggers my headaches".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` the pain.

    Returns:
        tuple[str, dict]: What differs.

    Raises:
        ValueError: With too few entries.
    """
    from modules.apollo.routine import _day, daily_series
    w = (m.get("w") or m.get("w2") or m.get("w3") or "").lower()
    word = "head" if re.search(r"head|migraine", w) else re.sub(r"\s*(?:pains?|aches?|s)$", "", w).strip() or w
    rows = [(d, int(r["severity"])) for r in ap.db.get_pain(180) if word in (r["area"] or "").lower() and (d := _day(r["logged_at"]))]
    bad = {d for d, _ in rows}
    if len(bad) < 5:
        raise ValueError(f"I need at least five days with {w} to compare, and I have {len(bad)}. Say \"log {'headache' if word == 'head' else w} 5 of 10\" each time; I compare it with your sleep, water, steps and coffee")
    first = min(bad)
    span = [first + timedelta(days=i) for i in range((date.today() - first).days + 1)]
    good = [d for d in span if d not in bad]
    if len(good) < 7:
        raise ValueError("Nearly every day had it, so there is nothing to compare with. That alone is a reason to see a doctor")
    series = {k: dict(v) for k, v in daily_series(ap.db, 190).items()}
    cups: dict[date, float] = defaultdict(float)
    for r in file_().all("caffeine"):
        cups[datetime.fromisoformat(r["at"]).date()] += r["mg"]
    looks = {"sleep the night before": (series.get("sleep") or {}, 0, "hours"), "water the day before": (series.get("water") or {}, 1, "ml"), "steps the day before": (series.get("steps") or {}, 1, "steps"), "caffeine the day before": (dict(cups), 1, "mg")}
    out, data = [], {}
    for name, (vals, back, unit) in looks.items():
        a = [vals[d - timedelta(days=back)] for d in bad if d - timedelta(days=back) in vals]
        b = [vals[d - timedelta(days=back)] for d in good if d - timedelta(days=back) in vals]
        if len(a) < 4 or len(b) < 6:
            continue
        sd = statistics.pstdev([*a, *b]) or 1.0
        gap = statistics.fmean(a) - statistics.fmean(b)
        if abs(gap) / sd >= 0.5:
            data[name] = round(gap / sd, 2)
            f = (lambda x: f"{x:.1f}") if unit == "hours" else (lambda x: f"{x:,.0f}")
            out.append((abs(gap) / sd, f"- {name[:1].upper() + name[1:]}: {f(statistics.fmean(a))} {unit} against {f(statistics.fmean(b))} on other days"))
    share = {i: sum(d.weekday() == i for d in bad) / max(1, sum(d.weekday() == i for d in span)) for i in range(7)}
    top = max(share, key=lambda i: share[i])
    if share[top] >= 2 * len(bad) / len(span) and sum(d.weekday() == top for d in bad) >= 3:
        out.append((0.5, f"- {['Mondays', 'Tuesdays', 'Wednesdays', 'Thursdays', 'Fridays', 'Saturdays', 'Sundays'][top]} stand out: {share[top]:.0%} of them"))
    head = f"{plural(len(bad), 'day')} with it in {plural(len(span), 'day')}, {statistics.fmean(s for _, s in rows):.1f} of 10 on average."
    if not out:
        return head + " Sleep, water, steps, coffee and weekday look the same before it as at other times. Other things worth writing down: skipped meals, screens, stress, weather, neck, and for women the cycle.", {"triggers": {}}
    return head + " Different before it:\n" + "\n".join(x for _, x in sorted(out, reverse=True)) + "\nThis shows what goes together, not what causes it. Change one thing for two weeks and see.", {"triggers": data}


# -- the cycle -----------------------------------------------------------------------------------------------------------

@SKILLS.add("apollo_cycle", r"(?:my )?period (?:started|began|came)(?: (?P<d>today|yesterday|(?:on )?.+))?", r"i got my period(?: (?P<d2>today|yesterday|(?:on )?.+))?", r"(?:when is|when's|when will) my (?:next )?(?P<q>period|ovulation)(?: (?:due|come))?|(?:show |how is )?my (?P<q2>cycle|periods)(?: (?:history|length|regular))?|is my (?:period|cycle) (?P<q3>late|regular)", r"(?:delete|forget) my (?:cycle|period)(?: data| history)?(?P<x>)")
def cycle(ap: Any, text: str, m: dict) -> Any:
    """Note the first day of a period and foresee the next; says when a cycle should be looked at. Kept encrypted, only here.

    Say, for example: "my period started today".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``d`` the first day, or a question.

    Returns:
        Any: The dates.

    Raises:
        ValueError: When nothing is noted.
    """
    from core.dates import resolve_day
    from core.skills import confirm
    f, today = file_(), date.today()
    if re.search(r"\b(?:delete|forget)\b", text, re.I) or m.get("wipe"):
        rows = f.all("cycle")
        if not m.get("sure"):
            return confirm("apollo_cycle", {"wipe": "1"}, f"That deletes {plural(len(rows), 'noted period')} for good.", "delete the cycle history")
        for r in rows:
            f.drop(r["id"])
        return "Deleted.", {}
    asked = m.get("q") or m.get("q2") or m.get("q3")
    if not asked:
        said = m.get("d") or m.get("d2") or "today"
        d = resolve_day(re.sub(r"^on ", "", said), today)
        if d is None:
            raise ValueError(f"I can't read the day {said}. Write it like 3 May")
        d = d.replace(year=d.year - 1) if d > today else d
        if not f.all("cycle", "period", day=d.isoformat()):
            f.add("cycle", "period", day=d.isoformat())
    days = sorted({date.fromisoformat(r["day"]) for r in f.all("cycle", "period")})
    if not days:
        raise ValueError("No period is noted. Say \"my period started today\"")
    gaps = [(b - a).days for a, b in zip(days, days[1:]) if 15 <= (b - a).days <= 90][-6:]
    length = statistics.fmean(gaps) if gaps else 28.0
    wide = max(2, round(statistics.pstdev(gaps) * 1.5)) if len(gaps) >= 2 else 4
    nxt = days[-1] + timedelta(days=round(length))
    day = lambda d: f"{d.day} {d:%B}"                             # noqa: E731
    out = ("" if asked else f"Noted: {day(days[-1])}. ") + (f"The next one is likely around {day(nxt)}, {plural(wide, 'day')} either way" if nxt >= today else f"It was expected around {day(nxt)}, so it is {plural((today - nxt).days, 'day')} late")
    out += f"; your cycle is {length:.0f} days on average." if gaps else ". With only one noted I assumed 28 days."
    if len(gaps) >= 2 and (asked or "").lower() == "ovulation":
        out += f" Ovulation is around {day(nxt - timedelta(days=14))}. Dates alone are not contraception."
    if (today - nxt).days >= 7:
        out += " If you could be pregnant, a test is reliable now."
    if gaps and (length < 21 or length > 35 or len(gaps) >= 3 and max(gaps) - min(gaps) > 9):
        out += " Cycles under 21 or over 35 days, or ones that swing by more than 9 days, are worth showing a doctor (thyroid, PCOS and stress are common reasons)."
    if (today - days[-1]).days > 90:
        out += " More than 90 days without a period: please see a doctor."
    return out, {"next": nxt.isoformat(), "length": round(length, 1)}


# -- food over the week ----------------------------------------------------------------------------------------------------

@SKILLS.add("apollo_nutrient_gaps", r"(?:which|what) (?:nutrients?|vitamins?) (?:am i|do i) (?:missing|lack(?:ing)?|need more of)", r"(?:what (?:is|am i) missing in|what does|is) my (?:diet|food|nutrition) (?:lack|missing|balanced|missing in|good enough)|what is my diet missing", r"am i (?:eating|getting) enough (?P<k>protein|fibre|fiber|iron|calcium)")
def nutrient_gaps(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Protein, fibre, iron and calcium of your logged days against the Indian recommendations, and foods that close the gap.

    Say, for example: "which nutrients am I missing".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``k`` one of them. Optional.

    Returns:
        tuple[str, dict]: Each as a share.

    Raises:
        ValueError: With fewer than three logged days.
    """
    from modules.apollo.vital_skills import weight_of
    since = (date.today() - timedelta(days=13)).isoformat()
    rows = [r for r in file_().all("nutrition") if r["day"] >= since]
    n = len({r["day"] for r in rows})
    if n < 3:
        raise ValueError(f"I have {plural(n, 'day')} of food with nutrients; from three on I can say something. Say \"log the nutrition of 2 chapatis, a bowl of dal and curd\"")
    p = body.profile()
    f = p.get("sex") == "f"
    # ICMR-NIN 2020, sitting work
    want = {"protein": (0.83 * (weight_of(ap) or (55 if f else 65)), "g", "dal with rice, curd, paneer, eggs, soya chunks, chicken"), "fibre": (25 if f else 30, "g", "whole grains, pulses, vegetables with the skin, fruit instead of juice"), "iron": (29 if f else 19, "mg", "rajma, chana, soya, green leaves, with lemon or other vitamin C, and tea an hour later"), "calcium": (1000, "mg", "milk, curd, paneer, ragi, sesame, tofu")}
    out, data = [], {}
    for k, (need, unit, foods) in want.items():
        got = sum(float(r.get(k) or 0) for r in rows) / n
        data[k] = round(got / need, 2)
        if m.get("k") and m["k"].lower().replace("fiber", "fibre") != k:
            continue
        out.append((got / need, f"- {k.capitalize()}: {got:.0f} of {need:.0f} {unit} a day, {min(got / need, 9.99):.0%}" + (f". More of it: {foods}" if got / need < 0.8 else "")))
    return f"From {plural(n, 'logged day')}:\n" + "\n".join(x for _, x in sorted(out)) + "\nWhat you forgot to log counts as missing here. B12 and vitamin D I can't see from food; a blood test shows them, and vegetarians in India are often short of both. Iron tablets only after a test.", {"share": data, "days": n}


# -- the whole of it -----------------------------------------------------------------------------------------------------

def overview(ap: Any) -> list[dict]:
    """Every area of health with a mark.

    Args:
        ap (Any): Apollo.

    Returns:
        list[dict]: ``area``, ``mark`` (0 fine, 1 watch, 2 act, None unknown), ``say`` and ``do``.
    """
    from modules.apollo import labs
    from modules.apollo.lab_skills import latest, reading
    from modules.apollo.vital_skills import summary, weight_of
    f, p, out = file_(), body.profile(), []

    def add(area: str, mark: Optional[int], say: str, do: str = "") -> None:
        """One line.

        Args:
            area (str): The part of life that it belongs to, such as sleep.
            mark (Optional[int]): How it stands.
            say (str): The figures.
            do (str): The next step. Defaults to ``''``.
        """
        out.append({"area": area, "mark": mark, "say": say, "do": do})
    s = summary("bp", days=60)
    if s:
        lv = body.judge("bp", {"value": s["mean"], "low": s["low"]})[0]
        add("Blood pressure", min(2, lv), f"{s['mean']:.0f} over {s['low'] or 0:.0f} on average ({plural(s['n'], 'time')})", "Measure for a week, morning and evening, and show a doctor" if lv >= 2 else "Less salt, more movement; measure weekly" if lv else "")
    else:
        add("Blood pressure", None, "not measured in 60 days", "Measure it once a month: \"my blood pressure is 120 over 80\"")
    kg = weight_of(ap)
    if kg and p.get("height"):
        bmi = kg / (p["height"] / 100) ** 2
        add("Weight", 0 if 18.5 <= bmi < 23 else 1 if 17 <= bmi < 27.5 else 2, f"{kg:g} kg, BMI {bmi:.1f}, {body.bmi_band(bmi)}", "" if 18.5 <= bmi < 23 else "Talk to a doctor about gaining weight" if bmi < 18.5 else "Movement and fewer sweet drinks first; the waist tells more than the scales")
    nights = [float(r["hours"]) for r in ap.db.get_sleep(14) if r.get("hours")]
    if len(nights) >= 4:
        h = statistics.fmean(nights)
        add("Sleep", 0 if 7 <= h <= 9.2 else 1 if h >= 6 else 2, f"{h:.1f} hours a night in two weeks", "" if 7 <= h <= 9.2 else "Ask \"when should I go to bed\"")
    else:
        add("Sleep", None, "hardly any nights noted", "Say \"I slept 7 hours\", or let your phone share it")
    steps = [float(r["steps"]) for r in ap.db.get_steps(14)]
    mins = sum(float(r.get("duration") or 0) for r in ap.db.get_workouts(7))
    if steps or mins:
        mean = statistics.fmean(steps) if steps else 0
        ok = mean >= 7000 or mins >= 150
        add("Movement", 0 if ok else 1 if mean >= 4000 or mins >= 60 else 2, (f"{mean:,.0f} steps a day" if steps else "") + (" and " if steps and mins else "") + (f"{mins:.0f} minutes of sport this week" if mins else ""), "" if ok else "Add a 10-minute walk after a meal; 7,000 steps or 150 minutes a week is the aim")
    else:
        add("Movement", None, "nothing noted", "Let your phone share its steps")
    r = summary("rest", days=30)
    if r:
        add("Heart rate at rest", 0 if r["mean"] < 80 else 1 if r["mean"] <= 100 else 2, f"{r['mean']:.0f} on average", "" if r["mean"] < 80 else "Endurance training lowers it within weeks")
    lab = latest()
    if lab:
        odd = [labs.TESTS[k].title for k, x in lab.items() if reading(labs.TESTS[k], x, p.get("sex") or "m")[0]]
        old = max(x["day"] for x in lab.values())
        add("Blood values", 1 if odd else 0, (f"outside the range: {listed(odd[:5])}" if odd else f"all {len(lab)} within the range") + f" (last test {old})", "Say \"explain my lab results\"" if odd else "")
    meds = [x for x in f.all("medicine") if x.get("on", True)]
    if meds:
        first = (date.today() - timedelta(days=6)).isoformat()
        due = sum(len(x["times"]) * min(7, (date.today() - date.fromisoformat(x["since"])).days + 1) for x in meds)
        took = sum(1 for d in f.all("dose") if d["day"] >= first)
        share = min(1.0, took / max(1, due))
        add("Medicines", 0 if share >= 0.8 else 1, f"{share:.0%} of this week's doses noted", "" if share >= 0.8 else "Say \"I took my ...\" or tick them on /apollo")
    moods = [x for x in f.all("screen") if x["day"] >= (date.today() - timedelta(days=60)).isoformat()]
    if moods:
        t = max(x["total"] for x in moods[-2:])
        add("Mind", 0 if t < 5 else 1 if t < 10 else 2, f"last questionnaire {moods[-1]['total']}", "" if t < 5 else "Talk to someone; Tele-MANAS is free, day and night: 14416" if t >= 10 else "Movement, daylight and people; again in two weeks")
    if p.get("smokes"):
        add("Tobacco", 2, "you smoke", "Nothing else you could change helps as much: \"help me quit smoking\"")
    if p.get("born"):
        from modules.apollo.drug_skills import due as due_
        a, b = due_()
        if a:
            add("Check-ups", 1, f"{plural(len(a), 'check-up')} without a recent note", "Ask \"which checkups are due\"")
    return out


@SKILLS.add("apollo_health_check", r"(?:how is my (?:body|health)(?: doing)?|how healthy am i|(?:give me |do |run )?(?:a |my )?(?:full |complete |whole )(?:health|body) (?:check|check-?up|scan|report|overview|status)|check my (?:whole |overall )?health|show my health status|scan my body)(?: today| now)?")
def health_check(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Every area at a glance, the most urgent first, with the one step that helps most.

    Say, for example: "how is my health".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The overview.
    """
    from modules.apollo.vital_skills import signals
    rows = overview(ap)
    word = {2: "Act", 1: "Watch", 0: "Fine", None: "Unknown"}
    known = sorted((r for r in rows if r["mark"] is not None), key=lambda r: -(r["mark"] or 0))
    out = [f"- {word[r['mark']]}: {r['area']}, {r['say']}." + (f" {r['do']}." if r["do"] else "") for r in known]
    dark = [r for r in rows if r["mark"] is None]
    if dark:
        out.append(f"- I can't see: {listed([r['area'].lower() for r in dark])}. {dark[0]['do']}.")
    sig = [s for s in signals(ap) if s["bad"]]
    if len(sig) >= 2:
        out.append(f"- Today {listed([s['what'] for s in sig])} are away from your usual; ask \"am I getting sick\".")
    top = next((r for r in known if r["mark"]), None)
    head = "Nothing I can see needs you to act." if known and not top else f"Begin with {top['area'].lower()}." if top else "I know too little yet to say how you are."
    return f"{head}\n" + "\n".join(out) + f"\n{body.ASK}", {"areas": rows}


# -- the report ----------------------------------------------------------------------------------------------------------

def chart(points: list[tuple[date, float]], unit: str, band: Optional[tuple[float, float]] = None, second: Optional[list[tuple[date, float]]] = None) -> str:
    """A small line chart as SVG.

    Args:
        points (list[tuple[date, float]]): Days and values.
        unit (str): For the labels.
        band (Optional[tuple[float, float]]): The range to shade. Optional.
        second (Optional[list[tuple[date, float]]]): A second line in the same unit, such as the lower blood pressure. Optional.

    Returns:
        str: The SVG, or "" with fewer than two points.
    """
    def daily(ps: list[tuple[date, float]]) -> list[tuple[date, float]]:
        """One point a day.

        Args:
            ps (list[tuple[date, float]]): Days and values.

        Returns:
            list[tuple[date, float]]: The mean of each day.
        """
        by: dict[date, list[float]] = defaultdict(list)
        for d, v in ps:
            by[d].append(v)
        return [(d, statistics.fmean(v)) for d, v in sorted(by.items())]
    points, second = daily(points), daily(second) if second else None
    if len(points) < 2:
        return ""
    all_ = [v for _, v in [*points, *(second or [])]] + (list(band) if band else [])
    lo, hi = min(all_), max(all_)
    pad = (hi - lo) * 0.12 or 1
    lo, hi = lo - pad, hi + pad
    a, b = points[0][0], points[-1][0]
    x = lambda d: 44 + 540 * ((d - a).days / max(1, (b - a).days))      # noqa: E731
    y = lambda v: 12 + 120 * (hi - v) / (hi - lo)                       # noqa: E731
    line = lambda ps, dash="": f"<polyline fill='none' stroke='#2f5f66' stroke-width='2'{dash} points='{' '.join(f'{x(d):.1f},{y(v):.1f}' for d, v in ps)}'/>" + "".join(f"<circle cx='{x(d):.1f}' cy='{y(v):.1f}' r='2.5' fill='#2f5f66'/>" for d, v in ps)     # noqa: E731
    shade = f"<rect x='44' width='540' y='{y(band[1]):.1f}' height='{max(0, y(band[0]) - y(band[1])):.1f}' fill='#dfe9e4'/>" if band else ""
    ticks = "".join(f"<text x='38' y='{y(v) + 4:.1f}' text-anchor='end'>{v:.0f}</text>" for v in (min(p[1] for p in [*points, *(second or [])]), max(p[1] for p in points)))
    return f"<svg viewBox='0 0 600 156' role='img' aria-label='{html.escape(unit)}'>{shade}{line(points)}{line(second, ' stroke-dasharray=' + chr(39) + '5 4' + chr(39)) if second else ''}<g font-size='11' fill='#555'>{ticks}<text x='44' y='150'>{a.isoformat()}</text><text x='584' y='150' text-anchor='end'>{b.isoformat()}</text></g></svg>"


@SKILLS.add("apollo_health_report", r"(?:make|create|write|export|print|give me)(?: me)? (?:a |my )?(?:health|medical|doctor'?s?) report(?: (?:for|to show) (?:my |the |a )?(?:doctor|physician|visit|appointment|clinic|hospital))?(?: (?:about|because of|for) (?P<w>.+))?")
def health_report(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """A page for your doctor: who you are, medicines, allergies, vital signs with charts, laboratory values, pain and sleep.

    Say, for example: "make a health report for my doctor".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` the reason. Optional.

    Returns:
        tuple[str, dict]: Where the report is.

    Raises:
        ValueError: When there is nothing to report.
    """
    from core.local_files import new
    from modules.apollo import labs
    from modules.apollo.lab_skills import latest, reading
    from modules.apollo.routine import daily_series
    f, p, e = file_(), body.profile(), lambda t: html.escape(str(t))
    parts: list[str] = []
    table = lambda head, rows: "<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows) + "</table>"     # noqa: E731
    recs = f.all("record")
    for title, kinds in (("Allergies", ("allergy",)), ("Diagnoses and conditions", ("diagnosis", "condition")), ("Operations", ("operation",)), ("Vaccinations", ("vaccination",)), ("Notes", ("note",))):
        got = [r for r in recs if r["sort"] in kinds]
        if got or title == "Allergies":
            parts.append(f"<h2>{title}</h2><p>{e('; '.join(r['name'] for r in got) or 'None noted')}</p>")
    meds = [r for r in f.all("medicine") if r.get("on", True)]
    if meds:
        parts.append("<h2>Medicines</h2>" + table(("Medicine", "Dose", "Times", "Since"), [(r["name"], r["dose"], ", ".join(r["times"]), r["since"]) for r in meds]))
    day = lambda r: date.fromisoformat(r["day"])                  # noqa: E731
    bands = {"bp": (90, 130), "sugar": (70, 180), "rest": (50, 90), "oxygen": (95, 100)}
    drawn = 0
    for key in ("bp", "sugar", "rest", "oxygen", "temp", "peakflow"):
        rows = body.readings(key, ME, 180)
        if not rows:
            continue
        v = [r["value"] for r in rows]
        low = [(day(r), r["low"]) for r in rows if r.get("low") is not None]
        mean = f"{statistics.fmean(v):.0f}" + (f"/{statistics.fmean(x for _, x in low):.0f}" if low else "")
        svg = chart([(day(r), r["value"]) for r in rows], VITALS[key].unit, bands.get(key), low or None)
        drawn += bool(svg)
        parts.append(f"<h2>{VITALS[key].title.capitalize()} ({VITALS[key].unit})</h2><p>{plural(len(rows), 'reading')} in 180 days, {mean} on average, {min(v):g} to {max(v):g}; last {rows[-1]['value']:g}{'/' + format(rows[-1]['low'], 'g') if rows[-1].get('low') is not None else ''} on {rows[-1]['day']}.{' Solid: upper, dashed: lower value.' if low and svg else ''}</p>{svg}")
    series = daily_series(ap.db, 180)
    for key, title, unit in (("weight", "Weight", "kg"), ("sleep", "Sleep", "hours a night"), ("steps", "Steps", "a day")):
        rows2 = series.get(key) or []
        if len(rows2) >= 2:
            v = [x for _, x in rows2]
            svg = chart(rows2, unit)
            drawn += 1
            parts.append(f"<h2>{title} ({unit})</h2><p>{statistics.fmean(v):,.1f} on average, {min(v):,.1f} to {max(v):,.1f}.</p>{svg}")
    lab = latest()
    if lab:
        parts.append("<h2>Laboratory values</h2>" + table(("Test", "Value", "Day", "Against the range"), [(labs.TESTS[k].title, f"{r['value']:g} {r['unit']}", r["day"], reading(labs.TESTS[k], r, p.get("sex") or "m")[1]) for k, r in lab.items()]))
    pain = ap.db.get_pain(90)
    if pain:
        by: dict[str, list[int]] = defaultdict(list)
        for r in pain:
            by[r["area"]].append(int(r["severity"]))
        parts.append("<h2>Pain, 90 days</h2>" + table(("Where", "How often", "Mean of 10", "Worst"), [(k, len(x), f"{statistics.fmean(x):.1f}", max(x)) for k, x in by.items()]))
    if len(parts) < 2 and not recs:
        raise ValueError("There is nothing to report yet. Note vital signs, medicines, allergies or laboratory values first")
    years = body.age(p)
    who = ", ".join(x for x in ({"m": "male", "f": "female"}.get(p.get("sex", ""), ""), f"{years} years" if years is not None else "", f"{p['height']:g} cm" if p.get("height") else "", f"blood group {p['blood']}" if p.get("blood") else "") if x)
    path = new("apollo", "health_report.html")
    path.write_text("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Health report</title><style>body{font:15px/1.5 system-ui,sans-serif;color:#1f2a2b;background:#fff;max-width:760px;margin:28px auto;padding:0 18px}h1{font-size:24px;margin:0}h2{font-size:16px;margin:22px 0 4px}p{margin:0 0 6px}"
                    "table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #ddd;vertical-align:top}svg{width:100%;height:auto}@media print{body{margin:0}h2,svg,table{break-inside:avoid}}</style>"
                    f"<h1>Health report</h1><p>{e(who) or 'No profile noted'}. Made on {date.today().isoformat()} from the owner's own entries and devices; nothing here was measured in a clinic unless it says so.</p>" + (f"<h2>Reason</h2><p>{e(m['w'])}</p>" if m.get("w") else "") + "".join(parts) + "</html>", encoding="utf-8")
    return f"The report is ready at {path}, with {plural(drawn, 'chart')}. Open it and print it, or save it as a PDF from the browser. It holds everything private about your body, so look through it before you send it to anyone.", {"file": str(path), "charts": drawn}
