"""
modules/apollo/care_skills.py

Nutrition, sleep rhythm, a workout that fits today, movement at the desk, and your medical file: records, lab values,
medicines with their stock, and questions for the next visit. Everything medical is encrypted when encryption at rest is
on. It keeps and orders what you enter; it does not diagnose and never changes a dose.
"""
from __future__ import annotations

import re
import statistics
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.book import Book, book
from core.skills import Skills, confirm, listed, plural

SKILLS = Skills("apollo")
_PRIVATE = ("record", "lab", "medicine", "dose", "visit", "vital", "profile", "screen", "asking", "cycle", "checkup", "draft", "quit", "caffeine", "nutrition")
#: Per 100 g: kcal, protein, carbohydrate, fat, fibre (g); calcium, iron (mg). Rounded from IFCT 2017 and USDA FoodData Central.
FOODS: dict[str, tuple[float, ...]] = {
    "rice": (130, 2.7, 28, 0.3, 0.4, 10, 0.2), "chapati": (297, 9.8, 56, 3.7, 8, 30, 2.7), "roti": (297, 9.8, 56, 3.7, 8, 30, 2.7), "dal": (105, 6.5, 16, 1.8, 4.5, 20, 1.8), "rajma": (127, 8.7, 23, 0.5, 6.4, 35, 2.2), "chana": (164, 8.9, 27, 2.6, 7.6, 49, 2.9),
    "paneer": (290, 19, 4.5, 22, 0, 480, 0.2), "curd": (61, 3.5, 4.7, 3.3, 0, 121, 0.1), "milk": (64, 3.3, 4.8, 3.5, 0, 119, 0.0), "egg": (147, 12.6, 0.8, 10, 0, 54, 1.7), "chicken": (165, 31, 0, 3.6, 0, 15, 1.0), "fish": (120, 22, 0, 3, 0, 20, 0.6),
    "potato": (87, 1.9, 20, 0.1, 1.8, 5, 0.3), "idli": (130, 4.2, 26, 0.6, 1.3, 15, 0.7), "dosa": (170, 3.9, 29, 3.9, 1.1, 15, 0.8), "poha": (130, 2.6, 25, 2.5, 1, 9, 2.3), "upma": (125, 3.2, 19, 4, 1.5, 12, 0.8), "bread": (260, 8.8, 49, 3.3, 2.7, 140, 3.5), "oats": (380, 13, 67, 7, 10, 52, 4.3),
    "banana": (89, 1.1, 23, 0.3, 2.6, 5, 0.3), "apple": (52, 0.3, 14, 0.2, 2.4, 6, 0.1), "mango": (60, 0.8, 15, 0.4, 1.6, 11, 0.2), "orange": (47, 0.9, 12, 0.1, 2.4, 40, 0.1), "spinach": (23, 2.9, 3.6, 0.4, 2.2, 99, 2.7), "salad": (20, 1, 4, 0.2, 1.5, 25, 0.5), "sabzi": (95, 2.2, 9, 5.5, 2.8, 35, 1.0),
    "peanuts": (567, 26, 16, 49, 8.5, 92, 4.6), "almonds": (579, 21, 22, 50, 12.5, 269, 3.7), "whey": (390, 78, 8, 6, 0, 500, 1.0), "soya chunks": (345, 52, 33, 0.5, 13, 350, 20), "tofu": (76, 8, 1.9, 4.8, 0.3, 350, 5.4), "ghee": (900, 0, 0, 100, 0, 0, 0), "sugar": (387, 0, 100, 0, 0, 1, 0), "samosa": (308, 5, 32, 18, 2.5, 25, 1.2),
}
_PIECE = {"chapati": 40, "roti": 40, "egg": 50, "banana": 118, "apple": 180, "mango": 200, "orange": 130, "idli": 40, "dosa": 90, "bread": 30, "samosa": 90, "potato": 150, "almonds": 1.2}
_SIZE = {"bowl": 180, "cup": 200, "katori": 150, "plate": 250, "glass": 250, "spoon": 10, "tablespoon": 15, "tbsp": 15, "teaspoon": 5, "tsp": 5, "scoop": 30, "slice": 30, "piece": 40, "handful": 30}


def file_() -> Book:
    """The medical file.

    Returns:
        Book: The store.
    """
    return book("apollo", _PRIVATE)


def eaten(text: str) -> tuple[list[dict], list[str]]:
    """Foods and amounts in a sentence.

    Args:
        text (str): Such as "2 chapatis, a bowl of dal and 100 g paneer".

    Returns:
        tuple[list[dict], list[str]]: ``food``, ``grams`` and nutrients; and the parts not recognised.
    """
    out, lost = [], []
    for part in re.split(r",|;|\band\b|\bwith\b|\+", text.lower()):
        s = part.strip(" .")
        if not s:
            continue
        name = next((f for f in sorted(FOODS, key=len, reverse=True) if re.search(rf"\b{f.rstrip('s')}(?:s|es)?\b", s)), None)
        if name is None:
            lost.append(s)
            continue
        q = re.search(r"(\d+(?:\.\d+)?|\ban?\b|\bhalf\b|\bone\b|\btwo\b|\bthree\b|\bfour\b)\s*(kg|g|gm|grams?|ml|l|litres?)?\b\s*(" + "|".join(_SIZE) + r")?", s)
        n = {"a": 1, "an": 1, "half": 0.5, "one": 1, "two": 2, "three": 3, "four": 4}.get(q[1]) if q and not q[1][0].isdigit() else float(q[1]) if q else 1.0
        unit = (q[2] or "") if q else ""
        size = next((w for w in _SIZE if re.search(rf"\b{w}s?\b", s)), "")
        g = n * 1000 if unit in ("kg", "l") or unit.startswith("litre") else n if unit else n * (_SIZE[size] if size else _PIECE.get(name, 150))         # type: ignore[operator]
        out.append({"food": name, "grams": g, "sure": bool(unit), **{k: v * g / 100 for k, v in zip(("kcal", "protein", "carbs", "fat", "fibre", "calcium", "iron"), FOODS[name])}})
    return out, lost


@SKILLS.add("apollo_nutrition", r"(?:how much |what(?:'s| is| are) the )(?:protein|carbs|calories|fat|fibre|fiber|iron|calcium|nutrition|nutrients|macros)(?: (?:is|are|do i get))? (?:in|from|of) (?P<f>.+)", r"(?:log|note) (?:the )?(?:nutrition|macros) (?:of|for)\s*:?\s*(?P<log>.+)", r"(?:show |what are )?my (?:macros|nutrients|nutrition)(?: (?:today|this week))?")
def nutrition(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Protein, carbohydrate, fat, fibre, calcium and iron of a meal, or of what you logged.

    Say, for example: "how much protein is in 2 chapatis and a bowl of dal".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``f`` a meal to look up, ``log`` a meal to keep.

    Returns:
        tuple[str, dict]: The figures.

    Raises:
        ValueError: When no food is recognised.
    """
    keys = ("kcal", "protein", "carbs", "fat", "fibre", "calcium", "iron")

    def said(t: dict) -> str:
        """The totals in words.

        Args:
            t (dict): The totals.

        Returns:
            str: The line.
        """
        return f"about {t['kcal']:.0f} kcal, {t['protein']:.0f} g protein, {t['carbs']:.0f} g carbohydrate, {t['fat']:.0f} g fat, {t['fibre']:.0f} g fibre, {t['calcium']:.0f} mg calcium and {t['iron']:.1f} mg iron"
    src = m.get("f") or m.get("log")
    if src:
        rows, lost = eaten(src)
        if not rows:
            raise ValueError(f"I have no figures for {src}. I know common foods such as {listed(list(FOODS)[:8])}")
        t = {k: sum(r[k] for r in rows) for k in keys}
        if m.get("log"):
            book("apollo", _PRIVATE).add("nutrition", src, day=date.today().isoformat(), **{k: round(v, 1) for k, v in t.items()})
        return f"{'Logged: ' if m.get('log') else ''}{said(t)[:1].upper() + said(t)[1:]}." + (" I estimated the portions; give grams for better figures." if not all(r["sure"] for r in rows) else "") + (f" I have no figures for {listed(lost)}." if lost else ""), {**t, "unknown": lost}
    days = 7 if "week" in text else 1
    since = (date.today() - timedelta(days=days - 1)).isoformat()
    rows = [r for r in book("apollo", _PRIVATE).all("nutrition") if r["day"] >= since]
    if not rows:
        raise ValueError("Nothing is logged. Say \"log the nutrition of 2 chapatis, a bowl of dal and curd\"")
    n = len({r["day"] for r in rows})
    t = {k: sum(r[k] for r in rows) / n for k in keys}
    return f"{'On average a day' if days > 1 else 'Today'}: {said(t)}. The figures are only as complete as your entries.", t


@SKILLS.add("apollo_sleep_rhythm", r"(?:how regular is|check|analy[sz]e|what about) my sleep(?: (?:rhythm|pattern|regularity|schedule))?", r"(?:do i (?:have|get) enough|how is my) sleep (?:debt|rhythm|regularity)|am i sleeping (?:regularly|enough)")
def sleep_rhythm(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How regular your sleep is, and what is missing.

    Say, for example: "how regular is my sleep".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The reading.

    Raises:
        ValueError: With fewer than five nights.
    """
    from modules.apollo.routine import _day
    rows = [(d, float(r["hours"])) for r in ap.db.get_sleep(28) if (d := _day(r.get("logged_at"))) and r.get("hours")]
    if len(rows) < 5:
        raise ValueError(f"I have only {plural(len(rows), 'night')} of the last four weeks; five are the least I can read anything from")
    h = [x for _, x in rows]
    mean, sd = statistics.mean(h), statistics.stdev(h)
    week, end = [x for d, x in rows if d.weekday() < 5], [x for d, x in rows if d.weekday() >= 5]
    goal = float((ap.db.get_goal("sleep") or {}).get("target_value") or 7.5)
    recent = [x for d, x in rows if (date.today() - d).days < 7]
    debt = sum(max(0, goal - x) for x in recent)
    lines = [f"Over {plural(len(rows), 'night')} you slept {mean:.1f} hours on average, {min(h):.1f} to {max(h):.1f}."]
    lines.append("It varies little." if sd < 0.75 else "It varies by more than an hour from night to night, which is a lot." if sd > 1.2 else "It varies somewhat.")
    if len(week) > 2 and len(end) > 1 and statistics.mean(end) - statistics.mean(week) > 1:
        lines.append(f"At weekends you sleep {statistics.mean(end) - statistics.mean(week):.1f} hours longer, a sign that weekday nights are too short.")
    if recent and debt > 3:
        lines.append(f"In the last 7 days you missed about {debt:.0f} hours against {goal:g} a night.")
    short = sum(x < 6 for x in h)
    if short >= len(h) / 3:
        lines.append(f"{plural(short, 'night')} were under 6 hours. Adults are advised to get at least 7 (American Academy of Sleep Medicine). If you go to bed in time and still can't sleep, or are tired after enough hours, talk to a doctor.")
    lines.append("I know hours, not bed times, so I can't see a late rhythm.")
    return " ".join(lines), {"mean": mean, "sd": sd, "debt": debt, "nights": len(rows)}


@SKILLS.add("apollo_workout_now", r"(?:give|make|suggest|build)(?: me)? (?:a |today's )?(?P<n>\d+)?[ -]?(?:minutes?|min)?\s*(?P<k>home|gym|strength|bodyweight|dumbbell|cardio|mobility)? ?(?:workout|exercise session)(?: for)?(?: today| now)?(?: (?:with|using) (?P<e>.+))?")
def workout_now(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """A session that fits today: what you trained lately, what hurts, how you slept, your equipment and time.

    Say, for example: "give me a 30 minute home workout".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n`` minutes, ``k`` kind, ``e`` equipment.

    Returns:
        tuple[str, dict]: The session.
    """
    from modules.apollo.routine import _day
    from modules.apollo.skills import form, loads
    mins, today = max(10, min(90, int(m.get("n") or 35))), date.today()
    past = ap.db.get_workouts(14)
    f = form(loads(ap.db.get_workouts(84), today))
    sleep = ap.db.get_sleep(2)
    pain = {r["area"].lower() for r in ap.db.get_pain(4) if int(r.get("severity") or 0) >= 4}
    kit = (m.get("e") or "").lower() + " " + (m.get("k") or "").lower()
    why, ease = [], 1.0
    if sleep and float(sleep[0].get("hours") or 8) < 6:
        why.append("you slept under 6 hours")
        ease = 0.7
    if f["ratio"] > 1.4:
        why.append("your last week was much harder than usual")
        ease = 0.6
    moves = {"legs": ["squats", "reverse lunges", "hip bridges"], "push": ["push-ups", "pike push-ups", "chair dips"], "pull": ["rows under a table", "back extensions", "towel rows"], "core": ["plank", "dead bugs", "side plank"]}
    if "dumbbell" in kit:
        moves.update(legs=["goblet squats", "dumbbell deadlifts", "lunges"], push=["dumbbell floor press", "shoulder press", "push-ups"], pull=["one-arm rows", "reverse flies", "curls"])
    if "gym" in kit:
        moves.update(legs=["squats", "Romanian deadlifts", "leg press"], push=["bench press", "overhead press", "dips"], pull=["lat pulldown", "cable rows", "face pulls"])
    avoid = {"legs": r"knee|hip|ankle|leg|hamstring|quad|foot", "push": r"shoulder|chest|wrist|elbow", "pull": r"shoulder|elbow|back", "core": r"back|neck"}
    said = " ".join(f"{w.get('type') or ''} {w.get('notes') or ''}".lower() for w in past if (d := _day(w.get("logged_at"))) and (today - d).days <= 1)
    tired = {k for k, rx in {"legs": r"\brun|leg|squat|cycl|football|hike", "push": r"chest|push|bench|shoulder", "pull": r"back|pull|row|deadlift"}.items() if re.search(rx, said)}
    use = [k for k in ("legs", "push", "pull", "core") if k not in tired and not any(re.search(avoid[k], a) for a in pain)]
    if tired:
        why.append(f"you trained your {listed(sorted({'legs': 'legs', 'push': 'chest and shoulders', 'pull': 'back'}[t] for t in tired))} yesterday or today")
    if pain:
        why.append(f"your {listed(sorted(pain))} hurts")
    if re.search(r"cardio", kit) or not use:
        body = [f"{int((mins - 10) * ease)} min easy walking or cycling, at a pace where you can talk"] if ease < 1 or pain else [f"{max(3, (mins - 12) // 4)} rounds of 2 min brisk and 2 min easy"]
    elif "mobility" in kit:
        body = ["cat-cow, 10", "hip flexor stretch, 45 s a side", "thoracic rotations, 8 a side", "hamstring stretch, 45 s a side", "shoulder circles with a towel, 10"]
    else:
        sets = max(2, round((3 if mins >= 30 else 2) * (0.8 if ease < 1 else 1)))
        room = max(2, int((mins - 8) / (sets * 1.8)))
        i = len(past) % 3
        body = [f"{moves[k][(i + j) % 3]}, {sets} × {('30 s' if k == 'core' else '10 to 12' if ease == 1 else '8, easy')}" for j in range(3) for k in use][:room]
    return f"{mins} minutes{', lighter than usual' if ease < 1 else ''}" + (f", because {listed(why)}" if why else "") + ":\n- 5 min warm-up\n" + "\n".join(f"- {b}" for b in body) + "\n- 3 min slow breathing and stretching\nLeave two repetitions in reserve, rest about 75 s between sets, and stop at sharp pain, dizziness or pressure in the chest.", {"minutes": mins, "moves": body, "ease": ease}


@SKILLS.add("apollo_movement", r"remind me to (?:move|stand up|stretch|take breaks)(?: every (?P<n>\d+) min(?:utes)?)?(?: (?:while|when) i(?:'m| am)? work(?:ing)?)?", r"stop (?:the )?(?:movement|stretch|stand[- ]up) reminders", r"(?:check|how is|help me with) my (?:desk|posture|ergonomics|workplace)(?: set-?up)?")
def movement(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Reminders to get up, and a check of your desk.

    Say, for example: "remind me to move every 45 minutes".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n``, minutes.

    Returns:
        tuple[str, dict]: A confirmation or the check list.
    """
    if re.search(r"desk|posture|ergonomic|workplace", text, re.I):
        return ("Your desk, from the floor up:\n- Feet flat, knees about level with your hips. If the chair is too high for that, put something under your feet.\n- Lower back touching the backrest.\n- Elbows close to the body at about 90 to 120 degrees, wrists straight.\n- Top of the screen at or just below eye level, an arm's length away. A laptop used for hours needs a stand and its own keyboard.\n"
                "- Screen at right angles to the window.\n- Every 20 minutes look at something 6 m away for 20 seconds; every 30 to 60 minutes stand up.\nPain that lasts more than two weeks, numbness or tingling is a reason to see a doctor or physiotherapist."), {}
    if re.match(r"\s*(?:please )?stop", text, re.I):
        ap.db.set_state("movement_every", "0")
        return "No more reminders to move.", {}
    n = max(15, min(180, int(m.get("n") or 45)))
    ap.db.set_state("movement_every", str(n))
    ap.db.set_state("movement_last", datetime.now().isoformat())
    return f"I'll remind you every {n} minutes to get up, between 9:00 and 21:00 while you are at the computer.", {"every": n}


def nudge(ap: Any, now: Optional[datetime] = None, idle: Optional[float] = None) -> str:
    """What to remind you of now: getting up, or a medicine.

    Args:
        ap (Any): Apollo.
        now (Optional[datetime]): The time. Optional.
        idle (Optional[float]): Seconds since you last used the computer, if known. Optional.

    Returns:
        str: The reminder, or nothing.
    """
    now, out = now or datetime.now(), []
    n = int(ap.db.get_state("movement_every") or 0)
    if n and 9 <= now.hour < 21:
        last = datetime.fromisoformat(ap.db.get_state("movement_last") or now.isoformat())
        if idle is not None and idle > 300:                                        # away from the desk already
            ap.db.set_state("movement_last", now.isoformat())
        elif now - last >= timedelta(minutes=n):
            ap.db.set_state("movement_last", now.isoformat())
            out.append("Time to get up for a minute or two.")
    today, f = now.date().isoformat(), file_()
    done = {(d["name"].lower(), d["at"]) for d in f.all("dose") if d["day"] == today}
    for r in f.all("medicine"):
        if not r.get("on", True):
            continue
        for t in r["times"]:
            due = datetime.combine(now.date(), datetime.strptime(t, "%H:%M").time())
            key = f"{today} {t}"
            if timedelta(0) <= now - due < timedelta(hours=2) and (r["name"].lower(), t) not in done and r.get("told") != key:
                f.change(r["id"], told=key)
                out.append(f"It's time for {r['name']} ({r['dose']}). Say \"I took my {r['name']}\" afterwards.")
        left = days_left(r)
        if left is not None and left <= 5 and r.get("low") != today:
            f.change(r["id"], low=today)
            out.append(f"{r['name']} is enough for {plural(left, 'more day')}. Time for a refill.")
    if now.hour >= 9 and ap.db.get_state("body_watch") != today:                        # once a day: is something coming, is something due?
        ap.db.set_state("body_watch", today)
        from modules.apollo.vital_skills import watch
        out += watch(ap, now.date())
    return " ".join(out)


# -- the medical file ---------------------------------------------------------------------------------------------------------
@SKILLS.add("apollo_record_add", r"(?:add|save|note|record) (?:to |in )?my (?:medical|health) (?:record|file|history)\s*:?\s*(?P<w>.+)", r"(?:add|record|note) (?:an? |my )?(?P<k>allergy|vaccination|operation|surgery|diagnosis|condition)\s*(?:to|for|:)?\s*(?P<w2>.+)")
def record_add(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Add to your medical file.

    Say, for example: "add allergy: penicillin".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` and ``k``.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    w = m.get("w") or m.get("w2") or ""
    k = (m.get("k") or next((x for x in ("allergy", "vaccination", "operation", "surgery", "diagnosis") if x[:6] in w.lower()), "note")).lower()
    n = file_().add("record", w, sort="operation" if k == "surgery" else k, day=date.today().isoformat())
    return f"It's in your medical file as {'an' if k[0] in 'ao' else 'a'} {k}.", {"number": n}


@SKILLS.add("apollo_records", r"(?:show|open|read|print|what(?:'s| is) in)(?: me)? my (?:medical|health) (?:records?|file|history)")
def records(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your medical file, as you would hand it to a doctor.

    Say, for example: "show my medical file".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: When it is empty.
    """
    f = file_()
    rows, meds, labs = f.all("record"), [r for r in f.all("medicine") if r.get("on", True)], f.all("lab")
    if not rows and not meds and not labs:
        raise ValueError("Your medical file is empty. Add with \"add allergy: penicillin\", \"add lab result HbA1c 5.6 %\" or \"I take metformin 500 mg at 8:00 and 20:00\"")
    out = []
    for k, head in (("allergy", "ALLERGIES"), ("diagnosis", "Diagnoses"), ("condition", "Conditions"), ("operation", "Operations"), ("vaccination", "Vaccinations"), ("note", "Notes")):
        if part := [r for r in rows if r["sort"] == k]:
            out.append(f"{head}: " + "; ".join(f"{r['name']} (noted {r['day']})" for r in part))
    if meds:
        out.append("Medicines: " + "; ".join(f"{r['name']} {r['dose']} at {', '.join(r['times'])}" for r in meds))
    last = {r["name"].lower(): r for r in labs}
    if last:
        out.append("Latest lab values: " + "; ".join(f"{r['name']} {r['value']:g} {r['unit']} ({r['day']})" for r in last.values()))
    return "\n".join(out), {"records": len(rows), "medicines": len(meds), "labs": len(last)}


@SKILLS.add("apollo_record_delete", r"(?:delete|remove|erase|clear) (?P<w>.+?) (?:from|in) my (?:medical|health) (?:records?|file|history)", r"(?:delete|erase|clear) (?:all )?my (?P<all>medical|health) (?:records?|file|history)", r"(?:delete|remove) my (?P<lab>.+?) (?:lab )?(?:results|values)")
def record_delete(ap: Any, text: str, m: dict) -> Any:
    """Delete an entry of your medical file, or all of it, for good and after a yes.

    Say, for example: "delete penicillin from my medical file".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w`` an entry, ``all`` everything, ``lab`` one lab value.

    Returns:
        Any: A question, or what was deleted.

    Raises:
        ValueError: When nothing fits.
    """
    f, kinds = file_(), ("lab",) if m.get("lab") else _PRIVATE
    want = "" if m.get("all") else (m.get("lab") or m.get("w") or "").lower().strip()
    rows = [(k, r) for k in kinds for r in f.all(k) if not want or r["name"].lower() in want or want in r["name"].lower()]
    if not rows:
        raise ValueError("Your medical file is empty" if m.get("all") else f"There is no {want} in your medical file")
    if not m.get("sure"):
        names = listed(list(dict.fromkeys(r["name"] for _, r in rows))[:8])
        return confirm("apollo_record_delete", {k: v for k, v in m.items() if k in ("w", "all", "lab")}, f"That deletes {plural(len(rows), 'entry', 'entries')} for good: {names}. Backups made before still hold them.", "delete from the medical file")
    for _, r in rows:
        f.drop(r["id"])
    return f"{plural(len(rows), 'entry is', 'entries are')} deleted.", {"deleted": len(rows)}


@SKILLS.add("apollo_lab_add", r"(?:add|log|save|note|record) (?:a |my )?(?:lab|blood|test) (?:result|value|test)s?\s*:?\s*(?P<n>[A-Za-z][\w \-+/]*?)\s*(?:is|was|=|:)?\s*(?P<v>\d+(?:\.\d+)?)\s*(?P<u>[^\d\s,()][^\s,()]*)?(?:\s*\(?(?:normal|reference|range|ref)\.?:?\s*(?P<lo>\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(?P<hi>\d+(?:\.\d+)?)\)?)?(?: (?:on|from) (?P<d>.+))?")
def lab_add(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a lab value with the range printed on the report.

    Say, for example: "add lab result HbA1c 5.6 %".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n``, ``v``, ``u``, ``lo``, ``hi`` and ``d``.

    Returns:
        tuple[str, dict]: A confirmation.
    """
    f, day = file_(), date.today()
    if m.get("d"):
        from core.dates import resolve_day
        day = resolve_day(m["d"], day) or day
    have = f.all("lab", m["n"])
    lo, hi, unit = (float(m["lo"]) if m.get("lo") else have[-1]["lo"] if have else None), (float(m["hi"]) if m.get("hi") else have[-1]["hi"] if have else None), m.get("u") or (have[-1]["unit"] if have else "")
    if have and unit.lower() != have[-1]["unit"].lower():
        raise ValueError(f"Your earlier {m['n']} is in {have[-1]['unit'] or 'no unit'}, this one in {unit}. Give both in the same unit, or they can't be compared")
    v = float(m["v"])
    f.add("lab", m["n"], value=v, unit=unit, lo=lo, hi=hi, day=day.isoformat())
    where = "" if lo is None or hi is None else " It is within the range on the report." if lo <= v <= hi else f" It is {'above' if v > hi else 'below'} the range on the report ({lo:g} to {hi:g}); ask your doctor what that means for you."
    return f"Saved: {m['n']} {v:g} {unit}.{where}" + (" Add the range from the report, like \"normal 4 to 5.6\", and I can say whether it lies within." if lo is None else ""), {"value": v}


@SKILLS.add("apollo_lab_trend", r"(?:show|how is|how has|what about|trend of)(?: me)? (?:the trend of )?my (?!lab |blood (?:test|results?|values?)|test )(?P<n>.+?) (?:trend|results|values|levels?|changed|developing|over time)(?: over time)?", r"(?:show|list) my (?:lab|blood|test) (?:results|values|tests)(?P<all>)")
def lab_trend(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """How lab values changed.

    Say, for example: "show my lab results".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n``, one value; every value without it.

    Returns:
        tuple[str, dict]: The course.

    Raises:
        ValueError: When none is saved.
    """
    rows = file_().all("lab")
    if m.get("n"):
        w = m["n"].lower()
        rows = [r for r in rows if w in r["name"].lower() or r["name"].lower() in w]
    if not rows:
        raise ValueError(f"I have no lab values{' for ' + m['n'] if m.get('n') else ''}. Add one with \"add lab result HbA1c 5.6 % (normal 4 to 5.6)\"")
    out = []
    for name in dict.fromkeys(r["name"].lower() for r in rows):
        v = sorted((r for r in rows if r["name"].lower() == name), key=lambda r: r["day"])
        a, b = v[0], v[-1]
        head = f"- {b['name']}: " + " → ".join(f"{r['value']:g} ({r['day']})" for r in v[-6:]) + f" {b['unit']}"
        if len(v) > 1 and a["value"]:
            d = (b["value"] - a["value"]) / a["value"]
            head += f", {'up' if d > 0 else 'down'} {abs(d):.0%}" if abs(d) >= 0.05 else ", about the same"
        if b["lo"] is not None and b["hi"] is not None:
            head += "; within the range" if b["lo"] <= b["value"] <= b["hi"] else f"; {'above' if b['value'] > b['hi'] else 'below'} the range {b['lo']:g} to {b['hi']:g}"
        out.append(head)
    return "\n".join(out) + "\nSmall changes between tests are normal, and laboratories differ. What a value means for you is a question for your doctor.", {"values": rows}


def days_left(r: dict) -> Optional[int]:
    """For how many days a medicine is enough.

    Args:
        r (dict): The medicine.

    Returns:
        Optional[int]: Days; None without a stock or times.
    """
    return None if r.get("stock") is None or not r["times"] else int(r["stock"] // (len(r["times"]) * (r.get("each") or 1)))


@SKILLS.add("apollo_medicine_add", r"i (?:take|am taking|have to take|was prescribed) (?P<n>[A-Za-z][\w\- ]*?) (?P<d>\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|iu|units?|drops?|tablets?|puffs?)(?: \([^)]*\))?) (?:at|every day at|daily at) (?P<t>[\d:apm., and]+?)(?:,? (?:and )?(?:i )?have (?P<s>\d+)(?: left| tablets?(?: left)?| pills?(?: left)?)?)?", r"i (?:bought|got|refilled) (?P<s2>\d+) (?:more )?(?:tablets?|pills?|capsules?|doses?) (?:of )?(?P<n2>.+)", r"i (?:stopped|no longer) (?:taking|take) (?P<n3>.+)")
def medicine_add(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep a medicine with its times and stock, as prescribed to you.

    Say, for example: "i take metformin 500 mg at 8:00 and 20:00".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): The parts of it.

    Returns:
        tuple[str, dict]: A confirmation.

    Raises:
        ValueError: When a time can't be read or the medicine isn't known.
    """
    f = file_()
    if m.get("n2") or m.get("n3"):
        r = f.one("medicine", re.sub(r"^my ", "", m.get("n2") or m["n3"]))
        if r is None:
            raise ValueError(f"I have no medicine called {m.get('n2') or m['n3']}")
        if m.get("n3"):
            f.change(r["id"], on=False)
            return f"No more reminders for {r['name']}. If you stopped by yourself, tell your doctor; some medicines must be reduced slowly.", {}
        f.change(r["id"], stock=(r.get("stock") or 0) + int(m["s2"]))
        return f"You now have {(r.get('stock') or 0) + int(m['s2']):g} of {r['name']}.", {}
    times = []
    for h, mi, ap_ in re.findall(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", m["t"]):
        k = int(h) % 12 + (12 if ap_ == "pm" else 0) if ap_ else int(h)
        if k > 23 or int(mi or 0) > 59:
            raise ValueError("I can't read those times. Write them like 8:00 and 20:00")
        times.append(f"{k:02d}:{int(mi or 0):02d}")
    each = float(x[1]) if (x := re.match(r"(\d+(?:\.\d+)?)\s*(?:tablets?|puffs?|drops?|units?)", m["d"])) else 1.0
    f.put("medicine", m["n"], dose=m["d"], times=sorted(set(times)), each=each, stock=int(m["s"]) if m.get("s") else None, on=True, since=date.today().isoformat())
    allergy = [r["name"] for r in f.all("record") if r["sort"] == "allergy" and any(w in m["n"].lower() for w in re.findall(r"[a-z]{4,}", r["name"].lower()))]
    return (f"WAIT: your file says you are allergic to {listed(allergy)}. Ask your doctor or pharmacist before you take it. " if allergy else "") + f"I'll remind you of {m['n']} {m['d']} at {listed(sorted(set(times)))}." + ("" if m.get("s") else f" Say \"I bought 30 tablets of {m['n']}\" and I'll also tell you when it runs low.") + " I keep to what you tell me; I don't check doses or whether medicines go together, so ask your pharmacist about that.", {"times": times}


@SKILLS.add("apollo_medicine_taken", r"i (?:took|have taken|just took|'ve taken) my (?P<n>.+)", r"(?:did i take|have i taken) my (?P<q>.+?)(?: today)?", r"how (?:regularly|often) do i take my (?:medicines?|medication|tablets|pills)|(?:show |what are )?my (?:medicines|medication|medication schedule)(?P<all>)")
def medicine_taken(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """Note a dose, or say what was taken and how regularly.

    Say, for example: "i took my metformin".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``n`` or ``q``.

    Returns:
        tuple[str, dict]: The answer.

    Raises:
        ValueError: When there is no such medicine.
    """
    f, now = file_(), datetime.now()
    today, meds = now.date().isoformat(), [r for r in f.all("medicine") if r.get("on", True)]
    if not meds:
        raise ValueError("No medicine is saved. Say \"I take metformin 500 mg at 8:00 and 20:00\"")
    if not (m.get("n") or m.get("q")):
        out = []
        for r in meds:
            days = min(30, max(1, (now.date() - date.fromisoformat(r["since"])).days + 1))
            first = (now.date() - timedelta(days=days - 1)).isoformat()
            took = [d for d in f.all("dose", r["name"]) if d["day"] >= first]
            due = max(1, days * len(r["times"]) - sum(t > f"{now:%H:%M}" for t in r["times"]))
            left = days_left(r)
            out.append(f"- {r['name']} {r['dose']} at {listed(r['times'])}: {min(1, len(took) / due):.0%} taken in {plural(days, 'day')}" + (f"; enough for {plural(left, 'day')}" if left is not None else ""))
        return "\n".join(out), {"medicines": meds}
    w = re.sub(r"\s*(?:tablet|pill|medicine|dose)s?$", "", m.get("n") or m["q"], flags=re.I)
    hit = [r for r in meds if w.lower() in r["name"].lower() or r["name"].lower() in w.lower()] or (meds if re.fullmatch(r"(?:medicines?|medication|tablets?|pills?)?", (m.get("n") or m["q"]).lower()) else [])
    if not hit:
        raise ValueError(f"I have no medicine called {w}. I know {listed([r['name'] for r in meds])}")
    said = []
    for r in hit:
        took = [d for d in f.all("dose", r["name"]) if d["day"] == today]
        if m.get("q"):
            said.append(f"{r['name']}: " + (f"yes, noted at {listed([d['clock'] for d in took])}" if took else "nothing noted today") + (f", {len(r['times']) - len(took)} still to come" if took and len(took) < len(r["times"]) else ""))
            continue
        open_ = [t for t in r["times"] if t not in {d["at"] for d in took}]
        if not open_:
            said.append(f"All of today's {r['name']} were already noted, the last at {took[-1]['clock']}. I noted nothing more. If you did take an extra one, ask a doctor, a pharmacist or a poison information service what to do")
            continue
        at = min(open_, key=lambda t: abs((datetime.combine(now.date(), datetime.strptime(t, "%H:%M").time()) - now).total_seconds()))
        f.add("dose", r["name"], day=today, at=at, clock=f"{now:%H:%M}")
        if r.get("stock") is not None:
            f.change(r["id"], stock=max(0, r["stock"] - (r.get("each") or 1)))
        left = days_left({**r, "stock": max(0, r["stock"] - (r.get("each") or 1)) if r.get("stock") is not None else None})
        said.append(f"Noted: {r['name']} at {now:%H:%M}" + (f". Only enough for {plural(left, 'more day')}" if left is not None and left <= 5 else ""))
    return ". ".join(said) + ".", {}


@SKILLS.add("apollo_visit_prep", r"(?:prepare|help me prepare|get me ready)(?: me)? for (?:my |a |the )?(?:doctor'?s?|dentist|hospital|clinic|medical)(?: (?:visit|appointment|check-?up))?(?: (?:about|for|because of) (?P<w>.+))?")
def visit_prep(ap: Any, text: str, m: dict) -> tuple[str, dict]:
    """One page to take along: what is wrong, what changed, medicines, allergies and questions.

    Say, for example: "prepare me for my doctor appointment".

    Args:
        ap (Any): Apollo.
        text (str): The request.
        m (dict): ``w``, the reason.

    Returns:
        tuple[str, dict]: The page.
    """
    f, out = file_(), []
    if m.get("w"):
        out.append(f"Reason: {m['w']}. Write down when it started, how often it comes, what makes it better or worse, and how bad it is from 0 to 10.")
    pain = ap.db.get_pain(30)
    if pain:
        by: dict[str, list[int]] = {}
        for r in pain:
            by.setdefault(r["area"], []).append(int(r["severity"]))
        out.append("Pain in the last 30 days: " + "; ".join(f"{k} {plural(len(v), 'time')}, up to {max(v)} of 10" for k, v in by.items()))
    s, w = ap.db.avg_sleep(30), ap.db.get_weight(180)
    if s:
        out.append(f"Sleep: {s:.1f} hours a night on average")
    if len(w) > 1:
        a, b = sorted((r["logged_at"], float(r["weight_kg"])) for r in w)[0], sorted((r["logged_at"], float(r["weight_kg"])) for r in w)[-1]
        if abs(b[1] - a[1]) >= 2:
            out.append(f"Weight: {a[1]:g} to {b[1]:g} kg since {a[0][:10]}")
    try:
        out.append(records(ap, text, {})[0])
    except ValueError:
        out.append("Take along: a list of your medicines and allergies")
    out.append("Questions: What do you think it is, and what else could it be? Which tests do I need, and what will they change? What can I do myself? Which side effects should I watch for? When should I come back, and what would be an emergency?")
    return "\n".join(f"- {x}" for x in "\n".join(out).split("\n")) + "\nChest pain, trouble breathing, sudden weakness or confusion can't wait for an appointment: call 112.", {}
