"""
modules/hestia/joint_skills.py

Everyday jobs that need several modules: a study week, colliding deadlines, a receipt, a trip and a week of meals.

Each only looks, through the modules' named questions, and never asks for more than it needs. What would change something becomes a plan
that waits for "approve plan". What it couldn't look at is said, so that a gap isn't taken for good news. Titles that others may see in a
calendar name the task, never a reason from your health or money.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from core.dates import future_day
from core.request_origin import is_guest, is_shared
from core.skills import Skills, listed, number, plural

SKILLS = Skills("hestia")
_SESSION, _LEAST, _REST = 90, 45, 15                          # minutes: a study session, the shortest useful one, and the pause after it
_WEAK = 0.6                                                   # below this a topic you already tried comes back in the same week


def _mine() -> None:
    """Keep these answers to yourself.

    Raises:
        ValueError: When a guest asks, or a speaker that everyone in the room hears.
    """
    if is_guest() or is_shared():
        raise ValueError("That is private, so I only answer it on your own devices")


def _offer(core: Any, title: str, steps: list) -> str:
    """Put changes into a plan that waits for you.

    Args:
        core (Any): Hestia's core module.
        title (str): What it is for.
        steps (list): The plan's steps.

    Returns:
        str: What to say about it.
    """
    if not steps:
        return ""
    number_ = core.actions.propose(title, steps)
    if not number_:
        return "\nI couldn't save this as a plan, so nothing is waiting for you."
    return f"\nNothing is changed yet. To {title[:1].lower() + title[1:]}, say \"approve plan {number_[:4]}\"."


def _span(slot: dict) -> tuple[datetime, datetime]:
    """A free stretch as times, beginning at a full quarter of an hour.

    Args:
        slot (dict): ``start`` and ``end``.

    Returns:
        tuple[datetime, datetime]: They.
    """
    at = datetime.fromisoformat(slot["start"])
    late = timedelta(minutes=at.minute % 15, seconds=at.second, microseconds=at.microsecond)
    return at + (timedelta(minutes=15) - late if late else late), datetime.fromisoformat(slot["end"])


def _calendar(core: Any, days: int) -> tuple[list, str]:
    """The events of your online calendar.

    Args:
        core (Any): Hestia's core module.
        days (int): How many days ahead, up to 14.

    Returns:
        tuple[list, str]: The events, and a warning when they couldn't be read.
    """
    rows = core.queries.ask("hermes", "upcoming_events", {"days": max(1, min(14, days))}, default=None)
    return rows or [], "" if rows is not None else "I couldn't read your online calendar, so check it for clashes."


def place(topics: list, slots: list, minutes: int, a_day: int = 2) -> tuple[list, int]:
    """Put study sessions into free time. Topics you are weak in come first and come back two days later; no session overlaps another.

    Args:
        topics (list): ``name``, ``mastery``, ``tried`` and ``needs``.
        slots (list): Free stretches in order.
        minutes (int): How much to study in all.
        a_day (int): Sessions on one day at most. Defaults to ``2``.

    Returns:
        tuple[list, int]: Sessions with ``topic``, ``start`` and ``end``, and the minutes that didn't fit.
    """
    known = {t["name"].lower() for t in topics if t["mastery"] >= _WEAK}
    order, left = [], sorted(topics, key=lambda t: (not t["tried"] or t["mastery"] >= _WEAK, t["mastery"] if t["tried"] else 0))
    while left:                                                 # what builds on something comes after it
        done = known | {t["name"].lower() for t in order}
        t = next((t for t in left if all(any(n.lower() in d or d in n.lower() for d in done) for n in t["needs"])), left[0])
        left.remove(t)
        order.append(t)
    again: list[tuple[date, dict]] = []                         # (not before this day, topic)
    out: list[dict] = []
    todo, count = list(order), {}
    for slot in slots:
        at, end = _span(slot)
        while minutes > 0 and count.get(at.date(), 0) < a_day:
            length = min(_SESSION, minutes if minutes >= _LEAST else _LEAST, int((end - at).total_seconds() // 60))
            if length < _LEAST:
                break
            back = next((x for x in again if x[0] <= at.date()), None)
            t = back[1] if back else todo.pop(0) if todo else None
            if t is None:                                       # all topics had their turn: the weakest again, but not the one just done
                rest = [x for x in sorted(topics, key=lambda x: x["mastery"]) if not out or x["name"] != out[-1]["topic"]] or topics
                t = rest[len(out) % len(rest)]
            if back:
                again.remove(back)
            elif t["tried"] and t["mastery"] < _WEAK and not any(o["topic"] == t["name"] for o in out):
                again.append((at.date() + timedelta(days=2), t))
            out.append({"topic": t["name"], "start": at, "end": at + timedelta(minutes=length)})
            count[at.date()] = count.get(at.date(), 0) + 1
            minutes -= length
            at += timedelta(minutes=length + _REST)
    return out, max(0, minutes)


@SKILLS.add("joint_study", r"plan (?:my|a) study week(?: for (?:my )?(?P<s>[\w .&-]+?))?(?:,? (?:with|of) (?P<h>\d{1,2}) hours?)?",
            r"plan (?P<h2>\d{1,2}) hours? of study(?:ing)?(?: (?:for|of) (?:my )?(?P<s2>[\w .&-]+?))?(?: this week)?")
def study(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Fit a week of study into your free time, weak topics first and repeated.

    Say, for example: "plan my study week for gate with 10 hours".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``s`` the subject and ``h`` the hours (10 when not said).

    Returns:
        tuple[str, dict]: The sessions, offered as a plan.

    Raises:
        ValueError: Without a syllabus or free time.
    """
    _mine()
    subject = (m.get("s") or m.get("s2") or "").strip()
    hours = max(1, min(40, int(m.get("h") or m.get("h2") or 10)))
    got = core.queries.ask("mnemosyne", "study_topics", {"subject": subject}, default=None)
    if not got:
        raise ValueError((f"I have no syllabus for {subject}" if subject else "I have no syllabus") + ". Tell me the topics first: \"syllabus for thermodynamics: first law; second law; entropy\"")
    slots = core.queries.ask("chronos", "free_slots", {"days": 7, "window": [8, 22], "min_minutes": _LEAST}, default=None)
    if not slots:
        raise ValueError("Your calendar isn't available" if slots is None else "There is no free stretch of 45 minutes in the next 7 days")
    plan, short = place(got["topics"], slots, hours * 60)
    _, warn = _calendar(core, 7)
    lines, last = [], None
    for x in plan:
        head = f"{x['start']:%A %d %b}"
        lines.append(("" if head == last else f"{head}\n") + f"- {x['start']:%H:%M} to {x['end']:%H:%M}: {x['topic']}")
        last = head
    steps = [{"intent": "chronos_block_time", "args": {"start": x["start"].isoformat(), "end": x["end"].isoformat(), "title": f"Study: {x['topic']}", "raw_query": f"study {x['topic']}"}, "label": f"block {x['start']:%a %H:%M} for {x['topic']}"} for x in plan]
    weak = [t["name"] for t in got["topics"] if t["tried"] and t["mastery"] < _WEAK]
    say = f"{sum((x['end'] - x['start']).seconds for x in plan) / 3600:g} hours for {got['subject']}:\n" + "\n".join(lines)
    say += f"\nYou are least sure of {listed(weak[:4])}, so {'it comes' if len(weak) == 1 else 'they come'} first and again later." if weak else ""
    say += f"\n{short / 60:.1f} hours didn't fit into your free time, with at most two sessions a day." if short else ""
    say += f"\n{warn}" if warn else ""
    title = f"Block {plural(len(steps), 'study session')}"
    groups = [steps[i:i + 20] for i in range(0, len(steps), 20)]                # a plan holds 20 steps
    return say + "".join(_offer(core, title if len(groups) == 1 else f"{title}, part {i}", g) for i, g in enumerate(groups, 1)), {"sessions": [{**x, "start": x["start"].isoformat(), "end": x["end"].isoformat()} for x in plan], "short_minutes": short}


def _needs(text: str, today: date) -> list[dict]:
    """The work you name with its hours and day.

    Args:
        text (str): Such as "thesis 6 hours by friday; assignment 2 hours by tomorrow".
        today (date): The day that counts as today.

    Returns:
        list[dict]: ``name``, ``minutes`` and ``due``.

    Raises:
        ValueError: When a day can't be read.
    """
    out = []
    for part in re.split(r"\s*;\s*|\s*,\s*(?:and\s+)?|\s+and\s+(?=[^;,]*\bhours?\b)", text):
        x = re.fullmatch(r"(?:the |my )?(.+?) (?:needs |takes )?(\d+(?:\.\d+)?) ?(?:hours?|hrs?|h) (?:by|before|due|until) (.+)", part.strip(" ."), re.I)
        if not x:
            continue
        word = x[3].strip().lower()
        due = today if word in ("today", "tonight") else today + timedelta(days=1) if word == "tomorrow" else future_day(word, today)
        if due is None:
            raise ValueError(f"I can't tell which day \"{x[3]}\" is")
        out.append({"name": x[1].strip(), "minutes": int(float(x[2]) * 60), "due": due})
    return out


def fit(work: list, slots: list, whole: bool = True) -> tuple[list, list]:
    """Do the most urgent first and see what doesn't fit before its day ends.

    Args:
        work (list): ``name``, ``minutes`` and ``due``.
        slots (list): Free stretches in order.
        whole (bool): Whether the day it is due may be used itself. Defaults to ``True``.

    Returns:
        tuple[list, list]: Pieces with ``name``, ``start`` and ``end``, and what is short with ``name`` and ``minutes``.
    """
    free, out, short = [list(_span(s)) for s in slots], [], []
    for w in sorted(work, key=lambda w: w["due"]):
        need = w["minutes"]
        for s in free:
            if need <= 0 or s[0].date() > w["due"] or not whole and s[0].date() == w["due"]:
                break
            take = min(need, int((s[1] - s[0]).total_seconds() // 60))
            if take < min(15, need):
                continue
            out.append({"name": w["name"], "start": s[0], "end": s[0] + timedelta(minutes=take)})
            s[0] += timedelta(minutes=take)
            need -= take
        if need > 0:
            short.append({"name": w["name"], "minutes": need, "due": w["due"]})
    return sorted(out, key=lambda x: x["start"]), short


@SKILLS.add("joint_deadlines", r"(?:sort out|reconcile|untangle|line up) (?:my |tomorrow'?s? |this week'?s? |all my )*(?:competing |colliding )?deadlines?(?: (?:for |of )?(?P<w>tomorrow|this week|next week))?(?:\s*:\s*(?P<l>.+))?",
            r"what (?:collides|clashes) (?:this week|tomorrow|next week)")
def deadlines(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Everything that is due, next to the time you have. With hours for each task it says what fits. It moves no appointment.

    Say, for example: "sort out my deadlines: thesis 6 hours by friday; assignment 2 hours by tomorrow".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``w`` the time, ``l`` your tasks with hours.

    Returns:
        tuple[str, dict]: What is due and what fits, with the work blocks as an offer.
    """
    _mine()
    today = date.today()
    work = _needs(m.get("l") or "", today)
    if m.get("l") and not work:
        raise ValueError("Give each task with its hours and day, such as \"thesis 6 hours by friday; assignment 2 hours by tomorrow\"")
    days = 2 if re.search(r"\btomorrow", text, re.I) else 14 if re.search(r"\bnext week", text, re.I) else 7
    days = max([days] + [min(31, (w["due"] - today).days + 1) for w in work])
    until, rows, blind = today + timedelta(days=days), [], []
    for module, name, what in (("artemis", "active_goals", "goals"), ("chronos", "coming_reminders", "reminders"), ("pluto", "bills_due", "bills")):
        got = core.queries.ask(module, name, {"days": days}, default=None)
        if got is None:
            blind.append(what)
            continue
        for r in got:
            when = str(r.get("due_date") or r.get("due") or "")[:16]
            if when and today.isoformat() <= when[:10] <= until.isoformat():
                rows.append((when[:10], when[11:16], f"{r.get('name') or r.get('text')}" + (f", {float(r['progress']):.0%} done" if "progress" in r else "") + (" (bill)" if what == "bills" else "")))
    events, warn = _calendar(core, days)
    for e in events:
        when = str(e.get("start") or "")
        if when[:10] and when[:10] <= until.isoformat():
            rows.append((when[:10], when[11:16], f"{e.get('title') or 'an appointment'} (calendar)"))
    slots = core.queries.ask("chronos", "free_slots", {"days": days, "window": [8, 22], "min_minutes": 30}, default=None)
    lines, by_day = [], {}
    for d, t, what in sorted(rows):
        by_day.setdefault(d, []).append(f"{t + ' ' if t else ''}{what}")
    for d, xs in by_day.items():
        lines.append(f"{date.fromisoformat(d):%A %d %b}" + (f" ({plural(len(xs), 'thing')} at once)" if len(xs) > 2 else "") + "\n" + "\n".join(f"- {x}" for x in xs))
    say = "\n".join(lines) or "I know of nothing that is due in that time."
    steps, short = [], []
    if slots is None:
        say += "\nI can't see your free time, so I can't say what fits."
    elif work:
        plan, short = fit(work, slots)
        say += "\nWhat fits:\n" + "\n".join(f"- {x['start']:%a %H:%M} to {x['end']:%H:%M}: {x['name']}" for x in plan)
        for x in short:
            say += f"\n{x['name']} is {x['minutes'] / 60:g} hours short before {x['due']:%A} ends. Give it more time, or drop or move something."
        steps = [{"intent": "chronos_block_time", "args": {"start": x["start"].isoformat(), "end": x["end"].isoformat(), "title": x["name"][:1].upper() + x["name"][1:], "raw_query": x["name"]}, "label": f"block {x['start']:%a %H:%M} for {x['name']}"} for x in plan][:20]
    else:
        say += f"\nYou have {sum(s['minutes'] for s in slots) / 60:.0f} free hours between 8:00 and 22:00 until {until:%A}. Tell me the hours each task needs and I'll say what fits: \"sort out my deadlines: thesis 6 hours by friday\"."
    say += (f"\nI couldn't look at your {listed(blind)}." if blind else "") + (f"\n{warn}" if warn else "") + "\nI moved no appointment."
    return say + _offer(core, f"Block time for {plural(len(work), 'task')}", steps), {"due": rows, "short": [{**x, "due": x["due"].isoformat()} for x in short]}


@SKILLS.add("joint_receipt", r"(?:turn|make|convert) (?:this |the |my )?receipt (?P<f>.+?) into an expense", r"(?:add|log|save) (?:an |the )?expense from (?:the |this |my )?receipt (?P<f2>.+)")
def receipt(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Read a receipt, show what it says, and log it once you agree. The same receipt isn't logged twice.

    Say, for example: "turn the receipt C:/photos/bill.jpg into an expense".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``f``, the picture.

    Returns:
        tuple[str, dict]: What was read, and the entry as an offer.

    Raises:
        ValueError: When the picture can't be found or read.
    """
    from core.local_files import need
    _mine()
    path = need(m.get("f") or m.get("f2") or text, (".jpg", ".jpeg", ".png", ".webp", ".heic", ".tiff", ".bmp"), "picture")
    seen = core.queries.ask("iris", "image_text", {"path": str(path)}, default=None)
    words = (seen or {}).get("text", "")
    if not words.strip():
        raise ValueError("I can't read any text in that picture. Tell me the amount instead: \"log 450 rupees for lunch\"")
    got = core.queries.ask("pluto", "receipt_look", {"text": words}, default=None)
    if got is None:
        raise ValueError("Pluto isn't available, so I can't log expenses")
    if got["amount"] is None:
        raise ValueError(f"I read a receipt from {got['merchant']} but no total. Tell me the amount instead")
    say = f"{got['merchant']}, ₹{got['amount']:,.2f}" + (f", {got['date']}" if got["date"] else ", without a date I can read") + "."
    if got["duplicate"]:
        return say + " That is already in your expenses, so I offer nothing.", {**got, "status": "already_done"}
    if not got["sure"]:
        return say + f" I'm not sure that this is the total. If it is, say \"log {got['amount']:g} rupees for {got['merchant']}\".", {**got, "status": "needs_input"}
    return say + " Compare the amount with the paper: photos are easily misread." + _offer(core, "Log this expense", [{"intent": "pluto_log_receipt", "args": {"receipt_text": words, "image_path": str(path)}, "label": f"log ₹{got['amount']:g} for {got['merchant']}"}]), got


def _dates(a: str, b: str, today: date) -> tuple[date, date]:
    """The first and last day of a trip.

    Args:
        a (str): Such as "3" or "3 January".
        b (str): Such as "8 January".
        today (date): The day that counts as today.

    Returns:
        tuple[date, date]: They.

    Raises:
        ValueError: When they can't be read or are in the wrong order.
    """
    last = future_day(b, today)
    if last is None:
        raise ValueError(f"I can't tell which day \"{b}\" is")
    if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", a.strip()):
        d = int(re.sub(r"\D", "", a))
        try:
            first = last.replace(day=d) if d <= last.day else (last.replace(day=1) - timedelta(days=1)).replace(day=d)
        except ValueError as exc:
            raise ValueError(f"There is no such day as {a} before {b}") from exc
    else:
        first = future_day(a, today)
    if first is None or first > last or first < today:
        raise ValueError("The first day has to be today or later, and before the last one")
    return first, last


@SKILLS.add("joint_travel_check", r"(?:check|does|will|would) (?:whether |if )?(?:a |my |the )?(?:conference |work |college )?trip to (?P<p>[\w .'-]+?) from (?P<a>\d{1,2}(?:st|nd|rd|th)?(?: [a-z]+)?) to (?P<b>\d{1,2}(?:st|nd|rd|th)? [a-z]+)(?: fits?| works?)?(?:,? (?:under|within|for|with) (?:rs\.?|₹|rupees )?\s*(?P<m>\d[\d,]*(?:\.\d+)?\s*(?:k|lakhs?)?)(?: rupees)?)?(?: fits?| works?)?",
            r"plan (?:a |my |the )?conference trip to (?P<p2>[\w .'-]+?) from (?P<a2>\d{1,2}(?:st|nd|rd|th)?(?: [a-z]+)?) to (?P<b2>\d{1,2}(?:st|nd|rd|th)? [a-z]+)(?:,? (?:under|within|for|with) (?:rs\.?|₹|rupees )?\s*(?P<m2>\d[\d,]*(?:\.\d+)?\s*(?:k|lakhs?)?)(?: rupees)?)?")
def trip(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Hold a trip against your calendar, deadlines and budget. It books and pays nothing.

    Say, for example: "check my trip to Pune from 10 to 12 January under 15000".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``p`` the place, ``a`` and ``b`` the days, ``m`` the money.

    Returns:
        tuple[str, dict]: What is in the way, and the trip as an offer.
    """
    _mine()
    place_, today = (m.get("p") or m.get("p2") or "").strip(), date.today()
    if not place_:
        raise ValueError("Tell me where and when, such as \"check my trip to Pune from 10 to 12 January under 15000\"")
    first, last = _dates(m.get("a") or m["a2"], m.get("b") or m["b2"], today)
    ahead = (last - today).days + 1
    clash, blind = [], []
    inside = lambda s: first.isoformat() <= str(s)[:10] <= last.isoformat()                     # noqa: E731
    events, warn = _calendar(core, ahead)
    if ahead > 14 and not warn:
        warn = "Your online calendar only shows me the next 14 days, so check it for the rest."
    clash += [f"{e.get('title') or 'an appointment'} on {datetime.fromisoformat(str(e['start'])[:10]):%d %b}" for e in events if inside(e.get("start"))]
    for module, name, key in (("chronos", "coming_reminders", "due"), ("artemis", "active_goals", "due_date")):
        got = core.queries.ask(module, name, {"days": min(60, ahead + 3)}, default=None)
        if got is None:
            blind.append({"chronos": "reminders", "artemis": "goals"}[module])
        for r in got or []:
            if inside(r.get(key)):
                clash.append(f"{r.get('name') or r.get('text')} is due on {date.fromisoformat(str(r[key])[:10]):%d %b}")
            elif module == "artemis" and r.get(key) and 0 < (date.fromisoformat(str(r[key])[:10]) - last).days <= 3:
                clash.append(f"{r['name']} is due {plural((date.fromisoformat(str(r[key])[:10]) - last).days, 'day')} after you are back")
    away = core.queries.ask("charon", "itinerary_constraints", {}, default=None) or {}
    for x in away.get("unavailable", []):
        if str(x["starts"])[:10] <= last.isoformat() and str(x["ends"])[:10] >= first.isoformat():
            clash.append(f"you already have a {x['kind']} booked on {date.fromisoformat(str(x['starts'])[:10]):%d %b}")
    say = f"{place_}, {first:%d %b} to {last:%d %b} ({plural((last - first).days + 1, 'day')}).\n" + ("In the way:\n" + "\n".join(f"- {c}" for c in clash) if clash else "I see nothing in the way.")
    money = number(m.get("m") or m.get("m2")) or 0.0
    left = core.queries.ask("pluto", "budget_left", {"categories": ["travel", "trips", "trip"]}, default=None)
    if money and left is None:
        blind.append("budget")
    elif money:
        have = sum(x["left"] for x in left.values()) if left else None
        say += f"\nYou set ₹{money:,.0f} for it. " + (f"Your travel budget has ₹{have:,.0f} left this month" + (", which covers it." if have >= money else f", ₹{money - have:,.0f} too little.") if have is not None else "You have no travel budget to compare with.")
        say += " I don't know the fares yet; ask \"find flights\" or \"find trains\" for them."
    say += (f"\nI couldn't look at your {listed(blind)}." if blind else "") + (f"\n{warn}" if warn else "") + "\nI booked and paid nothing."
    raw = f"plan a trip to {place_} from {first.day} {first:%B %Y} to {last.day} {last:%B %Y}"
    steps = [{"intent": "charon_trip", "args": {"raw_query": raw}, "label": raw}]
    if money:
        steps.append({"intent": "charon_trip_money", "args": {"raw_query": f"set the budget for my {place_} trip to {money:.0f}"}, "label": f"set its budget to ₹{money:,.0f}"})
    return say + _offer(core, f"Save the {place_} trip", steps), {"clashes": clash, "first": first.isoformat(), "last": last.isoformat()}


@SKILLS.add("joint_meals", r"(?:my |our )?weekly (?:meals|food) and (?:the )?(?:shopping|groceries)(?: (?:under|within|for) (?:rs\.?|₹)?\s*(?P<m3>\d[\d,]*))?(?: rupees)?",
            r"plan (?:my |the |our )?(?:meals|food|dinners)(?: for)?(?: the| this| next)? (?P<w>week|(?P<n>\d{1,2}) days) (?:and (?:the )?shopping(?: (?:under|within) (?:rs\.?|₹)?\s*(?P<m>\d[\d,]*))?|(?:under|within|for) (?:rs\.?|₹)?\s*(?P<m2>\d[\d,]*))(?: rupees)?")
def meals(core: Any, text: str, m: dict) -> tuple[str, dict]:
    """Check what a week of meals has to respect, then offer the plan and its shopping list. It orders nothing.

    Say, for example: "weekly meals and shopping within 1500 rupees".

    Args:
        core (Any): Hestia's core module.
        text (str): The request.
        m (dict): ``n`` days and ``m`` the money.

    Returns:
        tuple[str, dict]: What is respected and what isn't known, with the plan as an offer.
    """
    _mine()
    span = f"{max(1, min(14, int(m['n'])))} days" if m.get("n") else "week"
    file_, told = core.queries.ask("apollo", "allergies", {}, default=None), core.queries.ask("mnemosyne", "allergies", {}, default=None)
    diet = core.queries.ask("mnemosyne", "diet", {}, default=None) or []
    say = "Demeter leaves out what your allergies and way of eating rule out."
    if file_ is None and told is None:
        say = "I can't look up allergies right now, so check every dish yourself before you cook it."
    elif not (file_ or told):
        say = "No allergy is on record. That isn't proof that there is none: if someone at the table has one, tell me before you approve this."
    if diet:
        say += " Your way of eating is on record."
    money = number(m.get("m") or m.get("m2") or m.get("m3")) or 0.0
    left = core.queries.ask("pluto", "budget_left", {"categories": ["food", "grocery", "groceries"]}, default=None)
    if money:
        have = sum(x["left"] for x in left.values()) if left else None
        say += f"\nYou want to stay within ₹{money:,.0f}." + (f" Your food budget has ₹{have:,.0f} left this month" + ("." if have >= money else f", which is ₹{money - have:,.0f} less.") if have is not None else " You have no food budget to compare with.")
        say += " I don't know shop prices, so I can't promise the total; the list leaves out what your pantry has."
    steps = [{"intent": "demeter_meal_plan", "args": {"raw_query": f"plan my meals for {'the week' if span == 'week' else span}"}, "label": f"plan the meals for {'the week' if span == 'week' else span}"},
             {"intent": "demeter_plan_shopping", "args": {"raw_query": "make the shopping list for the meal plan"}, "label": "make the shopping list"}]
    return say + "\nI order nothing, and the pantry only changes when you cook." + _offer(core, "Plan the meals and the shopping list", steps), {"allergies_known": bool(file_ or told), "days": span}
