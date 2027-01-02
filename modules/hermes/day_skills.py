"""
modules/hermes/day_skills.py

Your calendar in plain words: a day, the next appointment, whether you are free, moving and cancelling one by its name, and putting what a
mail says into the calendar.
"""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import Any, Optional

from core.skills import Skills, confirm, plural
from modules.hermes.event_words import day_of, read_event
from modules.hermes.letters import PostError

SKILLS = Skills("hermes")
_STOP = frozenset("my the a an with for on at to of and in event events meeting meetings appointment appointments call calls session slot reminder it this that one from please".split())


def _when(iso: str, tz: Any) -> Any:
    """A time of the calendar on your clock.

    Args:
        iso (str): As the calendar gives it.
        tz (Any): Your time zone.

    Returns:
        Any: A time, or a date for a whole day.
    """
    if len(iso) == 10:
        return date.fromisoformat(iso)
    t = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return t.astimezone(tz) if t.tzinfo else t.replace(tzinfo=tz)


def clock(t: Any) -> str:
    """A time in words.

    Args:
        t (Any): The time.

    Returns:
        str: Such as ``3 PM`` or ``3:30 PM``.
    """
    return f"{t.hour % 12 or 12}{f':{t.minute:02d}' if t.minute else ''} {'PM' if t.hour >= 12 else 'AM'}"


def named(d: date, today: date) -> str:
    """A day in words.

    Args:
        d (date): The day.
        today (date): Today.

    Returns:
        str: Such as ``Tomorrow, Saturday 2 January``.
    """
    lead = {0: "Today, ", 1: "Tomorrow, "}.get((d - today).days, "")
    return f"{lead}{d:%A} {d.day} {d:%B}" + (f" {d.year}" if abs((d - today).days) > 300 else "")


def _on(d: date, today: date) -> str:
    """A day inside a sentence.

    Args:
        d (date): The day.
        today (date): Today.

    Returns:
        str: Such as `` on Friday 5 February`` or `` tomorrow, Saturday 2 January``.
    """
    n = named(d, today)
    return f" {n[:1].lower() + n[1:]}" if n.startswith("To") and ", " in n else f" on {n}"


def line(e: Any, tz: Any) -> str:
    """One appointment in words.

    Args:
        e (Any): It.
        tz (Any): Your time zone.

    Returns:
        str: The line.
    """
    s, f = _when(e.start, tz), _when(e.end or e.start, tz)
    at = "All day" if not isinstance(s, datetime) else clock(s) + (f" to {clock(f)}" if isinstance(f, datetime) and f > s else "")
    return f"{at}: {e.title}" + (f", {e.location.splitlines()[0][:80]}" if e.location else "")


def span(text: str, today: date) -> tuple[date, date, str]:
    """The days that somebody asks about.

    Args:
        text (str): The request.
        today (date): Today.

    Returns:
        tuple[date, date, str]: First day, the day after the last, and a name for it.
    """
    low = text.lower()
    monday = today - timedelta(days=today.weekday())
    if "next week" in low and not re.search(r"\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", low):
        return monday + timedelta(days=7), monday + timedelta(days=14), "next week"
    if "this week" in low:
        return today, monday + timedelta(days=7), "this week"
    if "weekend" in low:
        sat = today if today.weekday() == 6 else monday + timedelta(days=5)
        return sat, monday + timedelta(days=7), "this weekend"
    if m := re.search(r"\b(this|next) month\b", low):
        first = today.replace(day=1)
        after = (first + timedelta(days=32)).replace(day=1)
        return (today, after, "this month") if m[1] == "this" else (after, (after + timedelta(days=32)).replace(day=1), "next month")
    if m := re.search(r"\bnext (\d{1,2}) days\b", low):
        return today, today + timedelta(days=int(m[1])), f"in the next {m[1]} days"
    if re.search(r"\bnow\b|\bright now\b", low):
        return today, today + timedelta(days=1), "today"
    d = day_of(text, today)
    return (d, d + timedelta(days=1), {0: "today", 1: "tomorrow"}.get((d - today).days, f"on {d:%A} {d.day} {d:%B}")) if d else (today, today + timedelta(days=7), "in the next 7 days")


def show_days(he: Any, entities: dict) -> dict:
    """The appointments of the days somebody asks about.

    Args:
        he (Any): Hermes.
        entities (dict): The request and what was understood.

    Returns:
        dict: The reply.
    """
    now = datetime.now(he._tz)
    raw = str(entities.get("raw_query") or "")
    words = raw if day_of(raw, now.date()) or re.search(r"week|month|days|now", raw, re.I) else " ".join(str(entities.get(k) or "") for k in ("date", "day", "when", "period"))
    first, after, name = span(words, now.date())
    begin = datetime.combine(first, time(0), he._tz)
    try:
        rows = he._google.list_events_between(begin, datetime.combine(after, time(0), he._tz), max_results=50)
    except PostError as exc:
        return {"response": f"{exc}.", "data": {"status": "unreachable"}, "confidence": 0.0}
    left = [e for e in rows if not isinstance(_when(e.end or e.start, he._tz), datetime) or _when(e.end or e.start, he._tz) > now]
    missing = he._google.calendar_trouble()
    data = {"events": [e.to_dict() for e in rows], "from": first.isoformat(), "to": after.isoformat()}
    tail = f"\n{missing}" if missing else ""
    if not left:
        done = f" {plural(len(rows), 'appointment')} {'is' if len(rows) == 1 else 'are'} already over." if rows else ""
        return {"response": f"You have nothing {'more ' if rows else ''}on your calendar {name}.{done}{tail}", "data": data, "confidence": 0.95}
    out, last = [f"You have {plural(len(left), 'appointment')} {name}:"], None
    many = (after - first).days > 1
    for e in left[:20]:
        s = _when(e.start, he._tz)
        d = max(s.date() if isinstance(s, datetime) else s, first)
        if many and d != last:
            out.append(named(d, now.date()))
            last = d
        out.append("- " + line(e, he._tz))
    if len(left) > 20:
        out.append(f"and {len(left) - 20} more")
    return {"response": "\n".join(out) + tail, "data": data, "confidence": 0.95}


def complete(he: Any, entities: dict) -> dict:
    """What is needed for a new appointment, from your words. What you didn't say is asked for, never invented.

    Args:
        he (Any): Hermes.
        entities (dict): The request and what the language model understood.

    Returns:
        dict: The details, or a reply with a question.
    """
    now, raw = datetime.now(he._tz), str(entities.get("raw_query") or "")
    e = dict(entities)
    keep = e.get("_heard") or {}
    answer = str(e.pop("_answer", "") or "")
    f = read_event(answer or raw, now)
    day = f.day or (date.fromisoformat(keep["day"]) if keep.get("day") else None)
    begin = f.begin or (time.fromisoformat(keep["begin"]) if keep.get("begin") else None)
    end = f.end or (time.fromisoformat(keep["end"]) if keep.get("end") else None)
    minutes = f.minutes or keep.get("minutes") or 0
    if answer and begin is None and (m := re.fullmatch(r"\D*(\d{1,2})(?:[:.](\d{2}))?\D*", answer)):
        begin = read_event(f"at {m[1]}{':' + m[2] if m[2] else ''}", now).begin
    whole = f.whole_day or keep.get("whole") or bool(re.search(r"\b(?:all|whole|full) day\b", answer, re.I))
    guess = str(e.get("task") or e.get("title") or e.get("event") or "").strip()
    title = keep.get("title") or (guess if guess and all(w in raw.lower() for w in re.findall(r"\w+", guess.lower())) and len(guess) >= len(f.title) else "") or f.title
    if not raw and not answer:                                               # another part of Hestia gives finished details
        return e
    said_day = e.get("date") if not (f.day or keep) and e.get("date") else None
    if said_day and day is None:
        day = day_of(str(said_day), now.date()) if any(w in raw.lower() for w in re.findall(r"[a-z]{3,}|\d+", str(said_day).lower())) else None
    if answer and not (f.day or begin or whole) and title in ("Meeting", "Appointment", "Event", "Call", "Interview") and re.search(r"[a-z]{3}", answer, re.I):
        title = f.title or title                                             # you named it before you said when
    heard = {"day": day.isoformat() if day else "", "begin": begin.isoformat() if begin else "", "end": end.isoformat() if end else "", "minutes": minutes, "title": title, "whole": whole, "place": keep.get("place") or f.place}

    def ask(question: str) -> dict:
        """A question whose answer comes back here.

        Args:
            question (str): The question.

        Returns:
            dict: The reply.
        """
        return {"response": question, "data": {"needs_clarification": True, "missing_slot": "_answer", "slot_entities": {"raw_query": raw, "_heard": heard, **{k: e[k] for k in ("recurrence", "repeat", "frequency", "until", "count") if e.get(k)}}}, "confidence": 0.5}
    if not title:
        if answer and not f.day and not f.begin:
            heard["title"] = title = answer.strip(" .!?")[:120].capitalize()
        else:
            return ask("What is it about?")
    if day is None and begin is None and not whole:
        return ask(f"When is \"{title}\"? For example, tomorrow at 3 pm.")
    if begin is None and not whole:
        return ask(f"At what time{_on(day, now.date())}? You can also say \"all day\".")                    # type: ignore[arg-type]
    if day is None:
        day = now.date() + timedelta(days=begin <= now.time()) if begin else now.date()                                  # "at 9" said in the evening is tomorrow morning
    if day < now.date():
        return ask(f"{named(day, now.date())} {day.year} is over. Which day do you mean?")
    for k in ("_heard", "task", "event"):
        e.pop(k, None)
    e.update(title=title, date=day.isoformat(), raw_query=raw)
    if heard["place"]:
        e["location"] = heard["place"]
    if whole and begin is None:
        if he._google.agenda is None:
            return ask("At what time does it begin?")
        he._google.agenda.add(title, day, day + timedelta(days=1), heard["place"])
        return {"response": f"Done. \"{title}\" is on your calendar for {named(day, now.date())}, all day.", "data": {"status": "added"}, "confidence": 0.9}
    e["time"] = begin.strftime("%H:%M")                                          # type: ignore[union-attr]
    if end:
        minutes = int((datetime.combine(day, end) - datetime.combine(day, begin)).total_seconds() // 60) % 1440            # type: ignore[arg-type]
    if minutes:
        e["duration"] = f"{minutes} minutes"
    else:
        e.pop("duration", None)
    return e


def find(he: Any, words: str, now: datetime, days: int = 120) -> list[Any]:
    """Coming appointments that words describe.

    Args:
        he (Any): Hermes.
        words (str): Such as "my dentist appointment tomorrow".
        now (datetime): The present time.
        days (int): How far to look. Defaults to ``120``.

    Returns:
        list[Any]: The soonest first.
    """
    day = day_of(words, now.date())
    f = read_event(words, now)
    want = [w for w in re.findall(r"[\w']+", f.title.lower()) if w not in _STOP]
    a, b = (datetime.combine(day, time(0), he._tz), datetime.combine(day + timedelta(days=1), time(0), he._tz)) if day else (now, now + timedelta(days=days))
    rows = he._google.list_events_between(a, b, max_results=50)
    if same := [e for e in rows if e.title.lower() == f.title.lower()]:
        return same
    hit = [e for e in rows if all(w.removesuffix("'s") in f"{e.title} {e.location}".lower() for w in want)]
    if f.begin:
        hit = [e for e in hit if isinstance(s := _when(e.start, he._tz), datetime) and s.time().replace(tzinfo=None) == f.begin] or ([] if not want else hit)
    return hit


def cancel(he: Any, entities: dict) -> dict:
    """Take appointments out of the calendar: one by its name, or a day. It always says which ones and asks.

    Args:
        he (Any): Hermes.
        entities (dict): The request and what was understood.

    Returns:
        dict: The reply.
    """
    now, raw = datetime.now(he._tz), str(entities.get("raw_query") or "")
    if entities.get("_confirmed") and entities.get("ids"):
        n, bad = 0, ""
        for i in entities["ids"]:
            try:
                n += bool(he._google.delete_event(str(i)))
            except PostError as exc:
                bad = f" {exc}."
        if not n:
            return {"response": f"I couldn't take {'it' if len(entities['ids']) == 1 else 'them'} out.{bad}", "data": {"status": "cannot"}, "confidence": 0.0}
        return {"response": f"Done. {plural(n, 'appointment')} cancelled.{bad}", "data": {"deleted": n}, "confidence": 0.9}
    try:
        whole = re.search(r"\b(?:clear|empty|wipe|free up)\b|\b(?:all|every|everything)\b|\b(?:events|meetings|appointments|schedule|calendar)\b", raw, re.I) or not raw
        if "days" in entities and not raw:
            rows = he._google.list_events(max_results=50, days_ahead=max(1, min(90, int(entities["days"]))))
        elif whole:
            a, b, _ = span(raw if day_of(raw, now.date()) or re.search(r"week|month|days", raw) else str(entities.get("date") or "today"), now.date())
            f = read_event(re.sub(r"\b(?:clear|cancel|delete|remove|empty|wipe|free up)\b", "", raw, flags=re.I), now)
            want = [w for w in re.findall(r"[\w']+", f.title.lower()) if w not in _STOP | {"all", "every", "everything", "schedule", "calendar", "todays", "today's", "tomorrow's", "tomorrows", "day", "week"}]
            rows = [e for e in he._google.list_events_between(max(now, datetime.combine(a, time(0), he._tz)), datetime.combine(b, time(0), he._tz), max_results=50) if all(w in e.title.lower() for w in want)]
        else:
            rows = find(he, re.sub(r"^\W*(?:please )?(?:cancel|delete|remove|drop|scrap|call off|take)\b(?: out)?", "", raw, flags=re.I), now)
            if len(rows) > 1 and not all(e.title == rows[0].title for e in rows):
                return {"response": "Which one?\n" + "\n".join(f"- {named(_d(e, he._tz), now.date())}, {line(e, he._tz)}" for e in rows[:8]) + "\nSay it with its day or its full name.", "data": {"status": "cannot", "events": [e.to_dict() for e in rows]}, "confidence": 0.6}
            rows = rows[:1]                                                      # of a weekly one the next
    except PostError as exc:
        return {"response": f"{exc}.", "data": {"status": "cannot"}, "confidence": 0.0}
    if not rows:
        missing = he._google.calendar_trouble()
        return {"response": "I find no such appointment, so I changed nothing." + (f" {missing}" if missing else ""), "data": {"status": "cannot"}, "confidence": 0.8}
    ids = [e.event_id for e in rows]
    said = "\n".join(f"- {named(_d(e, he._tz), now.date())}, {line(e, he._tz)}" for e in rows[:10]) + (f"\nand {len(rows) - 10} more" if len(rows) > 10 else "")
    q = f"Cancel {line(rows[0], he._tz)}, {named(_d(rows[0], he._tz), now.date())}?" if len(rows) == 1 else f"Cancel these {len(rows)} appointments?\n{said}\n"
    return {"response": f"{q} Say yes to cancel {'it' if len(rows) == 1 else 'them'}.", "data": {"events": [e.to_dict() for e in rows]}, "confidence": 0.9, "needs_confirmation": True, "confirm_intent": "delete_events", "confirm_entities": {"ids": ids}, "confirm_label": f"cancel {plural(len(rows), 'appointment')}"}


def _d(e: Any, tz: Any) -> date:
    """The day of an appointment.

    Args:
        e (Any): It.
        tz (Any): Your time zone.

    Returns:
        date: The day.
    """
    s = _when(e.start, tz)
    return s.date() if isinstance(s, datetime) else s


def _cal(he: Any) -> Any:
    """The calendars.

    Args:
        he (Any): Hermes.

    Returns:
        Any: The connections.

    Raises:
        ValueError: When there is none.
    """
    if not he._is_ready():
        raise ValueError("Your calendar isn't connected")
    return he._google


@SKILLS.add("hermes_cancel_event", r"(?:cancel|delete|remove|call off|scrap) (?:my |the )?(?P<w>(?!(?:all|every)\b)(?=.*\b(?:meeting|appointment|event|call with|class|interview|lunch|dinner|viva|exam|session)\b)(?!.*\b(?:reminder|alarm|timer|flight|booking|trip|ticket)\b).+)")
def cancel_event(he: Any, text: str, m: dict) -> dict:
    """Cancel one appointment by its name; it asks first and touches nothing else.

    Say, for example: "cancel my meeting with Raj tomorrow".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``w`` names it.

    Returns:
        dict: A question, or why not.
    """
    _cal(he)
    return cancel(he, {"raw_query": text})


@SKILLS.add("hermes_next_event", r"(?:when(?:'s| is)|what(?:'s| is)) (?:my |the )?next (?:meeting|appointment|event|class|call)(?P<w>)(?: with (?P<who>.+))?", r"when(?:'s| is) (?:my |the )(?P<w2>(?!next\b|last\b|birthday).+?(?:meeting|appointment|interview|viva|class|exam|review|call|seminar|demo|presentation|flight|party|lecture|lab)(?: with .+)?)", r"when (?:am i|do i) (?:meeting|meet|seeing|see) (?P<w3>.+)")
def next_event(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Your next appointment, or when a certain one is.

    Say, for example: "when is my next meeting".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``who``, ``w2`` or ``w3`` name one.

    Returns:
        tuple[str, dict]: When, where and in how long.
    """
    _cal(he)
    now = datetime.now(he._tz)
    words = m.get("who") or m.get("w2") or m.get("w3") or ""
    rows = [e for e in find(he, words, now) if words or isinstance(_when(e.start, he._tz), datetime)]
    rows = [e for e in rows if not isinstance(s := _when(e.start, he._tz), datetime) or s >= now - timedelta(minutes=10)]
    missing = he._google.calendar_trouble()
    if not rows:
        return (f"I see no {words or 'appointment'} in the next four months. {missing}").strip(), {"event": None}
    e, s = rows[0], _when(rows[0].start, he._tz)
    left = f", in {_left(s - now)}" if isinstance(s, datetime) and timedelta(0) < s - now < timedelta(hours=20) else ""
    return f"{e.title}: {named(_d(e, he._tz), now.date())}, {line(e, he._tz).split(': ')[0]}{left}" + (f", {e.location.splitlines()[0]}" if e.location else "") + "." + (f"\n{missing}" if missing else ""), {"event": e.to_dict()}


def _left(d: timedelta) -> str:
    """How long until something.

    Args:
        d (timedelta): The time.

    Returns:
        str: In words.
    """
    h, mi = divmod(max(1, round(d.total_seconds() / 60)), 60)
    return " and ".join(x for x in (plural(h, "hour") if h else "", plural(mi, "minute") if mi and h < 5 else "") if x)


@SKILLS.add("hermes_am_i_free", r"(?:am i|will i be|are we) (?:free|available|busy)(?: (?P<w>(?!between meetings).+))?", r"(?:do i have|is there) (?:anything|something) (?:on |planned |scheduled )?(?P<w2>.*\b(?:today|tomorrow|tonight|\w+day|morning|afternoon|evening|\d).*)")
def am_i_free(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """Whether you are free at a time or in a part of a day.

    Say, for example: "am I free tomorrow at 4".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``w`` names the time.

    Returns:
        tuple[str, dict]: Yes, or what is in the way.
    """
    _cal(he)
    now = datetime.now(he._tz)
    f = read_event(m.get("w") or m.get("w2") or "today", now)
    day = f.day or now.date() + timedelta(days=bool(f.begin and f.begin <= now.time()))
    part = re.search(r"\b(morning|afternoon|evening|night|tonight)\b", text, re.I)
    if f.begin:
        a = datetime.combine(day, f.begin, he._tz)
        b = datetime.combine(day, f.end, he._tz) if f.end else a + timedelta(minutes=f.minutes or 60)
        name = f"{named(day, now.date())}, {clock(a)} to {clock(b)}"
    else:
        lo, hi = {"morning": (6, 12), "afternoon": (12, 17), "evening": (17, 22), "night": (19, 23), "tonight": (19, 23)}.get(part[1].lower() if part else "", (0, 24))
        a = datetime.combine(day, time(0), he._tz) + timedelta(hours=lo)
        b = datetime.combine(day, time(0), he._tz) + timedelta(hours=hi)
        name = named(day, now.date()) + (f", in the {part[1].lower()}" if part and part[1].lower() not in ("tonight", "night") else "")
    rows = [e for e in he._google.list_events_between(a, b) if isinstance(_when(e.start, he._tz), datetime)]
    missing = he._google.calendar_trouble()
    tail = f"\n{missing}" if missing else ""
    if not rows:
        return f"{'As far as I can see, yes' if missing else 'Yes'}, you're free: {name}.{tail}", {"free": True}
    if f.begin:
        return f"No. {line(rows[0], he._tz)}" + (f", and {plural(len(rows) - 1, 'more')}" if len(rows) > 1 else "") + f". I looked at {name}.{tail}", {"free": False}
    return f"{name}: {plural(len(rows), 'appointment')}.\n" + "\n".join("- " + line(e, he._tz) for e in rows[:10]) + tail, {"free": False}


@SKILLS.add("hermes_move_event", r"(?:move|shift|reschedule|push|postpone|bring forward) (?:my |the )?(?P<w>(?!it\b|this\b|that\b|window|mouse|file|folder).+?) (?:to|until|till) (?P<t>.*(?:\d|noon|tomorrow|today|day|week).*)", check=lambda m: bool(re.search(r"\b(?:meeting|appointment|event|class|interview|lunch|dinner|dentist|doctor|viva|exam|review|session|call|gym|standup|demo|flight)\b", m.get("w", ""), re.I)))
def move_event(he: Any, text: str, m: dict) -> Any:
    """Move an appointment to another time, keeping its length and place.

    Say, for example: "move my dentist appointment to Friday at 5 pm".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): ``w`` names it, ``t`` the new time.

    Returns:
        Any: A question, then what was done.

    Raises:
        ValueError: When it isn't found or the new time isn't clear.
    """
    g, now = _cal(he), datetime.now(he._tz)
    rows = [e for e in find(he, m["w"], now) if isinstance(_when(e.start, he._tz), datetime)]
    if m.get("sure") and m.get("id"):
        rows = [e for e in rows if e.event_id == m["id"]]
    if not rows:
        raise ValueError(f"I find no appointment called {m['w']}. {g.calendar_trouble()}".strip())
    if len({e.title for e in rows}) > 1:
        raise ValueError("Which one do you mean: " + "; ".join(f"{e.title} ({named(_d(e, he._tz), now.date())})" for e in rows[:5]) + "?")
    e = rows[0]
    s, f = _when(e.start, he._tz), _when(e.end or e.start, he._tz)
    to = read_event(m["t"] if re.search(r"[a-z:]", m["t"], re.I) else f"at {m['t']}", now)
    if not to.day and not to.begin:
        raise ValueError("To when? For example, \"to Friday at 5 pm\"")
    new = datetime.combine(to.day or s.date(), to.begin or s.time().replace(tzinfo=None), he._tz)
    if new < now:
        raise ValueError(f"{named(new.date(), now.date())} at {clock(new)} is over already")
    clash = [x for x in g.list_events_between(new, new + (f - s)) if x.event_id != e.event_id and isinstance(_when(x.start, he._tz), datetime)]
    if not m.get("sure"):
        warn = f" It overlaps with {clash[0].title}." if clash else ""
        return confirm("hermes_move_event", {**m, "raw_query": text, "id": e.event_id}, f"Move \"{e.title}\" from {named(s.date(), now.date())} at {clock(s)} to {named(new.date(), now.date())} at {clock(new)}?{warn}", f"move {e.title}")
    if not g.create_event(title=e.title, start_dt=new.replace(tzinfo=None), end_dt=(new + (f - s)).replace(tzinfo=None), location=e.location, description=e.description):
        raise ValueError("The new time couldn't be entered, so everything is as it was")
    gone = g.delete_event(e.event_id)                                          # only after the new one is there, so it can't get lost
    return f"Done. \"{e.title}\" is now on {named(new.date(), now.date())} at {clock(new)}." + ("" if gone else " I couldn't take out the old one, so you have it twice."), {"start": new.isoformat()}


@SKILLS.add("hermes_mail_to_event", r"(?:add|put|save) (?:this|it|that|the (?:event|meeting|interview|date))(?: (?:from|in) (?:this|that|the) (?:e-?mail|mail))? (?:to|in|into|on) (?:my |the )?(?:calendar|schedule)", r"(?:add|put) (?:the )?(?:e-?mail|mail) (?:to|in|into) (?:my |the )?calendar")
def mail_to_event(he: Any, text: str, m: dict) -> Any:
    """Put what the open mail invites to into your calendar.

    Say, for example: "add this to my calendar".

    Args:
        he (Any): Hermes.
        text (str): The request.
        m (dict): The details once you said yes.

    Returns:
        Any: A question with what was found, then what was done.

    Raises:
        ValueError: When no mail is open or it names no time.
    """
    from modules.hermes.agenda import parse
    from modules.hermes.letters import own_part
    from modules.hermes.mail_skills import opened
    g, now = _cal(he), datetime.now(he._tz)
    if m.get("sure"):
        a, b = datetime.fromisoformat(m["start"]), datetime.fromisoformat(m["end"])
        if not g.create_event(title=m["title"], start_dt=a, end_dt=b, location=m.get("place", "")):
            raise ValueError("The calendar didn't take it")
        return f"Done. \"{m['title']}\" is on your calendar for {named(a.date(), now.date())} at {clock(a)}.", {"start": m["start"]}
    le = opened()
    if le is None:
        raise ValueError("Open the mail first, for example \"read the latest email\"")
    title, place, a, b = le.subject, "", None, None
    for r in parse(le.invite, he._tz) if le.invite else []:
        if isinstance(r["start"], datetime) and r["end"] > now:
            title, place, a, b = r["title"], r["location"], r["start"].astimezone(he._tz), r["end"].astimezone(he._tz)
            break
    if a is None:
        best: Optional[tuple[date, Any]] = None
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n", own_part(le.text)):
            f = read_event(s, now)
            if f.day and f.day >= now.date() and (best is None or (f.begin and not best[1].begin)):
                best = (f.day, f)
            elif best and not best[1].begin and f.begin and not f.day:               # "Date: 5 February" on one line, "Time: 3 pm" on the next
                best[1].begin, best[1].end = f.begin, f.end
        if best is None or best[1].begin is None:
            raise ValueError("I find no day with a time in that mail. Tell me, for example: \"add interview on 5 February at 3 pm to my calendar\"")
        f = best[1]
        a = datetime.combine(f.day, f.begin, he._tz)
        b = datetime.combine(f.day, f.end, he._tz) if f.end and f.end > f.begin else a + timedelta(minutes=f.minutes or 60)
        place = f.place[:80]
        title = re.sub(r"^(?:(?:re|fwd?|invitation|reminder)\s*:\s*)+", "", title, flags=re.I)
    return confirm("hermes_mail_to_event", {"title": title[:150], "start": a.replace(tzinfo=None).isoformat(), "end": b.replace(tzinfo=None).isoformat(), "place": place, "raw_query": text},           # type: ignore[union-attr]
                   f"Add \"{title[:150]}\" on {named(a.date(), now.date())}, {clock(a)} to {clock(b)}" + (f", {place}" if place else "") + "?", "add it to your calendar")
