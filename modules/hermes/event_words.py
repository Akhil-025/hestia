"""
modules/hermes/event_words.py

Reads an appointment out of a sentence by fixed rules: when it begins and ends, where, and what it is. A language model invents a date when
none was said; this doesn't, so Hermes can ask.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional

_NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DAY = r"(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:rs(?:day)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
_H = r"(?:\d{1,2}(?:[:.]\d{2})?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_AP = r"(?:\s*(?:a\.?m\.?|p\.?m\.?)(?![a-z]))"
_PART = r"(?:\s*(?:in the (?P<part{n}>morning|afternoon|evening)|at (?P<night{n}>night)))"
_RANGE = re.compile(rf"\b(?:from |between |at )?(?P<a>{_H})(?P<aa>{_AP})?\s*(?:-|–|to|till|until|and)\s*(?P<b>{_H})(?P<bb>{_AP})?(?!\s*(?:/|days?|weeks?|months?|people|%|[a-z]*{_MON}))", re.I)
_HALF = re.compile(rf"\b(?:at )?(?P<w>half past|quarter past|quarter to|half)\s+(?P<h>{_H})(?P<ap>{_AP})?", re.I)
_AT = re.compile(rf"\b(?:at|@|by|around)\s*(?P<h>{_H})(?P<ap>{_AP})?(?:\s*o'?clock)?(?![\d/:]|\s*(?:/|days?|weeks?|months?|st\b|nd\b|rd\b|th\b|{_MON}))", re.I)
_BARE = re.compile(rf"\b(?P<h>\d{{1,2}}(?:[:.]\d{{2}})?)(?P<ap>{_AP})|\b(?P<h2>[01]?\d:[0-5]\d|2[0-3]:[0-5]\d)\b|\b(?P<h3>{_H})\s*o'?clock", re.I)
_DATE = re.compile(rf"\b(?:on |this |next |coming |the )*(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}|(?:\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {_MON}|{_MON} \d{{1,2}}(?:st|nd|rd|th)?)(?:,? \d{{4}})?|\d{{1,2}}(?:st|nd|rd|th)\b|day after tomorrow|tomorrow|today|tonight|{_DAY})\b", re.I)


@dataclass
class Found:
    """What a sentence says about an appointment; what it doesn't say is None or empty."""

    day: Optional[date] = None
    begin: Optional[time] = None
    end: Optional[time] = None
    minutes: int = 0
    title: str = ""
    place: str = ""
    whole_day: bool = False


def _clock(h: str, ap: str, hint: str = "") -> Optional[time]:
    """An hour as said.

    Args:
        h (str): Such as ``5``, ``5:30`` or ``five``.
        ap (str): ``am``, ``pm`` or "".
        hint (str): ``morning``, ``afternoon``, ``evening`` or ``night`` from elsewhere. Defaults to ``''``.

    Returns:
        Optional[time]: The time. Without am or pm the usual hours of a day count: 7 to 11 in the morning, 12 to 6 after noon.
    """
    a, _, b = h.lower().replace(".", ":").partition(":")
    hour, minute = _NUM.get(a, int(a) if a.isdigit() else -1), int(b or 0)
    ap = re.sub(r"[^apm]", "", (ap or "").lower())
    if not 0 <= hour <= 23 or minute > 59 or (ap and not 1 <= hour <= 12):
        return None
    if ap:
        hour = hour % 12 + (12 if ap == "pm" else 0)
    elif hint == "morning":
        hour = hour % 12 if hour <= 12 else hour
    elif hint and 1 <= hour <= 11:
        hour += 12
    elif not b and 1 <= hour <= 6 or b and 1 <= hour <= 6 and not a.startswith("0"):
        hour += 12
    return time(hour, minute)


def day_of(text: str, today: date) -> Optional[date]:
    """The day that a sentence names.

    Args:
        text (str): The sentence.
        today (date): The day that counts as today.

    Returns:
        Optional[date]: The coming such day.
    """
    low = text.lower()
    if "day after tomorrow" in low:
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", low):
        return today + timedelta(days=1)
    if re.search(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b", low):
        return today
    if m := re.search(r"\bin (\d+|a|an|one|two|three|four|five|six) (day|week)s?\b", low):
        n = int(m[1]) if m[1].isdigit() else _NUM.get(m[1], 1)
        return today + timedelta(days=n * (7 if m[2] == "week" else 1))
    if m := re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b", low):                                # day first
        try:
            return date(int(m[3]) + (2000 if len(m[3]) == 2 else 0), int(m[2]), int(m[1]))
        except ValueError:
            return None
    iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", low)
    a = re.search(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?: of)? (?P<m>{_MON})\b(?:,? (?P<y>\d{{4}}))?", low) or re.search(rf"\b(?P<m>{_MON}) (?P<d>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,? (?P<y>\d{{4}}))?", low)
    if iso or a:
        y, mo, d = (int(x) for x in iso.groups()) if iso else (int(a["y"] or 0), 1 + "jan feb mar apr may jun jul aug sep oct nov dec".split().index(a["m"][:3]), int(a["d"]))          # type: ignore[index]
        for year in (y,) if y else (today.year, today.year + 1, today.year + 2, today.year + 3, today.year + 4):           # 29 February may be far away
            try:
                if date(year, mo, d) >= today or y:
                    return date(year, mo, d)
            except ValueError:
                continue
        return None
    if m := re.search(rf"\b(next |coming |this )?({_DAY})\b", low):
        ahead = ("mon tue wed thu fri sat sun".split().index(m[2][:3]) - today.weekday()) % 7
        return today + timedelta(days=ahead + (7 if m[1] == "next " and ahead == 0 else 0))
    if m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b", low):
        y, mo = today.year, today.month
        for _ in range(13):
            try:
                if (d := date(y, mo, int(m[1]))) >= today:
                    return d
            except ValueError:
                pass
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    return None


def times(text: str) -> tuple[Optional[time], Optional[time], str]:
    """When something begins and ends.

    Args:
        text (str): The sentence.

    Returns:
        tuple[Optional[time], Optional[time], str]: Begin, end, and the sentence without them.
    """
    part = re.search(r"\b(?:in the |this |tomorrow |today )?(morning|afternoon|evening|night|tonight)\b", text, re.I)
    hint = part[1].lower().replace("tonight", "night") if part else ""
    text_days = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th)?(?: of)? {_MON}(?:,? \d{{4}})?|\b{_MON} \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?|\b\d{{1,4}}[/-]\d{{1,2}}[/-]\d{{1,4}}", lambda m: "\x00" * len(m[0]), text, flags=re.I)

    def cut(m: re.Match) -> str:
        """The sentence without a piece.

        Args:
            m (re.Match): The piece.

        Returns:
            str: The rest.
        """
        return text[:m.start()] + " " + text[m.end():]
    if (m := _RANGE.search(text_days)) and (m["aa"] or m["bb"] or ":" in m[0] or re.match(r"(?:from|between|at) ", m[0], re.I)):
        b = _clock(m["b"], m["bb"] or "", hint)
        a = _clock(m["a"], m["aa"] or "", hint)
        if a and b:
            if not m["aa"] and m["bb"]:
                same = _clock(m["a"], m["bb"])
                a = same if same and same < b else _clock(m["a"], "am") or a
            if b <= a and not m["bb"] and b.hour < 12:
                b = time(b.hour + 12, b.minute)
            return a, b, cut(m)
    if m := _HALF.search(text_days):
        t = _clock(m["h"], m["ap"] or "", hint)
        if t:
            w = m["w"].lower()
            at = datetime.combine(date(2000, 1, 2), t) + timedelta(minutes={"half past": 30, "half": 30, "quarter past": 15, "quarter to": -15}[w])
            return at.time(), None, cut(m)
    if re.search(r"\b(?:noon|midday)\b", text, re.I):
        return time(12), None, re.sub(r"\b(?:at )?(?:noon|midday)\b", " ", text, flags=re.I)
    for rx in (_BARE, _AT):
        if m := rx.search(text_days):
            g = m.groupdict()
            h = g.get("h") or g.get("h2") or g.get("h3")
            t = _clock(h, g.get("ap") or "", hint)
            if g.get("h2") and not hint:                                         # "17:30" and "09:00" are meant as they stand
                hh, mm = g["h2"].split(":")
                t = time(int(hh), int(mm)) if int(hh) > 6 or len(hh) == 2 else t
            if t:
                return t, None, cut(m)
    return None, None, text


_LEAD = re.compile(r"^\W*(?:(?:please|can you|could you|i want(?: you)? to|i need to|hey|hestia|ok)\s+)*(?:(?:add|put|create|make|schedule|plan|set(?: up)?|book|arrange|fix|organi[sz]e|block|enter|note|have|there(?:'s| is))\b(?: (?:me|up|in|down))?\s*)?(?:(?:a|an|the|my|new)\s+)*(?:(?:calendar )?(?:event|entry)\b(?: (?:called|named|titled|for|about))?\s*)?", re.I)
_TAIL = re.compile(r"\b(?:(?:to|in|on|into) (?:my |the )?(?:google )?(?:calendar|schedule|agenda)|for me|please|every ?day|daily|weekly|monthly|yearly|every (?:week|month|year|weekday|other \w+|\w+day)s?(?: and \w+day)?|repeating)\b", re.I)


def read_event(text: str, now: datetime) -> Found:
    """What a sentence says about an appointment.

    Args:
        text (str): Such as "dentist on Friday 4 to 5 pm at Ruby Hall".
        now (datetime): The present time.

    Returns:
        Found: What was said, and nothing else.
    """
    f, t = Found(), " ".join(text.split()).strip(" .!?")
    if m := re.search(r"\bin (\d+|an?|half an) (minute|min|hour)s?\b", t, re.I):                       # "in 2 hours"
        n = 0.5 if m[1].lower() == "half an" else int(m[1]) if m[1].isdigit() else 1
        at = now + timedelta(minutes=n * (60 if m[2].lower() == "hour" else 1))
        f.day, f.begin, t = at.date(), at.time().replace(second=0, microsecond=0, tzinfo=None), t[:m.start()] + t[m.end():]
    if m := re.search(r"\bfor (\d+(?:\.\d+)?|an?|one|two|three|four|half an) (minute|min|hour|hr)s?\b(?: and a half)?", t, re.I):
        n = 0.5 if m[1].lower() == "half an" else float(m[1]) if m[1][0].isdigit() else float(_NUM.get(m[1].lower(), 1))
        f.minutes = int((n + 0.5 * ("and a half" in m[0])) * (1 if m[2].lower().startswith("min") else 60))
        t = t[:m.start()] + t[m.end():]
    f.day = f.day or day_of(t, now.date())
    if f.begin is None:
        f.begin, f.end, t = times(t)
    t = _DATE.sub(" ", _TAIL.sub(" ", t))
    t = re.sub(r"\b(?:in \w+ (?:days?|weeks?)|all day|whole day|(?:in the |this )?(?:morning|afternoon|evening)|at night|next week)\b", lambda m: (setattr(f, "whole_day", True) or " ") if "day" in m[0].lower() and re.match(r"all|whole", m[0], re.I) else " ", t, flags=re.I)
    if m := re.search(r"\b(?:called|titled|named)\s+(.+)$", t, re.I):
        t = m[1]
    t = " ".join(_LEAD.sub("", " ".join(t.split()), count=1).split())
    if m := re.search(r"^(?P<w>.*?\S)\s+(?:at|in) (?P<p>(?:the )?[A-Z0-9][\w'&.-]*(?: [\w'&.-]+){0,5}|(?:the )?(?:office|college|home|library|hospital|clinic|cafe|gym|lab|station|airport|school|canteen|temple|hostel)\b.*)$", t):
        f.place, t = m["p"].strip(" .,"), m["w"]
    t = re.sub(r"(?:\s+(?:on|at|from|for|by|to|the|and|of|in|with|,|-))+$|^(?:(?:on|at|from|for|by|to|about|,|-)\s+)+", "", " ".join(t.split()), flags=re.I).strip(" .,:-'\"")
    t = re.sub(r"\b(?:at|on|for)\s+(?=(?:from|to|with|for)\b)", "", t, flags=re.I)
    f.title = t[:1].upper() + t[1:]
    if f.day == now.date() and f.begin and f.begin < now.time().replace(tzinfo=None) and re.search(rf"\b{_DAY}\b", text, re.I) and not re.search(r"\btoday\b", text, re.I):
        f.day += timedelta(days=7)                                           # said on a Friday evening, "Friday at 4" is next week
    return f
