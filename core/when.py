"""
core/when.py

Reads a day and a time out of a request, in English and everyday Hinglish: "on friday at 5", "in an hour and a half",
"at quarter to seven tomorrow evening", "on the 15th at 4 pm", "kal subah 7 baje".

It is made of plain rules, reads days before months (5/1 is 5 January), and never guesses in silence: what it had to assume
is in ``Found.note``, and what it can't read gives None, so that the caller asks.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional

_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
          "fifteen": 15, "twenty": 20, "twenty-five": 25, "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60, "ninety": 90, "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "panch": 5, "chhe": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10}
_N = r"(?:\d+(?:\.\d+)?|" + "|".join(sorted((w for w in _WORDS if w not in ("do",)), key=len, reverse=True)) + r")"
_H = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_HB = r"(?:\d{1,2}|ek|do|teen|char|paanch|panch|chhe|saat|aath|nau|das|gyarah|barah)"
_WORDS.update({"gyarah": 11, "barah": 12})
_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6, "mon": 0, "tue": 1, "tues": 1, "wed": 2, "thu": 3, "thur": 3, "thurs": 3, "fri": 4, "sat": 5, "sun": 6,
         "somvar": 0, "somwar": 0, "mangalvar": 1, "mangalwar": 1, "budhvar": 2, "budhwar": 2, "guruvar": 3, "guruwar": 3, "shukravar": 4, "shukrawar": 4, "shanivar": 5, "shaniwar": 5, "ravivar": 6, "raviwar": 6, "itvaar": 6}
_D = r"(?:" + "|".join(sorted(_DAYS, key=len, reverse=True)) + r")"
_FULL = r"(?:" + "|".join(sorted((d for d in _DAYS if len(d) > 5), key=len, reverse=True)) + r")"         # "sun" and "sat" alone are words, not days
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_M = r"(?P<{0}>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_YEAR = r"(?:,?\s+(?P<{0}>20\d\d))?"
#: When a part of the day is named without an hour.
PARTS = {"morning": 9, "afternoon": 14, "evening": 18, "night": 20}
_PART = {"morning": "morning", "subah": "morning", "subeh": "morning", "savere": "morning", "afternoon": "afternoon", "dopahar": "afternoon", "dopehar": "afternoon", "evening": "evening", "shaam": "evening", "sham": "evening",
         "shyam": "evening", "night": "night", "raat": "night"}
_UNIT = {"s": 1, "m": 60, "h": 3600, "g": 3600}


def _rx(p: str) -> re.Pattern:
    """Compile a rule for whole words.

    Args:
        p (str): The rule.

    Returns:
        re.Pattern: The compiled rule.
    """
    return re.compile(rf"(?<![\w.]){p}(?![\w])", re.I)


_SPAN_UNIT = r"(?:seconds?|secs?|minutes?|mins?|minat|hours?|hrs?|ghan?t[eao])"
_REL = (
    (_rx(rf"(?:in |after |within )?half an hour(?: from now| later| baad)?"), lambda m: 1800),
    (_rx(rf"(?:in |after )?an? hour and a half(?: from now)?"), lambda m: 5400),
    (_rx(rf"(?:in |after )?(?P<n>{_N}) and a half (?P<u>hours?|hrs?|minutes?|mins?)(?: from now)?"), lambda m: (_num(m["n"]) + 0.5) * _UNIT[m["u"][0].lower()]),
    (_rx(rf"(?:in |after )(?P<n>{_N}) ?(?:hours?|hrs?|h)(?: and)? (?P<k>{_N}) ?(?:minutes?|mins?|m)"), lambda m: _num(m["n"]) * 3600 + _num(m["k"]) * 60),
    (_rx(rf"(?:in|after|within) (?:another |about |the next )?(?P<n>{_N}) ?(?P<u>{_SPAN_UNIT})"), lambda m: _num(m["n"]) * _UNIT[m["u"][0].lower()]),
    (_rx(rf"(?P<n>{_N}) ?(?P<u>{_SPAN_UNIT}) (?:from now|later|baad|mein|me)"), lambda m: _num(m["n"]) * _UNIT[m["u"][0].lower()]),
)
_LEAD = r"(?:(?:at|by|before|around|about|till|until|@)\s+)*"
_AP = r"(?P<{0}>a\.?m\.?|p\.?m\.?)"
_CLOCK = (
    ("past", _rx(rf"{_LEAD}(?P<w>half|quarter|{_N})(?: minutes?)? past (?P<h>{_H})(?: ?{_AP.format('ap')})?")),
    ("to", _rx(rf"(?<!from ){_LEAD}(?P<w>quarter|(?:5|10|20|25|five|ten|twenty|twenty-five)(?: minutes?)?) (?:to|before|till) (?P<h>{_H})(?: ?{_AP.format('ap')})?(?: o'?clock)?")),
    ("hindi", _rx(rf"(?P<w>saadhe|sadhe|sava|savaa|paune)? ?(?P<h>{_HB})(?:[:.](?P<mi>\d\d))? ?baje(?: (?:tak|ko|se pehle))?")),
    ("colon", _rx(rf"{_LEAD}(?P<h>\d{{1,2}})[:.](?P<mi>[0-5]\d)(?: ?{_AP.format('ap')})?(?: ?hrs| ?hours)?")),
    ("joined", _rx(rf"{_LEAD}(?P<h>\d{{1,2}})(?P<mi>[0-5]\d) ?{_AP.format('ap')}")),
    ("spoken", _rx(rf"{_LEAD}(?P<h>{_H}) (?P<mi>thirty|fifteen|forty-five|forty five|[0-5]\d) ?{_AP.format('ap')}")),
    ("plain", _rx(rf"{_LEAD}(?P<h>{_H}) ?{_AP.format('ap')}")),
    ("oclock", _rx(rf"{_LEAD}(?P<h>{_H}) ?o'?clock")),
    ("word", _rx(rf"{_LEAD}(?:12 )?(?P<x>noon|midday|midnight|aadhi raat)")),
    ("bare", _rx(rf"(?:at|by|before|around|@)\s+(?P<h>{_H})(?!\s*(?:%|percent|rupees|rs|km|kg|places|people|times|days?|weeks?|months?|minutes?|hours?|[/.:-]\d))")),
)


@dataclass
class Found:
    """A day and a time that were read."""

    at: datetime                         # without a time zone, in the zone of the base
    day_said: bool = False
    time_said: bool = False
    note: str = ""                       # what had to be assumed, as a sentence for the reply
    spans: list = field(default_factory=list)
    rest: str = ""                       # the request without the words of the day and time


def _num(w: str) -> float:
    """A number in digits or words.

    Args:
        w (str): Such as ``45`` or ``six``.

    Returns:
        float: Its value.
    """
    w = w.lower().split()[0] if not re.match(r"[\d.]+$", w) else w
    return float(w) if re.match(r"[\d.]+$", w) else float(_WORDS[w])


def _day_in(y: int, m: int, d: int) -> Optional[date]:
    """A date, if there is such a day.

    Args:
        y (int): Year.
        m (int): Month.
        d (int): Day.

    Returns:
        Optional[date]: The date, or None.
    """
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _coming(m: int, d: int, year: Optional[str], today: date) -> Optional[date]:
    """The next such day of a month.

    Args:
        m (int): Month.
        d (int): Day.
        year (Optional[str]): The year, when it was named.
        today (date): Today.

    Returns:
        Optional[date]: The date, or None when it doesn't exist.
    """
    if year:
        return _day_in(int(year), m, d)
    for y in range(today.year, today.year + 5):                              # 29 February may be some years off
        got = _day_in(y, m, d)
        if got and got >= today:
            return got
    return None


def _find_day(t: str, today: date) -> tuple[Optional[date], list, str, str]:
    """The day that is named.

    Args:
        t (str): The request in lower case.
        today (date): Today.

    Returns:
        tuple[Optional[date], list, str, str]: The day, where it stands, how ("weekday", "in", "" or "day"), and a note.
    """
    def hit(p: str) -> Optional[re.Match]:
        """Search for a rule.

        Args:
            p (str): The rule.

        Returns:
            Optional[re.Match]: The match.
        """
        return _rx(p).search(t)
    if m := hit(r"(?:on )?(?:the )?(?:day after tomorrow|overmorrow|parson?)"):
        return today + timedelta(2), [m.span()], "day", ""
    if m := hit(r"(?:on |by |before )?(?P<y>20\d\d)-(?P<m>\d\d)-(?P<d>\d\d)"):
        return _day_in(int(m["y"]), int(m["m"]), int(m["d"])), [m.span()], "day", ""
    if m := hit(r"(?:on |by |before )?(?P<d>\d{1,2})[/-](?P<m>\d{1,2})(?:[/-](?P<y>\d{4}|\d\d))?"):
        d, mo = int(m["d"]), int(m["m"])
        if mo > 12 >= d:
            d, mo = mo, d
        year = m["y"] and (m["y"] if len(m["y"]) == 4 else "20" + m["y"])
        if 1 <= mo <= 12:
            return _coming(mo, d, year, today), [m.span()], "day", ""
    of = r"(?:on |by |before )?(?:the )?"
    m = hit(of + r"(?P<d>\d{1,2})(?:st|nd|rd|th)?(?: of)? " + _M.format("m") + _YEAR.format("y")) or hit(of + _M.format("m") + r" (?:the )?(?P<d>\d{1,2})(?:st|nd|rd|th)?(?!:\d| ?[ap]\.?m)" + _YEAR.format("y"))
    if m:
        return _coming(_MONTHS[m["m"][:3]], int(m["d"]), m["y"], today), [m.span()], "day", ""
    for p, md in ((r"(?:on )?new year'?s day|naye saal", (1, 1)), (r"(?:on )?new year'?s eve", (12, 31)), (r"(?:on )?christmas eve", (12, 24)), (r"(?:on )?christmas(?: day)?", (12, 25)),
                  (r"(?:on )?republic day", (1, 26)), (r"(?:on )?independence day", (8, 15)), (r"(?:on )?gandhi jayanti", (10, 2))):
        if m := hit(f"(?:{p})"):
            return _coming(*md, None, today), [m.span()], "day", ""
    if m := hit(r"(?:at |by |before )?(?:the )?end of (?:the |this )?(?P<n>next )?month"):
        y, mo = (today.year + (today.month == 12), today.month % 12 + 1) if m["n"] else (today.year, today.month)
        return date(y, mo, calendar.monthrange(y, mo)[1]), [m.span()], "day", ""
    if m := hit(rf"(?:in |after )?(?P<n>{_N}) ?(?P<u>days?|weeks?|months?|din|hafte|mahine)(?: from now| later| baad| mein)") or hit(rf"(?:in|after) (?P<n>{_N}) (?P<u>days?|weeks?|months?|din|hafte|mahine)"):
        n, u = int(_num(m["n"])), m["u"][0]
        if u != "m":
            return today + timedelta(n * (7 if u in "wh" else 1)), [m.span()], "in", ""
        y, mo = divmod(today.month - 1 + n, 12)
        return date(today.year + y, mo + 1, min(today.day, calendar.monthrange(today.year + y, mo + 1)[1])), [m.span()], "in", ""
    if m := hit(r"(?:on )?the (?P<d>\d{1,2})(?:st|nd|rd|th)(?: of (?P<n>next|this|the) month)?") or hit(r"on (?P<d>\d{1,2})(?:st|nd|rd|th)"):
        d = int(m["d"])
        first = today.replace(day=1)
        if m.groupdict().get("n") == "next":
            first = (first + timedelta(32)).replace(day=1)
        for _ in range(4):
            got = _day_in(first.year, first.month, d)
            if got and got >= today:
                return got, [m.span()], "day", ""
            first = (first + timedelta(32)).replace(day=1)
        return None, [m.span()], "day", ""
    if m := hit(rf"(?:on )?(?P<d>{_D}) next week") or hit(rf"next week(?: on)? (?P<d>{_D})"):
        return today - timedelta(today.weekday()) + timedelta(7 + _DAYS[m["d"]]), [m.span()], "day", ""
    m = hit(rf"(?:on |by |before |till )?(?P<w>this coming |this |next |coming )?(?P<d>{_FULL})(?: ko)?") or hit(rf"(?:on |by |before |till )(?P<w>this |next |coming )?(?P<d>{_D})") or hit(rf"(?P<w>this |next |coming )(?P<d>{_D})")
    if m:
        ahead = (_DAYS[m["d"]] - today.weekday()) % 7
        return today + timedelta(ahead or (7 if (m["w"] or "").strip() == "next" else 0)), [m.span()], "weekday", ""
    if m := hit(r"next month"):
        y, mo = today.year + (today.month == 12), today.month % 12 + 1
        return date(y, mo, 1), [m.span()], "day", ""
    if m := hit(r"next week"):
        return today + timedelta(7), [m.span()], "in", ""
    if m := hit(r"(?:on |over )?(?:this |the )?weekend"):
        return today + timedelta((5 - today.weekday()) % 7), [m.span()], "day", ""
    if m := hit(r"(?:by |before )?(?:tomorrow|tomorow|tmrw|tmr|kal)"):
        return today + timedelta(1), [m.span()], "day", ""
    if m := hit(r"(?:later )?(?:today|aaj)"):
        return today, [m.span()], "today", ""
    return None, [], "", ""


def _hour(h: int, mi: int, ap: Optional[str], part: str, base: datetime, day: Optional[date], how: str) -> tuple[Optional[datetime], str]:
    """Put an hour on a day, deciding between morning and evening when it wasn't said.

    Args:
        h (int): The hour as said.
        mi (int): The minutes.
        ap (Optional[str]): ``am`` or ``pm``, if said.
        part (str): The part of the day, if said.
        base (datetime): Now.
        day (Optional[date]): The day, if said.
        how (str): How the day was said.

    Returns:
        tuple[Optional[datetime], str]: The moment and a note about what was assumed.
    """
    if h > 23 or mi > 59 or (ap and not 1 <= h <= 12):
        return None, ""
    on = day or base.date()

    def at(d: date, hour: int) -> datetime:
        """A moment.

        Args:
            d (date): The day.
            hour (int): The hour.

        Returns:
            datetime: Both together.
        """
        return datetime(d.year, d.month, d.day, hour, mi)
    ap = (ap or "").replace(".", "").lower()
    if ap:
        got = at(on, h % 12 + (12 if ap == "pm" else 0))
    elif h > 12 or h == 0:
        got = at(on, h)
    elif part == "night" and (h == 12 or h <= 4):
        got = at(on + timedelta(1), h % 12)
    elif part:
        got = at(on, h % 12 + (0 if part == "morning" else 12))
    elif day is None or how == "today" or day == base.date():                  # the next time the clock shows it
        first = [x for x in (at(base.date(), h % 12), at(base.date(), h % 12 + 12)) if x > base]
        if first:
            return first[0], ""
        if day is not None and how != "weekday":
            return None, ""
        return at(base.date() + timedelta(7 if how == "weekday" else 1), h % 12 + (12 if h <= 6 or h == 12 else 0)), ""
    else:
        pm = h <= 6 or h == 12
        got = at(on, h % 12 + (12 if pm else 0))
        return got, f"I took {h}{f':{mi:02d}' if mi else ''} {'PM' if pm else 'AM'}."
    if got <= base:
        if day is None:
            got += timedelta(1)
        elif how == "weekday" and got.date() == base.date():
            got += timedelta(7)
        else:
            return None, ""
    return got, ""


def passed(text: str, base: datetime) -> bool:
    """Whether a request names a time today that is over already, such as "tonight at 11" at half past.

    Args:
        text (str): The request.
        base (datetime): Now.

    Returns:
        bool: True if so.
    """
    now = base.replace(tzinfo=None)
    if read(text, now) is not None:
        return False
    early = read(text, now.replace(hour=0, minute=0))
    return early is not None and early.at.date() == now.date() and early.at <= now


def read(text: str, base: datetime) -> Optional[Found]:
    """The day and time in a request.

    Args:
        text (str): The request.
        base (datetime): Now; its time zone is ignored.

    Returns:
        Optional[Found]: What was read, or None when nothing was, when it lies in the past or can't be made out.
    """
    base = base.replace(tzinfo=None, second=0, microsecond=0)
    text = text or ""
    t = text.lower().replace("’", "'").replace("\n", " ")
    if len(t) > 2000:
        return None
    if _rx(r"yesterday|last (?:week|month|year|night)").search(t):
        return None
    for rule, secs in _REL:
        if m := rule.search(t):
            at = base + timedelta(seconds=secs(m))
            return Found(at, True, True, "", [m.span()], _rest(text, [m.span()])) if at > base else None
    # The clock is read first and blanked out, so that "at 5 on 6 january" can't lose its 5 to the date.
    spans: list = []
    day, day_at, how, _ = _find_day(t, base.date())
    if day_at and day is None:
        return None
    u = t
    for a, b in day_at:
        u = u[:a] + "\x00" * (b - a) + u[b:]
    part = ""
    if m := _rx(r"(?:in the |at |this |the |early in the |late in the |late |early )?(?P<p>tonight|" + "|".join(_PART) + r")(?: ko| me| mein)?").search(u):
        part = "night" if m["p"] == "tonight" else _PART[m["p"]]
        spans.append(m.span())
        if m["p"] == "tonight" and day is None or m[0].startswith("this ") and day is None:
            day, how = base.date(), "today"
        u = u[:m.start()] + "\x00" * (m.end() - m.start()) + u[m.end():]
    clock: Optional[tuple[int, int, Optional[str]]] = None
    for kind, rule in _CLOCK:
        m = rule.search(u)
        if not m:
            continue
        g = m.groupdict()
        ap = g.get("ap")
        if kind == "word":
            clock = (0, 0, "midnight") if g["x"] in ("midnight", "aadhi raat") else (12, 0, "pm")
        elif kind == "past":
            clock = (int(_num(g["h"])), {"half": 30, "quarter": 15}.get(g["w"]) or int(_num(g["w"])), ap)
        elif kind == "to":
            h = int(_num(g["h"]))
            clock = (12 if h == 1 else h - 1, 60 - (15 if g["w"] == "quarter" else int(_num(g["w"]))), ap)
        elif kind == "hindi":
            h, w = int(_num(g["h"])), g["w"] or ""
            clock = (h - 1 or 12, 45, None) if w == "paune" else (h, 30 if w.startswith("sa") and "dhe" in w else 15 if w else int(g["mi"] or 0), None)
        else:
            mi = {"thirty": 30, "fifteen": 15, "forty-five": 45, "forty five": 45}.get(g.get("mi") or "") or int(g.get("mi") or 0)
            clock = (int(_num(g["h"])), mi, ap)
        spans.append(m.span())
        break
    spans += day_at
    if not spans:
        return None
    note = ""
    if clock and clock[2] == "midnight":
        got = datetime.combine(day or base.date(), datetime.min.time())
        if day is None or how == "today":
            got += timedelta(1)
    elif clock:
        got, note = _hour(*clock, part, base, day, how)
    elif part:
        got = datetime.combine(day or base.date(), datetime.min.time()).replace(hour=PARTS[part])
        if part == "night" and got <= base < got.replace(hour=22):
            got = got.replace(hour=22)
        if got <= base:
            if day is not None and how != "weekday":
                return None
            got += timedelta(7 if how == "weekday" else 1)
    elif how == "in":
        got = datetime.combine(day, base.time())
    else:
        got = datetime.combine(day, datetime.min.time()).replace(hour=9)
        note = "You gave no time, so I took 9 AM."
        if got <= base:
            if how != "weekday":
                return None
            got += timedelta(7)
    if got is None or got <= base:
        return None
    spans.sort()
    return Found(got, day is not None, bool(clock or part), note, spans, _rest(text, spans))


def _rest(text: str, spans: list) -> str:
    """The request without some of its parts.

    Args:
        text (str): The request.
        spans (list): The parts to leave out.

    Returns:
        str: What is left, tidied.
    """
    out, last = [], 0
    for a, b in sorted(spans):
        out.append(text[last:a])
        last = max(last, b)
    out.append(text[last:])
    left = re.sub(r"\s+", " ", " ".join(out)).strip()
    return re.sub(r"\s+(?:at|on|by|before|in|around|from|till|until|this|next|and|ko)$", "", left, flags=re.I).strip(" ,.;")
