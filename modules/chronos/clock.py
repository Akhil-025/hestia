"""Chronos' clock maths: world time, converting a time between zones, a meeting planner across zones, date
arithmetic in plain English, and finding free time in a day. Pure functions (the clock is passed in), so every rule
is testable without waiting for midnight.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Any, Callable, Iterable, Optional
from zoneinfo import ZoneInfo

from .recurrence import _CITY_TZ, _TZ_ABBREVIATIONS, parse_time_of_day, resolve_timezone_name

# A few more places people ask about, on top of the reminder city list.
EXTRA_CITY_TZ = {
    "washington": "America/New_York", "miami": "America/New_York", "atlanta": "America/New_York",
    "houston": "America/Chicago", "dallas": "America/Chicago", "austin": "America/Chicago",
    "phoenix": "America/Phoenix", "las vegas": "America/Los_Angeles", "san diego": "America/Los_Angeles",
    "san jose": "America/Los_Angeles", "silicon valley": "America/Los_Angeles", "california": "America/Los_Angeles",
    "texas": "America/Chicago", "mexico city": "America/Mexico_City", "montreal": "America/Toronto",
    "buenos aires": "America/Argentina/Buenos_Aires", "lisbon": "Europe/Lisbon", "dublin": "Europe/Dublin",
    "edinburgh": "Europe/London", "manchester": "Europe/London", "munich": "Europe/Berlin",
    "frankfurt": "Europe/Berlin", "stuttgart": "Europe/Berlin", "germany": "Europe/Berlin", "france": "Europe/Paris",
    "milan": "Europe/Rome", "italy": "Europe/Rome", "vienna": "Europe/Vienna", "prague": "Europe/Prague",
    "warsaw": "Europe/Warsaw", "stockholm": "Europe/Stockholm", "oslo": "Europe/Oslo",
    "copenhagen": "Europe/Copenhagen", "helsinki": "Europe/Helsinki", "athens": "Europe/Athens",
    "brussels": "Europe/Brussels", "netherlands": "Europe/Amsterdam", "geneva": "Europe/Zurich",
    "riyadh": "Asia/Riyadh", "doha": "Asia/Qatar", "qatar": "Asia/Qatar", "kuwait": "Asia/Kuwait",
    "muscat": "Asia/Muscat", "tehran": "Asia/Tehran", "tel aviv": "Asia/Jerusalem", "kabul": "Asia/Kabul",
    "kuala lumpur": "Asia/Kuala_Lumpur", "jakarta": "Asia/Jakarta", "manila": "Asia/Manila",
    "taipei": "Asia/Taipei", "ho chi minh city": "Asia/Ho_Chi_Minh", "hanoi": "Asia/Bangkok", "osaka": "Asia/Tokyo",
    "china": "Asia/Shanghai", "korea": "Asia/Seoul", "brisbane": "Australia/Brisbane",
    "adelaide": "Australia/Adelaide", "australia": "Australia/Sydney", "wellington": "Pacific/Auckland",
    "new zealand": "Pacific/Auckland", "cape town": "Africa/Johannesburg", "accra": "Africa/Accra",
    "addis ababa": "Africa/Addis_Ababa", "casablanca": "Africa/Casablanca", "chennai": "Asia/Kolkata",
    "ahmedabad": "Asia/Kolkata", "jaipur": "Asia/Kolkata", "goa": "Asia/Kolkata", "nepal": "Asia/Kathmandu",
    "sri lanka": "Asia/Colombo", "bangladesh": "Asia/Dhaka", "pakistan": "Asia/Karachi", "us": None, "usa": None,
}
PLACES = {**_CITY_TZ, **{k: v for k, v in EXTRA_CITY_TZ.items() if v}}
_SHORT_ABBR = {k for k in _TZ_ABBREVIATIONS if len(k) <= 2} | {"la", "uk"}   # match only in capitals ("LA", not "la")


@dataclass
class Place:
    """Place record."""
    label: str
    zone: str
    start: int
    end: int


def find_places(text: str) -> list[Place]:
    """Places and zones named in *text*, in order: cities ("Tokyo"), abbreviations ("PST", "IST"), IANA names.

    Args:
        text (str): The text.

    Returns:
        list[Place]: Places and zones named in *text*, in order: cities ("Tokyo"), abbreviations
            ("PST", "IST"), IANA names.
    """
    t = text or ""
    low = t.lower()
    found: list[Place] = []
    taken: list[tuple[int, int]] = []

    def free(a, b):
        """Whether a part of the sentence isn't used by another place yet.

        Args:
            a: The start of the time.
            b: The end of the time.

        Returns:
            The value of ``all((b <= s or a >= e for s, e in taken))``.
        """
        return all(b <= s or a >= e for s, e in taken)

    for name in sorted(PLACES, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w/]){re.escape(name)}(?![\w/])", low):
            if name in _SHORT_ABBR and t[m.start():m.end()] != name.upper():
                continue
            if free(m.start(), m.end()):
                found.append(Place(t[m.start():m.end()] if name in _SHORT_ABBR else name.title(), PLACES[name],
                                   m.start(), m.end()))
                taken.append((m.start(), m.end()))
    for abbr in sorted(_TZ_ABBREVIATIONS, key=len, reverse=True):
        for m in re.finditer(rf"(?<![\w/]){re.escape(abbr)}(?![\w/])", low):
            if len(abbr) <= 2 and t[m.start():m.end()] != abbr.upper():
                continue
            if abbr in ("est", "mt", "ct", "et", "pt") and t[m.start():m.end()].islower():
                continue                               # "est", "pt" as ordinary words
            if free(m.start(), m.end()):
                found.append(Place(abbr.upper(), _TZ_ABBREVIATIONS[abbr], m.start(), m.end()))
                taken.append((m.start(), m.end()))
    for m in re.finditer(r"\b[A-Za-z]+/[A-Za-z_]+(?:/[A-Za-z_]+)?\b", t):
        z = resolve_timezone_name(m.group(0))
        if z and free(m.start(), m.end()):
            found.append(Place(m.group(0), z, m.start(), m.end()))
            taken.append((m.start(), m.end()))
    found.sort(key=lambda p: p.start)
    return found


def _offset(dt: datetime) -> str:
    """Write how far a zone is from UTC.

    Args:
        dt (datetime): The time.

    Returns:
        str: How far a zone is from UTC.
    """
    off = dt.utcoffset() or timedelta()
    mins = int(off.total_seconds() // 60)
    sign = "+" if mins >= 0 else "-"
    mins = abs(mins)
    return f"UTC{sign}{mins // 60}" + (f":{mins % 60:02d}" if mins % 60 else "")


def _clock(dt: datetime) -> str:
    """Write a time as people say it.

    Args:
        dt (datetime): The time.

    Returns:
        str: A time as people say it.
    """
    return dt.strftime("%I:%M %p").lstrip("0")


def _day_word(dt: datetime, ref: datetime) -> str:
    """Say how a day lies to today: tomorrow, yesterday or its date.

    Args:
        dt (datetime): The time.
        ref (datetime): The day to count from.

    Returns:
        str: The finished text.
    """
    d = (dt.date() - ref.date()).days
    return {0: "", 1: " tomorrow", -1: " yesterday"}.get(d, f" on {dt:%a %d %b}")


def difference(a: datetime, b: datetime) -> str:
    """'4 hours 30 minutes ahead' of b, from a's offset minus b's.

    Args:
        a (datetime): The first time.
        b (datetime): The second time.

    Returns:
        str: The text.
    """
    diff = ((a.utcoffset() or timedelta()) - (b.utcoffset() or timedelta())).total_seconds() / 60
    if diff == 0:
        return "the same time as"
    h, m = divmod(int(abs(diff)), 60)
    span = (f"{h} hour{'s' if h != 1 else ''}" if h else "") + (f" {m} minutes" if m else "")
    return f"{span.strip()} {'ahead of' if diff > 0 else 'behind'}"


def world_time(places: list[Place], now_utc: datetime, home: ZoneInfo, home_label: str = "you") -> str:
    """Say what time it is in some places and how far that is from home.

    Args:
        places (list[Place]): The places.
        now_utc (datetime): The present time in UTC.
        home (ZoneInfo): Your time zone.
        home_label (str): What to call the place where you are. Defaults to ``'you'``.

    Returns:
        str: The finished text.
    """
    here = now_utc.astimezone(home)
    out = []
    for p in places:
        there = now_utc.astimezone(ZoneInfo(p.zone))
        out.append(f"In {p.label} it's {_clock(there)}{_day_word(there, here)} ({there:%A}, {_offset(there)}), "
                   f"{difference(there, here)} {home_label}.")
    return " ".join(out)


_HERE = re.compile(r"\b(?:here|my time|for me|local(?: time)?|in india|ist|our time)\b", re.I)


def convert(text: str, now_utc: datetime, home: ZoneInfo) -> Optional[dict]:
    """'3 pm IST in London', 'convert 9am PST to IST', 'what time is 6 pm New York here', 'when it's 10 am in
    Tokyo what time is it for me'. Returns {'from','to','src','dst','text'} or None.

    Args:
        text (str): The text to work on.
        now_utc (datetime): The present time in UTC.
        home (ZoneInfo): Your time zone.

    Returns:
        Optional[dict]: A dictionary with ``src``, ``dst``, ``from``, ``to`` and ``text``. None if
            ``tod is None`` or ``not places``.
    """
    tod = parse_time_of_day(text or "")
    if tod is None:
        return None
    hour, minute, (ts, te) = tod
    places = [p for p in find_places(text) if not (p.start < te and p.end > ts)]
    home_name = getattr(home, "key", "UTC")
    if not places:
        return None
    if len(places) >= 2:
        src, dst = places[0], places[-1]
        # "6 pm in London, what is it in Pune": time next to the first place; "Pune time at 6 pm London": nearest
        near = min(places, key=lambda p: min(abs(p.start - te), abs(ts - p.end)))
        if near is not src:
            src, dst = near, next(p for p in places if p is not near)
    else:
        p = places[0]
        after_time = 0 <= p.start - te <= 12 or 0 <= ts - p.end <= 3
        to_there = re.search(r"\b(?:in|to|for|at)\s+" + re.escape(text[p.start:p.end]), text, re.I) and not after_time
        if _HERE.search(text) and not to_there or after_time and not to_there:
            src, dst = p, Place("your time", home_name, -1, -1)
        else:
            src, dst = Place("your time", home_name, -1, -1), p
    zs, zd = ZoneInfo(src.zone), ZoneInfo(dst.zone)
    base = now_utc.astimezone(zs).date()
    if re.search(r"\btomorrow\b", text, re.I):
        base += timedelta(days=1)
    when = datetime.combine(base, dtime(hour, minute), tzinfo=zs)
    if not re.search(r"\b(?:today|tomorrow|yesterday|tonight)\b", text, re.I) and \
            when < now_utc.astimezone(zs) - timedelta(minutes=30):
        when += timedelta(days=1)          # "9 am PST" when it's already afternoon there means the next one
    there = when.astimezone(zd)
    day = "" if there.date() == when.date() else (" the next day" if there.date() > when.date() else " the day before")
    src_l = src.label if src.label != "your time" else "your time"
    dst_l = dst.label if dst.label != "your time" else "your time"
    return {"src": src_l, "dst": dst_l, "from": when.isoformat(), "to": there.isoformat(),
            "text": f"{_clock(when)} {src_l} is {_clock(there)}{day} {dst_l} ({there:%a %d %b})."}


def meeting_slots(zones: list[tuple[str, str]], day: date, work: tuple[int, int] = (9, 18),
                  ok: tuple[int, int] = (8, 21)) -> dict:
    """Hours on *day* that are inside working hours everywhere (else inside 'acceptable' hours, else the least bad
    hour). *zones*: [(label, iana)], the first is the user's. Times are given in every zone.

    Args:
        zones (list[tuple[str, str]]): *zones*: [(label, iana)], the first is the user's.
        day (date): The day it is about.
        work (tuple[int, int]): The working hours. Defaults to ``(9, 18)``.
        ok (tuple[int, int]): The hours that suit everyone. Defaults to ``(8, 21)``.

    Returns:
        dict: A dictionary with ``level``, ``windows`` and ``utc``.
    """
    first = ZoneInfo(zones[0][1])
    start = datetime.combine(day, dtime(0), tzinfo=first)
    hours = [start + timedelta(hours=h) for h in range(24)]

    def score(t: datetime, lo: int, hi: int) -> int:
        """How many people would have to meet outside these hours.

        Args:
            t (datetime): The time to rate.
            lo (int): The start of the time.
            hi (int): The end of the time.

        Returns:
            int: The computed value.
        """
        return sum(1 for _, z in zones if not lo <= t.astimezone(ZoneInfo(z)).hour < hi)

    def windows(lo, hi):
        """The stretches of time within these hours for everyone.

        Args:
            lo: The start of the time.
            hi: The end of the time.

        Returns:
            The stretches of time within these hours for everyone.
        """
        good = [t for t in hours if score(t, lo, hi) == 0]
        out, run = [], []
        for t in good:
            if run and t - run[-1] != timedelta(hours=1):
                out.append(run)
                run = []
            run.append(t)
        if run:
            out.append(run)
        return out

    level, wins = "working hours", windows(*work)
    if not wins:
        level, wins = "waking hours (8 am to 9 pm)", windows(*ok)
    if not wins:
        best = min(hours, key=lambda t: (score(t, *ok), score(t, *work)))
        level, wins = "no hour suits everyone; the least bad", [[best]]

    def fmt(run):
        """Write a possible time in every person's time zone.

        Args:
            run: The days that follow each other.

        Returns:
            The formatted text.
        """
        s, e = run[0], run[-1] + timedelta(hours=1)
        parts = [f"{_clock(s.astimezone(ZoneInfo(z)))}-{_clock(e.astimezone(ZoneInfo(z)))} {label}" for label, z in zones]
        return " = ".join(parts)
    return {"level": level, "windows": [fmt(w) for w in wins],
            "utc": [(w[0].astimezone(timezone.utc).isoformat(), len(w)) for w in wins]}


# ------------------------------------------------------------------ dates
_SETTINGS = {"DATE_ORDER": "DMY", "PREFER_DAY_OF_MONTH": "first", "RETURN_AS_TIMEZONE_AWARE": False}


def parse_day(text: str, today: date, prefer: str = "future",
              named: Optional[Callable[[str], Optional[date]]] = None) -> Optional[date]:
    """A date in plain words, relative to *today* ('15 Jan', 'next Friday', '2027-03-01', 'Christmas'). *named* maps
    saved countdown names ('my thesis defence') to dates.

    Args:
        text (str): The text to work on.
        today (date): The day that counts as today.
        prefer (str): Whether a day without a year lies ahead or behind. Defaults to ``'future'``.
        named (Optional[Callable[[str], Optional[date]]]): *named* maps saved countdown names ('my thesis
            defence') to dates. Optional.

    Returns:
        Optional[date]: The parsed day.
    """
    s = (text or "").strip(" ?.!,")
    if not s:
        return None
    if named is not None:
        d = named(s)
        if d is not None:
            return d
    fixed = {"christmas": (12, 25), "new year": (1, 1), "new year's day": (1, 1), "new years": (1, 1),
             "independence day": (8, 15), "republic day": (1, 26), "gandhi jayanti": (10, 2),
             "valentine's day": (2, 14), "valentines day": (2, 14), "halloween": (10, 31), "new year's eve": (12, 31)}
    key = re.sub(r"^(?:the\s+|this\s+|next\s+)", "", s.lower())
    if key in fixed:
        m, dd = fixed[key]
        d = date(today.year, m, dd)
        if prefer == "future" and d < today:
            d = date(today.year + 1, m, dd)
        if prefer == "past" and d > today:
            d = date(today.year - 1, m, dd)
        return d
    if re.fullmatch(r"(?:the\s+)?(?:end of (?:the\s+)?(?:this\s+)?month|month[- ]?end)", key):
        return date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    if re.fullmatch(r"(?:the\s+)?(?:end of (?:the\s+)?(?:this\s+)?year|year[- ]?end)", key):
        return date(today.year, 12, 31)
    import dateparser
    base = datetime.combine(today, dtime(12))
    dt = dateparser.parse(s, settings={**_SETTINGS, "RELATIVE_BASE": base,
                                       "PREFER_DATES_FROM": "past" if prefer == "past" else "future"})
    return dt.date() if dt else None


def _span(days: int) -> str:
    """Write a number of days, with weeks or months for longer ones.

    Args:
        days (int): Number of days.

    Returns:
        str: A number of days.
    """
    d = abs(days)
    if d < 14:
        return f"{d} day{'s' if d != 1 else ''}"
    w, r = divmod(d, 7)
    out = f"{d} days ({w} week{'s' if w != 1 else ''}" + (f" {r} day{'s' if r != 1 else ''}" if r else "") + ")"
    if d >= 60:
        out = out[:-1] + f", about {d / 30.44:.1f} months)"
    return out


def working_days(a: date, b: date, holidays: Iterable[date] = ()) -> int:
    """Mon-Fri days after *a* up to and including *b* (a < b), minus *holidays*.

    Args:
        a (date): The first day.
        b (date): The last day.
        holidays (Iterable[date]): The days that don't count as working days. Defaults to ``()``.

    Returns:
        int: The number.
    """
    if b <= a:
        return 0
    hol = set(holidays)
    n, d = 0, a + timedelta(days=1)
    while d <= b:
        if d.weekday() < 5 and d not in hol:
            n += 1
        d += timedelta(days=1)
    return n


def age(born: date, on: date) -> tuple[int, int, int]:
    """(years, months, days) from *born* to *on*.

    Args:
        born (date): The date of birth.
        on (date): The day for which the age is wanted.

    Returns:
        tuple[int, int, int]: In this order: ``y``, ``m`` and ``(on - last).days``.
    """
    months = (on.year - born.year) * 12 + on.month - born.month - (1 if on.day < born.day else 0)
    last = _shift(born, months, "month")
    if last > on:                              # a clamped month end (born on the 31st) overshot
        months -= 1
        last = _shift(born, months, "month")
    y, m = divmod(months, 12)
    return y, m, (on - last).days


_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
              "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "fifty": 50, "hundred": 100}


def _n(s: str) -> int:
    """Read a small number in words or digits.

    Args:
        s (str): The text.

    Returns:
        int: A small number in words or digits.
    """
    return int(s) if s.isdigit() else _NUM_WORDS.get(s.lower(), 0)


def _shift(d: date, n: int, unit: str) -> date:
    """Move a date by days, weeks, months or years.

    Args:
        d (date): The day.
        n (int): How many.
        unit (str): The unit.

    Returns:
        date: The date.
    """
    unit = unit.lower().rstrip("s")
    if unit == "day":
        return d + timedelta(days=n)
    if unit == "week":
        return d + timedelta(weeks=n)
    if unit == "fortnight":
        return d + timedelta(weeks=2 * n)
    months = n * (12 if unit == "year" else 1)
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def date_answer(text: str, today: date, named: Optional[Callable[[str], Optional[date]]] = None,
                holidays: Iterable[date] = ()) -> Optional[dict]:
    """Plain-English date questions. Returns {'text', ...} or None when it isn't one.

    Args:
        text (str): The text to work on.
        today (date): Today's date (injectable for tests).
        named (Optional[Callable[[str], Optional[date]]]): Finds a day by its name, such as a
            holiday. Optional.
        holidays (Iterable[date]): The days that don't count as working days. Defaults to ``()``.

    Returns:
        Optional[dict]: A dictionary with ``text`` and ``week``. None when there is nothing to give.
    """
    t = (text or "").strip()
    low = t.lower()
    nm = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|fifty|hundred)"
    unit = r"(days?|weeks?|fortnights?|months?|years?)"

    m = re.search(r"\b(?:what(?:'s| is)? the )?week(?: number)?\b.*\b(?:is it|today|this week|now)\b|\bwhich week (?:is it|of the year)", low)
    if m:
        y, w, _ = today.isocalendar()
        return {"text": f"It's week {w} of {y} (ISO).", "week": w}
    m = re.search(r"\bis (\d{4}) a leap year", low)
    if m:
        y = int(m.group(1))
        return {"text": f"{y} is {'' if calendar.isleap(y) else 'not '}a leap year.", "leap": calendar.isleap(y)}
    m = re.search(r"\bhow many days (?:are there )?in ([a-z]+)(?: (\d{4}))?", low)
    if m and m.group(1)[:3] in [x.lower() for x in calendar.month_abbr[1:]]:
        mi = [x.lower() for x in calendar.month_abbr].index(m.group(1)[:3])
        y = int(m.group(2) or today.year)
        n = calendar.monthrange(y, mi)[1]
        return {"text": f"{calendar.month_name[mi]} {y} has {n} days.", "days": n}
    m = re.search(r"\b(?:what )?day of the year\b", low)
    if m and not re.search(r"\b(?:until|till|between)\b", low):
        n = today.timetuple().tm_yday
        left = (date(today.year, 12, 31) - today).days
        return {"text": f"Today is day {n} of {today.year}; {left} days left in the year.", "day_of_year": n}
    # born on X / how old
    m = re.search(r"\b(?:born (?:on|in)?|birthday (?:is|was)?|age of (?:someone|a person) born(?: on)?)\s+(.+?)(?:[,?]|$)", low)
    if m and re.search(r"\bhow old|\bage\b|\bborn\b", low):
        b = parse_day(t[m.start(1):m.end(1)], today, "past")
        if b and b < today:
            y, mo, d = age(b, today)
            nxt = b.replace(year=today.year) if (b.month, b.day) != (2, 29) else date(today.year, 3, 1)
            if nxt <= today:
                nxt = nxt.replace(year=today.year + 1)
            return {"text": f"Born {b:%d %b %Y}: {y} years, {mo} months and {d} days old; next birthday in "
                            f"{_span((nxt - today).days)} ({nxt:%A %d %b}).", "age": [y, mo, d]}
    # N units from/after/before X, or ago
    m = re.search(rf"\b{nm}\s+{unit}\s+(from|after|before|ago|since|later|hence|back)\b"
                  rf"(?:\s+(?:now|today)|\s+(?!now\b|today\b)(.+?))?\s*(?:[?.!]|$)", low)
    if m:
        n, u, rel, anchor = _n(m.group(1)), m.group(2), m.group(3), m.group(4)
        base = today
        if anchor and rel in ("from", "after", "before", "since"):
            base = parse_day(t[m.start(4):m.end(4)], today, "future", named) or today
        sign = -1 if rel in ("before", "ago", "back") else 1
        d = _shift(base, sign * n, u)
        if base != today:
            phrase = f"{m.group(1)} {u} {'before' if sign < 0 else 'after'} {base:%d %b %Y} is"
        elif sign < 0:
            phrase = f"{m.group(1)} {u} ago was"
        else:
            phrase = f"{m.group(1)} {u} from today is"
        return {"text": f"{phrase[0].upper() + phrase[1:]} {d:%A, %d %B %Y}.", "date": d.isoformat()}
    m = re.search(rf"\bin\s+{nm}\s+{unit}\b", low)
    if m and re.search(r"\b(?:date|day|what|when)\b", low):
        d = _shift(today, _n(m.group(1)), m.group(2))
        return {"text": f"In {m.group(1)} {m.group(2)} it will be {d:%A, %d %B %Y}.", "date": d.isoformat()}
    # between X and Y
    m = re.search(r"\b(?:days?|weeks?|working days?|business days?|weekdays?)?\s*(?:between|from)\s+(.+?)\s+(?:and|to|till|until)\s+(.+?)(?:[?.!]|$)", low)
    if m and re.search(r"\bhow (?:many|long)|\bdays?\b|\bweeks?\b", low):
        a = parse_day(t[m.start(1):m.end(1)], today, "past", named)
        b = parse_day(t[m.start(2):m.end(2)], today, "future", named)
        if a and b:
            if b < a:
                a, b = b, a
            if re.search(r"working|business|weekdays?", low):
                n = working_days(a - timedelta(days=1), b, holidays)
                return {"text": f"{n} working days from {a:%d %b %Y} to {b:%d %b %Y} (Monday to Friday, both days "
                                "counted" + (", minus your marked holidays" if holidays else "") + ").", "days": n}
            n = (b - a).days
            return {"text": f"{_span(n)} from {a:%A %d %b %Y} to {b:%A %d %b %Y}.", "days": n}
    # until X
    m = re.search(r"\b(?:until|till|til|to|before|left (?:until|till|for|before))\s+(.+?)(?:[?.!]|$)", low)
    if m and re.search(r"\bhow (?:many|long|much time)|\bdays? (?:left|to go|remaining)|\bcount|"
                       r"^\W*(?:the\s+)?(?:number of\s+)?(?:(?:working|business|week)\s*)?days?\s+(?:until|till|til|to|before)\b", low):
        target = t[m.start(1):m.end(1)]
        d = parse_day(target, today, "future", named)
        if d:
            n = (d - today).days
            label = re.sub(r"^(?:my|the)\s+", "", target.strip(" ?.!"), flags=re.I)
            if re.search(r"working|business|weekdays?", low):
                w = working_days(today, d, holidays)
                return {"text": f"{w} working days until {label} ({d:%A %d %b %Y}).", "days": w}
            if n == 0:
                return {"text": f"{label.capitalize()} is today!", "days": 0}
            if n < 0:
                return {"text": f"{label.capitalize()} was {_span(-n)} ago ({d:%A %d %b %Y}).", "days": n}
            return {"text": f"{_span(n)} until {label} ({d:%A %d %b %Y}).", "days": n}
    # since / ago
    m = re.search(r"\b(?:since|ago was|long ago (?:was|did)|ago did)\s+(.+?)(?:[?.!]|$)", low) or \
        re.search(r"\bhow long ago (?:was|is)\s+(.+?)(?:[?.!]|$)", low)
    if m and re.search(r"\bhow (?:many|long)|\bdays? since\b", low):
        d = parse_day(t[m.start(1):m.end(1)], today, "past", named)
        if d:
            n = (today - d).days
            return {"text": f"{_span(n)} since {d:%A %d %b %Y}.", "days": n}
    # what day is X
    m = re.search(r"\bwhat (?:day(?: of the week)?|weekday) (?:is|was|will be|does|did|falls?(?: on)?)\s+(.+?)(?:\s+(?:fall|be|on))?(?:[?.!]|$)", low)
    if m:
        d = parse_day(t[m.start(1):m.end(1)], today, "future", named)
        if d:
            rel = (d - today).days
            when = "today" if rel == 0 else (f"in {_span(rel)}" if rel > 0 else f"{_span(-rel)} ago")
            return {"text": f"{d:%d %B %Y} is a {d:%A} ({when}).", "date": d.isoformat()}
    return None


# ------------------------------------------------------------------ free time
@dataclass
class Slot:
    """Slot record."""
    start: datetime
    end: datetime

    @property
    def minutes(self) -> int:
        """The length in minutes.

        Returns:
            int: The length in minutes.
        """
        return int((self.end - self.start).total_seconds() // 60)


PARTS = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 21), "night": (19, 23)}


def free_slots(items: Iterable[Any], day: date, tz: Any, now: datetime, *, window: tuple[int, int] = (9, 21),
               min_minutes: int = 30, default_minutes: int = 30) -> list[Slot]:
    """Gaps of at least *min_minutes* between timed agenda items on *day*, inside *window* hours, after *now*.

    Args:
        items (Iterable[Any]): Items to work on.
        day (date): The day it is about.
        tz (Any): Time zone to use.
        now (datetime): The present time.
        window (tuple[int, int]): The hours of the day to look at. Defaults to ``(9, 21)``.
        min_minutes (int): How long a free time must be, in minutes. Defaults to ``30``.
        default_minutes (int): How long a free time must be when you don't say it. Defaults to
            ``30``.

    Returns:
        list[Slot]: Gaps of at least *min_minutes* between timed agenda items on *day*, inside
            *window* hours, after *now*.
    """
    lo = datetime.combine(day, dtime(window[0] % 24), tzinfo=tz)
    hi = datetime.combine(day, dtime(min(window[1], 23), 59 if window[1] >= 24 else 0), tzinfo=tz)
    lo = max(lo, now.astimezone(tz))
    busy = []
    for it in items:
        when = getattr(it, "when", None)
        if when is None or getattr(it, "all_day", False):
            continue
        end = getattr(it, "end", None) or when + timedelta(minutes=default_minutes)
        busy.append((when.astimezone(tz), end.astimezone(tz)))
    busy.sort()
    out, cur = [], lo
    for s, e in busy:
        if e <= cur:
            continue
        if s > cur and (s - cur) >= timedelta(minutes=min_minutes):
            out.append(Slot(cur, min(s, hi)))
        cur = max(cur, e)
        if cur >= hi:
            break
    if hi - cur >= timedelta(minutes=min_minutes):
        out.append(Slot(cur, hi))
    return [s for s in out if s.minutes >= min_minutes]
