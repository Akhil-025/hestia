"""
modules/charon/words.py

Reads travel details out of a sentence or a pasted confirmation: dates, times, places, prices, booking references,
flight and train numbers. No language model, so a date is never invented: what isn't there stays empty.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from core.dates import _MONTHS, future_day

_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORD = r"(?:st|nd|rd|th)?"
_DAY1 = rf"(?:(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?,? )?(?P<d>\d{{1,2}}){_ORD}(?: of)?[ -](?P<m>{_MON})\b\.?(?:,?[ -](?P<y>\d{{4}}|'\d{{2}}\b))?"
_MONTH_FIRST = rf"(?P<m>{_MON})\.? (?P<d>\d{{1,2}}){_ORD}\b(?!:)(?:,? (?P<y>\d{{4}}))?"
_ISO = r"(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})"
_DMY = r"(?P<d>\d{1,2})/(?P<m>\d{1,2})/(?P<y>\d{4}|\d{2})"
_ANY_DATE = [re.compile(rf"\b{p}", re.I) for p in (_ISO, _DMY, _DAY1, _MONTH_FIRST)]
KINDS = {
    "flight": r"flights?|air ?tickets?|plane", "train": r"trains?|railway|rail tickets?|irctc", "bus": r"bus(?:es)?|coach", "ferry": r"ferr(?:y|ies)|boat", "cruise": r"cruises?",
    "car": r"(?:rental|hire|self[- ]drive) cars?|car (?:rental|hire)s?|(?:rent|hire|hired|rented|booked) a car", "transfer": r"(?:airport|station) (?:transfer|pickup|pick-up|drop)s?|transfers?", "cab": r"cabs?|taxis?|uber|ola",
    "hostel": r"hostels?", "rental": r"airbnbs?|vacation rentals?|holiday homes?|homestays?|villas?|apartments?", "resort": r"resorts?", "hotel": r"hotels?|guest ?houses?|accommodations?|stays?|rooms?|lodges?",
    "activity": r"activit(?:y|ies)|tours?|tickets? (?:to|for) (?:the )?(?:museum|show|park)|safaris?",
}
MOVES, STAYS = ("flight", "train", "bus", "ferry", "cruise", "cab", "car", "transfer"), ("hotel", "hostel", "resort", "rental")
_CUR = {"₹": "INR", "rs": "INR", "inr": "INR", "rupees": "INR", "rupee": "INR", "$": "USD", "usd": "USD", "dollars": "USD", "€": "EUR", "eur": "EUR", "euros": "EUR", "£": "GBP", "gbp": "GBP", "pounds": "GBP",
        "aed": "AED", "dirhams": "AED", "sgd": "SGD", "thb": "THB", "baht": "THB", "jpy": "JPY", "yen": "JPY", "¥": "JPY", "myr": "MYR", "lkr": "LKR", "npr": "NPR", "aud": "AUD", "cad": "CAD", "chf": "CHF"}
_AIRLINES = (r"IndiGo|Air India Express|Air India|SpiceJet|Akasa Air|Vistara|Emirates|Etihad Airways|Etihad|Qatar Airways|Singapore Airlines|Lufthansa|British Airways|Air France|KLM|"
             r"SriLankan Airlines|Thai Airways|AirAsia|Malaysia Airlines|Scoot|Cathay Pacific|Turkish Airlines|Oman Air|flydubai|Air Arabia|Virgin Atlantic|United Airlines|Alliance Air|Star Air")
_CUR_RX = "|".join(sorted((re.escape(c) for c in _CUR), key=len, reverse=True))
_STOP = (r"(?= on\b| from\b| to\b| for\b| in\b(?! (?:the )?[a-z]+ city)| at\b| via\b| by\b| with\b| arriving\b| arrives\b| departing\b| leaving\b| returning\b| return\b| check|"
         rf" pnr\b| ref\b| confirmation\b| booking\b| seat\b| next\b| this\b| tomorrow\b| today\b| \d| (?:{_MON})\b|,|\.(?: |$)|;|\?|!|$)")


_SMALL = frozenset(("""a an the and or then of in at on to from for with by via near around during between until till through into my our your his her their me us i we you it is are was were be been has have had do does
did will would can could should may not no yes this that these those next last first new old one two three four five six seven eight nine ten day days night nights week weeks weekend weekends month months year years hour
hours minute minutes am pm today tomorrow tonight yesterday morning afternoon evening noon midnight daily everyday trip trips travel journey vacation holiday holidays tour tours business leisure family group solo road
international domestic honeymoon plan create start add make set up organise organize book booked reserve reserved find search look show get suggest need save store record log cancel cancelled canceled change modify move update
reschedule rebook delete remove forget got received refund refunds expect expected booking bookings reservation reservations confirmation number code pnr ref reference seat seats price fare cost costs costing paid spent spend
total budget expense expenses split shared equally everyone each flight flights train trains bus buses cab cabs taxi car cars rental rent rented hire hired ferry cruise transfer hotel hotels hostel hostels resort resorts room
rooms stay stays airbnb villa homestay apartment activity ticket tickets boarding pass passport passports visa visas insurance permit permits document documents expire expires expiring valid people person persons adults
adult passengers guests friends friend colleagues economy premium class business return round way arriving arrives arrive departing departs leaving leaves landing cheap cheapest best good direct per about how when where what
which who whom why much many long far time weather safe safety itinerary dinner lunch breakfast food coffee snacks scooter bike auto fuel petrol shopping late delayed delay missed check checkin check-in checkout check-out
option options compare points miles membership gold silver platinum diamond expiring prefer window aisle my mine rupees rs inr usd eur gbp dollars euros pounds k lakh as stop route order optimise optimize emergency contact
estimate track watch monitor list all any some another other if so also just already please approved applied rejected submitted granted denied tourist""").split())


def smarten(text: str) -> str:
    """Give names their capitals when a request has none, as in speech: "a hotel taj fort aguada in goa".

    Args:
        text (str): The request.

    Returns:
        str: The request; unchanged when it has capitals of its own.
    """
    if re.search(r"[A-Z]", re.sub(r"\bI\b", "", text)) or re.search(r":\\|https?:", text):
        return text
    t = re.sub(r"\b(flight|flights) ([a-z]{2}|[a-z]\d|\d[a-z]) ?-?(\d{2,4})\b", lambda m: f"{m.group(1)} {m.group(2).upper()} {m.group(3)}", text)
    return re.sub(r"\b[a-z][a-z']+\b", lambda m: m.group(0) if m.group(0) in _SMALL or m.group(0).split("'")[0] in _SMALL and "'" in m.group(0) else m.group(0)[0].upper() + m.group(0)[1:], t)


def _year(y: Optional[str], m: int, d: int, today: date) -> Optional[date]:
    """A date, with the year worked out when it isn't given: the next time that day comes.

    Args:
        y (Optional[str]): The year, two or four digits. Optional.
        m (int): Month.
        d (int): Day.
        today (date): The day that counts as today.

    Returns:
        Optional[date]: The date, or None if there is none.
    """
    try:
        if y:
            n = int(y.lstrip("'"))
            return date(n + 2000 if n < 100 else n, m, d)
        for year in range(today.year, min(today.year+9, 10000)):
            try:
                candidate = date(year, m, d)
            except ValueError:
                continue
            if candidate >= today - timedelta(days=1):
                return candidate
        return None
    except ValueError:
        return None


def dates(text: str, today: Optional[date] = None) -> list[date]:
    """Every date in a text, in order. "3 to 8 January" gives both.

    Args:
        text (str): The text.
        today (Optional[date]): The day that counts as today. Optional.

    Returns:
        list[date]: Every date in a text, in order.
    """
    now = today or date.today()
    # Give both ends of a range their month and year: "3-8 Jan 2027", "3 to 8 January", "Jan 3 to 8".
    t = re.sub(rf"\b(\d{{1,2}}){_ORD} ?(?:-|–|to|till|until|and) ?(\d{{1,2}}){_ORD}(?: of)? ({_MON})\b(,? \d{{4}})?", r"\1 \3\4 to \2 \3\4", text, flags=re.I)
    t = re.sub(rf"\b({_MON}) (\d{{1,2}}){_ORD} ?(?:-|–|to|till|until) ?(\d{{1,2}}){_ORD}\b(?! (?:{_MON}))(,? \d{{4}})?", r"\2 \1\4 to \3 \1\4", t, flags=re.I)
    hits: list[tuple[int, int, date]] = []
    for rx in _ANY_DATE:
        for m in rx.finditer(t):
            mon = _MONTHS.get(m["m"].lower()) if not m["m"].isdigit() else int(m["m"])
            d = _year(m["y"], int(mon or 0), int(m["d"]), now) if mon else None
            if d and not any(a < m.end() and m.start() < b for a, b, _ in hits):
                hits.append((m.start(), m.end(), d))
    for m in re.finditer(r"\b(?:day after tomorrow|tomorrow|today|tonight|(?:next |this |coming )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", t, re.I):
        w = m.group(0).lower()
        d = now if w in ("today", "tonight") else now + timedelta(days=1) if w == "tomorrow" else now + timedelta(days=2) if w.startswith("day") else future_day(re.sub(r"^(?:next|this|coming) ", "", w), now)
        if d and w.startswith("next ") and (d - now).days < 7 and d.isocalendar()[1] == now.isocalendar()[1]:
            d += timedelta(days=7)
        if d and not any(a < m.end() and m.start() < b for a, b, _ in hits):
            hits.append((m.start(), m.end(), d))
    out = [d for _, _, d in sorted(hits)]
    if not out and re.search(r"\b(?:this |next |coming )?weekend\b", t, re.I):
        sat = now + timedelta(days=(5 - now.weekday()) % 7 + (7 if re.search(r"next weekend", t, re.I) and now.weekday() < 5 else 0))
        out = [sat, sat + timedelta(days=1)]
    m = re.search(r"\b(?:for )?(\d{1,2}|a|one|two|three|four|five|six|seven|ten) (days?|nights?|weeks?)\b", t, re.I)
    if len(out) == 1 and m:
        n = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "ten": 10}.get(m.group(1).lower()) or int(m.group(1))
        n = n * 7 if m.group(2).lower().startswith("week") else n - 1 if m.group(2).lower().startswith("day") else n
        out.append(out[0] + timedelta(days=max(n, 0)))
    return out


def times(text: str) -> list[str]:
    """Every clock time in a text.

    Args:
        text (str): The text.

    Returns:
        list[str]: Times as ``HH:MM``, in order.
    """
    out = []
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s?(am|pm|a\.m\.|p\.m\.)(?!\w)|\b([01]?\d|2[0-3]):([0-5]\d)\b(?:\s?hrs?)?", text, re.I):
        if m.group(3):
            h = int(m.group(1))
            if 1 <= h <= 12 and int(m[2] or 0) < 60:
                out.append(f"{h % 12 + (12 if m.group(3).lower().startswith('p') else 0):02d}:{int(m.group(2) or 0):02d}")
        else:
            out.append(f"{int(m.group(4)):02d}:{m.group(5)}")
    return out


def money(text: str) -> Optional[tuple[float, str]]:
    """The price in a text.

    Args:
        text (str): The text.

    Returns:
        Optional[tuple[float, str]]: Amount and currency code (empty when none is written), or None.
    """
    num = r"(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)(?: ?(k|lakhs?))?"
    m = re.search(rf"({_CUR_RX})\.? ?{num}(?![\w:])", text, re.I)
    if m:
        cur, n, big = m.group(1), m.group(2), m.group(3)
    else:
        m = re.search(rf"\b{num} ?({_CUR_RX})(?!\w)", text, re.I)
        if m:
            n, big, cur = m.group(1), m.group(2), m.group(3)
        else:
            m = re.search(rf"\b(?:for|cost(?:s|ing)?|paid|price|fare|total|of|to|spent|budget(?: is)?)[: ]+{num}(?! ?(?:days?|nights?|weeks?|people|persons?|adults?|travell?ers?|pm|am|{_MON})\b)(?![\w:%/-])", text, re.I)
            if not m or float(m.group(1).replace(",", "")) < 50:
                return None
            n, big, cur = m.group(1), m.group(2), ""
    v = float(n.replace(",", "")) * (1000 if (big or "").lower() == "k" else 100_000 if big else 1)
    return v, _CUR.get(cur.lower(), "")


def kind_of(text: str) -> str:
    """The kind of booking a text is about.

    Args:
        text (str): The text.

    Returns:
        str: A key of ``KINDS``, or empty.
    """
    if re.search(r"\b(?:airline|e-?ticket|boarding pass|departure terminal)\b", text, re.I):
        return "flight"
    hits = [(m.start(), k) for k, rx in KINDS.items() if (m := re.search(rf"\b(?:{rx})\b", text, re.I))]
    hits.sort(key=lambda x: (x[0], list(KINDS).index(x[1])))
    # "airport transfer" also has "transfer"; a hotel's text may mention its rooms. The first word decides.
    return hits[0][1] if hits else ""


def _place(s: Optional[str]) -> str:
    """Tidy a place name.

    Args:
        s (Optional[str]): The words. Optional.

    Returns:
        str: The name.
    """
    p = re.sub(r"^(?:the|my) ", "", " ".join((s or "").split()).strip(" .,;:"), flags=re.I)
    p = re.sub(r"\s*\([A-Z]{3}\)$", "", p)
    return p if p != p.lower() else p.title()


def route(text: str) -> tuple[str, str]:
    """Where a journey starts and ends.

    Args:
        text (str): The request.

    Returns:
        tuple[str, str]: From and to; empty when not given.
    """
    a = re.search(rf"\bfrom (?:the )?([A-Za-z][A-Za-z .'-]*?(?: \([A-Z]{{3}}\))?){_STOP}", text, re.I)
    b = re.search(rf"\bto (?:the )?(?!book|find|see|pay|go\b|be\b)([A-Za-z][A-Za-z .'-]*?(?: \([A-Z]{{3}}\))?){_STOP}", text, re.I)
    if not a or not b:
        m = re.search(r"\b([A-Z][A-Za-z ]{2,30}?)(?: \([A-Z]{3}\))? ?(?:-|–|→|->) ?([A-Z][A-Za-z ]{2,30})\b", text)
        if m and not a and not b:
            return _place(m.group(1)), _place(m.group(2))
    ok = lambda s: bool(s) and not re.match(rf"^(?:{_MON}|monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today|next|this)\b", s, re.I)    # noqa: E731
    x, y = _place(a.group(1) if a else ""), _place(b.group(1) if b else "")
    return (x if ok(x) else ""), (y if ok(y) else "")


def where(text: str) -> str:
    """The place something is in ("hotels in Goa").

    Args:
        text (str): The text.

    Returns:
        str: The place, or empty.
    """
    for m in re.finditer(rf"\b(?:in|at|near|around) (?:the )?([A-Za-z][A-Za-z .'-]*?){_STOP}", text, re.I):
        p = m.group(1)
        if not re.match(rf"^(?:{_MON}|monday|tuesday|wednesday|thursday|friday|saturday|sunday|morning|evening|night|advance|total|case)\b", p, re.I):
            return _place(p)
    return ""


def people(text: str) -> int:
    """How many travel.

    Args:
        text (str): The text.

    Returns:
        int: The number; 0 when not given.
    """
    m = re.search(r"\b(\d{1,2}|one|two|three|four|five|six) (?:people|persons?|adults?|passengers?|travell?ers?|guests?|of us)\b", text, re.I)
    if not m:
        return 0
    return {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}.get(m.group(1).lower()) or int(m.group(1))


def booking(text: str, today: Optional[date] = None) -> dict[str, Any]:
    """Read a booking from your words or a pasted confirmation.

    Args:
        text (str): The text.
        today (Optional[date]): The day that counts as today. Optional.

    Returns:
        dict[str, Any]: ``kind``, ``number``, ``ref``, ``origin``, ``dest``, ``start``, ``end`` (ISO), ``price``,
            ``currency``, ``seat``, ``provider``; only what was found.
    """
    out: dict[str, Any] = {}
    kind = kind_of(text)
    m = re.search(r"\b(?:PNR|booking (?:ref(?:erence)?|id|code|number|no)|confirmation(?: (?:number|code|no))?|ref(?:erence)?(?: (?:number|no))?|record locator|reservation (?:number|code|id))\b\.?\s*(?:is|:|#|no\.?|number)?\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{3,19})\b", text, re.I)
    if m and re.search(r"\d", m.group(1)) or m and m.group(1).isupper():
        out["ref"] = m.group(1).upper()                         # type: ignore[union-attr]
    clean = text.replace(m.group(0), " ") if m else text
    f = re.search(r"\b((?:[A-Z]{2}|[A-Z]\d|\d[A-Z])[ -]?\d{2,4})\b(?! ?(?:am|pm|rs|inr|%))", clean)
    if f and kind in ("flight", "") and not re.match(r"(?:RS|AM|PM|NO)\b", f.group(1)):
        out["number"], kind = re.sub(r"[ -]", " ", f.group(1)) if " " in f.group(1) or "-" in f.group(1) else f"{f.group(1)[:2]} {f.group(1)[2:]}", kind or "flight"
    t = re.search(r"\b(\d{5})\b", clean)
    if kind == "train" and t:
        out["number"] = t.group(1)
        clean = clean.replace(t.group(1), " ", 1)
    out["kind"] = kind
    line = re.search(rf"\b({_AIRLINES})\b", clean) if kind == "flight" else None
    if line:
        out["provider"], clean = line.group(1), clean.replace(line.group(1), " ")
    body = clean.replace(f.group(1), " ") if f and "number" in out and kind == "flight" else clean
    o, d = route(body)
    ds, ts = dates(body, today), times(body)
    arr = re.search(r"\b(?:arriv\w*|lands?|reach\w*|till|until|drop-?off|check-?out)\b", body, re.I)
    if kind in STAYS:
        n = re.search(r"\b(?:hotel|hostel|resort|villa|homestay|airbnb|apartment|guest ?house|stay|room)\b(?: (?:called|named|at|in))?:? (?:the )?([A-Z][\w&'. -]+?)(?= in\b| from\b| on\b| for\b| near\b|,|;|\.(?: |$)|\n|$)", body)
        # "Taj Fort Aguada Resort": the name comes first in a confirmation.
        n2 = re.search(r"\b((?:[A-Z][\w&'.-]* ){1,5}(?:Hotel|Resort|Hostel|Inn|Palace|Lodge|Suites|Residency|Villa|Homestay))\b", body)
        n3 = re.search(r"\b(?:at|booked) (?:the )?([A-Z][\w&'.-]*(?: [A-Z][\w&'.-]*){0,5})", body)
        name = next((x.group(1).strip() for x in (n2, n, n3) if x), "")
        if name:
            out["provider"] = name
        out["dest"] = where(re.sub(rf"(?:\b(?:at|in) )?(?:the )?{re.escape(name)}", " ", body, flags=re.I) if name else body)
    elif kind == "activity":
        n = re.search(r"\b(?:tour|activity|safari)\b(?: (?:called|of|to|in))?:? (?:the )?([\w&'. -]+?)(?= from\b| on\b| for\b|,|;|\.(?: |$)|$)", body, re.I)
        out["provider"], out["dest"] = _place(n.group(1)) if n else "", where(body)
    else:
        out["origin"], out["dest"] = o, d or (where(body) if kind == "car" else "")
        n = re.search(r"\b(?:with|by|on) ([A-Z][A-Za-z]+(?: (?:Airlines|Airways|Air|India|Express|Travels|Rail|Cars))?)\b", body)
        if n and "provider" not in out and n.group(1).lower() not in _MONTHS and not re.match(r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)", n.group(1)):
            out["provider"] = n.group(1)
    if ds:
        first = ts[0] if ts else ""
        out["start"] = ds[0].isoformat() + (f"T{first}" if first else "")
        if kind in STAYS or kind == "car":
            if len(ds) > 1:
                out["end"] = ds[1].isoformat() + (f"T{ts[1]}" if len(ts) > 1 else "")
        elif len(ts) > 1 or arr and len(ds) > 1:
            day = ds[1] if len(ds) > 1 else ds[0]
            last = ts[1] if len(ts) > 1 else ""
            if last and len(ds) == 1 and last < first:          # lands after midnight
                day += timedelta(days=1)
            out["end"] = day.isoformat() + (f"T{last}" if last else "")
    p = money(clean)
    if p:
        out["price"], out["currency"] = p
    s = re.search(r"\bseats?(?: (?:number|no))?:? ?(\d{1,3}[A-K]|[A-Z]\d{1,2}[ -]?\d{0,3}(?:[A-Z]{0,2}))\b", text, re.I)
    if s:
        out["seat"] = s.group(1).upper()
    return {k: v for k, v in out.items() if v not in ("", None)}


def nice(iso: str, year: bool = False) -> str:
    """A date or date-time to show.

    Args:
        iso (str): Such as ``2027-01-03T06:40``.
        year (bool): Always show the year, and not only for a day far away. Defaults to ``False``.

    Returns:
        str: Such as ``Sun 3 Jan, 06:40``.
    """
    if not iso:
        return ""
    d = datetime.fromisoformat(iso)
    s = f"{d:%a} {d.day} {d:%b}" + (f" {d.year}" if year or not -60 < (d.date() - date.today()).days < 300 else "")
    return s + (f", {d:%H:%M}" if "T" in iso else "")
