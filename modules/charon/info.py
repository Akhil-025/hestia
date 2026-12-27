"""
modules/charon/info.py

Facts about places, from free public sources that need no key. Every answer is kept, so it still works offline later,
and every answer says where it comes from.

* Open-Meteo: where a place is, its forecast, and its weather in past years
* Wikivoyage: what to see, getting around, customs, food
* The UK government's travel advice: safety warnings, entry rules, local laws
* The Passport Index dataset: whether a passport needs a visa
* OpenStreetMap: hotels, and places a wheelchair can enter
"""
from __future__ import annotations

import csv
import html
import io
import json
import logging
import math
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Any, Callable, Optional

from modules.charon.store import TripStore

logger = logging.getLogger(__name__)

_AGENT = "Hestia-Charon/1.0 (personal assistant)"
_VISA = "https://raw.githubusercontent.com/imorte/passport-index-data/main/passport-index-tidy-iso2.csv"
_DAY = 86400.0
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


# Indian states and regions travellers name as if they were towns. The place search knows only towns, and found a Goa in the
# Philippines and a village in Tamil Nadu for Ladakh. Position (of the usual base there) and the towns whose guides list the sights.
_REGIONS: dict[str, tuple[float, float, tuple[str, ...]]] = {
    "goa": (15.49, 73.83, ("Panaji", "Old Goa", "Calangute", "Anjuna", "Margao", "Palolem")),
    "north goa": (15.55, 73.76, ("Calangute", "Anjuna", "Panaji")),
    "south goa": (15.27, 73.96, ("Margao", "Palolem", "Colva")),
    "ladakh": (34.16, 77.58, ("Leh", "Nubra Valley", "Pangong Tso")),
    "kashmir": (34.08, 74.80, ("Srinagar", "Gulmarg", "Pahalgam")),
    "himachal": (31.10, 77.17, ("Shimla", "Manali", "Dharamsala")),
    "himachal pradesh": (31.10, 77.17, ("Shimla", "Manali", "Dharamsala")),
    "uttarakhand": (30.32, 78.03, ("Rishikesh", "Mussoorie", "Nainital")),
    "rajasthan": (26.91, 75.79, ("Jaipur", "Udaipur", "Jodhpur", "Jaisalmer")),
    "kerala": (9.93, 76.27, ("Kochi", "Munnar", "Alappuzha", "Varkala")),
    "coorg": (12.42, 75.74, ("Madikeri",)),
    "sikkim": (27.33, 88.61, ("Gangtok", "Pelling")),
    "meghalaya": (25.57, 91.88, ("Shillong", "Cherrapunji")),
    "andaman": (11.62, 92.73, ("Port Blair", "Havelock Island")),
    "andamans": (11.62, 92.73, ("Port Blair", "Havelock Island")),
    "spiti": (32.23, 78.07, ("Kaza",)),
    "konkan": (16.99, 73.31, ("Ratnagiri", "Ganpatipule")),
}

class LookupFailed(RuntimeError):
    """A source couldn't be reached and nothing was saved earlier. The message is shown to the user."""


def _get(url: str, timeout: float = 15.0) -> bytes:
    """Fetch an address.

    Args:
        url (str): The address.
        timeout (float): Seconds to wait. Defaults to ``15.0``.

    Returns:
        bytes: The page.
    """
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": _AGENT}), timeout=timeout) as r:    # noqa: S310 (addresses below are https)
        return r.read()


def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distance as the crow flies.

    Args:
        a (tuple[float, float]): Latitude and longitude.
        b (tuple[float, float]): Latitude and longitude.

    Returns:
        float: Kilometres.
    """
    p, q = math.radians(a[0]), math.radians(b[0])
    h = math.sin((q - p) / 2) ** 2 + math.cos(p) * math.cos(q) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def plain(wikitext: str) -> str:
    """Wiki markup as plain sentences.

    Args:
        wikitext (str): The markup.

    Returns:
        str: The text.
    """
    t = re.sub(r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<gallery.*?</gallery>", "", wikitext, flags=re.S)
    for _ in range(4):
        t = re.sub(r"\{\{[^{}]*\}\}", "", t)
    t = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", "", t, flags=re.I)
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+ ?([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}|<[^>]+>|^[*#:;=]+\s*|\{\|.*?\|\}", "", t, flags=re.M | re.S)
    return re.sub(r"\n{2,}", "\n", html.unescape(t)).strip()


def short(text: str, most: int = 700) -> str:
    """The start of a text, cut at a sentence.

    Args:
        text (str): The text.
        most (int): Characters. Defaults to ``700``.

    Returns:
        str: The start.
    """
    t = " ".join(text.split())
    if len(t) <= most:
        return t
    cut = t[:most]
    i = max(cut.rfind(". "), cut.rfind("! "))
    return cut[:i + 1] if i > most // 3 else cut.rsplit(" ", 1)[0] + " ..."


class Info:
    """Looks things up, and remembers them."""

    def __init__(self, store: TripStore, get: Optional[Callable[[str], bytes]] = None) -> None:
        """Create the lookup.

        Args:
            store (TripStore): Where answers are kept.
            get (Optional[Callable[[str], bytes]]): Fetches an address; for tests. Optional.
        """
        self.store, self._get = store, get or _get
        self.home_code = "IN"                                           # among namesakes, the one at home is meant

    def _ask(self, key: str, url: str, days: float, read: Callable[[bytes], Any]) -> tuple[Any, float]:
        """Ask a source, or use the saved answer when it is fresh or the source can't be reached.

        Args:
            key (str): What is asked.
            url (str): Where.
            days (float): How long an answer stays fresh.
            read (Callable[[bytes], Any]): Turns the page into the answer.

        Returns:
            tuple[Any, float]: The answer, and when it was fetched.

        Raises:
            LookupFailed: If there is no answer, new or old.
        """
        old = self.store.cached(key)
        if old and time.time() - old[0] < days * _DAY:
            return old[1], old[0]
        try:
            body = read(self._get(url))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                body = None
            elif old:
                return old[1], old[0]
            else:
                raise LookupFailed(f"{urllib.parse.urlsplit(url).hostname} answered with error {exc.code}. Try again later.") from exc
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.info("Charon: %s failed: %s", key, exc)
            if old:
                return old[1], old[0]
            raise LookupFailed(f"I couldn't reach {urllib.parse.urlsplit(url).hostname}. I need the internet for this the first time.") from exc
        self.store.cache(key, body)
        return body, time.time()

    def place(self, name: str) -> Optional[dict]:
        """Where a place is.

        Args:
            name (str): The place.

        Returns:
            Optional[dict]: ``name``, ``lat``, ``lon``, ``country``, ``code`` and ``timezone``; None if there is no such place.
        """
        q = re.sub(r"\s+(?:airport|railway station|station|international)\b.*$", "", name, flags=re.I).strip() or name

        region = _REGIONS.get(q.lower())
        if region:
            return {"name": q.title(), "lat": region[0], "lon": region[1], "country": "India", "code": "IN", "timezone": "Asia/Kolkata"}

        def read(b: bytes) -> Optional[dict]:
            """Read the reply.

            Args:
                b (bytes): The page.

            Returns:
                Optional[dict]: The place.
            """
            rows = json.loads(b).get("results") or []
            if not rows:
                return None
            # The first is the best match by name; among equal names the largest is meant.
            same = [r for r in rows if r["name"].lower() == q.lower()] or [r for r in rows if q.lower() in r["name"].lower().split()] or rows
            r = max(same, key=lambda x: x.get("population") or 0)
            near = [x for x in same if x.get("country_code") == self.home_code]
            if near and (r.get("population") or 0) < 1_000_000:         # a small namesake abroad is hardly ever what you mean
                r = max(near, key=lambda x: x.get("population") or 0)
            return {"name": r["name"], "lat": r["latitude"], "lon": r["longitude"], "country": r.get("country", ""), "code": r.get("country_code", ""), "timezone": r.get("timezone", "")}
        return self._ask(f"place:{self.home_code}:{q.lower()}", "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({"name": q, "count": 10, "language": "en"}), 3650, read)[0]

    # -- weather -----------------------------------------------------------------
    def forecast(self, p: dict) -> dict[str, dict]:
        """The next sixteen days' weather.

        Args:
            p (dict): The place.

        Returns:
            dict[str, dict]: ISO day -> ``high``, ``low``, ``rain`` (mm) and ``chance`` (%).
        """
        url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({"latitude": p["lat"], "longitude": p["lon"], "timezone": "auto", "forecast_days": 16,
                                                                                  "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max"})

        def read(b: bytes) -> dict:
            """Read the reply.

            Args:
                b (bytes): The page.

            Returns:
                dict: Day -> weather.
            """
            d = json.loads(b)["daily"]
            return {t: {"high": h, "low": lo, "rain": r, "chance": c} for t, h, lo, r, c in
                    zip(d["time"], d["temperature_2m_max"], d["temperature_2m_min"], d["precipitation_sum"], d["precipitation_probability_max"])}
        return self._ask(f"forecast:{p['lat']:.2f},{p['lon']:.2f}", url, 0.25, read)[0]

    def climate(self, p: dict) -> dict[str, dict]:
        """What each month is usually like, from the last three full years.

        Args:
            p (dict): The place.

        Returns:
            dict[str, dict]: "1" to "12" -> ``high``, ``low``, ``rain`` (mm a month) and ``wet`` (rainy days).
        """
        last = date.today().year - 1
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode({"latitude": p["lat"], "longitude": p["lon"], "timezone": "auto", "start_date": f"{last - 2}-01-01", "end_date": f"{last}-12-31",
                                                                                         "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum"})

        def read(b: bytes) -> dict:
            """Average the days by month.

            Args:
                b (bytes): The page.

            Returns:
                dict: Month -> averages.
            """
            d = json.loads(b)["daily"]
            by: dict[int, list] = {m: [] for m in range(1, 13)}
            for t, h, lo, r in zip(d["time"], d["temperature_2m_max"], d["temperature_2m_min"], d["precipitation_sum"]):
                if h is not None and lo is not None:
                    by[int(t[5:7])].append((h, lo, r or 0.0))
            return {str(m): {"high": round(statistics.mean(x[0] for x in v), 1), "low": round(statistics.mean(x[1] for x in v), 1), "rain": round(sum(x[2] for x in v) / 3), "wet": round(sum(x[2] >= 1 for x in v) / 3)}
                    for m, v in by.items() if v}
        return self._ask(f"climate:{p['lat']:.2f},{p['lon']:.2f}", url, 200, read)[0]

    @staticmethod
    def comfort(c: dict) -> float:
        """How pleasant a month is, from 0 to 100: warm but not hot days, few rainy ones.

        Args:
            c (dict): The month's averages.

        Returns:
            float: The score.
        """
        return max(0.0, 100 - abs(c["high"] - 26) * (4 if c["high"] > 26 else 2.5) - c["wet"] * 2.5)

    # -- guides and advice ----------------------------------------------------------
    def guide(self, name: str) -> Optional[dict[str, str]]:
        """A Wikivoyage page by section, as markup.

        Args:
            name (str): The place.

        Returns:
            Optional[dict[str, str]]: Lower-case heading -> markup; None if there is no page.
        """
        url = "https://en.wikivoyage.org/w/api.php?" + urllib.parse.urlencode({"action": "parse", "page": name, "prop": "wikitext", "format": "json", "formatversion": 2, "redirects": 1})

        def read(b: bytes) -> Optional[dict]:
            """Split the page into sections.

            Args:
                b (bytes): The page.

            Returns:
                Optional[dict]: The sections.
            """
            d = json.loads(b)
            if "parse" not in d:
                return None
            parts = re.split(r"^==([^=].*?)==\s*$", d["parse"]["wikitext"], flags=re.M)
            return {"": parts[0], **{parts[i].strip().lower(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}}
        return self._ask(f"guide:{name.lower()}", url, 30, read)[0]

    def section(self, names: list[str], headings: tuple[str, ...]) -> Optional[tuple[str, str]]:
        """The first of some sections found in the guides of a place or its country.

        Args:
            names (list[str]): Pages to try, best first.
            headings (tuple[str, ...]): Sections to try.

        Returns:
            Optional[tuple[str, str]]: Page name and plain text.
        """
        for n in names:
            g = self.guide(n) if n else None
            for h in headings:
                t = plain((g or {}).get(h, ""))
                if len(t) > 80:
                    return n, t
        return None

    def sights(self, name: str) -> list[dict]:
        """Things to see and do, from the guide's listings.

        Args:
            name (str): The place.

        Returns:
            list[dict]: ``name``, ``about``, ``lat``, ``lon``, ``hours`` and ``price``; the ones with a position first.
        """
        towns = _REGIONS[name.lower()][2] if name.lower() in _REGIONS else ()
        if towns:                                                       # a region's own page mostly points to its towns
            seen = {s["name"].lower(): s for s in self._listed(name)}
            for t in towns:
                if len(seen) >= 40:
                    break
                try:
                    for s in self._listed(t):
                        seen.setdefault(s["name"].lower(), s)
                except LookupFailed:
                    logger.info("Charon: no guide for %s.", t)
            return sorted(seen.values(), key=lambda s: s["lat"] is None)
        return self._listed(name)

    def _listed(self, name: str) -> list[dict]:
        """The listings on one place's own page.

        Args:
            name (str): The place.

        Returns:
            list[dict]: As in ``sights``.
        """
        g = self.guide(name) or {}
        out = []
        for h in ("see", "do", "see and do"):
            for m in re.finditer(r"\{\{\s*(?:see|do|listing|marker)\b((?:[^{}]|\{\{[^{}]*\}\})*)\}\}", g.get(h, ""), re.I | re.S):
                f = {k.strip().lower(): v.strip() for k, v in re.findall(r"\|\s*([\w -]+?)\s*=\s*((?:[^|{}\[]|\[\[.*?\]\]|\[.*?\]|\{\{.*?\}\})*)", m.group(1), re.S)}
                if not f.get("name") or re.search(r"\bvolunteer", f["name"], re.I):
                    continue
                num = lambda x: float(x) if re.fullmatch(r"-?\d+(?:\.\d+)?", x or "") else None                # noqa: E731
                out.append({"name": plain(f["name"]), "about": short(plain(f.get("content", "")), 160), "lat": num(f.get("lat")), "lon": num(f.get("long") or f.get("lon")), "hours": plain(f.get("hours", "")), "price": plain(f.get("price", ""))})
        return sorted(out, key=lambda s: s["lat"] is None)

    def advice(self, country: str) -> Optional[dict]:
        """The UK government's travel advice for a country. The safety part applies to any traveller; the entry rules are for British passports.

        Args:
            country (str): The name of the country.

        Returns:
            Optional[dict]: ``updated``, ``change``, ``alert`` and ``parts`` (title -> text); None if there is none.
        """
        slug = {"united states": "usa", "united arab emirates": "united-arab-emirates", "türkiye": "turkey", "czechia": "czech-republic", "ivory coast": "cote-d-ivoire"}.get(country.lower(), re.sub(r"[^a-z]+", "-", country.lower()).strip("-"))

        def read(b: bytes) -> dict:
            """Read the reply.

            Args:
                b (bytes): The page.

            Returns:
                dict: The advice.
            """
            d = json.loads(b)
            x = d.get("details") or {}
            return {"updated": str(x.get("reviewed_at") or d.get("public_updated_at") or "")[:10], "change": plain(x.get("change_description") or ""), "alert": x.get("alert_status") or [],
                    "parts": {p["title"]: re.sub(r"<li[^>]*>", "\n- ", p.get("body", "")) for p in x.get("parts") or []}, "url": f"https://www.gov.uk/foreign-travel-advice/{slug}"}
        got, _ = self._ask(f"advice:{slug}", f"https://www.gov.uk/api/content/foreign-travel-advice/{slug}", 1, read)
        return got

    def visa(self, passport: str, code: str) -> Optional[tuple[str, str]]:
        """Whether a passport needs a visa for a country.

        Args:
            passport (str): Two-letter code of the passport's country.
            code (str): Two-letter code of the destination.

        Returns:
            Optional[tuple[str, str]]: The rule in the dataset's words, and the day it was fetched; None when unknown.
        """
        p, c = passport.upper(), code.upper()

        def read(b: bytes) -> dict:
            """Keep one passport's rows.

            Args:
                b (bytes): The dataset.

            Returns:
                dict: Destination -> rule.
            """
            rows = {r[1]: r[2] for r in csv.reader(io.StringIO(b.decode("utf-8"))) if len(r) == 3 and r[0] == p}
            if len(rows) < 100:
                raise ValueError("the visa dataset has an unexpected form")
            return rows
        rows, at = self._ask(f"visa:{p}", _VISA, 7, read)
        return (rows[c], date.fromtimestamp(at).isoformat()) if c in rows else None

    # -- the map ------------------------------------------------------------------
    def nearby(self, p: dict, what: str) -> list[dict]:
        """Places on OpenStreetMap around a point.

        Args:
            p (dict): The place.
            what (str): ``hotel``, ``hostel`` or ``accessible``.

        Returns:
            list[dict]: ``name``, ``kind`` and ``stars``.
        """
        tag = {"hotel": '["tourism"~"^(hotel|guest_house|resort)$"]', "hostel": '["tourism"="hostel"]', "accessible": '["wheelchair"="yes"]["tourism"]'}[what]
        q = f"[out:json][timeout:20];nwr{tag}[\"name\"](around:12000,{p['lat']},{p['lon']});out tags 60;"

        def read(b: bytes) -> list:
            """Read the reply.

            Args:
                b (bytes): The page.

            Returns:
                list: The places.
            """
            rows = [e.get("tags") or {} for e in json.loads(b)["elements"]]
            return [{"name": t["name"], "kind": t.get("tourism", ""), "stars": t.get("stars", "")} for t in rows if t.get("name")]
        return self._ask(f"near:{what}:{p['lat']:.2f},{p['lon']:.2f}", "https://overpass-api.de/api/interpreter?" + urllib.parse.urlencode({"data": q}), 60, read)[0]


def shortest(places: list[tuple[str, tuple[float, float]]], fixed_end: bool = False) -> list[int]:
    """The order that visits every place with the least distance, starting from the first.

    Exact up to eight places; above that, nearest-next improved by reversing stretches.

    Args:
        places (list[tuple[str, tuple[float, float]]]): Name and position.
        fixed_end (bool): Whether the last place must stay last. Defaults to ``False``.

    Returns:
        list[int]: Indexes in order.
    """
    import itertools
    n = len(places)
    if n < 3:
        return list(range(n))
    d = [[km(a[1], b[1]) for b in places] for a in places]

    def length(o: list[int]) -> float:
        """The distance of an order.

        Args:
            o (list[int]): The order.

        Returns:
            float: Kilometres.
        """
        return sum(d[a][b] for a, b in zip(o, o[1:]))
    tail = [n - 1] if fixed_end else []
    mid = [i for i in range(1, n) if i not in tail]
    if len(mid) <= 7:
        return min(([0, *m, *tail] for m in itertools.permutations(mid)), key=length)
    order, left = [0], set(mid)
    while left:
        k = min(left, key=lambda j: d[order[-1]][j])
        order.append(k)
        left.remove(k)
    order += tail
    better = True
    while better:
        better = False
        for i in range(1, n - 1 - len(tail)):
            for j in range(i + 1, n - len(tail)):
                new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                if length(new) < length(order) - 1e-6:
                    order, better = new, True
    return order


def spread(sights: list[dict], room: list[int]) -> list[list[dict]]:
    """Share sights out over days, evenly, so that each day stays in one area.

    Args:
        sights (list[dict]): The sights, best first.
        room (list[int]): How many fit on each day.

    Returns:
        list[list[dict]]: The sights of each day.
    """
    near, loose = [s for s in sights if s["lat"] is not None], [s for s in sights if s["lat"] is None]
    near = near[:sum(room)]
    out: list[list[dict]] = []
    for i, most in enumerate(room):
        open_days = sum(r > 0 for r in room[i:])
        want = min(most, -(-(len(near) + len(loose)) // open_days)) if open_days else 0
        day: list[dict] = []
        while len(day) < want and (near or loose):
            if not near:
                day.append(loose.pop(0))
            elif not day or day[-1]["lat"] is None:
                day.append(near.pop(0))                     # guides put the main sights first
            else:
                here = (day[-1]["lat"], day[-1]["lon"])
                k = min(range(len(near)), key=lambda j: km(here, (near[j]["lat"], near[j]["lon"])))
                if km(here, (near[k]["lat"], near[k]["lon"])) > 60:
                    break
                day.append(near.pop(k))
        out.append(day)
    return out


def days_between(a: str, b: str) -> list[str]:
    """Every day from one to another.

    Args:
        a (str): First ISO day.
        b (str): Last ISO day.

    Returns:
        list[str]: Every day from one to another.
    """
    x, y = date.fromisoformat(a[:10]), date.fromisoformat(b[:10])
    return [(x + timedelta(days=i)).isoformat() for i in range(min((y - x).days, 365) + 1)]
