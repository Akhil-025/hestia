"""
modules/chronos/api_skills.py

What happens in the sky and on the ground, from free public services: earthquakes, disaster warnings, rocket launches, the space
station, solar storms, what happened on this day, and whether several weather forecasts agree.
"""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Any, Callable, Optional

from core import api_hub as hub
from core.skills import Skills, listed, plural

SKILLS = Skills("chronos")
_IN = r"(?: (?:in|near|around|for|at) (?P<p>[\w .,'-]+?))?"


def _spot(ch: Any, place: str) -> tuple[str, float, float]:
    """Where a place is; yours when none is named.

    Args:
        ch (Any): Chronos.
        place (str): The name, or "".

    Returns:
        tuple[str, float, float]: Its name, latitude and longitude.
    """
    place = re.sub(r"^(?:me|here|my (?:place|home|city|area|location))$", "", place.strip(), flags=re.I)
    return hub.locate(place) if place else ch._place_for({})


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """How far two points on the earth are apart.

    Args:
        a (tuple[float, float]): Latitude and longitude.
        b (tuple[float, float]): Latitude and longitude.

    Returns:
        float: Kilometres.
    """
    la, lb = math.radians(a[0]), math.radians(b[0])
    h = math.sin((lb - la) / 2) ** 2 + math.cos(la) * math.cos(lb) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return 12742.0 * math.asin(min(1.0, math.sqrt(h)))


def _local(ch: Any, t: datetime, short: bool = False) -> str:
    """A moment in your own time.

    Args:
        ch (Any): Chronos, for the time zone.
        t (datetime): The moment.
        short (bool): Only the time of day. Defaults to ``False``.

    Returns:
        str: Such as "Sun 27 Dec 14:05".
    """
    return t.astimezone(ch._tz).strftime("%H:%M" if short else "%a %d %b %H:%M")


@SKILLS.add("chronos_earthquakes", rf"(?:(?:was|were|is|are) there |have there been )?(?:any |an |a |recent |the latest |latest )*(?:earthquakes?|tremors?|quakes?){_IN}(?: (?:today|now|just now|just|recently|this week|lately|right now))?", r"did (?:the (?:ground|earth) (?:just )?shake|(?:you|we) (?:just )?feel (?:an? )?(?:earthquake|tremor))")
def earthquakes(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Earthquakes of the last week near a place, or the strongest in the world.

    Say, for example: "any earthquakes near Delhi".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``p`` is the place.

    Returns:
        tuple[str, dict]: The list.
    """
    world = bool(re.search(r"\b(?:world|globe|global|anywhere)\b", text, re.I))
    q: dict = {"format": "geojson", "orderby": "time", "limit": 8, "starttime": (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")}
    if world:
        name, here, q["minmagnitude"] = "the world", None, 6
    else:
        name, lat, lon = _spot(ch, m.get("p", ""))
        here = (lat, lon)
        q.update(latitude=round(lat, 2), longitude=round(lon, 2), maxradiuskm=500, minmagnitude=3)
    rows = []
    for f in (hub.get("usgs", "https://earthquake.usgs.gov/fdsnws/event/1/query", q, ttl=120) or {}).get("features") or []:
        p, (x, y, depth) = f["properties"], f["geometry"]["coordinates"][:3]
        rows.append({"magnitude": p.get("mag"), "place": p.get("place") or "at sea", "at": datetime.fromtimestamp(p["time"] / 1000, timezone.utc), "depth": depth, "km": round(distance_km(here, (y, x))) if here else None, "url": p.get("url")})
    if not rows:
        return f"No earthquake of {q['minmagnitude']} or stronger within 500 km of {name} in the last week. A quake of the last few minutes can still be missing.", {"earthquakes": []}
    lines = [f"Earthquakes {'of 6 or stronger in the world' if world else f'within 500 km of {name}'} in the last week:"]
    lines += [f"- {r['magnitude']:.1f}, {r['place']}, {_local(ch, r['at'])}, {r['depth']:.0f} km deep" + (f", {r['km']} km from there" if r["km"] is not None else "") for r in rows]
    return "\n".join(lines), {"earthquakes": [{**r, "at": r["at"].isoformat()} for r in rows]}


@SKILLS.add("chronos_disaster_alerts", rf"(?:are there |is there )?(?:any |current |the latest |latest )*(?:natural )?(?:disaster|cyclone|flood|tsunami|volcano) (?:alerts?|warnings?|news){_IN}(?: (?:today|now|right now))?", r"(?:any|are there any) (?:natural )?(?:disasters|cyclones|floods)(?: (?:in|near|around) (?P<p2>[\w .,'-]+?))?(?: (?:today|now|right now))?")
def disasters(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Warnings of the UN and EU disaster system, the nearest first when you name a place.

    Say, for example: "any disaster alerts".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``p`` or ``p2`` is the place.

    Returns:
        tuple[str, dict]: The warnings.
    """
    doc = hub.get("gdacs", "https://www.gdacs.org/gdacsapi/api/events/geteventlist/EVENTS4APP", ttl=900) or {}
    kinds = {"EQ": "Earthquake", "TC": "Cyclone", "FL": "Flood", "VO": "Volcano", "DR": "Drought", "WF": "Wildfire", "TS": "Tsunami"}
    place = m.get("p") or m.get("p2") or ""
    here = _spot(ch, place) if place else None
    rows = []
    for f in doc.get("features") or []:
        p, g = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or []
        level = str(p.get("alertlevel") or "").lower()
        if level not in ("orange", "red") and not here:
            continue
        km = round(distance_km(here[1:], (g[1], g[0]))) if here and len(g) >= 2 and all(isinstance(v, (int, float)) for v in g[:2]) else None
        if here and (km is None or km > 1500):
            continue
        rows.append({"kind": kinds.get(p.get("eventtype"), "Event"), "name": p.get("name") or p.get("description") or p.get("country") or "", "level": level, "country": p.get("country") or "", "km": km, "until": str(p.get("todate") or "")[:10]})
    rows = [dict(t) for t in dict.fromkeys(tuple(r.items()) for r in rows)]
    rows.sort(key=lambda r: ({"red": 0, "orange": 1}.get(r["level"], 2), r["km"] or 0))
    if not rows:
        return (f"No warnings within 1,500 km of {here[0]}." if here else "No orange or red warnings anywhere right now.") + " Your own weather office can still have a local one.", {"alerts": []}
    lines = [f"Disaster warnings{f' within 1,500 km of {here[0]}' if here else ' in the world, orange and red'}:"]
    lines += [f"- {r['level'].capitalize()}: {r['name']}" + (f" ({r['country']})" if r["country"] and r["country"] not in r["name"] else "") + (f", {r['km']} km away" if r["km"] is not None else "") for r in rows[:8]]
    return "\n".join(lines), {"alerts": rows}


@SKILLS.add("chronos_on_this_day", r"what (?:happened|took place) (?:on this day|today in history)(?: in history)?", r"(?:on this day|today in history|this day in history)", r"what (?:happened|took place) (?:in history )?on (?P<d>\d{1,2}(?:st|nd|rd|th)?(?: of)? [a-z]+|[a-z]+ \d{1,2}(?:st|nd|rd|th)?)(?: in history)?")
def on_this_day(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Events of this date in earlier years, from Wikipedia.

    Say, for example: "what happened on this day".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``d`` is another date.

    Returns:
        tuple[str, dict]: Five events.

    Raises:
        ValueError: When the date can't be read.
    """
    day = datetime.now(ch._tz).date()
    if m.get("d"):
        words = re.sub(r"(?<=\d)(?:st|nd|rd|th)|\bof\b", "", m["d"], flags=re.I)
        for shape in ("%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y"):
            try:
                day = datetime.strptime(" ".join(words.split()) + " 2024", shape).date()          # a leap year, so 29 February is a date
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"I can't read \"{m['d']}\" as a date")
    doc = hub.get("wikipedia", f"https://en.wikipedia.org/api/rest_v1/feed/onthisday/selected/{day:%m}/{day:%d}", ttl=43200) or {}
    rows = [{"year": e.get("year"), "text": e.get("text")} for e in doc.get("selected") or [] if e.get("text")]
    if not rows:
        raise ValueError(f"Wikipedia has nothing chosen for {day.day} {day:%B}")
    rows = sorted(rows[:: max(1, len(rows) // 5)][:5], key=lambda r: r["year"] or 0)
    return f"On {day.day} {day:%B}:\n" + "\n".join(f"- {r['year']}: {r['text']}" for r in rows), {"events": rows}


@SKILLS.add("chronos_space", r"when(?:'s| is) the next (?:rocket |space )?launch(?: (?:of|by|from) (?P<who>[\w .-]+))?", r"(?:next|upcoming) (?:rocket|space) launch(?:es)?(?: (?:of|by|from) (?P<who2>[\w .-]+))?", r"where(?:'s| is) (?:the )?(?P<iss>iss|international space station|space station)(?: (?:now|right now))?",
            r"when (?:can|will) i (?:next )?see (?:the )?(?P<pass>iss|international space station|space station)(?: (?:from|in|over) (?P<p>[\w .,'-]+))?", r"(?:is there|are there|any) (?:a |any )?(?P<sun>solar storms?|geomagnetic storms?|space weather)(?: (?:today|now|right now))?", r"(?P<sun2>space weather)(?: (?:today|now|report))?",
            r"(?:show me |what is |what's )?(?:nasa'?s? )(?P<apod>picture|photo|image) of the day", r"(?:are there |any )?(?P<rock>asteroids)(?: (?:near|close to|passing) (?:the )?earth)?(?: (?:today|this week))?", r"(?P<news>space news)")
def space(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Launches, the space station, solar storms, asteroids and NASA's picture of the day.

    Say, for example: "when is the next rocket launch".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): Which of them.

    Returns:
        tuple[str, dict]: The answer.

    Raises:
        ValueError: When there is nothing to tell.
    """
    low = text.lower()
    if m.get("pass") or ("see" in low and "station" in low):
        name, lat, lon = _spot(ch, m.get("p", ""))
        doc = hub.get("n2yo", f"https://api.n2yo.com/rest/v1/satellite/visualpasses/25544/{lat:.2f}/{lon:.2f}/0/7/120", ttl=3600) or {}
        rows = [{"at": datetime.fromtimestamp(p["startUTC"], timezone.utc), "minutes": round(p["duration"] / 60), "height": p["maxEl"], "from": p["startAzCompass"], "to": p["endAzCompass"]} for p in doc.get("passes") or [] if p.get("maxEl", 0) >= 20]
        if not rows:
            raise ValueError(f"The space station isn't well visible from {name} in the next week")
        return f"From {name} you can see the space station, if the sky is clear:\n" + "\n".join(f"- {_local(ch, r['at'])}, {plural(r['minutes'], 'minute')}, from {r['from']} to {r['to']}, up to {r['height']:.0f}° high" for r in rows[:5]), {"passes": [{**r, "at": r["at"].isoformat()} for r in rows]}
    if m.get("iss") or re.search(r"\b(?:iss|space station)\b", low):
        d = hub.get("issnow", "https://api.wheretheiss.at/v1/satellites/25544", ttl=5)
        lat, lon = d["latitude"], d["longitude"]
        words = f"{abs(lat):.1f}° {'north' if lat >= 0 else 'south'}, {abs(lon):.1f}° {'east' if lon >= 0 else 'west'}"
        return f"The space station is over {words}, {d['altitude']:.0f} km up, at {d['velocity']:,.0f} km/h, {'in sunlight' if d['visibility'] == 'daylight' else 'in the shadow of the earth'}. https://www.openstreetmap.org/?mlat={lat:.2f}&mlon={lon:.2f}&zoom=3", {"latitude": lat, "longitude": lon}
    if m.get("sun") or m.get("sun2") or "solar storm" in low or "space weather" in low:
        d = hub.get("swpc", "https://services.swpc.noaa.gov/products/noaa-scales.json", ttl=600)
        now, ahead = d["0"], [d[k]["G"]["Scale"] for k in ("1", "2", "3") if k in d]
        level = {k: int(now[k]["Scale"] or 0) for k in "RSG"}
        what = {"R": "radio blackouts", "S": "radiation", "G": "a magnetic storm"}
        on = [f"{what[k]} at level {v} of 5" for k, v in level.items() if v]
        worst = max((int(x or 0) for x in ahead), default=0)
        return (f"There is {listed(on)}." if on else "It is quiet: no solar storm.") + (f" A magnetic storm up to level {worst} of 5 is expected in the next three days." if worst else " None is expected in the next three days."), {"now": level, "ahead": worst}
    if m.get("apod") or "of the day" in low:
        d = hub.get("nasa", "https://api.nasa.gov/planetary/apod", ttl=21600, timeout=20) or {}
        first = re.split(r"(?<=[.!?]) ", str(d.get("explanation") or ""))[:2]
        return f"{d['title']} ({d['date']})\n{' '.join(first)}\n{d.get('hdurl') or d.get('url')}" + (f"\nPicture: {' '.join(str(d['copyright']).split())}" if d.get("copyright") else ""), {"title": d["title"], "url": d.get("url")}
    if m.get("rock") or "asteroid" in low:
        today = datetime.now(timezone.utc).date()
        d = hub.get("nasa", "https://api.nasa.gov/neo/rest/v1/feed", {"start_date": today.isoformat(), "end_date": (today + timedelta(days=2)).isoformat()}, ttl=21600, timeout=20) or {}
        rocks = sorted(({"name": n["name"].strip("()"), "metres": round(n["estimated_diameter"]["meters"]["estimated_diameter_max"]), "moon": round(float(n["close_approach_data"][0]["miss_distance"]["lunar"]), 1), "day": n["close_approach_data"][0]["close_approach_date"]} for x in (d.get("near_earth_objects") or {}).values() for n in x), key=lambda r: r["moon"])
        if not rocks:
            raise ValueError("NASA lists no asteroid that passes in the next three days")
        return f"{plural(len(rocks), 'asteroid')} pass in the next three days; none is on its way to us as far as NASA knows. The nearest:\n" + "\n".join(f"- {r['name']}, up to {r['metres']} m across, {r['day']}, {r['moon']:g} times as far as the moon" for r in rocks[:4]), {"asteroids": rocks}
    if m.get("news") or "space news" in low:
        d = hub.get("spaceflightnews", "https://api.spaceflightnewsapi.net/v4/articles/", {"limit": 6}, ttl=1800) or {}
        rows = [{"title": a["title"], "url": a["url"], "from": a.get("news_site")} for a in d.get("results") or []]
        if not rows:
            raise ValueError("There is no space news right now")
        return "Space news:\n" + "\n".join(f"- {r['title']} ({r['from']}) {r['url']}" for r in rows), {"articles": rows}
    who = m.get("who") or m.get("who2") or ""
    d = hub.get("spacedevs", "https://ll.thespacedevs.com/2.3.0/launches/upcoming/", {"limit": 5, "mode": "list", "format": "json", "hide_recent_previous": "true", "search": who or None}, ttl=1800) or {}
    now = datetime.now(timezone.utc)
    rows = [{"name": x["name"], "at": datetime.fromisoformat(x["net"].replace("Z", "+00:00")), "exact": (x.get("net_precision") or {}).get("abbrev") in ("SEC", "MIN", "HR"), "status": (x.get("status") or {}).get("name", "")} for x in d.get("results") or [] if x.get("net")]
    rows = [r for r in rows if r["at"] >= now - timedelta(minutes=30)]
    if not rows:
        raise ValueError("I found no coming launch" + (f" of {who}" if who else ""))
    return f"Next launches{f' of {who}' if who else ''}:\n" + "\n".join(f"- {r['name'].replace(' | ', ': ')}, " + (_local(ch, r["at"]) if r["exact"] else f"around {r['at']:%d %b %Y}") + (f" ({r['status'].lower()})" if r["status"] and "Go" not in r["status"] else "") for r in rows[:4]), {"launches": [{**r, "at": r["at"].isoformat()} for r in rows]}


def _norway(lat: float, lon: float, day: date, tz: Any) -> Optional[dict]:
    """The forecast of MET Norway for a day.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        day (date): The day it is about.
        tz (Any): Your time zone.

    Returns:
        Optional[dict]: ``high``, ``low``, ``mm``; None when the day is too far away.
    """
    d = hub.get("metno", "https://api.met.no/weatherapi/locationforecast/2.0/compact", {"lat": round(lat, 2), "lon": round(lon, 2)}, ttl=1800)
    temps, mm = [], 0.0
    for t in d["properties"]["timeseries"]:
        at = datetime.fromisoformat(t["time"].replace("Z", "+00:00")).astimezone(tz)
        if at.date() != day:
            continue
        temps.append(t["data"]["instant"]["details"]["air_temperature"])
        nxt = t["data"].get("next_1_hours") or t["data"].get("next_6_hours") or {}
        mm += float((nxt.get("details") or {}).get("precipitation_amount") or 0)
    return {"high": max(temps), "low": min(temps), "mm": round(mm, 1), "rain": None} if temps else None


def _openweather(lat: float, lon: float, day: date, tz: Any) -> Optional[dict]:
    """The forecast of OpenWeather for a day.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        day (date): The day it is about.
        tz (Any): Your time zone.

    Returns:
        Optional[dict]: The day, or None.
    """
    d = hub.get("openweather", "https://api.openweathermap.org/data/2.5/forecast", {"lat": round(lat, 2), "lon": round(lon, 2), "units": "metric"}, ttl=1800)
    rows = [x for x in d["list"] if datetime.fromtimestamp(x["dt"], tz).date() == day]
    return {"high": max(x["main"]["temp_max"] for x in rows), "low": min(x["main"]["temp_min"] for x in rows), "mm": round(sum((x.get("rain") or {}).get("3h", 0) for x in rows), 1), "rain": round(100 * max(x.get("pop", 0) for x in rows))} if rows else None


def _forecasts(lat: float, lon: float, day: date, tz: Any) -> list[tuple[str, Callable[[], Optional[dict]]]]:
    """Every weather service and how to ask it for one day.

    Args:
        lat (float): Latitude.
        lon (float): Longitude.
        day (date): The day it is about.
        tz (Any): Your time zone.

    Returns:
        list[tuple[str, Callable[[], Optional[dict]]]]: Service and question.
    """
    at, iso = f"{lat:.2f},{lon:.2f}", day.isoformat()

    def meteo() -> Optional[dict]:
        """Open-Meteo.

        Returns:
            Optional[dict]: The day.
        """
        d = hub.get("openmeteo", "https://api.open-meteo.com/v1/forecast", {"latitude": round(lat, 2), "longitude": round(lon, 2), "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max", "timezone": "auto", "start_date": iso, "end_date": iso}, ttl=1800)["daily"]
        return {"high": d["temperature_2m_max"][0], "low": d["temperature_2m_min"][0], "mm": d["precipitation_sum"][0], "rain": d["precipitation_probability_max"][0]}

    def weatherapi() -> Optional[dict]:
        """WeatherAPI, which looks three days ahead for free.

        Returns:
            Optional[dict]: The day.
        """
        days = hub.get("weatherapi", "https://api.weatherapi.com/v1/forecast.json", {"q": at, "days": 3}, ttl=1800)["forecast"]["forecastday"]
        return next(({"high": x["day"]["maxtemp_c"], "low": x["day"]["mintemp_c"], "mm": x["day"]["totalprecip_mm"], "rain": x["day"]["daily_chance_of_rain"]} for x in days if x["date"] == iso), None)

    def crossing() -> Optional[dict]:
        """Visual Crossing.

        Returns:
            Optional[dict]: The day.
        """
        x = hub.get("visualcrossing", f"https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/{at}/{iso}", {"unitGroup": "metric", "include": "days"}, ttl=1800)["days"][0]
        return {"high": x["tempmax"], "low": x["tempmin"], "mm": x.get("precip") or 0, "rain": x.get("precipprob")}

    def tomorrow() -> Optional[dict]:
        """Tomorrow.io.

        Returns:
            Optional[dict]: The day.
        """
        days = hub.get("tomorrow", "https://api.tomorrow.io/v4/weather/forecast", {"location": at, "timesteps": "1d", "units": "metric"}, ttl=1800)["timelines"]["daily"]
        return next(({"high": v["temperatureMax"], "low": v["temperatureMin"], "mm": v.get("rainAccumulationSum") or 0, "rain": v.get("precipitationProbabilityMax")} for v in (x["values"] for x in days if x["time"][:10] == iso)), None)

    return [("openmeteo", meteo), ("metno", lambda: _norway(lat, lon, day, tz)), ("weatherapi", weatherapi), ("openweather", lambda: _openweather(lat, lon, day, tz)), ("visualcrossing", crossing), ("tomorrow", tomorrow)]


@SKILLS.add("chronos_forecasts_agree", r"(?:do|will) (?:all )?(?:the )?(?:weather )?forecasts? agree(?: (?:for|in|on|about) (?P<p>[\w .,'-]+?))?(?: (?P<d>today|tomorrow|the day after tomorrow))?", r"(?:compare|check|cross-?check) (?:all )?(?:the )?(?:weather )?forecasts(?: (?:for|in) (?P<p2>[\w .,'-]+?))?(?: (?P<d2>today|tomorrow|the day after tomorrow))?", r"how (?:sure|certain) is (?:the )?(?:rain|weather|forecast)(?: (?:for|in) (?P<p3>[\w .,'-]+?))?(?: (?P<d3>today|tomorrow|the day after tomorrow))?")
def forecasts_agree(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Asks every weather service there is a key for and says how far they are apart.

    Say, for example: "do the forecasts agree for Pune tomorrow".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``p`` is the place, ``d`` the day.

    Returns:
        tuple[str, dict]: The comparison.

    Raises:
        ValueError: When fewer than two answer.
    """
    name, lat, lon = _spot(ch, m.get("p") or m.get("p2") or m.get("p3") or "")
    which = (m.get("d") or m.get("d2") or m.get("d3") or ("tomorrow" if "tomorrow" in text.lower() else "today")).lower()
    day = datetime.now(ch._tz).date() + timedelta(days={"today": 0, "tomorrow": 1}.get(which, 2))
    rows = {}
    for sid, ask in _forecasts(lat, lon, day, ch._tz):
        if not hub.ready(sid):
            continue
        try:
            got = ask()
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if got and got["high"] is not None:
            rows[hub.service(sid).name] = got
    if len(rows) < 2:
        raise ValueError("Fewer than two weather services answered, so there is nothing to compare")
    wet = [n for n, r in rows.items() if (r["mm"] or 0) >= 1 or (r["rain"] or 0) >= 50]
    highs = [r["high"] for r in rows.values()]
    share = len(wet) / len(rows)
    verdict = "All of them expect rain" if share == 1 else "None of them expects rain worth mentioning" if not wet else f"{len(wet)} of {len(rows)} expect rain, so it is uncertain"
    lines = [f"{name.split(',')[0]}, {day:%A}: {verdict}. The high is about {median(highs):.0f}°" + (f", give or take {(max(highs) - min(highs)) / 2:.0f}." if max(highs) - min(highs) >= 2 else "; they agree on that.")]
    lines += [f"- {n}: {r['low']:.0f} to {r['high']:.0f}°, {r['mm'] or 0:g} mm" + (f", {r['rain']:.0f}% chance of rain" if r["rain"] is not None else "") for n, r in rows.items()]
    return "\n".join(lines), {"place": name, "day": day.isoformat(), "forecasts": rows}


@SKILLS.add("chronos_air_station", r"what does the (?:nearest |official )?air (?:quality )?station(?: (?:in|near|at) (?P<p>[\w .,'-]+?))? (?:say|show|measure)", r"(?:the )?(?:official|measured) (?:air quality|aqi)(?: (?:in|near|at|for) (?P<p2>[\w .,'-]+))?")
def air_station(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """What the nearest official station measures, not a model.

    Say, for example: "what does the air station in Pune say".

    Args:
        ch (Any): Chronos.
        text (str): The request.
        m (dict): ``p`` is the place.

    Returns:
        tuple[str, dict]: The reading.

    Raises:
        ValueError: When there is no reading.
    """
    hub.need("waqi")
    name, lat, lon = _spot(ch, m.get("p") or m.get("p2") or "")
    d = (hub.get("waqi", f"https://api.waqi.info/feed/geo:{lat:.2f};{lon:.2f}/", ttl=900) or {})
    if d.get("status") != "ok" or not isinstance((d.get("data") or {}).get("aqi"), (int, float)):
        raise ValueError(f"No station near {name} has a reading right now")
    d = d["data"]
    aqi, at = int(d["aqi"]), (d.get("city") or {}).get("geo") or []
    word = next(w for top, w in ((50, "good"), (100, "fair"), (150, "unhealthy for sensitive people"), (200, "unhealthy"), (300, "very unhealthy"), (10**6, "hazardous")) if aqi <= top)
    km = f", {distance_km((lat, lon), (float(at[0]), float(at[1]))):.0f} km away" if len(at) == 2 else ""
    return f"{(d.get('city') or {}).get('name', 'The nearest station')}{km}: {aqi} on the American scale, {word}. Mostly {str(d.get('dominentpol') or 'fine dust').replace('pm25', 'PM2.5').replace('pm10', 'PM10')}, measured {(d.get('time') or {}).get('s', '')}.", {"aqi": aqi, "station": (d.get("city") or {}).get("name")}
