"""
modules/charon/api_skills.py

On the way: PIN codes, aircraft in the air, flights on time, the drive with today's traffic, charging points and facts about countries.
"""
from __future__ import annotations

import math
import re
import urllib.parse
from datetime import datetime
from typing import Any, Optional

from core import api_hub as hub
from core.skills import Skills, listed, plural

SKILLS = Skills("charon")
#: IATA to ICAO: what is printed on the ticket, and what the pilot says.
_LINES = {"AI": "AIC", "6E": "IGO", "IX": "AXB", "SG": "SEJ", "QP": "AKJ", "9I": "LLR", "S5": "SDG", "EK": "UAE", "QR": "QTR", "EY": "ETD", "SQ": "SIA", "BA": "BAW", "LH": "DLH", "AF": "AFR", "KL": "KLM", "UA": "UAL", "AA": "AAL", "DL": "DAL", "TG": "THA", "MH": "MAS", "CX": "CPA", "UL": "ALK", "TK": "THY", "FZ": "FDB", "G9": "ABY",
          "WY": "OMA", "GF": "GFA", "SV": "SVA", "KU": "KAC", "AK": "AXM", "TR": "TGW", "VS": "VIR", "NH": "ANA", "JL": "JAL", "KE": "KAL", "QF": "QFA", "AC": "ACA", "LX": "SWR", "VN": "HVN", "VJ": "VJC"}
_FLIGHT = r"(?P<{0}>[a-z0-9]{{2}}[ -]?\d{{1,4}})"


@SKILLS.add("charon_pin_code", r"(?:which|what) (?:area|place|city|post office) (?:is|has) (?:the )?(?:pin ?code )?(?P<n>\d{3} ?\d{3})", r"(?:look up |what is )?(?:the )?pin ?code (?P<n2>\d{3} ?\d{3})", r"(?:what(?:'s| is) )?(?:the )?pin ?code (?:of|for) (?P<p>[a-z .'-]+)")
def pin_code(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """The area of a PIN code, or the PIN code of a place.

    Say, for example: "which area is 411058".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``n`` is a code, ``p`` a place.

    Returns:
        tuple[str, dict]: Post offices.

    Raises:
        ValueError: When there is none.
    """
    code, place = re.sub(r"\D", "", m.get("n") or m.get("n2") or ""), (m.get("p") or "").strip()
    if not code and not place:
        raise ValueError("Which PIN code or place? For example \"which area is 411058\"")
    d = hub.get("postalpincode", "https://api.postalpincode.in/" + (f"pincode/{code}" if code else f"postoffice/{urllib.parse.quote(place)}"), ttl=86400 * 30, timeout=20)
    rows = (d or [{}])[0].get("PostOffice") or []
    if not rows:
        raise ValueError(f"India Post has no {'PIN code ' + code if code else 'post office called ' + place}")
    if code:
        r = rows[0]
        return f"{code} is {listed([x['Name'] for x in rows[:6]])}" + (f" and {len(rows) - 6} more" if len(rows) > 6 else "") + f", {r['District']} district, {r['State']}.", {"pincode": code, "district": r["District"], "state": r["State"], "offices": [x["Name"] for x in rows]}
    seen = list(dict.fromkeys((r.get("Pincode") or "", r["Name"], r["District"], r["State"]) for r in rows))
    return f"{place.title()}:\n" + "\n".join(f"- {c}: {n}, {dist}, {st}" for c, n, dist, st in seen[:8]), {"places": seen}


def _callsign(said: str) -> tuple[str, str]:
    """A flight number as printed and as used on the radio.

    Args:
        said (str): Such as "6e 2134".

    Returns:
        tuple[str, str]: Such as ("6E2134", "IGO2134").
    """
    s = re.sub(r"[ -]", "", said).upper()
    return s, _LINES.get(s[:2], s[:2]) + s[2:].lstrip("0")


@SKILLS.add("charon_live_flight", rf"where (?:is|has) (?:the )?(?:flight|plane) {_FLIGHT.format('f')}(?: (?:now|right now|got to))?", rf"(?:track|follow) (?:the )?flight {_FLIGHT.format('f2')}", rf"(?:is|has) (?:the )?flight {_FLIGHT.format('f3')} (?P<t>on time|late|delayed|landed|cancelled)(?: (?:today|yet))?", rf"(?P<t2>status) of (?:the )?flight {_FLIGHT.format('f4')}", rf"flight {_FLIGHT.format('f5')} (?P<t3>status)")
def live_flight(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Where a flight is in the air now, and with a key whether it is on time.

    Say, for example: "where is flight AI101".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``f`` is the flight.

    Returns:
        tuple[str, dict]: Route, position and delay.

    Raises:
        ValueError: When nothing is known.
    """
    said = next((m[k] for k in ("f", "f2", "f3", "f4", "f5") if m.get(k)), "")
    if not said:
        raise ValueError("Which flight? For example \"where is flight AI101\"")
    num, sign = _callsign(said)
    lines, data, trouble = [], {"flight": num}, []
    if (m.get("t") or m.get("t2") or m.get("t3")) and hub.ready("aviationstack"):
        try:
            rows = (hub.get("aviationstack", "https://api.aviationstack.com/v1/flights", {"flight_iata": num, "limit": 1}, ttl=600) or {}).get("data") or []
            if rows:
                r, a, b = rows[0], rows[0]["departure"], rows[0]["arrival"]
                clock = lambda t: str(t or "")[11:16]                 # noqa: E731
                lines.append(f"{num} on {r['flight_date']} is {r['flight_status']}: {a['airport']} {clock(a.get('actual') or a.get('estimated') or a['scheduled'])}" + (f", {a['delay']} minutes late" if a.get("delay") else "") + (f", terminal {a['terminal']}" if a.get("terminal") else "") + (f", gate {a['gate']}" if a.get("gate") else "") + f"; {b['airport']} {clock(b.get('estimated') or b['scheduled'])}" + (f", terminal {b['terminal']}" if b.get("terminal") else "") + ". Times are local.")
                data["flight_state"] = r["flight_status"]
        except ValueError as exc:
            trouble.append(str(exc))
    route = None
    try:
        got = (hub.get("adsb", f"https://api.adsbdb.com/v0/callsign/{sign}", ttl=86400) or {}).get("response")
        route = got.get("flightroute") if isinstance(got, dict) else None
        planes = (hub.get("adsb", f"https://api.adsb.lol/v2/callsign/{sign}", ttl=20) or {}).get("ac") or []
    except ValueError as exc:
        trouble.append(str(exc))
        planes = []
    if route:
        a, b = route["origin"], route["destination"]
        data["route"] = [a["iata_code"], b["iata_code"]]
        if not lines:
            lines.append(f"{num} ({route['airline']['name'] if route.get('airline') else sign}) usually flies from {a['municipality']} to {b['municipality']}.")
    p = next((x for x in planes if isinstance(x.get("lat"), (int, float))), None)
    if p:
        high = p.get("alt_baro")
        if high == "ground":
            lines.append("It is on the ground.")
        else:
            lines.append(f"It is in the air, {p['lat']:.1f}°, {p['lon']:.1f}°, {float(high or 0) * 0.0003048:.1f} km up at {float(p.get('gs') or 0) * 1.852:.0f} km/h.")
            if route:
                km = _km((p["lat"], p["lon"]), (route["destination"]["latitude"], route["destination"]["longitude"]))
                speed = float(p.get("gs") or 0) * 1.852
                lines[-1] = lines[-1][:-1] + f", {km:,.0f} km from {route['destination']['municipality']}" + (f", about {_hours(km / speed + 0.25)} to go." if speed > 300 else ".")
        lines.append(f"https://adsb.lol/?icao={p['hex']}")
        data.update(latitude=p["lat"], longitude=p["lon"])
    elif lines:
        lines.append("Nobody receives its signal at the moment: it is on the ground, over the sea, or the number is flown under another name.")
    if not lines:
        raise ValueError("; ".join(trouble) or f"I know nothing about {num}. Look at the airline's own page")
    return " ".join(lines), data


def _km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """The distance between two points on the earth.

    Args:
        a (tuple[float, float]): Latitude and longitude.
        b (tuple[float, float]): Latitude and longitude.

    Returns:
        float: Kilometres.
    """
    p, q, d = math.radians(a[0]), math.radians(b[0]), math.radians(b[1] - a[1])
    return 6371 * math.acos(max(-1.0, min(1.0, math.sin(p) * math.sin(q) + math.cos(p) * math.cos(q) * math.cos(d))))


def _hours(h: float) -> str:
    """A length of time in words.

    Args:
        h (float): Hours.

    Returns:
        str: Such as "2 h 10 min".
    """
    mins = round(h * 60)
    return f"{mins // 60} h {mins % 60} min" if mins >= 60 else f"{mins} min"


@SKILLS.add("charon_traffic", r"how(?:'s| is) (?:the )?traffic (?:from (?P<a>[\w .,'-]+?) )?(?:to|towards) (?P<b>[\w .,'-]+?)(?: (?:now|right now|today))?", r"how long (?:is|does|will) (?:the |it take to |it )?drive (?:from (?P<a2>[\w .,'-]+?) )?to (?P<b2>[\w .,'-]+?)(?: take)? (?:with|in) (?:the |today's |current )?traffic(?: (?:now|right now))?", r"(?:check |show )?(?:the )?traffic (?:from (?P<a3>[\w .,'-]+?) )?to (?P<b3>[\w .,'-]+)")
def traffic(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """The drive with the traffic there is now.

    Say, for example: "how is the traffic from Pune to Mumbai".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``a`` is the start, ``b`` the end.

    Returns:
        tuple[str, dict]: Distance, time and delay.

    Raises:
        ValueError: When the start isn't known.
    """
    start = m.get("a") or m.get("a2") or m.get("a3") or ch.home_city
    end = m.get("b") or m.get("b2") or m.get("b3") or ""
    if not end:
        raise ValueError("Where to? For example \"how is the traffic from Pune to Mumbai\"")
    if not start:
        raise ValueError("From where? Say \"traffic from Pune to ...\", or set charon.home_city in the config")
    if not hub.ready("openrouteservice"):
        hub.need("tomtom")
    a, b = hub.locate(start), hub.locate(end)

    def tomtom() -> Optional[dict]:
        """TomTom, with traffic.

        Returns:
            Optional[dict]: Kilometres, hours and delay.
        """
        r = (hub.get("tomtom", f"https://api.tomtom.com/routing/1/calculateRoute/{a[1]:.5f},{a[2]:.5f}:{b[1]:.5f},{b[2]:.5f}/json", {"traffic": "true", "computeTravelTimeFor": "all"}, ttl=120) or {}).get("routes") or []
        s = r[0]["summary"] if r else None
        return {"km": s["lengthInMeters"] / 1000, "hours": s["travelTimeInSeconds"] / 3600, "delay": s.get("trafficDelayInSeconds", 0) / 60, "usual": s.get("historicTrafficTravelTimeInSeconds", 0) / 3600, "live": True} if s else None

    def ors() -> Optional[dict]:
        """OpenRouteService, without traffic.

        Returns:
            Optional[dict]: Kilometres and hours.
        """
        f = (hub.get("openrouteservice", "https://api.openrouteservice.org/v2/directions/driving-car", {"start": f"{a[2]:.5f},{a[1]:.5f}", "end": f"{b[2]:.5f},{b[1]:.5f}"}, ttl=3600) or {}).get("features") or []
        s = f[0]["properties"]["summary"] if f else None
        return {"km": s["distance"] / 1000, "hours": s["duration"] / 3600, "live": False} if s else None
    source, d = hub.first(("tomtom", tomtom), ("openrouteservice", ors))
    names = f"{a[0].split(',')[0]} to {b[0].split(',')[0]}"
    if not d["live"]:
        return f"{names}: {d['km']:.0f} km, about {_hours(d['hours'])} on empty roads. For today's traffic I need a free TomTom key.", {**d, "source": source}
    more = f"{d['delay']:.0f} minutes of it are traffic jams" if d["delay"] >= 2 else "the road is free"
    usual = f"; usually it takes {_hours(d['usual'])} at this time" if d["usual"] and abs(d["usual"] - d["hours"]) > 0.1 else ""
    return f"{names}: {d['km']:.0f} km, {_hours(d['hours'])} if you leave now; {more}{usual}. You'd arrive around {datetime.fromtimestamp(datetime.now().timestamp() + d['hours'] * 3600):%H:%M}. It is measured from centre to centre.", {**d, "source": source}


@SKILLS.add("charon_charging", r"(?:find |show |where are |are there )?(?:the |any )?(?:ev|electric (?:car|vehicle|scooter)|car) charg(?:ers?|ing (?:points?|stations?))(?: (?:near|in|around|at) (?P<p>[\w .,'-]+))?")
def charging(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Charging points near a place.

    Say, for example: "ev chargers near Lonavala".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``p`` is the place.

    Returns:
        tuple[str, dict]: The points.

    Raises:
        ValueError: When the place isn't known or has none.
    """
    place = re.sub(r"^(?:me|here|my (?:home|place))$", "", m.get("p") or "", flags=re.I) or ch.home_city
    if not place:
        raise ValueError("Near where? For example \"ev chargers near Lonavala\"")
    hub.need("openchargemap")
    name, lat, lon = hub.locate(place)
    d = hub.get("openchargemap", "https://api.openchargemap.io/v3/poi", {"latitude": round(lat, 4), "longitude": round(lon, 4), "distance": 15, "distanceunit": "KM", "maxresults": 12, "compact": "true", "verbose": "false"}, ttl=3600) or []
    rows = [{"name": x["AddressInfo"].get("Title"), "street": x["AddressInfo"].get("AddressLine1"), "km": round(x["AddressInfo"].get("Distance") or 0, 1), "kw": max((c.get("PowerKW") or 0 for c in x.get("Connections") or []), default=0), "points": x.get("NumberOfPoints") or len(x.get("Connections") or [])} for x in d]
    if not rows:
        raise ValueError(f"Open Charge Map has no charging point within 15 km of {name}. It is filled in by volunteers, so there may be some")
    rows.sort(key=lambda r: r["km"])
    return f"Charging near {name}:\n" + "\n".join(f"- {r['name']}, {r['street'] or 'no street given'}, {r['km']} km" + (f", up to {r['kw']:g} kW" if r["kw"] else "") for r in rows[:7]) + "\nCall before you rely on one; the list is kept by volunteers.", {"chargers": rows}


@SKILLS.add("charon_country", r"(?:tell me |give me |some )?(?:the )?(?:basic )?facts (?:about|on) (?P<c>[a-z .'-]+)", r"what (?:currency|language|languages) (?:does|do|is|are) (?:they |people )?(?:(?:use|used|speak|spoken|have) )?(?:in )?(?P<c2>[a-z .'-]+?)(?: (?:use|speak|have))?", r"(?:what(?:'s| is) )?(?:the )?(?:capital|currency|dialling code|dial code|country code) of (?P<c3>[a-z .'-]+)", r"which countries (?:border|are next to) (?P<c4>[a-z .'-]+)")
def country(ch: Any, text: str, m: dict) -> tuple[str, dict]:
    """Capital, currency, languages, neighbours and size of a country, from a file on this computer.

    Say, for example: "facts about Bhutan" or "what is the capital of Mongolia".

    Args:
        ch (Any): Charon.
        text (str): The request.
        m (dict): ``c`` is the country.

    Returns:
        tuple[str, dict]: The facts.

    Raises:
        ValueError: When there is no such country.
    """
    from core.free_apis import find_country
    want = next((m[k] for k in ("c", "c2", "c3", "c4") if m.get(k)), "")
    c = find_country(want)
    if not c:
        raise ValueError(f"I don't know a country called {want}" if want else "Which country?")
    money = listed([f"{n} ({k})" for k, n in c["currencies"].items()])
    low = text.lower()
    if "capital" in low:
        return f"The capital of {c['name']} is {listed(c['capital'])}.", c
    if "currency" in low:
        return f"{c['name']} uses the {money}.", c
    if "language" in low:
        return f"In {c['name']}: {listed(c['languages'])}.", c
    if "code" in low:
        return f"{c['name']} is {c['dial']}, and {c['code']} on the internet and in parcels.", c
    near = f"It borders {listed(c['borders'])}." if c["borders"] else "It has no land border."
    if "border" in low or "next to" in low:
        return near.replace("It", c["name"], 1), c
    return f"{c['name']} ({c['official']}), {c['region']}. Capital {listed(c['capital']) or 'none'}; money: {money}; {'languages' if len(c['languages']) > 1 else 'language'}: {listed(c['languages'])}. {near} {c['area']:,.0f} km². Phone {c['dial']}. For Indians, ask \"do I need a visa for {c['name']}\".", {**c, "borders_count": plural(len(c["borders"]), "country", "countries")}
