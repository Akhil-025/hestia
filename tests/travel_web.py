"""Stand-ins for the travel sites Charon reads, in the form those sites answer. No test needs the internet."""
import json
import urllib.error
import urllib.parse
from datetime import date, timedelta

PLACES = {
    "goa": ("Goa", 15.49, 73.83, "India", "IN"), "chennai": ("Chennai", 13.08, 80.27, "India", "IN"), "hampi": ("Hampi", 15.33, 76.46, "India", "IN"), "bengaluru": ("Bengaluru", 12.97, 77.59, "India", "IN"),
    "mysuru": ("Mysuru", 12.30, 76.64, "India", "IN"), "bangkok": ("Bangkok", 13.75, 100.5, "Thailand", "TH"), "thailand": ("Thailand", 15.0, 101.0, "Thailand", "TH"), "india": ("India", 21.0, 78.0, "India", "IN"),
    "paris": ("Paris", 48.85, 2.35, "France", "FR"), "france": ("France", 46.0, 2.0, "France", "FR"), "rome": ("Rome", 41.89, 12.48, "Italy", "IT"), "venice": ("Venice", 45.44, 12.33, "Italy", "IT"),
}
GUIDE = """'''Goa''' is a state on the [[India|west coast]] of India, known for its beaches.
==Get around==
Buses run between towns. Many visitors rent a scooter; carry your licence, because the police check for it often on the coast roads.
==See==
* {{see
| name=Fort Aguada | url=http://x.org | lat=15.4920 | long=73.7737
| hours=09:30-18:00 | price=Free
| content=A Portuguese fort from 1612 with a lighthouse. {{dead link|date=x}}
}}
* {{see | name=Basilica of Bom Jesus | lat=15.5009 | long=73.9116 | content=A [[church]] that holds the remains of St Francis Xavier.}}
* {{see | name=Se Cathedral | lat=15.5037 | long=73.9120 | content=Large cathedral.}}
* {{see | name=Dudhsagar Falls | lat=15.3144 | long=74.3143 | content=A tall waterfall.}}
==Do==
* {{do | name=Spice farm tour | lat=15.4100 | long=74.0100 | content=Walk and lunch.}}
==Respect==
Cover shoulders and knees in churches and temples, and ask before you take photographs of people. Nudity on beaches is against the law here.
"""


class Web:
    """Answers like the real sites. ``down`` makes every request fail."""

    def __init__(self):
        """Start with everything reachable."""
        self.asked, self.down, self.advice_date, self.advice_text = [], False, "2026-12-01T10:00:00Z", "Updated information about roads."

    def __call__(self, url, timeout=15.0):
        """Answer one request.

        Args:
            url: The address.
            timeout: Unused.

        Returns:
            bytes: The page.
        """
        self.asked.append(url)
        if self.down:
            raise OSError("no network")
        u = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        if "geocoding" in u.netloc:
            p = PLACES.get(q["name"].lower())
            return json.dumps({"results": [dict(zip(("name", "latitude", "longitude", "country", "country_code"), p), population=5, timezone="Asia/Kolkata")]} if p else {}).encode()
        if "archive" in u.netloc:
            d, rows = date.fromisoformat(q["start_date"]), []
            while d <= date.fromisoformat(q["end_date"]):
                wet = d.month in (6, 7, 8, 9)
                rows.append((d.isoformat(), 38.0 if d.month in (4, 5) else 30.0 if wet else 27.0, 20.0, 12.0 if wet else 0.0))
                d += timedelta(days=1)
            return json.dumps({"daily": dict(zip(("time", "temperature_2m_max", "temperature_2m_min", "precipitation_sum"), map(list, zip(*rows))))}).encode()
        if u.netloc == "api.open-meteo.com":
            days = [(date(2026, 12, 26) + timedelta(days=i)).isoformat() for i in range(16)]
            return json.dumps({"daily": {"time": days, "temperature_2m_max": [31.0] * 16, "temperature_2m_min": [21.0] * 16, "precipitation_sum": [0.0] * 16, "precipitation_probability_max": [10, 50] * 8}}).encode()
        if "wikivoyage" in u.netloc:
            return json.dumps({"parse": {"title": q["page"], "wikitext": GUIDE}} if q["page"] == "Goa" else {"error": {"code": "missingtitle"}}).encode()
        if "gov.uk" in u.netloc:
            if u.path.endswith("/india"):
                raise urllib.error.HTTPError(url, 404, "missing", {}, None)
            return json.dumps({"public_updated_at": self.advice_date, "details": {"reviewed_at": self.advice_date, "change_description": self.advice_text, "alert_status": ["avoid_all_travel_to_parts"], "parts": [
                {"title": "Entry requirements", "body": "<h2>Passport validity</h2><p>x</p><h2>Vaccine requirements</h2><p>y</p>"},
                {"title": "Safety and security", "body": "<h2>Terrorism</h2><p>a</p><h2>Laws and cultural differences</h2><h3>Alcohol laws</h3><p>b</p><h3>Smoking bans</h3><p>c</p><h2>Transport risks</h2>"},
                {"title": "Getting help", "body": "<h3>Ambulance</h3><p>Dial 1669.</p><h3>Police</h3><p>Dial 191.</p>"}]}}).encode()
        if "passport-index" in url:
            rules = {"TH": "60", "FR": "visa required", "IT": "visa required", "NP": "visa free", "LK": "eta", "MV": "visa on arrival"}
            return ("Passport,Destination,Requirement\n" + "".join(f"IN,{c},{r}\n" for c, r in rules.items()) + "".join(f"IN,X{i},visa required\n" for i in range(120))).encode()
        if "overpass" in u.netloc:
            return json.dumps({"elements": [{"tags": {"name": "Taj Fort Aguada", "tourism": "hotel", "stars": "5"}}, {"tags": {"name": "Sea View", "tourism": "guest_house"}}, {"tags": {}}]}).encode()
        raise AssertionError(url)
